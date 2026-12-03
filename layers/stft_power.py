"""Power STFT with exactly N / hop frames.

Two numerically equivalent paths: torch.stft (fast, training) and a conv1d DFT (only standard ops,
so the graph exports cleanly to ONNX). Only bins [bin_lo, bin_hi) are computed/kept.
Origin: research session (`strnadi_ml/features.py`).

The export path has two forms (`dft`). 'conv' is the DFT written as one convolution per bin: a
kernel of n_fft taps for every bin, the largest single cost of a small model's graph. 'split'
is the same DFT in two stages, for n_fft = b * b: with sample n = b m + r of a frame and bin
k = q + b j,

    X[q + b j] = sum_r W[r, q] e^(-2 pi i j r / b),
    W[r, q]    = sum_m window[b m + r] x[b m + r] e^(-2 pi i q (b m + r) / n_fft)

stage one is a grouped convolution over blocks of b samples (one group per r), stage two one
matrix product over r for the j that reach a kept bin: the same numbers with about a third of
the arithmetic (`serving/export_compact.py` writes the same thing node by node).
'split_frames' is 'split' with the frames as the first axis after stage one, the layout a
TFLite build wants (`_split_power`).

`window` longer than `n_fft` (a multiple of it) is for a hop longer than the DFT: every frame is
`window` samples under a Hann window of that length, and the spectrum is taken at the `n_fft`
frequencies only. That is every (window / n_fft)-th bin of the DFT of the whole frame, computed
exactly by adding the windowed frame's pieces of n_fft samples on top of each other first, so
it costs one DFT of n_fft per frame. The bins keep their spacing (and the filterbank its
matrix); each of them is narrower. `StftPower(1024, 1280, window=2048)`: a frame every 40 ms
from 64 ms of audio.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class StftPower(nn.Module):
    def __init__(self, n_fft=1024, hop=320, bin_lo=0, bin_hi=None, window=None):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.window = window or n_fft  # samples of audio in one frame
        assert self.window % n_fft == 0 and self.window >= hop, (n_fft, hop, window)
        self.bin_lo = bin_lo
        if bin_hi is None:
            bin_hi = n_fft // 2 + 1  # keep everything up to the last (Nyquist) bin
        self.bin_hi = bin_hi
        self.use_fft = True  # set False before export (see training/checkpoint.py::export_mode)
        self.dft = 'conv'  # the export path: 'conv', 'split' or 'split_frames'
        self._split = None  # cache of `_split_tables`
        self.register_buffer('win', torch.hann_window(self.window, periodic=True), persistent=False)
        self._kernels = None  # cache of `_dft_kernels`

    def _dft_kernels(self):
        """Windowed DFT basis as conv1d kernels: (real, imaginary), each (bins, 1, window).

        Built on first use and again when the module has moved to another device."""
        cache_is_stale = self._kernels is None or self._kernels[0].device != self.win.device
        if cache_is_stale:
            device = self.win.device
            bin_index = torch.arange(self.bin_lo, self.bin_hi, device=device).float()[:, None]
            sample_index = torch.arange(self.window, device=device).float()[None]
            # phase of bin k at sample n: 2 * pi * k * n / n_fft (it repeats every n_fft samples)
            angle = 2 * math.pi * bin_index * sample_index / self.n_fft  # (bins, window)
            real_kernel = (torch.cos(angle) * self.win)[:, None, :]  # (bins, 1, window)
            imag_kernel = (-torch.sin(angle) * self.win)[:, None, :]  # (bins, 1, window)
            self._kernels = (real_kernel, imag_kernel)
        return self._kernels

    def _split_tables(self):
        """(stage-one kernels (b * 2 b, 1, window / b), stage-two matrix (2 j, 2 b), b, the kept
        j as a range) of the two-stage DFT."""
        if self._split is None or self._split[0].device != self.win.device:
            b = math.isqrt(self.n_fft)
            assert b * b == self.n_fft and self.hop % b == 0, (
                'the split DFT needs n_fft = b * b and a hop that is a multiple of b'
            )
            device = self.win.device
            block = torch.arange(self.window // b, device=device)  # m
            offset = torch.arange(b, device=device)  # r, and q
            sample = b * block[None, :] + offset[:, None]  # (r, m): b m + r
            turns = (sample[:, None, :] * offset[None, :, None]) % self.n_fft  # (r, q, m)
            phase = 2 * math.pi * turns.double() / self.n_fft
            first = torch.stack([torch.cos(phase), -torch.sin(phase)], 1)  # (r, re | im, q, m)
            first = first * self.win.double()[sample][:, None, None, :]
            j_lo, j_hi = self.bin_lo // b, (self.bin_hi - 1) // b + 1
            j = torch.arange(j_lo, j_hi, device=device)
            angle = 2 * math.pi * ((j[:, None] * offset[None, :]) % b).double() / b  # (j, r)
            cos, sin = torch.cos(angle), torch.sin(angle)
            real_rows = torch.stack([cos, sin], 2).flatten(1)  # (j, (r, re | im))
            imag_rows = torch.stack([-sin, cos], 2).flatten(1)
            self._split = (
                first.reshape(2 * b * b, 1, -1).float(),
                torch.cat([real_rows, imag_rows]).float(),
                b,
                (j_lo, j_hi),
            )
        return self._split

    def _split_power(self, padded):
        """Padded signal (B, 1, N') -> power (B, bins, frames) by the two-stage DFT.

        Two layouts of the same arithmetic. 'split' keeps the frames last and does stage two
        as one matrix product: the faster one in ONNX Runtime. 'split_frames' puts the frames
        first after stage one: a converter that keeps channels last (TFLite) otherwise has to
        turn the largest tensor of the graph around between the two stages, which at 400
        frames cost more than both stages together."""
        first, second, b, (j_lo, j_hi) = self._split_tables()
        n_j, batch = j_hi - j_lo, padded.shape[0]
        blocks = padded.reshape(batch, -1, b).transpose(1, 2)  # (B, r, N' / b)
        w = F.conv1d(blocks, first, stride=self.hop // b, groups=b)  # (B, (r, re | im, q), T)
        kept = slice(self.bin_lo - b * j_lo, self.bin_hi - b * j_lo)
        if self.dft == 'split_frames':
            rows = w.transpose(1, 2).reshape(batch, -1, 2 * b, b)  # (B, T, (r, re | im), q)
            x = torch.matmul(second, rows)  # (B, T, (re | im, j), q)
            power = x[:, :, :n_j] * x[:, :, :n_j] + x[:, :, n_j:] * x[:, :, n_j:]
            return power.reshape(batch, -1, n_j * b)[:, :, kept].transpose(1, 2)  # bin b j + q
        n_frames = w.shape[2]
        rows = w.reshape(batch, 2 * b, b * n_frames)  # ((r, re | im), (q, T))
        x = torch.matmul(second, rows)  # (B, (re | im, j), (q, T))
        power = x[:, :n_j] * x[:, :n_j] + x[:, n_j:] * x[:, n_j:]  # (B, j, (q, T))
        return power.reshape(batch, n_j * b, n_frames)[:, kept]  # bin b j + q

    def forward(self, wave):
        """Waveform (B, N) -> power (B, bin_hi - bin_lo, N // hop)."""
        # window - hop samples of zero padding in total, split between both ends, give exactly
        # N // hop frames
        total_padding = self.window - self.hop
        left = total_padding // 2
        right = total_padding - left
        padded = F.pad(wave.unsqueeze(1), (left, right))  # (B, 1, N + window - hop)

        if self.use_fft and self.window > self.n_fft:
            frames = padded.squeeze(1).unfold(1, self.window, self.hop) * self.win  # (B, T, window)
            folded = frames.unflatten(2, (-1, self.n_fft)).sum(2)  # (B, T, n_fft)
            spectrum = torch.fft.rfft(folded, dim=2)[:, :, self.bin_lo : self.bin_hi]
            return (spectrum.real**2 + spectrum.imag**2).transpose(1, 2)
        if self.use_fft:
            spectrum = torch.stft(
                padded.squeeze(1),
                self.n_fft,
                self.hop,
                window=self.win,
                center=False,
                return_complex=True,
            )  # complex (B, n_fft // 2 + 1, N // hop)
            spectrum = spectrum[:, self.bin_lo : self.bin_hi]
            return spectrum.real**2 + spectrum.imag**2

        if self.dft != 'conv':
            return self._split_power(padded)
        # export path: the same DFT as two strided convolutions
        real_kernel, imag_kernel = self._dft_kernels()
        real = F.conv1d(padded, real_kernel, stride=self.hop)  # (B, bins, N // hop)
        imag = F.conv1d(padded, imag_kernel, stride=self.hop)  # (B, bins, N // hop)
        return real * real + imag * imag
