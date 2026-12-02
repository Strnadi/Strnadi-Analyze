"""Power STFT that never looks ahead: frame t ends at sample (t + 1) * hop.

`StftPower` splits its zero padding between both ends, so its frame t reaches
(n_fft - hop) / 2 samples (11 ms with the default window) past the end of the hop it stands for.
Here all the padding is on the left: frame t is the window [(t + 1) * hop - n_fft, (t + 1) * hop),
the most recent `n_fft` samples at the moment the hop is complete. Still exactly N / hop frames,
and the same two numerically equivalent paths (torch.stft for training, conv1d for export).
Origin: streaming variant (`model/strnadnet_causal.py`), 2026-11-29.
"""

import torch
import torch.nn.functional as F

from .stft_power import StftPower


class CausalStftPower(StftPower):
    def forward(self, wave):
        """Waveform (B, N) -> power (B, bin_hi - bin_lo, N // hop); no frame sees later samples."""
        # n_fft - hop zeros on the left only: the first window ends with the first hop
        padded = F.pad(wave.unsqueeze(1), (self.n_fft - self.hop, 0))  # (B, 1, N + n_fft - hop)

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

        # export path: the same DFT as two strided convolutions
        real_kernel, imag_kernel = self._dft_kernels()
        real = F.conv1d(padded, real_kernel, stride=self.hop)  # (B, bins, N // hop)
        imag = F.conv1d(padded, imag_kernel, stride=self.hop)  # (B, bins, N // hop)
        return real * real + imag * imag
