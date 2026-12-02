"""Kaldi-style log-mel filterbank ("fbank") for a whole batch, in torch.

AST, Bird-MAE, EAT and BEATs were all trained on `torchaudio.compliance.kaldi.fbank` features.
That function takes one clip at a time; this layer computes the same numbers for a batch
`(B, N)` in one go, so the pretrained encoders in `model/pretrained_audio_temporal.py` can keep
their preprocessing inside the model (training and serving then share it).

Steps, as in Kaldi with `snip_edges=True`: cut frames -> remove the mean of every frame ->
pre-emphasis -> window -> zero-pad to the next power of two -> power spectrum -> triangular mel
filters (linear in mel) -> natural log.

Checked against `torchaudio.compliance.kaldi.fbank` by `tests/check_pretrained_audio.py`.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def kaldi_mel_weights(sample_rate, n_fft, n_mels, low_freq=20.0, high_freq=0.0):
    """Kaldi's triangular mel filters as a float32 tensor (n_fft // 2 + 1, n_mels).

    The triangles are linear on the mel axis (not in Hz) and not area-normalised; the Nyquist bin
    gets weight zero. `high_freq <= 0` is counted down from the Nyquist frequency, as in Kaldi.
    """
    if high_freq <= 0.0:
        high_freq = sample_rate / 2.0 + high_freq

    def hz_to_mel(hz):
        return 1127.0 * torch.log(1.0 + hz / 700.0)

    mel_low = 1127.0 * math.log(1.0 + low_freq / 700.0)
    mel_high = 1127.0 * math.log(1.0 + high_freq / 700.0)
    mel_step = (mel_high - mel_low) / (n_mels + 1)

    filter_index = torch.arange(n_mels, dtype=torch.float64).unsqueeze(1)  # (n_mels, 1)
    left_mel = mel_low + filter_index * mel_step
    centre_mel = left_mel + mel_step
    right_mel = centre_mel + mel_step

    # mel value of every STFT bin except the Nyquist bin
    bin_hz = torch.arange(n_fft // 2, dtype=torch.float64) * (sample_rate / n_fft)
    bin_mel = hz_to_mel(bin_hz).unsqueeze(0)  # (1, n_fft // 2)

    rising = (bin_mel - left_mel) / (centre_mel - left_mel)
    falling = (right_mel - bin_mel) / (right_mel - centre_mel)
    weights = torch.minimum(rising, falling).clamp_min(0.0)  # (n_mels, n_fft // 2)
    weights = F.pad(weights, (0, 1))  # the Nyquist bin: weight zero
    return weights.T.contiguous().float()  # (n_fft // 2 + 1, n_mels)


class KaldiFbank(nn.Module):
    """Waveform (B, N) -> log-mel energies (B, T, n_mels), T = 1 + (N - window) // hop.

    Args:
        sample_rate: sample rate the encoder believes the audio has, Hz.
        n_mels: number of mel filters.
        frame_length_ms: window length, ms.
        frame_shift_ms: hop, ms.
        window: 'hanning' (AST, Bird-MAE, EAT) or 'povey' (Kaldi's default, BEATs).
        low_freq: lower edge of the first mel filter, Hz.
        high_freq: upper edge of the last filter, Hz; 0 means the Nyquist frequency.
        preemphasis: pre-emphasis coefficient.
        scale: the waveform is multiplied by this first (BEATs uses 2 ** 15, i.e. 16-bit integers).
    """

    def __init__(
        self,
        sample_rate=16000,
        n_mels=128,
        frame_length_ms=25.0,
        frame_shift_ms=10.0,
        window='hanning',
        low_freq=20.0,
        high_freq=0.0,
        preemphasis=0.97,
        scale=1.0,
    ):
        super().__init__()
        self.window_length = int(sample_rate * frame_length_ms * 0.001)
        self.hop = int(sample_rate * frame_shift_ms * 0.001)
        self.n_fft = 1 << (self.window_length - 1).bit_length()  # next power of two
        self.n_mels = n_mels
        self.preemphasis = preemphasis
        self.scale = scale

        hann = torch.hann_window(self.window_length, periodic=False, dtype=torch.float64)
        if window == 'hanning':
            window_values = hann
        elif window == 'povey':
            window_values = hann.pow(0.85)
        else:
            raise ValueError(f'unknown window {window!r}')
        self.register_buffer('window', window_values.float(), persistent=False)
        mel = kaldi_mel_weights(sample_rate, self.n_fft, n_mels, low_freq, high_freq)
        self.register_buffer('mel', mel, persistent=False)

    def n_frames(self, n_samples):
        """Number of frames this layer makes from `n_samples` samples."""
        return 1 + (n_samples - self.window_length) // self.hop

    def forward(self, wave):
        wave = wave * self.scale  # (B, N)
        frames = wave.unfold(-1, self.window_length, self.hop)  # (B, T, window)
        frames = frames - frames.mean(-1, keepdim=True)  # remove the DC offset of every frame
        # pre-emphasis inside the frame; the first sample uses itself as its predecessor
        previous = F.pad(frames, (1, 0), mode='replicate')[..., :-1]
        frames = frames - self.preemphasis * previous
        frames = frames * self.window
        spectrum = torch.fft.rfft(frames, n=self.n_fft)  # (B, T, n_fft // 2 + 1), zero-padded
        power = spectrum.real.square() + spectrum.imag.square()
        mel_energy = power @ self.mel  # (B, T, n_mels)
        # Kaldi's floor: the smallest float32 step, so silence gives log(1.19e-7) = -15.9
        return mel_energy.clamp_min(torch.finfo(torch.float32).eps).log()


# %% Quick look: shapes for 4 s of audio at 16 kHz and at 32 kHz
if __name__ == '__main__':
    for rate in (16000, 32000):
        layer = KaldiFbank(sample_rate=rate)
        features = layer(torch.randn(2, 4 * rate) * 0.1)
        print(f'{rate} Hz: {tuple(features.shape)}, n_fft {layer.n_fft}')
