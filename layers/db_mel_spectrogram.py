"""Mel spectrogram in decibels, the way torchaudio builds it: `Spectrogram` -> `MelScale` ->
`AmplitudeToDB`.

ConvNeXt-BirdSet, AudioProtoPNet and Dasheng were trained on this picture (each with its own
window, hop and number of bins). It is rebuilt here without torchaudio so the pretrained encoders
in `model/pretrained_audio_temporal.py` keep their preprocessing inside the model.

One deliberate difference: `top_db` is applied per clip. The reference pipelines take the maximum
over whatever tensor they are given, which for a batch makes one clip's picture depend on the
loudest clip next to it; per clip is what they do for a single recording.

Checked against the torchaudio transforms by `tests/check_pretrained_audio.py`.
"""

import numpy as np
import torch
import torch.nn as nn


def htk_mel_weights(sample_rate, n_fft, n_mels, f_min=0.0, f_max=None):
    """Triangular mel filters, HTK mel scale, no area normalisation: (n_fft // 2 + 1, n_mels).

    Identical to `torchaudio.functional.melscale_fbanks(norm=None, mel_scale='htk')`.
    """
    if f_max is None:
        f_max = sample_rate / 2

    def hz_to_mel(hz):
        return 2595.0 * np.log10(1.0 + np.asarray(hz, np.float64) / 700.0)

    def mel_to_hz(mel):
        return 700.0 * (10.0 ** (np.asarray(mel, np.float64) / 2595.0) - 1.0)

    bin_hz = np.linspace(0, sample_rate // 2, n_fft // 2 + 1)  # centre of every STFT bin
    # n_mels + 2 points equally spaced in mel: filter i rises from point i to point i + 1 and
    # falls back to zero at point i + 2
    edge_hz = mel_to_hz(np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2))
    edge_spacing = np.diff(edge_hz)  # (n_mels + 1,)
    slopes = edge_hz[None, :] - bin_hz[:, None]  # (n_fft // 2 + 1, n_mels + 2)
    rising = -slopes[:, :-2] / edge_spacing[:-1]
    falling = slopes[:, 2:] / edge_spacing[1:]
    weights = np.maximum(0.0, np.minimum(rising, falling))  # (n_fft // 2 + 1, n_mels)
    return torch.from_numpy(weights.astype(np.float32))


class DbMelSpectrogram(nn.Module):
    """Waveform (B, N) -> mel power in dB (B, n_mels, T), T = 1 + N // hop.

    Args:
        sample_rate: sample rate the encoder believes the audio has, Hz.
        n_fft: window length of the STFT, samples (a periodic Hann window; the signal is
            reflect-padded so frame t is centred on sample t * hop).
        hop: hop of the STFT, samples.
        n_mels: number of mel filters.
        f_min: lower edge of the first mel filter, Hz.
        f_max: upper edge of the last mel filter, Hz; None means the Nyquist frequency.
        top_db: values more than this far below the clip's maximum are raised to that floor;
            None switches the floor off.
    """

    def __init__(
        self, sample_rate=32000, n_fft=1024, hop=320, n_mels=128, f_min=0.0, f_max=None, top_db=80.0
    ):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.n_mels = n_mels
        self.top_db = top_db
        self.register_buffer('window', torch.hann_window(n_fft), persistent=False)
        mel = htk_mel_weights(sample_rate, n_fft, n_mels, f_min, f_max)
        self.register_buffer('mel', mel, persistent=False)

    def n_frames(self, n_samples):
        """Number of frames this layer makes from `n_samples` samples."""
        return 1 + n_samples // self.hop

    def forward(self, wave):
        spectrum = torch.stft(
            wave,
            self.n_fft,
            hop_length=self.hop,
            window=self.window,
            center=True,
            pad_mode='reflect',
            return_complex=True,
        )  # (B, n_fft // 2 + 1, T)
        power = spectrum.real.square() + spectrum.imag.square()
        mel_power = (power.transpose(1, 2) @ self.mel).transpose(1, 2)  # (B, n_mels, T)
        decibels = 10.0 * torch.log10(mel_power.clamp_min(1e-10))
        if self.top_db is not None:
            loudest = decibels.amax(dim=(1, 2), keepdim=True)  # per clip
            decibels = torch.maximum(decibels, loudest - self.top_db)
        return decibels


# %% Quick look: the three pictures used by the pretrained encoders, for 4 s of audio
if __name__ == '__main__':
    settings = {
        'ConvNeXt-BirdSet': dict(sample_rate=32000, n_fft=1024, hop=320, n_mels=128),
        'AudioProtoPNet': dict(sample_rate=32000, n_fft=2048, hop=256, n_mels=256),
        'Dasheng': dict(sample_rate=16000, n_fft=512, hop=160, n_mels=64, f_max=8000, top_db=120),
    }
    for name, arguments in settings.items():
        picture = DbMelSpectrogram(**arguments)(torch.randn(2, 4 * arguments['sample_rate']) * 0.1)
        print(f'{name}: {tuple(picture.shape)}')
