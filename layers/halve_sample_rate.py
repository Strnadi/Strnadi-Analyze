"""Resample a waveform to half its sample rate (32 kHz -> 16 kHz): low-pass, keep every 2nd sample.

Used by the `rate='resample'` option of `model/pretrained_audio_temporal.py`. Everything above
the new Nyquist frequency (8 kHz for our audio) is removed, which is the point of comparing it with
`rate='half_speed'`.

The filter is the windowed sinc of `torchaudio.functional.resample(x, 2, 1)` with its default
settings (Hann window, 6 zero crossings, roll-off 0.99), written out so the model does not need
torchaudio for it. Checked against that function by `tests/check_pretrained_audio.py`.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class HalveSampleRate(nn.Module):
    """Waveform (B, N) -> waveform (B, ceil(N / 2)) at half the sample rate."""

    def __init__(self, zero_crossings=6, rolloff=0.99):
        super().__init__()
        cutoff = rolloff  # in units of the new Nyquist frequency
        self.half_width = math.ceil(zero_crossings * 2 / cutoff)  # taps on each side, old samples
        # tap positions in units of the new sampling period, times the cut-off
        position = torch.arange(-self.half_width, self.half_width + 2, dtype=torch.float64) / 2
        position = (position * cutoff).clamp(-zero_crossings, zero_crossings)
        hann = torch.cos(position * math.pi / zero_crossings / 2) ** 2
        sinc = torch.sinc(position)  # sin(pi x) / (pi x)
        kernel = sinc * hann * (cutoff / 2)
        self.register_buffer('kernel', kernel.float().view(1, 1, -1), persistent=False)

    def forward(self, wave):
        n_out = math.ceil(wave.shape[-1] / 2)
        padded = F.pad(wave.unsqueeze(1), (self.half_width, self.half_width + 2))
        resampled = F.conv1d(padded, self.kernel, stride=2)  # (B, 1, >= n_out)
        return resampled[:, 0, :n_out]


# %% Quick look: a 3 kHz tone survives, a 12 kHz tone (above the new Nyquist frequency) does not
if __name__ == '__main__':
    time = torch.arange(32000) / 32000
    layer = HalveSampleRate()
    for frequency in (3000, 12000):
        tone = torch.sin(2 * math.pi * frequency * time).unsqueeze(0)
        out = layer(tone)
        print(f'{frequency} Hz: {tuple(out.shape)}, rms in {tone.std():.3f} -> out {out.std():.3f}')
