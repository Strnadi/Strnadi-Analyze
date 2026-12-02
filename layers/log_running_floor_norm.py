"""log + subtraction of a per-frequency noise floor that is tracked from the past only.

The causal counterpart of `LogMedianNorm` / `LogPercentileNorm`, which take their floor from the
whole window and so need the end of the window before they can normalise its first frame. Here
every band keeps one number, its floor in log power, updated at every frame:

    floor += rate * (log power - floor),   rate = rise when the band is above its floor, else fall

with a slow rise (time constant `rise_s`, 2 s) and a fast fall (`fall_s`, 0.2 s): the floor sinks
quickly to the background and is lifted only a little by a syllable or a whistle, so, like the
low percentile, it does not subtract song energy from itself. The floor starts at the first frame
of the window (a phone that streams would carry it over from the audio before).

The update is a loop over frames (one small step per 10 ms); it has no parameters.
Origin: streaming variant (`model/strnadnet_causal.py`), 2026-11-29. Untrained, time constants
not tuned.
"""

import math

import torch
import torch.nn as nn


class LogRunningFloorNorm(nn.Module):
    out_channels = 1

    def __init__(self, frame_s=0.01, rise_s=2.0, fall_s=0.2, scale=4.0, eps=1e-8):
        super().__init__()
        # per-frame update rates of a one-pole tracker with the given time constants
        self.rise = 1.0 - math.exp(-frame_s / rise_s)
        self.fall = 1.0 - math.exp(-frame_s / fall_s)
        self.scale = scale
        self.eps = eps

    def forward(self, bands):
        """Band power (B, F, T) -> (B, 1, F, T); frame t uses frames 0 .. t only."""
        log_bands = torch.log(bands + self.eps)  # (B, F, T)
        floor = log_bands[..., 0]  # (B, F)
        floors = []
        for frame in range(log_bands.shape[-1]):
            excess = log_bands[..., frame] - floor  # (B, F)
            rate = torch.where(excess > 0, self.rise, self.fall)
            floor = floor + rate * excess
            floors.append(floor)
        noise_floor = torch.stack(floors, dim=-1)  # (B, F, T)
        normalised = (log_bands - noise_floor) / self.scale
        return normalised.unsqueeze(1)  # (B, 1, F, T)
