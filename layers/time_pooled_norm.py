"""A normalisation that first averages neighbouring frames: band power (B, F, T) at the frame
rate of the STFT -> averaged over `pool` frames -> the wrapped normalisation, (B, C, F, T / pool).

It lets a model with coarse frames use the STFT of a model with fine frames: a detector at 20 ms
frames reads the classifier's 10 ms STFT, pooled in pairs, so one spectrogram serves both
(`model/band_tcn.py`, `frame_pool=2`). The filterbank is linear, so averaging the bands after it
equals averaging the STFT power before it.
"""

import torch.nn as nn
import torch.nn.functional as F


class TimePooledNorm(nn.Module):
    def __init__(self, norm, pool=2):
        super().__init__()
        self.norm = norm
        self.pool = pool
        self.out_channels = norm.out_channels

    def forward(self, bands):
        """Band power (B, F, T) -> normalised (B, C, F, T // pool)."""
        return self.norm(F.avg_pool1d(bands, self.pool))
