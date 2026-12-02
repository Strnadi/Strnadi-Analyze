"""`TemporalDilatedBlock` without look-ahead: the dilated depthwise conv is padded on the left
only, so frame t sees frames t - dil * (k - 1) .. t.

Three of them with dilation 1/2/4 and kernel 5 reach 28 frames back (1.12 s at 40 ms frames): the
same span as the symmetric blocks, all of it in the past. That is what the ORDER of the terminal
elements needs: when the last element sounds, the one before it is 0.2-0.6 s behind.
Origin: streaming variant (`model/strnadnet_causal.py`), 2026-11-29."""

import torch.nn as nn
import torch.nn.functional as F


class CausalTemporalBlock(nn.Module):
    def __init__(self, d, k=5, dil=1, drop=0.1):
        super().__init__()
        self.left_padding = dil * (k - 1)
        # depthwise conv along time over the current frame and the k - 1 dilated steps before it
        self.conv = nn.Conv1d(d, d, k, dilation=dil, groups=d)
        self.norm = nn.BatchNorm1d(d)
        # pointwise (1x1) convs: expand to 2d channels, then back to d
        self.pw = nn.Sequential(
            nn.Conv1d(d, 2 * d, 1),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Conv1d(2 * d, d, 1),
        )

    def forward(self, x):
        """Frame series (B, D, T) -> (B, D, T)."""
        past_and_present = F.pad(x, (self.left_padding, 0))
        residual = self.pw(self.norm(self.conv(past_and_present)))
        return x + residual
