"""The default normalisation (log + per-frequency median subtraction) plus its first and second
time derivatives as two more channels.

`DbDeltaChannels` (the legacy "physics channels") changes two things against the default front-end
at once: it adds the derivative channels and it has no median subtraction. This layer adds the
derivatives and keeps everything else, so the effect of the derivative channels can be measured on
its own. The derivative kernels are the legacy ones, [-0.5, 0, 0.5] and [1, -2, 1] along time;
their output is not rescaled (the batch normalisation after the first convolution sets the scale).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .log_median_norm import LogMedianNorm


class LogMedianDeltaNorm(nn.Module):
    out_channels = 3

    def __init__(self, scale=4.0, eps=1e-8):
        super().__init__()
        self.median_norm = LogMedianNorm(scale, eps)
        delta_kernel = [-0.5, 0.0, 0.5]  # first time derivative
        delta_delta_kernel = [1.0, -2.0, 1.0]  # second time derivative
        kernels = torch.tensor([delta_kernel, delta_delta_kernel])  # (2, 3)
        # conv2d weight layout: (2 output channels, 1 input channel, 1 bin, 3 frames)
        self.register_buffer('k', kernels.view(2, 1, 1, 3), persistent=False)

    def forward(self, bands):
        """Band power (B, F, T) -> (B, 3, F, T): normalised log spectrogram, delta, delta-delta."""
        normalised = self.median_norm(bands)  # (B, 1, F, T)
        # repeat the first and last frame so the 3-frame kernels keep T frames
        padded = F.pad(normalised, (1, 1, 0, 0), mode='replicate')  # (B, 1, F, T + 2)
        deltas = F.conv2d(padded, self.k)  # (B, 2, F, T)
        return torch.cat([normalised, deltas], 1)  # (B, 3, F, T)
