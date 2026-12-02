"""Attentive statistics pooling as a running value: at every frame, the weighted mean and std of
the frames so far.

(B, D, T) -> running pooled (B, 2D, T) and the frame weights (B, T). Frame t of the output is
what `AttentiveStatsPool` would return for the series cut after frame t, so its last frame is the
ordinary pooled vector of the whole window, and a live display can show a decision after every
frame that uses the past only.

The weights are exp(score) with the score clamped to +-`max_score`, accumulated with running
sums. (A softmax over the window would divide by a sum that includes the future; the ratio is the
same on paper, but a loud later frame would then change the rounding of earlier ones.) Computed
in float32 also under mixed precision: exp(12) overflows half precision.
Origin: streaming variant (`model/strnadnet_causal.py`), 2026-11-29.
"""

import torch
import torch.nn as nn


class RunningAttentiveStatsPool(nn.Module):
    def __init__(self, d, max_score=12.0):
        super().__init__()
        self.att = nn.Conv1d(d, 1, 1)  # one attention score per frame
        self.max_score = max_score

    def forward(self, frames):
        """Frame series (B, D, T) -> running pooled (B, 2D, T), frame weights (B, T)."""
        with torch.autocast(frames.device.type, enabled=False):
            frames = frames.float()
            scores = self.att(frames).clamp(-self.max_score, self.max_score)  # (B, 1, T)
            weights = scores.exp()  # (B, 1, T), not normalised
            weight_so_far = weights.cumsum(-1)  # (B, 1, T)
            mean = (weights * frames).cumsum(-1) / weight_so_far  # (B, D, T)
            mean_of_squares = (weights * frames * frames).cumsum(-1) / weight_so_far  # (B, D, T)
            variance = mean_of_squares - mean * mean
            std = variance.clamp_min(1e-6).sqrt()
            pooled = torch.cat([mean, std], 1)  # (B, 2D, T)
            # the weights as they stand at the end of the window (they sum to 1 over T)
            final_weights = (weights / weight_so_far[..., -1:]).squeeze(1)  # (B, T)
        return pooled, final_weights
