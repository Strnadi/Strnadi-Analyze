"""Conv2d -> BatchNorm -> SiLU that never looks ahead in time.

Same as `ConvBNAct`, but along time all the padding is on the left: kernel - stride frames. An
output frame then ends exactly where the last input frame it covers ends (stride 1: inputs
t - k + 1 .. t; stride 2, kernel 3: inputs 2t - 1 .. 2t + 1, the two frames it stands for and one
before). Frequency is padded on both sides as usual. Kernel and stride are (frequency, time).
Origin: streaming variant (`model/strnadnet_causal.py`), 2026-11-29.
"""

import torch.nn as nn
import torch.nn.functional as F


def _pair(value):
    return (value, value) if isinstance(value, int) else tuple(value)


class CausalConvBNAct(nn.Module):
    def __init__(self, cin, cout, k=3, s=1, act=True):
        super().__init__()
        freq_kernel, time_kernel = _pair(k)
        freq_stride, time_stride = _pair(s)
        assert time_kernel >= time_stride, 'a kernel shorter than its stride would skip frames'
        # F.pad order: (time left, time right, frequency low, frequency high)
        self.padding = (time_kernel - time_stride, 0, freq_kernel // 2, freq_kernel // 2)
        self.conv = nn.Conv2d(
            cin, cout, (freq_kernel, time_kernel), (freq_stride, time_stride), bias=False
        )
        self.norm = nn.BatchNorm2d(cout)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        """(B, cin, F, T) -> (B, cout, F / freq stride, T / time stride)."""
        return self.act(self.norm(self.conv(F.pad(x, self.padding))))
