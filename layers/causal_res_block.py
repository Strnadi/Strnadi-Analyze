"""`ResBlock` without look-ahead in time: two causal 3x3 convs and the same average-pool + 1x1
projection skip (the pool's window is its stride, so it only averages the frames an output frame
stands for). Stride is (freq, time).
Origin: streaming variant (`model/strnadnet_causal.py`), 2026-11-29."""

import torch.nn as nn

from .causal_conv_bn_act import CausalConvBNAct


class CausalResBlock(nn.Module):
    def __init__(self, cin, cout, stride=(1, 1)):
        super().__init__()
        stride = tuple(stride)  # (freq, time)
        self.body = nn.Sequential(
            CausalConvBNAct(cin, cout, 3, stride),
            CausalConvBNAct(cout, cout, 3, act=False),
        )

        keeps_shape = cin == cout and stride == (1, 1)
        if keeps_shape:
            self.skip = nn.Identity()
        else:
            if stride != (1, 1):
                skip_pool = nn.AvgPool2d(stride, stride, ceil_mode=True)
            else:
                skip_pool = nn.Identity()
            self.skip = nn.Sequential(
                skip_pool,
                nn.Conv2d(cin, cout, 1, bias=False),
                nn.BatchNorm2d(cout),
            )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        """(B, cin, F, T) -> (B, cout, F', T') with F', T' set by `stride`."""
        return self.act(self.body(x) + self.skip(x))
