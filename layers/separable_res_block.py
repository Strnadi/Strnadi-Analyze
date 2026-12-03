"""Residual block whose two 3x3 convolutions are depthwise-separable: a 3x3 convolution inside
every channel, then a 1x1 convolution that mixes the channels.

A plain 3x3 convolution from C to C channels has 9 C^2 weights; the separable one 9 C + C^2,
eight times fewer at C = 64. Unlike the inverted-residual block (`inverted_res_block.py`) it
does not widen the channels inside the block, so it has no more activations than the plain
block (`res_block.py`), whose shape and skip it keeps.
"""

import torch.nn as nn

from .conv_bn_act import ConvBNAct


def _separable(cin, cout, stride, act):
    """3x3 inside every channel (carries the stride), then 1x1 across channels."""
    return nn.Sequential(
        nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False),
        ConvBNAct(cin, cout, 1, act=act),
    )


class SeparableResBlock(nn.Module):
    def __init__(self, cin, cout, stride=(1, 1)):
        super().__init__()
        stride = tuple(stride)  # (freq, time)
        self.body = nn.Sequential(
            _separable(cin, cout, stride, act=True),
            _separable(cout, cout, (1, 1), act=False),
        )

        keeps_shape = cin == cout and stride == (1, 1)
        if keeps_shape:
            self.skip = nn.Identity()
        else:
            # the skip must follow the body: average-pool to the new resolution, 1x1 conv to cout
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
