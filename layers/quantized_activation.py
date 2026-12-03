"""Activations on a grid of 2^bits levels during training (quantisation-aware training of the
activations), with the grid learned: LSQ+ (Bhalgat et al. 2020).

`layers/compressed_weight.py` rounds the WEIGHTS, which makes the file small. A processor
without floating point, or an accelerator that only multiplies 8-bit integers, also needs the
numbers that flow between the layers on a grid. A network trained in floating point and
converted afterwards loses accuracy at that step (`evaluation/compression.py`: -0.22 points for
the calibrated 8-bit graph); a network that has seen the rounding during training has learned to
live with it.

Every activation function of the model gets a quantiser on its output:

    x -> offset + step * round(clamp((x - offset) / step, 0, 2^bits - 1))

with `step` and `offset` trained (straight-through estimator for the rounding). The offset is
what LSQ+ adds to LSQ: SiLU reaches down to -0.28, so a grid that starts at zero wastes its
lowest levels or clips. Both are set from the first training batch (the range between the
0.1 % and 99.9 % points of the values) and stored as start times e^s like the weight steps, so
that weight decay pulls them to their start.

This is the simulation used for training and for measuring the cost.
`evaluation/integer_graph.py` turns a model trained this way into the graph an 8-bit runtime
executes, with the learned grids of the weights and of these activations handed to the
runtime's converter instead of the ones it would calibrate itself.
"""

import torch
import torch.nn as nn

ACTIVATIONS = (nn.SiLU, nn.ReLU, nn.ReLU6, nn.Hardswish, nn.GELU, nn.Sigmoid, nn.Hardsigmoid)


class QuantizedActivation(nn.Module):
    """One learned grid of 2^bits levels for one activation output."""

    def __init__(self, bits=8):
        super().__init__()
        self.levels = 2**bits - 1
        self.as_affine = False  # True: compute on the integer grid of `affine` (set for export)
        self.register_buffer('step_start', torch.ones(()))
        self.register_buffer('offset_start', torch.zeros(()))
        self.register_buffer('ready', torch.zeros((), dtype=torch.bool))
        self.log_step = nn.Parameter(torch.zeros(()))
        self.offset_shift = nn.Parameter(torch.zeros(()))  # in steps

    @torch.no_grad()
    def _start(self, x):
        values = x.detach().float().flatten()
        if values.numel() > 200_000:  # a sample is enough for two quantiles
            values = values[torch.randint(0, values.numel(), (200_000,), device=values.device)]
        low, high = torch.quantile(values, torch.tensor([0.001, 0.999], device=values.device))
        self.offset_start.copy_(low)
        # an output that is (nearly) constant in the first batch still gets a usable grid
        self.step_start.copy_(((high - low) / self.levels).clamp_min(1e-4))
        self.ready.fill_(True)

    def affine(self):
        """(scale, zero_point) of the 8-bit affine grid a runtime uses: value = scale * (q -
        zero_point). The learned offset is moved to the nearest whole step (at most half a step,
        a 500th of the range), because an integer zero point cannot hold a fraction."""
        step = float(self.step_start * self.log_step.exp())
        offset = float(self.offset_start + self.offset_shift * self.step_start)
        return step, int(min(max(round(-offset / step), 0), self.levels))

    def forward(self, x):
        if not self.ready:
            if not self.training:
                return x
            self._start(x)
        if self.as_affine:  # for export: becomes QuantizeLinear / DequantizeLinear in the graph
            step, zero_point = self.affine()
            return torch.fake_quantize_per_tensor_affine(
                x.float(), step, zero_point, 0, self.levels
            ).to(x.dtype)
        # in float32 whatever the mixed-precision mode: a small step underflows in float16
        values = x.float()
        step = (self.step_start * self.log_step.exp()).float()
        offset = (self.offset_start + self.offset_shift * self.step_start).float()
        scaled = ((values - offset) / step).clamp(0, self.levels)
        rounded = scaled + (torch.round(scaled) - scaled).detach()
        return (rounded * step + offset).to(x.dtype)


def _quantize_output(module, _inputs, output):
    # the quantiser is a child of the activation module, so a copy of the model (the averaged
    # weights the trainer evaluates) uses its own
    return module.quantizer(output)


def quantize_activations(model, bits=8):
    """Put a `QuantizedActivation` behind every activation function of `model` (after the
    front-end), as a child `quantizer` of the activation module: trained, averaged and saved
    with the model. Returns how many were added."""
    count = 0
    for name, module in model.named_modules():
        if isinstance(module, ACTIVATIONS) and not name.startswith('frontend'):
            module.quantizer = QuantizedActivation(bits)
            module.register_forward_hook(_quantize_output)
            count += 1
    return count
