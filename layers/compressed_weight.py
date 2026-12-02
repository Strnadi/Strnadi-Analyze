"""A weight that a layer computes with in compressed form while the optimiser keeps its
floating-point original: a few bits, three values, or a pattern of zeros that is fixed or changes
during training.

Registered on a convolution or linear layer with `torch.nn.utils.parametrize`
(`compress_weights`). The gradient passes the rounding unchanged (straight-through estimator).
Used by `model/strnadnet_compressed.py` and `model/band_tcn.py`.

Rounding (`quantizer`):

    'max'   the grid is set by the largest weight of every output channel (or, for
            `ternary='bitnet'` / `'twn'`, by the mean magnitude). Simple, but with few levels
            the largest weight is a poor guide: at 2 bits most weights round to zero.
    'lsq'   learned step size quantisation (Esser et al. 2020): the step of every output channel
            is a parameter trained with the weights. Its gradient comes out of the same
            straight-through expression (inside the range the rounding error, outside it the
            clipping level). The step is stored as its starting value times e^s with s trained,
            so that the weight decay of the optimiser pulls it to where it started, not to zero.

Zeros (`SparseSchedule`): the mask of every layer is a buffer. It can be given once (a lottery
ticket, `model/strnadnet_compressed.py`) or driven during training:

    'gmp'   gradual magnitude pruning (Zhu and Gupta 2018): the share of zeros grows along a
            cubic curve; every few steps the smallest surviving weights, over all layers
            together, are removed for good. One training, no dense run first.
    'acdc'  alternating compressed / decompressed training (Peste et al. 2021): phases with the
            smallest weights held at zero alternate with phases in which all weights train, and
            the run ends compressed. Weights removed too early can come back.
    'rigl'  sparse from the first step (Evci et al. 2020): every layer has a fixed number of
            weights; every few steps the smallest are dropped and as many are grown where the
            gradient of the absent weights is largest. Never trains a dense network.

While the schedule runs the network that is validated is not the one that will be shipped (it
has fewer zeros, or other ones), so its validation score must not pick the checkpoint or stop
the training: experiments with a schedule set `checkpoint_from_epoch` (training/settings.py) to
the epoch the schedule ends. From then on the network is evaluated at exactly the final share of
zeros (the smallest weights of the averaged weights are zeroed in evaluation mode).
"""

import math

import torch
import torch.nn as nn
from torch.nn.utils import parametrize


class CompressedWeight(nn.Module):
    """weight -> mask * weight -> rounded, with a straight-through gradient.

    Args:
        weight: the layer's weight as it is now (sets shapes and the starting step of 'lsq').
        weight_bits: 0 (no rounding) or the number of bits.
        ternary: None | 'bitnet' | 'twn' | 'lsq' (three values; takes precedence over the bits).
        quantizer: 'max' | 'lsq', how `weight_bits` are rounded.
        dense_gradient: True lets the gradient reach the weights the mask holds at zero (their
            value stays out of the computation); 'rigl' needs it to choose what to grow.
    """

    def __init__(self, weight, weight_bits=0, ternary=None, quantizer='max', dense_gradient=False):
        super().__init__()
        self.weight_bits = weight_bits
        self.ternary = ternary
        self.quantizer = 'lsq' if ternary == 'lsq' else quantizer
        self.dense_gradient = dense_gradient
        self.use_eval_mask = False  # a SparseSchedule adds the buffer `eval_mask` and sets this
        self.register_buffer('mask', torch.ones_like(weight))
        if self.quantizer == 'lsq' and (weight_bits or ternary):
            if ternary:
                self.lowest, self.highest = -1, 1
            else:
                self.lowest, self.highest = -(2 ** (weight_bits - 1)), 2 ** (weight_bits - 1) - 1
            flat = weight.detach().reshape(weight.shape[0], -1)
            start = 2 * flat.abs().mean(1) / math.sqrt(max(self.highest, 1))
            self.register_buffer('step_start', start.clamp_min(1e-8))
            self.log_step = nn.Parameter(torch.zeros(weight.shape[0]))

    def steps(self):
        """The step of every output channel, (channels, 1)."""
        return (self.step_start * self.log_step.exp()).unsqueeze(1)

    def forward(self, weight):
        mask = self.eval_mask if (self.use_eval_mask and not self.training) else self.mask
        masked = weight * mask
        if self.dense_gradient and self.training:
            masked = masked + (weight - weight.detach()) * (1 - mask)  # value unchanged
        weight = masked
        flat = weight.reshape(weight.shape[0], -1)
        if self.quantizer == 'lsq' and (self.weight_bits or self.ternary):
            step = self.steps()
            scaled = (flat / step).clamp(self.lowest, self.highest)
            rounded = scaled + (torch.round(scaled) - scaled).detach()
            return (rounded * step).view_as(weight)
        if self.ternary == 'bitnet':
            scale = weight.abs().mean().clamp_min(1e-8)
            rounded = torch.round(weight / scale).clamp(-1, 1) * scale
        elif self.ternary == 'twn':
            threshold = 0.7 * flat.abs().mean(1, keepdim=True)
            kept = (flat.abs() > threshold).float()
            scale = (flat.abs() * kept).sum(1, keepdim=True) / kept.sum(1, keepdim=True).clamp_min(
                1
            )
            rounded = (torch.sign(flat) * kept * scale).view_as(weight)
        elif self.weight_bits:
            levels = 2 ** (self.weight_bits - 1) - 1
            scale = flat.abs().amax(1, keepdim=True).clamp_min(1e-12) / levels
            rounded = (torch.round(flat / scale).clamp(-levels, levels) * scale).view_as(weight)
        else:
            return weight
        return weight + (rounded - weight).detach()  # forward: rounded; backward: identity


def compressible_modules(model):
    """Every convolution and linear layer after the front-end, with its name."""
    return [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Linear)) and not name.startswith('frontend')
    ]


def compress_weights(
    model, weight_bits=0, ternary=None, masks=None, quantizer='max', dense_gradient=False
):
    """Register the compression on every convolution and linear layer of `model`.

    Args:
        weight_bits: 0 (off) or the number of bits every weight is rounded to.
        ternary: None | 'bitnet' | 'twn' | 'lsq' (takes precedence over `weight_bits`).
        masks: None or {layer name: 0/1 tensor}, weights held at zero.
        quantizer: 'max' | 'lsq'.
        dense_gradient: see `CompressedWeight`.
    """
    for name, module in compressible_modules(model):
        compression = CompressedWeight(
            module.weight, weight_bits, ternary, quantizer, dense_gradient
        )
        if masks and name in masks:
            compression.mask.copy_(masks[name])
        parametrize.register_parametrization(module, 'weight', compression, unsafe=True)
    return model


def _compressions(model):
    """[(the layer's CompressedWeight, its floating-point weight)] of a compressed model."""
    return [
        (module.parametrizations.weight[0], module.parametrizations.weight.original)
        for _, module in compressible_modules(model)
        if parametrize.is_parametrized(module, 'weight')
    ]


class SparseSchedule:
    """Drives the masks of a compressed model during training (see the module text).

    The trainer calls the model's `after_optimizer_step(step, total_steps)` after every optimiser
    step, which calls `after_step` here.

    Args:
        model: a model whose layers carry `CompressedWeight` (with `dense_gradient` for 'rigl').
        method: 'gmp' | 'acdc' | 'rigl'.
        sparsity: the share of weights that are zero at the end.
        start, end: the part of training (0..1) in which the masks change. Before `start` 'gmp'
            and 'acdc' train all weights; after `end` every method trains with fixed masks.
        every: optimiser steps between two changes of the masks ('gmp', 'rigl').
        phase: length of one compressed or decompressed phase of 'acdc', as a part of training.
        drop_fraction: the share of a layer's weights 'rigl' exchanges at first (it falls to
            zero along a cosine until `end`).
    """

    def __init__(self, model, method, sparsity, start=0.05, end=0.5, every=16, phase=0.1,
                 drop_fraction=0.3):  # fmt: skip
        assert method in ('gmp', 'acdc', 'rigl') and 0 < sparsity < 1
        self.model, self.method, self.sparsity = model, method, sparsity
        self.start, self.end, self.every, self.phase = start, end, every, phase
        self.drop_fraction = drop_fraction
        self.compressed_phase = False
        for compression, _ in _compressions(model):
            compression.register_buffer('eval_mask', torch.ones_like(compression.mask))
            compression.use_eval_mask = True
        if method == 'rigl':
            self._random_masks()
        self.apply_target()

    # ---------------------------------------------------------------------------- the masks
    def _densities(self):
        """Share of weights every layer keeps under 'rigl': Erdos-Renyi-kernel, i.e. in
        proportion to (inputs + outputs + kernel sizes) / (their product), so that small layers
        stay dense and the large ones carry the zeros."""
        shapes = [tuple(weight.shape) for _, weight in _compressions(self.model)]
        sizes = [math.prod(shape) for shape in shapes]
        raw = [sum(shape) / math.prod(shape) for shape in shapes]
        wanted = (1 - self.sparsity) * sum(sizes)
        dense = [False] * len(shapes)
        while True:  # layers whose share would exceed 1 stay dense; the rest share what is left
            free = wanted - sum(size for size, full in zip(sizes, dense) if full)
            scale = free / sum(r * size for r, size, full in zip(raw, sizes, dense) if not full)
            over = [not full and scale * r > 1 for r, full in zip(raw, dense)]
            if not any(over):
                break
            dense = [full or more for full, more in zip(dense, over)]
        return [1.0 if full else scale * r for r, full in zip(raw, dense)]

    @torch.no_grad()
    def _random_masks(self):
        generator = torch.Generator().manual_seed(0)
        for (compression, weight), density in zip(_compressions(self.model), self._densities()):
            keep = round(density * weight.numel())
            order = torch.randperm(weight.numel(), generator=generator)
            mask = torch.zeros(weight.numel())
            mask[order[:keep]] = 1
            compression.mask.copy_(mask.reshape(weight.shape))
            weight.mul_(compression.mask)

    @torch.no_grad()
    def _global_masks(self, sparsity, among_survivors):
        """0/1 masks that zero the `sparsity` share of smallest weights over all layers."""
        layers = _compressions(self.model)
        magnitudes = [
            weight.abs() * ((compression.mask > 0.5) if among_survivors else 1)
            for compression, weight in layers
        ]
        everything = torch.cat([magnitude.flatten() for magnitude in magnitudes])
        n_zero = min(int(sparsity * everything.numel()), everything.numel() - 1)
        if n_zero <= 0:
            return [torch.ones_like(magnitude) for magnitude in magnitudes]
        threshold = everything.float().kthvalue(n_zero).values
        return [(magnitude > threshold).float() for magnitude in magnitudes]

    @torch.no_grad()
    def apply_target(self, finished=True):
        """Set the masks used in evaluation mode: the network at its final share of zeros, or,
        while the schedule is still running (`finished=False`), the masks training has now."""
        layers = _compressions(self.model)
        if not finished:
            for compression, _ in layers:
                compression.eval_mask.copy_((compression.mask > 0.5).float())
            return
        if self.method == 'rigl':  # every layer keeps its number of weights
            for (compression, weight), density in zip(layers, self._densities()):
                keep = round(density * weight.numel())
                magnitude = weight.abs().flatten()
                mask = torch.zeros_like(magnitude)
                mask[magnitude.topk(keep).indices] = 1
                compression.eval_mask.copy_(mask.reshape(weight.shape))
            return
        masks = self._global_masks(self.sparsity, among_survivors=self.method == 'gmp')
        for (compression, _), mask in zip(layers, masks):
            compression.eval_mask.copy_(mask)

    # ------------------------------------------------------------------------- the schedule
    @torch.no_grad()
    def after_step(self, step, total_steps):
        progress = step / max(total_steps, 1)
        layers = _compressions(self.model)
        if self.method == 'gmp':
            if progress < self.start or step % self.every:
                return
            ramp = min((progress - self.start) / max(self.end - self.start, 1e-9), 1.0)
            current = self.sparsity * (1 - (1 - ramp) ** 3)
            for (compression, _), mask in zip(layers, self._global_masks(current, True)):
                compression.mask.copy_(mask)
        elif self.method == 'acdc':
            if progress < self.start:
                return
            # phases alternate from `start`, compressed first; from `end` on always compressed
            compressed = progress >= self.end or int((progress - self.start) / self.phase) % 2 == 0
            if compressed and not self.compressed_phase:
                for (compression, _), mask in zip(layers, self._global_masks(self.sparsity, False)):
                    compression.mask.copy_(mask)
            elif not compressed and self.compressed_phase:
                for compression, weight in layers:
                    weight.mul_(compression.mask)  # removed weights start again from zero
                    compression.mask.fill_(1)
            self.compressed_phase = compressed
        elif self.method == 'rigl':
            for compression, weight in layers:
                weight.mul_(compression.mask)  # absent weights took a step: put them back to zero
            if progress >= self.end or step % self.every or step == 0:
                return
            fraction = self.drop_fraction / 2 * (1 + math.cos(math.pi * progress / self.end))
            for compression, weight in layers:
                if weight.grad is None:
                    continue
                active = compression.mask.flatten() > 0.5
                n_active = int(active.sum())
                exchange = min(int(fraction * n_active), weight.numel() - n_active)
                if exchange <= 0:
                    continue
                magnitude = weight.abs().flatten().masked_fill(~active, float('inf'))
                dropped = magnitude.topk(exchange, largest=False).indices
                gradient = weight.grad.abs().flatten().masked_fill(active, -1.0)
                grown = gradient.topk(exchange).indices
                mask = compression.mask.flatten().clone()
                mask[dropped] = 0
                mask[grown] = 1
                compression.mask.copy_(mask.reshape(weight.shape))
                changed = torch.zeros(weight.numel(), dtype=torch.bool, device=weight.device)
                changed[dropped] = True
                changed[grown] = True  # a grown weight starts from zero
                # (the weight may be stored channels-last: no flat view of it exists)
                weight.masked_fill_(changed.reshape(weight.shape), 0.0)

    def share_of_zeros(self, evaluation=True):
        layers = _compressions(self.model)
        masks = [c.eval_mask if evaluation else c.mask for c, _ in layers]
        return 1 - sum(float((m > 0.5).sum()) for m in masks) / sum(m.numel() for m in masks)


def bake_weights(model):
    """Replace every compressed weight by the value it computes in evaluation mode (mask applied,
    rounded) and drop the parametrisation: the model is then an ordinary one with those weights,
    which is what exporting, rounding further and counting zeros want. Returns the model."""
    model.eval()
    schedule = getattr(model, 'schedule', None)
    if schedule is not None:
        schedule.apply_target()
        model.schedule = None
    for _, module in compressible_modules(model):
        if parametrize.is_parametrized(module, 'weight'):
            parametrize.remove_parametrizations(module, 'weight', leave_parametrized=True)
    return model
