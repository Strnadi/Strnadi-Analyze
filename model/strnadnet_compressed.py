"""StrnadNet trained with compressed weights: a few bits per weight, three values per weight, or
most weights fixed at zero.

The network keeps ordinary floating-point weights for the optimiser, and every convolution and
linear layer computes with a compressed copy of them (`torch.nn.utils.parametrize`). The gradient
passes the rounding as if it were not there (straight-through estimator), which is how
quantisation-aware training and ternary networks are trained. The front-end has no learned
weights and is left alone; activations stay in floating point.

- `weight_bits=b`: symmetric uniform rounding to b bits, one scale per output channel (what
  `evaluation/compression.py` does to a finished model, here during training).
- `ternary='bitnet'`: weights in {-a, 0, +a} with a = the mean magnitude of the layer (BitNet
  b1.58, Ma et al. 2024); `ternary='twn'`: per output channel with the 0.7 x mean threshold of
  ternary weight networks (Li et al. 2016).
- `mask_from=<checkpoint>, sparsity=s`: the s smallest-magnitude weights of that TRAINED
  checkpoint, over all layers together, stay zero for the whole training (the lottery-ticket
  setting: with the same seed the surviving weights start from the values they had in the dense
  run, `tools/lottery_ticket.py`). `random_mask=True` zeroes as many weights per layer at random
  positions instead: the control that tells a winning ticket from a merely smaller network.

- `quantizer='lsq'` (or `ternary='lsq'`): the step of every output channel is learned with the
  weights (learned step size quantisation) instead of being set by the largest weight.
- `sparse_method='gmp' | 'acdc' | 'rigl'` with `sparsity=s`: the zeros are found during this
  training (gradual magnitude pruning, alternating compressed / decompressed training, RigL)
  instead of being taken from a finished run: one training instead of two.
  `layers/compressed_weight.py` describes the three; `sparse_options` are passed to its
  `SparseSchedule` (start, end, every, phase, drop_fraction).

- `activation_bits=b`: the output of every activation function is put on a learned grid of 2^b
  levels during training (LSQ+, `layers/quantized_activation.py`): quantisation-aware training
  of the activations, for runtimes that compute in 8-bit integers.

Rounding and zeros combine: the mask is applied first, then the rounding (zero is a level).

What `evaluation/compression.py` measured without any retraining (merged_190k_tags, 3,597
held-out clips): 4 bits cost nothing, 3 bits 0.7 points, 2 bits and ternary collapse; 30 % zeros
cost nothing, 50 % 2.1 points, 70 % collapse. Training with the constraint is what these models
are for.
"""

import os

import torch
import torch.nn as nn

from config import workspace_path
from layers.compressed_weight import SparseSchedule, compress_weights, compressible_modules
from layers.quantized_activation import quantize_activations
from losses.fixed_prototypes import fixed_prototypes
from model.strnadnet import StrnadNet
from model.strnadnet_atlas import YELLOWHAMMER_BRANCH_CLASSES, YELLOWHAMMER_BRANCHES, AtlasMixin


def magnitude_masks(state, names, sparsity):
    """{layer name: 0/1 mask}: the `sparsity` share of smallest |weights| of a trained state
    dict, over all the named layers together, is 0."""

    def trained(name):
        if f'{name}.weight' in state:
            return state[f'{name}.weight']
        # a checkpoint of this class: the weights it computed with are the stored ones times its
        # own mask, so that weights pruned in an earlier round stay the smallest
        prefix = f'{name}.parametrizations.weight'
        return state[f'{prefix}.original'] * state[f'{prefix}.0.mask']

    magnitudes = torch.cat([trained(name).abs().flatten() for name in names])
    threshold = torch.quantile(magnitudes, sparsity)
    return {name: (trained(name).abs() > threshold).float() for name in names}


class CompressedStrnadNet(AtlasMixin, StrnadNet):
    """StrnadNet whose weights are compressed during training.

    Args:
        weight_bits: 0 (off) or the number of bits every weight is rounded to.
        ternary: None | 'bitnet' | 'twn' (takes precedence over `weight_bits`).
        quantizer: 'max' | 'lsq', how the weights are rounded.
        mask_from: None, or a trained checkpoint (path relative to the workspace) whose smallest
            weights are kept at zero.
        sparsity: the share of weights the mask sets to zero.
        sparse_method: None (the mask of `mask_from`, fixed) | 'gmp' | 'acdc' | 'rigl'.
        sparse_options: None or arguments of `layers.compressed_weight.SparseSchedule`.
        activation_bits: 0 (off) or the number of bits of the activations during training
            (`layers/quantized_activation.py`).
        learned_places: True adds learned class places in the embedding, returned as `places`
            (`losses/learned_places.py`; train with `learned_places_weight`).
        atlas: True lays the embedding out as the Yellowhammer tree of
            `model/strnadnet_atlas.py`, the unfinished song being the Yellowhammer branch itself;
            'leaf': the unfinished song as a sixth leaf (train with `atlas_weight`).
        atlas_through_attention: as in `model/strnadnet_atlas.py`.
        random_mask: True puts each layer's zeros at random positions (the control).
        **kw: the arguments of `StrnadNet`.
    """

    def __init__(
        self,
        n_classes=7,
        weight_bits=0,
        ternary=None,
        mask_from=None,
        sparsity=0.0,
        random_mask=False,
        quantizer='max',
        sparse_method=None,
        sparse_options=None,
        activation_bits=0,
        learned_places=False,
        atlas=False,
        atlas_through_attention=True,
        **kw,
    ):
        super().__init__(n_classes=n_classes, **kw)
        modules = compressible_modules(self)
        masks = {}
        if mask_from and sparsity > 0 and os.path.exists(workspace_path(mask_from)):
            checkpoint = torch.load(
                workspace_path(mask_from), map_location='cpu', weights_only=False
            )
            masks = magnitude_masks(checkpoint['state'], [name for name, _ in modules], sparsity)
            if random_mask:
                generator = torch.Generator().manual_seed(0)
                for name, mask in masks.items():
                    shuffled = mask.flatten()[torch.randperm(mask.numel(), generator=generator)]
                    masks[name] = shuffled.view_as(mask)
        # (a rebuilt model whose mask file is gone starts with masks of ones; the state dict of
        # the checkpoint being loaded then puts the stored masks back)
        compress_weights(
            self, weight_bits, ternary, masks, quantizer, dense_gradient=sparse_method == 'rigl'
        )
        if activation_bits:
            quantize_activations(self, activation_bits)
        if atlas:  # as `model/strnadnet_atlas.py`: the embedding laid out as a tree
            if atlas == 'leaf':  # the unfinished song as a sixth leaf
                self.add_atlas(through_attention=atlas_through_attention)
            else:  # ... as the Yellowhammer branch itself
                self.add_atlas(
                    YELLOWHAMMER_BRANCHES,
                    branch_classes=YELLOWHAMMER_BRANCH_CLASSES,
                    through_attention=atlas_through_attention,
                )
        if learned_places:  # as `model/strnadnet_places.py`: class places that are parameters
            emb_dim = self.emb[0].out_features
            self.places = nn.Parameter(fixed_prototypes(emb_dim, n_classes).clone())
            self.register_buffer('previous_places', torch.full((n_classes, emb_dim), float('nan')))
        self.schedule = None
        if sparse_method:
            self.schedule = SparseSchedule(self, sparse_method, sparsity, **(sparse_options or {}))
            # how far the training is (optimiser steps done, of how many): integer buffers, so
            # the averaged copy of the model the trainer evaluates knows it too, and a checkpoint
            self.register_buffer('steps_done', torch.zeros((), dtype=torch.long))
            self.register_buffer('steps_total', torch.zeros((), dtype=torch.long))

    def after_optimizer_step(self, step, total_steps):
        """Called by the trainer after every optimiser step: lets the schedule change the masks."""
        if self.schedule is not None:
            self.steps_done.fill_(step)
            self.steps_total.fill_(total_steps)
            self.schedule.after_step(step, total_steps)

    def schedule_finished(self):
        """True once the masks no longer change (also for a model that was never trained here)."""
        total = int(self.steps_total)
        return total == 0 or int(self.steps_done) >= self.schedule.end * total

    def forward(self, x):
        if self.schedule is not None and not self.training:
            # once the schedule has ended: exactly the final share of zeros; before: as trained
            self.schedule.apply_target(finished=self.schedule_finished())
        outputs = super().forward(x)
        if hasattr(self, 'places'):
            outputs['places'] = self.places
        if hasattr(self, 'atlas'):
            outputs['atlas_places'] = self.atlas.places
        return outputs

    def sparsity(self):
        """Share of the compressible weights that the masks hold at zero (in evaluation)."""
        if self.schedule is not None:
            return self.schedule.share_of_zeros()
        masks = [module.parametrizations.weight[0].mask for _, module in compressible_modules(self)]
        return 1 - sum(float(mask.sum()) for mask in masks) / sum(mask.numel() for mask in masks)
