"""Compressing a trained network WITHOUT retraining, but with a look at data: second-order
rounding and pruning.

    python -m evaluation.calibrated_compression <run> [--folds 0 1 2 3 4] [--calibration-clips 128]
                                                [--no-save]

`evaluation/compression.py` rounds or zeroes every weight on its own (nearest grid point, smallest
magnitude). That ignores what the layer is fed: an error in a weight that multiplies a large
input matters more, and an error made in one weight can be made up for by nudging the others.
The methods here use a few training clips to measure what each layer is fed, and nothing else:
no labels, no gradient steps.

    Wanda        (Sun et al. 2024) prune by |weight| x norm of its input instead of |weight|;
                 the remaining weights are not touched
    SparseGPT    (Frantar and Alistarh 2023) prune weight by weight, and after each one adjust
                 the weights not yet visited so that the layer's output on the calibration data
                 changes least (the optimal-brain-surgeon update, layer by layer)
    GPTQ         (Frantar et al. 2023) the same for rounding: round a weight, spread its error
                 over the weights not yet rounded
    + statistics after any of them, BatchNorm's running mean and variance are re-estimated on
                 the calibration clips (the layer before it now produces slightly different
                 numbers); also shown for the plain methods, to tell the two effects apart

For a layer with weights W (outputs x inputs) and inputs X, the change of its output is
(W - W') X, so everything needed is the matrix H = X X^T of the layer's inputs: for a convolution
the inputs are its patches, for a grouped convolution every group has its own H. H is measured
once per fold on the unmodified network and used by every method (the layers are treated
independently; the original papers go through the layers in order, which a network this small
does not need to make the table below).

Zeros are spread evenly here (the same share in every layer), which is how these methods are
defined; the plain magnitude row uses one threshold over all layers as in
`evaluation/compression.py`, and a second plain row with even shares is added for comparison.

Every clip is scored by the fold model that never saw its recording; the calibration clips are
training clips of that fold. Written to `results/calibrated_compression_<run>.{md,json}`.
"""

import argparse
import copy
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import CLASSES, WS
from evaluation.compression import (
    clip_waveforms,
    predict,
    prune_smallest,
    round_weights,
    spectrograms_of,
)
from evaluation.report import load_run_predictions
from layers.compressed_weight import bake_weights, compressible_modules
from training.checkpoint import load_model


# ------------------------------------------------------------------ what every layer is fed
def _patches(module, x):
    """The inputs of `module` as (groups, features, rows): for a convolution its patches."""
    if isinstance(module, nn.Linear):
        return x.reshape(-1, x.shape[-1]).T.unsqueeze(0)
    if isinstance(module, nn.Conv1d):
        x = x.unsqueeze(2)
        kernel, dilation, stride = (
            (1, module.kernel_size[0]),
            (1, module.dilation[0]),
            (1, module.stride[0]),
        )
        padding = module.padding if isinstance(module.padding, str) else (0, module.padding[0])
    else:
        kernel, dilation, stride, padding = (
            module.kernel_size,
            module.dilation,
            module.stride,
            module.padding,
        )
    if isinstance(padding, str):  # 'same'
        padding = tuple(d * (k - 1) // 2 for k, d in zip(kernel, dilation))
    columns = F.unfold(x, kernel, dilation=dilation, padding=padding, stride=stride)  # (B, C*K, L)
    batch, _, length = columns.shape
    groups = module.groups
    columns = columns.reshape(batch, groups, -1, length)  # (B, groups, C/groups * K, L)
    return columns.permute(1, 2, 0, 3).reshape(groups, columns.shape[2], batch * length)


@torch.no_grad()
def input_statistics(model, spectrograms, batch=16):
    """{layer name: H (groups, features, features)}, H = mean over rows of x x^T."""
    sums, rows, hooks = {}, {}, []
    for name, module in compressible_modules(model):

        def collect(module, inputs, _output, name=name):
            patches = _patches(module, inputs[0].detach()).double()
            sums[name] = sums.get(name, 0) + patches @ patches.transpose(1, 2)
            rows[name] = rows.get(name, 0) + patches.shape[2]

        hooks.append(module.register_forward_hook(collect))
    model.eval()
    for start in range(0, len(spectrograms), batch):
        model(spectrograms[start : start + batch])
    for hook in hooks:
        hook.remove()
    return {name: sums[name] / rows[name] for name in sums}


@torch.no_grad()
def recalibrate_statistics(model, spectrograms, batch=32):
    """Re-estimate the running statistics of every BatchNorm on `spectrograms`."""
    norms = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    saved = [m.momentum for m in norms]
    model.eval()
    for norm in norms:
        norm.reset_running_stats()
        norm.momentum = None  # plain average over the batches
        norm.train()
    for start in range(0, len(spectrograms), batch):
        model(spectrograms[start : start + batch])
    for norm, momentum in zip(norms, saved):
        norm.momentum = momentum
    return model.eval()


# ------------------------------------------------------------------------ the two solvers
def _row_steps(weights, levels):
    """A step per row for symmetric rounding to +-levels: the clipping that gives the smallest
    squared error among a few candidates (the row's maximum times 1.0 ... 0.5)."""
    largest = weights.abs().amax(1, keepdim=True).clamp_min(1e-12)
    best, best_error = largest / levels, None
    for shrink in np.linspace(1.0, 0.5, 11):
        step = largest * shrink / levels
        error = ((torch.round(weights / step).clamp(-levels, levels) * step - weights) ** 2).sum(
            1, keepdim=True
        )
        if best_error is None:
            best_error = error
            best = step
        else:
            better = error < best_error
            best = torch.where(better, step, best)
            best_error = torch.where(better, error, best_error)
    return best


def reconstruct(weights, statistics, sparsity=0.0, bits=0, damping=0.01, block=64):
    """SparseGPT / GPTQ on one weight matrix.

    Args:
        weights: (outputs, features).
        statistics: (features, features), the H of the layer's inputs.
        sparsity: share of the weights to zero (0: none).
        bits: 0, or round the kept weights to this many bits (a step per row, fixed first).

    Returns the new weights. Columns are visited left to right; after a column is fixed, its
    error is spread over the columns to the right by the inverse of H restricted to them (the
    rows of the upper Cholesky factor of H^-1).
    """
    weights = weights.double().clone()
    statistics = statistics.double().clone()
    features = weights.shape[1]
    dead = torch.diag(statistics) == 0  # an input that is always zero: its weight is free
    statistics[dead, dead] = 1
    weights[:, dead] = 0
    statistics += damping * torch.diag(statistics).mean() * torch.eye(features, dtype=torch.double)
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(statistics))
    upper = torch.linalg.cholesky(inverse, upper=True)
    levels = 2 ** (bits - 1) - 1 if bits else 0
    steps = _row_steps(weights, levels) if bits else None

    for first in range(0, features, block):
        last = min(first + block, features)
        part = weights[:, first:last].clone()
        fixed = torch.zeros_like(part)
        errors = torch.zeros_like(part)
        factor = upper[first:last, first:last]
        keep = torch.ones_like(part, dtype=torch.bool)
        if sparsity > 0:  # which weights of this block go: smallest w^2 / [H^-1]_ii
            saliency = part**2 / torch.diag(factor).reshape(1, -1) ** 2
            n_zero = int(sparsity * saliency.numel())
            if n_zero > 0:
                threshold = saliency.flatten().kthvalue(n_zero).values
                keep = saliency > threshold
        for column in range(last - first):
            value = part[:, column]
            new = value.clone()
            if bits:
                step = steps[:, 0]
                new = torch.round(new / step).clamp(-levels, levels) * step
            new = torch.where(keep[:, column], new, torch.zeros_like(new))
            fixed[:, column] = new
            error = (value - new) / factor[column, column]
            part[:, column:] -= error.unsqueeze(1) * factor[column, column:].unsqueeze(0)
            errors[:, column] = error
        weights[:, first:last] = fixed
        weights[:, last:] -= errors @ upper[first:last, last:]
    return weights.float()


def wanda_prune(weights, statistics, sparsity):
    """Zero, in every row, the `sparsity` share of weights with the smallest |w| x input norm."""
    score = weights.abs() * torch.diag(statistics).clamp_min(0).sqrt().float().unsqueeze(0)
    n_zero = int(sparsity * weights.shape[1])
    if n_zero <= 0:
        return weights.clone()
    threshold = score.kthvalue(n_zero, dim=1, keepdim=True).values
    return weights * (score > threshold)


@torch.no_grad()
def compress(model, statistics, method, sparsity=0.0, bits=0):
    """A copy of `model` with every layer compressed by `method`:
    'wanda' | 'reconstruct' (SparseGPT / GPTQ) | 'magnitude' (even shares, plain) | 'round'."""
    model = copy.deepcopy(model)
    for name, module in compressible_modules(model):
        weight = module.weight
        groups = getattr(module, 'groups', 1)
        flat = weight.reshape(groups, weight.shape[0] // groups, -1)  # (groups, outputs, features)
        new = []
        for group in range(groups):
            rows, layer_statistics = flat[group], statistics[name][group]
            if method == 'wanda':
                rows = wanda_prune(rows, layer_statistics, sparsity)
            elif method == 'reconstruct':
                rows = reconstruct(rows, layer_statistics, sparsity, bits)
            elif method == 'magnitude' and sparsity > 0:
                n_zero = int(sparsity * rows.numel())
                if n_zero > 0:
                    rows = rows * (rows.abs() > rows.abs().flatten().kthvalue(n_zero).values)
            new.append(rows)
        module.weight.copy_(torch.stack(new).reshape(weight.shape))
    if bits and method != 'reconstruct':
        round_weights(model, bits)
    return model


# ---------------------------------------------------------------------------------------- main
VARIANTS = [  # (row name, method, sparsity, bits, re-estimate BatchNorm statistics)
    ('50 % zeros: magnitude, one threshold', 'global', 0.5, 0, False),
    ('50 % zeros: magnitude, even shares', 'magnitude', 0.5, 0, False),
    ('50 % zeros: magnitude, even shares + statistics', 'magnitude', 0.5, 0, True),
    ('50 % zeros: Wanda + statistics', 'wanda', 0.5, 0, True),
    ('50 % zeros: SparseGPT + statistics', 'reconstruct', 0.5, 0, True),
    ('70 % zeros: magnitude, one threshold', 'global', 0.7, 0, False),
    ('70 % zeros: magnitude, even shares + statistics', 'magnitude', 0.7, 0, True),
    ('70 % zeros: Wanda + statistics', 'wanda', 0.7, 0, True),
    ('70 % zeros: SparseGPT + statistics', 'reconstruct', 0.7, 0, True),
    ('80 % zeros: SparseGPT + statistics', 'reconstruct', 0.8, 0, True),
    ('3 bits: nearest', 'round', 0.0, 3, False),
    ('3 bits: nearest + statistics', 'round', 0.0, 3, True),
    ('3 bits: GPTQ + statistics', 'reconstruct', 0.0, 3, True),
    ('2 bits (three values): nearest', 'round', 0.0, 2, False),
    ('2 bits (three values): GPTQ + statistics', 'reconstruct', 0.0, 2, True),
    ('50 % zeros and 4 bits: SparseGPT + statistics', 'reconstruct', 0.5, 4, True),
    ('70 % zeros and 4 bits: SparseGPT + statistics', 'reconstruct', 0.7, 4, True),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('run')
    parser.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    parser.add_argument('--calibration-clips', type=int, default=128)
    parser.add_argument('--no-save', action='store_true')
    arguments = parser.parse_args()
    torch.set_num_threads(int(os.environ.get('STRNADI_THREADS', '4')))

    predictions = load_run_predictions(arguments.run).reset_index(drop=True)
    labels = predictions.label.map(CLASSES.index).values
    run_dir = f'{WS}/runs/{arguments.run}'
    print(f'{arguments.run}: {len(predictions)} clips; reading their audio ...', flush=True)
    first = bake_weights(load_model(f'{run_dir}/fold{arguments.folds[0]}/model.pt'))
    spectrograms = spectrograms_of(first, clip_waveforms(predictions))

    correct, total = {}, 0
    random = np.random.default_rng(0)
    for fold in arguments.folds:
        model = bake_weights(load_model(f'{run_dir}/fold{fold}/model.pt')).eval()
        held_out = np.where((predictions.cv_fold == fold).values)[0]
        training = np.where((predictions.cv_fold != fold).values)[0]
        calibration = spectrograms[
            random.choice(training, arguments.calibration_clips, replace=False)
        ]
        truth = labels[held_out]
        total += len(held_out)

        def score(name, candidate):
            correct[name] = correct.get(name, 0) + int(
                (predict(candidate, spectrograms[held_out]) == truth).sum()
            )

        score('as trained', model)
        statistics = input_statistics(model, calibration)
        for name, method, sparsity, bits, statistics_again in VARIANTS:
            if method == 'global':
                candidate = prune_smallest(copy.deepcopy(model), sparsity)
            else:
                candidate = compress(model, statistics, method, sparsity, bits)
            if statistics_again:
                recalibrate_statistics(candidate, calibration)
            score(name, candidate)
        print(f'fold {fold} done', flush=True)

    reference = 100 * correct['as trained'] / total
    lines = [
        f'# Compression without retraining, with calibration data: `{arguments.run}`',
        '',
        f'{total} held-out clips, {arguments.calibration_clips} training clips per fold for calibration.',
        '',
        '| Change to the trained network | Accuracy | Change |',
        '|---|---|---|',
    ]
    for name, hits in correct.items():
        accuracy = 100 * hits / total
        lines.append(f'| {name} | {accuracy:.2f} % | {accuracy - reference:+.2f} |')
    text = '\n'.join(lines)
    print(text)
    if not arguments.no_save:
        path = f'{WS}/results/calibrated_compression_{arguments.run}'
        with open(path + '.md', 'w') as file:
            file.write(text + '\n')
        with open(path + '.json', 'w') as file:
            json.dump({name: hits / total for name, hits in correct.items()}, file, indent=2)
        print(f'written: {path}.md')


if __name__ == '__main__':
    main()
