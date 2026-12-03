"""How few bits does every layer need? Bits per layer chosen from calibration clips, no retraining.

    python -m evaluation.mixed_precision <run> [--folds 0 1 2 3 4] [--calibration-clips 256]
                                         [--budgets 0.002 0.005 0.01 0.02] [--no-save]

`evaluation/compression.py` rounds every layer to the same number of bits: four or five cost
nothing, three cost a point or more. But the layers are not equally sensitive: some hold their
answer at two bits, a few need five. Here every layer gets its own number:

1. on calibration clips (training clips of the fold, with their labels), the loss is measured
   with one layer at a time rounded to 4, 3 and 2 bits and all others untouched: the loss each
   layer adds at each width;
2. starting from 5 bits everywhere, the step that saves the most bytes per unit of added loss is
   taken again and again (one layer, one bit less) for as long as the sum of the added losses
   stays under a budget;
3. the network with those widths is scored on the held-out clips of the fold.

The budget is in units of the loss (cross-entropy, nats per clip); several are tried. The sum of
the losses the layers add one at a time is only an estimate of what they add together, which is
why the result is measured, not predicted. Written to `results/mixed_precision_<run>.{md,json}`.
"""

import argparse
import copy
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from config import CLASSES, WS
from evaluation.compression import clip_waveforms, predict, spectrograms_of, weight_modules
from evaluation.report import load_run_predictions
from layers.compressed_weight import bake_weights
from training.checkpoint import load_model

WIDTHS = (5, 4, 3, 2)


def rounded(weight, bits):
    """Symmetric rounding with one scale per output channel (as `compression.round_weights`)."""
    levels = 2 ** (bits - 1) - 1
    flat = weight.reshape(weight.shape[0], -1)
    scale = flat.abs().amax(1, keepdim=True).clamp_min(1e-12) / levels
    return (torch.round(flat / scale).clamp(-levels, levels) * scale).view_as(weight)


@torch.no_grad()
def loss_of(model, spectrograms, labels, batch=64):
    logits = torch.cat(
        [model(spectrograms[i : i + batch])['logits'] for i in range(0, len(spectrograms), batch)]
    )
    return float(F.cross_entropy(logits, labels))


@torch.no_grad()
def sensitivities(model, spectrograms, labels):
    """added[layer][bits]: the calibration loss with that one layer rounded, minus the loss of
    the untouched network (never below zero)."""
    modules = weight_modules(model)
    reference = loss_of(model, spectrograms, labels)
    added = []
    for module in modules:
        original = module.weight.clone()
        row = {}
        for bits in WIDTHS:
            module.weight.copy_(rounded(original, bits))
            row[bits] = max(loss_of(model, spectrograms, labels) - reference, 0.0)
        module.weight.copy_(original)
        added.append(row)
    return added


def allocate(sizes, added, budget):
    """Bits per layer: greedy, from WIDTHS[0] everywhere, one layer one step down at a time, the
    step with the most bytes saved per added loss first, while the added losses sum to at most
    `budget`."""
    bits = [WIDTHS[0]] * len(sizes)
    spent = sum(row[WIDTHS[0]] for row in added)
    while True:
        best = None
        for layer, current in enumerate(bits):
            position = WIDTHS.index(current)
            if position + 1 == len(WIDTHS):
                continue
            lower = WIDTHS[position + 1]
            extra = added[layer][lower] - added[layer][current]
            if spent + extra > budget:
                continue
            gain = sizes[layer] * (current - lower) / max(extra, 1e-9)
            if best is None or gain > best[0]:
                best = (gain, layer, lower, extra)
        if best is None:
            return bits
        _, layer, lower, extra = best
        bits[layer] = lower
        spent += max(extra, 0.0)


@torch.no_grad()
def apply(model, bits):
    model = copy.deepcopy(model)
    for module, width in zip(weight_modules(model), bits):
        module.weight.copy_(rounded(module.weight, width))
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('run')
    parser.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    parser.add_argument('--calibration-clips', type=int, default=256)
    parser.add_argument('--budgets', type=float, nargs='+', default=[0.002, 0.005, 0.01, 0.02])
    parser.add_argument('--no-save', action='store_true')
    arguments = parser.parse_args()
    torch.set_num_threads(int(os.environ.get('STRNADI_THREADS', '4')))

    predictions = load_run_predictions(arguments.run).reset_index(drop=True)
    labels = predictions.label.map(CLASSES.index).values
    print(f'{arguments.run}: {len(predictions)} clips; reading their audio ...', flush=True)
    first = bake_weights(load_model(f'{WS}/runs/{arguments.run}/fold{arguments.folds[0]}/model.pt'))
    spectrograms = spectrograms_of(first, clip_waveforms(predictions))

    names = (
        ['as trained']
        + [f'{bits} bits everywhere' for bits in WIDTHS]
        + [f'budget {b}' for b in arguments.budgets]
    )
    correct = dict.fromkeys(names, 0)
    stored = dict.fromkeys(names, 0.0)
    n_weights, total, chosen = 0, 0, {}
    random = np.random.default_rng(0)
    for fold in arguments.folds:
        model = bake_weights(load_model(f'{WS}/runs/{arguments.run}/fold{fold}/model.pt')).eval()
        held_out = np.where((predictions.cv_fold == fold).values)[0]
        training = random.choice(
            np.where((predictions.cv_fold != fold).values)[0],
            arguments.calibration_clips,
            replace=False,
        )
        truth = labels[held_out]
        total += len(held_out)
        sizes = [module.weight.numel() for module in weight_modules(model)]
        n_weights = sum(sizes)
        added = sensitivities(model, spectrograms[training], torch.as_tensor(labels[training]))

        correct['as trained'] += int((predict(model, spectrograms[held_out]) == truth).sum())
        stored['as trained'] += 32.0
        plans = {f'{bits} bits everywhere': [bits] * len(sizes) for bits in WIDTHS}
        plans.update({f'budget {b}': allocate(sizes, added, b) for b in arguments.budgets})
        for name, bits in plans.items():
            correct[name] += int(
                (predict(apply(model, bits), spectrograms[held_out]) == truth).sum()
            )
            stored[name] += sum(size * width for size, width in zip(sizes, bits)) / n_weights
            chosen.setdefault(name, []).append(bits)
        print(f'fold {fold} done', flush=True)

    reference = 100 * correct['as trained'] / total
    lines = [
        f'# Bits per layer chosen from calibration clips: `{arguments.run}`',
        '',
        f'{total} held-out clips, {n_weights:,} weights; {arguments.calibration_clips} training clips per fold to measure '
        'what each layer adds to the loss.',
        '',
        '| Weights | Bits per weight (mean) | Bytes of weights | Accuracy | Change |',
        '|---|---|---|---|---|',
    ]
    results = {}
    for name in names:
        accuracy = 100 * correct[name] / total
        mean_bits = stored[name] / len(arguments.folds)
        lines.append(
            f'| {name} | {mean_bits:.2f} | {mean_bits * n_weights / 8 / 1e3:.1f} kB | {accuracy:.2f} % | {accuracy - reference:+.2f} |'
        )
        results[name] = dict(accuracy=accuracy / 100, bits=mean_bits)
    layer_names = [
        name
        for name, module in first.named_modules()
        if any(module is m for m in weight_modules(first))
    ]
    widest = chosen.get(f'budget {arguments.budgets[-1]}', [[]])[0]
    if widest:
        lines += [
            '',
            f'Fold {arguments.folds[0]}, budget {arguments.budgets[-1]}: bits per layer',
            '',
        ]
        lines.append(', '.join(f'`{name}` {width}' for name, width in zip(layer_names, widest)))
    text = '\n'.join(lines)
    print(text)
    if not arguments.no_save:
        path = f'{WS}/results/mixed_precision_{arguments.run}'
        with open(path + '.md', 'w') as file:
            file.write(text + '\n')
        with open(path + '.json', 'w') as file:
            json.dump(results, file, indent=1)
        print(f'written: {path}.md')


if __name__ == '__main__':
    main()
