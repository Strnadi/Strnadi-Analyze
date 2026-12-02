"""Random search over the SHAPE of StrnadNet under a budget on parameters and multiply-adds.

    python -m tools.search_shapes --plan [--trials 16]      build and cost every trial, no training
    python -m tools.search_shapes [--trials 16] [--name search_shapes]

`tools/tune_hyperparameters.py` searched how the network is trained; the shape of the 0.19 M
network (stage widths 8, 16, 32, 64, temporal width 64) is the reference shape divided by two and
was never searched. Each trial draws one value per entry of `SEARCH_SPACE`: stage widths and
depths, the width and depth of the temporal module, the embedding size, plain or depthwise
blocks, where the time stride sits, and the resolution of the spectrogram (mel bins, hop). A
draw that exceeds the budget (`--max-params`, `--max-gmacs`) is drawn again, so every trial is a
network that could replace the reference on a phone. Only the network is drawn again, the
resolution of the trial is kept: otherwise the budget, which the reference nearly fills at full
resolution, would leave almost only coarse spectrograms in the search.

Trial 0 is the network of `experiments/final_combined_190k_tuned.py`, and every trial is trained
with the recipe and optimisation settings of that experiment (imported from it, not copied), on
folds 0-2 with early stopping, and scored on the held-out clips of those three folds. Two
settings follow the spectrogram so that the augmentation stays the same in Hz and in
milliseconds: the SpecAugment mask widths are scaled with the number of bins and with the hop.

**Folds 3 and 4 are never seen by the search** (see `tools/tune_hyperparameters.py`): the
winner is afterwards trained on all five folds as an ordinary experiment. Two seeds of one
configuration differ by about 0.005 accuracy; a shape that wins by less has not won.

Cost is counted as everywhere in the repository (`evaluation/inference_cost.py::cost_of_model`):
parameters, and the multiply-adds of the network for one 4 s window (the front-end is not in
that number; its time is listed separately). The times are single-thread wall times and only
mean something on an idle machine.

Results: `$STRNADI_WS/results/<name>.csv`, one row per trial with its shape, parameters,
multiply-adds, accuracy and macro-F1; printed best first, followed by the Pareto front of
accuracy against multiply-adds. Trials are ordinary runs (`runs/<name>_<nn>/`); a finished trial
is not repeated. `--plan` writes nothing.
"""

import argparse
import dataclasses

import numpy as np
import pandas as pd
import torch

from config import CLASSES, SR, WS
from evaluation.inference_cost import cost_of_model
from experiments.final_combined_190k_tuned import make_model as reference_model
from experiments.final_combined_190k_tuned import settings as reference_settings
from model.strnadnet import StrnadNet
from tools.tune_hyperparameters import SEARCH_FOLDS, score_trial
from training.fit import cross_validate

#: What is searched: `StrnadNet` argument (or front-end setting) -> candidate values. The first
#: value of each is that of the reference, the 0.19 M network.
SEARCH_SPACE = {
    'widths': [
        (8, 16, 32, 64),
        (6, 12, 24, 48),
        (8, 12, 24, 48),
        (8, 16, 24, 48),
        (8, 16, 32, 48),
        (8, 16, 32, 96),
        (12, 16, 32, 64),
        (12, 24, 48, 64),
        (12, 24, 48, 96),
        (16, 32, 64, 96),
    ],
    'depths': [(1, 1, 2, 1), (1, 1, 1, 1), (1, 2, 2, 1), (1, 1, 2, 2), (1, 1, 3, 1)],
    'd': [64, 48, 96, 128],
    'n_temporal': [3, 2, 4],
    'emb_dim': [64, 32, 128],
    'dw': [False, True],
    # time stride of the first block of each stage, after the stem's 2: four of the five keep
    # frames of 4 hops and move the stride between stages; (1, 1, 1, 1) keeps frames of 2 hops
    'time_strides': [(1, 2, 1, 1), (2, 1, 1, 1), (1, 1, 2, 1), (1, 1, 1, 2), (1, 1, 1, 1)],
    'n_bins': [128, 96, 64],  # mel bins of the front-end
    'hop': [320, 480, 640],  # hop of the front-end in samples: 10, 15, 20 ms
}

#: Dropout and head of the reference network; not searched.
FIXED_ARGUMENTS = dict(head='factorized', drop=0.3)

#: The entries that set the resolution of the spectrogram (front-end settings).
RESOLUTION = ('n_bins', 'hop')

MAX_DRAWS = 500  # draws per trial before giving up on the budget


def build_shape(shape):
    """The `StrnadNet` of a trial."""
    arguments = {name: value for name, value in shape.items() if name not in RESOLUTION}
    frontend = dict(n_bins=shape['n_bins'], hop=shape['hop'])
    return StrnadNet(frontend=frontend, **arguments, **FIXED_ARGUMENTS)


def draw_trial(trial, max_parameters_m, max_gmacs):
    """The shape of a trial and its cost: the reference for trial 0, else a random draw that
    fits the budget (the same draw every time for the same trial number and budget).

    The resolution (bins, hop) is drawn once; the network is drawn again until it fits.

    Returns (shape, cost): the drawn values, and the dict of `cost_of_model`.
    """
    if trial == 0:
        shape = {name: values[0] for name, values in SEARCH_SPACE.items()}
        return shape, cost_of_model(build_shape(shape).eval())

    rng = np.random.default_rng(trial)

    def draw(names):
        return {name: SEARCH_SPACE[name][rng.integers(len(SEARCH_SPACE[name]))] for name in names}

    resolution = draw(RESOLUTION)
    network_names = [name for name in SEARCH_SPACE if name not in RESOLUTION]
    for _ in range(MAX_DRAWS):
        shape = {**draw(network_names), **resolution}
        model = build_shape(shape).eval()
        # parameters are counted at once; the multiply-adds need a forward pass
        parameters_m = sum(value.numel() for value in model.parameters()) / 1e6
        if parameters_m > max_parameters_m:
            continue
        cost = cost_of_model(model)
        if cost['network_gmacs'] <= max_gmacs:
            return shape, cost
    raise SystemExit(f'trial {trial}: no draw within the budget in {MAX_DRAWS} attempts')


def trial_settings(shape):
    """`TrainSettings` of `final_combined_190k_tuned`, on the search folds, with the SpecAugment
    masks as wide in Hz and in milliseconds as in the reference."""
    reference_bins, reference_hop = SEARCH_SPACE['n_bins'][0], SEARCH_SPACE['hop'][0]
    return dataclasses.replace(
        reference_settings,
        folds=SEARCH_FOLDS,
        freq_mask_width=round(
            reference_settings.freq_mask_width * shape['n_bins'] / reference_bins
        ),
        time_mask_width=round(reference_settings.time_mask_width * reference_hop / shape['hop']),
    )


@torch.no_grad()
def check_forward(model):
    """One forward pass on random audio; returns (frames per window, milliseconds per frame)."""
    waveform = torch.randn(2, int(4 * SR)) * 0.1
    outputs = model.eval()(waveform)
    logits = outputs['logits']
    assert logits.shape == (2, len(CLASSES)) and torch.isfinite(logits).all(), logits.shape
    assert torch.allclose(logits.exp().sum(1), torch.ones(2), atol=1e-4), 'not log-probabilities'
    n_frames = outputs['frames'].shape[-1]
    return n_frames, 4000.0 / n_frames


def same_architecture(model, other):
    """True when two models have the same parameters and buffers (names and shapes)."""
    shapes = {name: tuple(value.shape) for name, value in model.state_dict().items()}
    other_shapes = {name: tuple(value.shape) for name, value in other.state_dict().items()}
    return shapes == other_shapes


def pareto_front(table, cost='gmacs', score='accuracy'):
    """Rows no other row beats on both counts: cheaper (or equal) AND more accurate."""
    by_cost = table.sort_values([cost, score], ascending=[True, False])
    best_so_far = by_cost[score].cummax().shift(fill_value=-np.inf)
    return by_cost[by_cost[score] > best_so_far]


def shape_text(shape):
    """A trial's shape on one line."""
    return (
        f'widths {shape["widths"]} depths {shape["depths"]} d {shape["d"]} '
        f'temporal {shape["n_temporal"]} emb {shape["emb_dim"]} dw {int(shape["dw"])} '
        f'time strides {shape["time_strides"]} bins {shape["n_bins"]} hop {shape["hop"]}'
    )


def plan(arguments):
    """Build every trial's network, check one forward pass and print the cost table."""
    print(
        f'budget: at most {arguments.max_params:.2f} M parameters and '
        f'{arguments.max_gmacs:.2f} G multiply-adds per 4 s window (network only)'
    )
    print(
        f'{"trial":>5s}{"params (M)":>12s}{"GMACs":>8s}{"frames":>8s}{"ms/frame":>10s}'
        f'{"front-end ms":>14s}{"network ms":>12s}{"masks f/t":>11s}  shape'
    )
    for trial in range(arguments.trials):
        shape, cost = draw_trial(trial, arguments.max_params, arguments.max_gmacs)
        model = build_shape(shape)
        n_frames, frame_ms = check_forward(model)
        settings = trial_settings(shape)
        if trial == 0:
            assert same_architecture(model, reference_model()), 'trial 0 is not the reference'
        print(
            f'{trial:5d}{cost["parameters_m"]:12.3f}{cost["network_gmacs"]:8.3f}{n_frames:8d}'
            f'{frame_ms:10.1f}{cost["frontend_ms"]:14.1f}{cost["network_ms"]:12.1f}'
            f'{settings.freq_mask_width:>7d}/{settings.time_mask_width:<3d}  {shape_text(shape)}',
            flush=True,
        )
    print(
        f'\ntrial 0 is the network of final_combined_190k_tuned (same parameters and buffers); '
        f'every trial: one forward pass ok, 7 log-probabilities.\n'
        f'training would use folds {SEARCH_FOLDS}, {reference_settings.epochs} epochs, batch '
        f'{reference_settings.batch_size}, learning rate {reference_settings.learning_rate}, '
        f'weight decay {reference_settings.weight_decay} (final_combined_190k_tuned). '
        f'Nothing was trained or written.'
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--trials', type=int, default=16)
    parser.add_argument('--name', default='search_shapes')
    parser.add_argument(
        '--max-params', type=float, default=0.30, help='budget: parameters in millions'
    )
    parser.add_argument(
        '--max-gmacs',
        type=float,
        default=0.30,
        help='budget: multiply-adds of the network per 4 s window, in 1e9 (the reference: 0.27)',
    )
    parser.add_argument(
        '--plan', action='store_true', help='build and cost every trial, train nothing'
    )
    arguments = parser.parse_args()
    torch.set_num_threads(1)  # the unit of `evaluation/inference_cost.py`

    if arguments.plan:
        plan(arguments)
        return

    rows = []
    for trial in range(arguments.trials):
        shape, cost = draw_trial(trial, arguments.max_params, arguments.max_gmacs)
        run = f'{arguments.name}_{trial:02d}'
        cross_validate(run, lambda: build_shape(shape), trial_settings(shape))
        accuracy, macro_f1 = score_trial(run)
        rows.append(
            {
                'trial': trial,
                'parameters_m': cost['parameters_m'],
                'gmacs': cost['network_gmacs'],
                'accuracy': accuracy,
                'macro_f1': macro_f1,
                **shape,
            }
        )
        pd.DataFrame(rows).to_csv(f'{WS}/results/{arguments.name}.csv', index=False)
        print(
            f'trial {trial}: accuracy {accuracy:.4f}  macro-F1 {macro_f1:.4f}  '
            f'{cost["parameters_m"]:.3f} M  {cost["network_gmacs"]:.3f} GMACs  {shape_text(shape)}',
            flush=True,
        )

    table = pd.DataFrame(rows)
    print('\nbest first (folds 0-2 only; confirm the winner on folds 3-4):')
    print(table.sort_values(['accuracy', 'macro_f1'], ascending=False).to_string(index=False))
    print('\nPareto front, accuracy against multiply-adds (cheapest first):')
    print(pareto_front(table).to_string(index=False))


if __name__ == '__main__':
    main()
