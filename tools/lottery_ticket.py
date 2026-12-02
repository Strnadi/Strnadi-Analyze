"""Lottery tickets: is there a small sub-network inside the trained one that trains to the same
accuracy from the same starting weights?

    python -m tools.lottery_ticket --dense merged_190k_tags --name lottery_190k \\
        [--rounds 6] [--prune 0.36] [--random-control]

Iterative magnitude pruning with rewinding (Frankle & Carbin 2019). Round 0 is the dense run that
exists already. In round r every fold takes the model its own fold trained in round r-1, sets the
`--prune` share of its smallest remaining weights (over all layers together) to zero for good,
and trains again from the SAME initial weights (the same seed gives them) with those zeros held:
`runs/<name>_r<r>`. With 0.36 per round the kept share is 64 %, 41 %, 26 %, 17 %, 11 %, 7 %.
`--random-control` trains, next to every round, a network with as many zeros per layer at random
positions (`<name>_r<r>_random`): if it does as well, the result is "a smaller network is
enough", not "a winning ticket".

Every fold prunes by its own trained model, which never saw the fold's held-out recordings, so
the cross-validated accuracy of every round is as clean as that of an ordinary run. The masks
are per fold; a shipped sparse model would be pruned by the model trained on all data.

`train_sparse` is also what the single experiments `experiments/lottery_*.py` call (one round at
a chosen sparsity). What sparsity costs with no retraining at all is in
`evaluation/compression.py` (30 % zeros: nothing; 50 %: 2 points; 70 %: collapse).
"""

import argparse
import os

from config import WS, effective_run_name, workspace_path
from model.strnadnet_compressed import CompressedStrnadNet
from training.fit import cross_validate


def train_sparse(run, masks_from_run, sparsity, settings, model_arguments, random_mask=False):
    """Train `run` fold by fold; fold k keeps at zero the `sparsity` share of smallest weights of
    `runs/<masks_from_run>/fold<k>/model.pt`.

    The folds are those of `settings` (or of STRNADI_FOLDS, as for every experiment). The seed
    has to be that of the dense run for the surviving weights to start where they started there:
    with STRNADI_SEED=n the masks come from `<masks_from_run>_s<n>` when that run exists.
    """
    seeded = effective_run_name(masks_from_run)
    if os.path.isdir(workspace_path(f'runs/{seeded}')):
        masks_from_run = seeded
    folds = settings.folds
    if os.environ.get('STRNADI_FOLDS'):
        folds = [int(fold) for fold in os.environ['STRNADI_FOLDS'].split(',')]
    asked = os.environ.get('STRNADI_FOLDS')
    try:
        for fold in folds:
            os.environ['STRNADI_FOLDS'] = str(fold)  # the trainer reads the fold list from here

            def make_model(fold=fold):
                return CompressedStrnadNet(
                    mask_from=f'runs/{masks_from_run}/fold{fold}/model.pt',
                    sparsity=sparsity,
                    random_mask=random_mask,
                    **model_arguments,
                )

            cross_validate(run, make_model, settings)
    finally:
        if asked is None:
            os.environ.pop('STRNADI_FOLDS', None)
        else:
            os.environ['STRNADI_FOLDS'] = asked


def main():
    import importlib

    from evaluation.report import load_run_predictions

    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument(
        '--dense', required=True, help='the trained dense run, also an experiment name'
    )
    parser.add_argument('--name', required=True)
    parser.add_argument('--rounds', type=int, default=6)
    parser.add_argument(
        '--prune', type=float, default=0.36, help='share of the remaining weights removed per round'
    )
    parser.add_argument('--random-control', action='store_true')
    arguments = parser.parse_args()

    experiment = importlib.import_module(f'experiments.{arguments.dense}')
    dense_model = experiment.make_model()
    model_arguments = dense_model.init_args  # the dense network's own arguments
    previous = arguments.dense
    rows = [(arguments.dense, 0.0)]
    for round_number in range(1, arguments.rounds + 1):
        sparsity = 1 - (1 - arguments.prune) ** round_number
        run = f'{arguments.name}_r{round_number}'
        train_sparse(run, previous, sparsity, experiment.settings, model_arguments)
        rows.append((run, sparsity))
        if arguments.random_control:
            control = f'{run}_random'
            train_sparse(
                control, previous, sparsity, experiment.settings, model_arguments, random_mask=True
            )
            rows.append((control, sparsity))
        previous = run
    print('run, weights at zero, accuracy on the held-out clips')
    for run, sparsity in rows:
        if os.path.isdir(f'{WS}/runs/{run}'):
            predictions = load_run_predictions(run)
            print(
                f'{run:40s} {sparsity:6.1%} {100 * predictions.correct.mean():6.2f} %  ({len(predictions)} clips)'
            )


if __name__ == '__main__':
    main()
