"""Fit the temperature of a run's class probabilities: honest confidence without retraining.

    python -m tools.fit_temperature <run> [<run> ...] [--no-save]

The networks are trained with label smoothing and dropout, and what comes out is less sure than
it is right: on the held-out clips the most likely class has a mean probability of 93 % and is
right 97 % of the time. One number mends it: probabilities = softmax(logits / T). T does not
change which class is the most likely, so accuracy, the confusion matrix and every label stay as
they are; only the probability says what it should.

For every run given, on the held-out predictions of its cross-validation (`runs/<run>/oof.csv`,
no model is run): T is fitted on the clips of four folds (the T with the lowest log-loss) and
read on the fifth, for every fold. Reported, before and after: the expected calibration error
(15 bins: the mean gap between how sure and how often right), the log-loss, the mean confidence,
and the share of clips with a probability of at least 0.6 and how often those are right (0.6 is
the service's default `MIN_CONFIDENCE_PERCENT`). The T to export with is the one fitted on all
folds together; it is written to `results/temperature_<run>.json` and given to the exports as
`--temperature` (`serving/export_onnx.py`, `export_compact.py`, `export_tflite.py`).

It is fitted on single windows. What the service reports for a song is the vote-weighted mean
of its windows; on the whole recordings of the held-out males that mean is 95 % sure of labels
that are right 99 % of the time, and 98 % with T = 0.7, with the same songs found
(`docs/SMALLEST_MODEL.md`, section 15).
"""

import argparse
import json

import numpy as np
from scipy.optimize import minimize_scalar

from config import CLASSES, WS
from evaluation.report import load_run_predictions


def with_temperature(probabilities, temperature):
    """softmax(log(p) / T): the probabilities a graph exported with this temperature gives."""
    scaled = np.log(probabilities.clip(1e-9)) / temperature
    scaled = np.exp(scaled - scaled.max(1, keepdims=True))
    return scaled / scaled.sum(1, keepdims=True)


def log_loss(probabilities, labels):
    return float(-np.log(probabilities[np.arange(len(labels)), labels].clip(1e-9)).mean())


def calibration_error(probabilities, labels, n_bins=15):
    """Expected calibration error: the mean gap between confidence and accuracy over bins of
    confidence, weighted by how many clips fall into each."""
    confidence, right = probabilities.max(1), probabilities.argmax(1) == labels
    bins = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
    return float(
        sum(
            abs(right[bins == b].mean() - confidence[bins == b].mean()) * (bins == b).mean()
            for b in range(n_bins)
            if (bins == b).any()
        )
    )


def fit(probabilities, labels):
    """The temperature with the lowest log-loss on these clips."""
    loss = lambda temperature: log_loss(with_temperature(probabilities, temperature), labels)
    return float(minimize_scalar(loss, bounds=(0.3, 3.0), method='bounded').x)


def describe(probabilities, labels):
    sure = probabilities.max(1) >= 0.6
    right = probabilities.argmax(1) == labels
    return dict(
        calibration_error=calibration_error(probabilities, labels),
        log_loss=log_loss(probabilities, labels),
        mean_confidence=float(probabilities.max(1).mean()),
        share_at_least_0_6=float(sure.mean()),
        accuracy_at_least_0_6=float(right[sure].mean()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('runs', nargs='+')
    parser.add_argument('--no-save', action='store_true')
    arguments = parser.parse_args()
    for run in arguments.runs:
        table = load_run_predictions(run).reset_index(drop=True)
        probabilities = table[[f'p_{name}' for name in CLASSES]].values
        probabilities = probabilities / probabilities.sum(1, keepdims=True)
        labels = table.label.map(CLASSES.index).values
        folds = table.cv_fold.values
        held_out, per_fold = np.zeros_like(probabilities), []
        for fold in np.unique(folds):
            others = folds != fold
            per_fold.append(fit(probabilities[others], labels[others]))
            held_out[~others] = with_temperature(probabilities[~others], per_fold[-1])
        result = dict(
            run=run,
            clips=len(labels),
            accuracy=float((probabilities.argmax(1) == labels).mean()),
            temperature=round(fit(probabilities, labels), 2),
            temperature_per_fold=[round(value, 3) for value in per_fold],
            as_trained=describe(probabilities, labels),
            with_temperature_of_the_other_folds=describe(held_out, labels),
        )
        print(f'{run}: {len(labels)} held-out clips, accuracy {100 * result["accuracy"]:.2f} %')
        for name in ('as_trained', 'with_temperature_of_the_other_folds'):
            row = result[name]
            print(
                f'   {name.replace("_", " "):36s} calibration error {100 * row["calibration_error"]:.2f} %'
                f'   log-loss {row["log_loss"]:.4f}   mean confidence {100 * row["mean_confidence"]:.1f} %'
                f'   at least 0.6: {100 * row["share_at_least_0_6"]:.1f} % of the clips, '
                f'{100 * row["accuracy_at_least_0_6"]:.2f} % of them right'
            )
        folds_text = ', '.join(f'{value:.2f}' for value in per_fold)
        print(f'   temperature per fold {folds_text}; on all folds: {result["temperature"]}')
        if not arguments.no_save:
            path = f'{WS}/results/temperature_{run}.json'
            with open(path, 'w') as file:
                json.dump(result, file, indent=1)
            print(f'   written: {path}')


if __name__ == '__main__':
    main()
