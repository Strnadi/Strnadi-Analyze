"""Bout-level hidden Markov model: the songs of one recording share the dialect of the bird.

    python -m evaluation.bout_hmm [--songs final_combined] [--no-save]

A male repeats his song, so the per-song decisions of one recording are not independent. The
hidden state of song t is the dialect of the bird that sang it (5 states); between consecutive
songs the state stays with probability 1 - `switch` and moves to one of the other four dialects
with probability `switch` (two birds on one recording; 0 = one bird per recording).

Emission model: a bird of dialect d sings

    an Unfinished song      with probability  u
    nothing ("None")        with probability  n       (a detection that is not a song)
    a complete song of d    with probability  (1 - u - n) (1 - eps)
    another dialect         with probability  (1 - u - n) eps, shared equally by the other four

What is observed is not the song's class but the classifier's 7 class probabilities; they are
used as soft evidence: likelihood(song | d) = sum over classes of P(class | d) * p_classifier(class).
An Unfinished- or None-looking song therefore says little about the dialect, without a threshold.

Forward-backward gives, per recording, the posterior of the bird's dialect (the mean state
posterior over its songs, which is the exact posterior when `switch` is 0) and a smoothed class
distribution for every song.

Evaluated on the archive recordings whose file label names one dialect, exactly the recordings
and labels of `training/bird_level.py` (per-song probabilities from
`results/song_emb_<run>.npz`, already out of fold), next to that module's baseline: the mean
dialect probability over the songs the classifier calls complete.

The four free parameters (u, n, eps, switch) are chosen by cross-validation over the recording
folds: for every fold, the grid point with the highest accuracy on the recordings of the OTHER
four folds (ties: the lower negative log posterior of the true dialect) scores that fold. Nothing
is chosen on the recordings it is scored on.

Songs are put into time order with the weak table the song archive was built from (`--table`),
which only matters when `switch` > 0; without the table the stored order is used.

Writes `$STRNADI_WS/results/bout_hmm_<run>.json` (summary and one row per recording) unless
`--no-save` is given.
"""

import argparse
import itertools
import json
import os

import numpy as np

from config import CLASSES, DIALECT_IDX, DIALECTS, NONE_IDX, UNFINISHED_IDX, WS, workspace_path
from training.bird_level import collect_bags, mean_probability_baseline

#: The grid the cross-validation chooses from.
PARAMETER_GRID = {
    'unfinished': [0.05, 0.1, 0.2, 0.4, 0.6],  # u: share of a bird's songs left unfinished
    'none': [0.02, 0.05, 0.1, 0.2],  # n: share of detections that are not a song
    'confusion': [0.01, 0.03, 0.1, 0.2, 0.3],  # eps: a complete song read as another dialect
    'switch': [0.0, 0.01, 0.03, 0.1],  # another bird takes over between two songs
}


# =========================================================================================== model
def emission_matrix(unfinished, none, confusion):
    """P(class of a song | dialect of the bird) as a (5, 7) matrix, rows in the order of DIALECTS."""
    n_dialects = len(DIALECTS)
    complete = 1.0 - unfinished - none
    assert complete > 0, 'unfinished + none must stay below 1'
    emission = np.zeros((n_dialects, len(CLASSES)))
    emission[:, UNFINISHED_IDX] = unfinished
    emission[:, NONE_IDX] = none
    for dialect, own_class in enumerate(DIALECT_IDX):
        emission[dialect, DIALECT_IDX] = complete * confusion / (n_dialects - 1)
        emission[dialect, own_class] = complete * (1.0 - confusion)
    return emission


def transition_matrix(switch, n_states=len(DIALECTS)):
    """Stay with probability 1 - switch, else move to one of the other states (symmetric)."""
    transition = np.full((n_states, n_states), switch / (n_states - 1))
    np.fill_diagonal(transition, 1.0 - switch)
    return transition


def forward_backward(likelihood, recording, position, switch):
    """State posterior of every song, for all recordings at once.

    Args:
        likelihood: (S, 5) likelihood of every song under every dialect.
        recording: (S,) index of the recording each song belongs to, 0 .. R - 1.
        position: (S,) index of the song inside its recording, 0 = the first song in time.
        switch: probability that the state changes between two consecutive songs.

    Returns:
        (S, 5) P(state of the song | all songs of its recording). The initial state is uniform.
    """
    n_states = likelihood.shape[1]
    transition = transition_matrix(switch, n_states)
    songs_per_recording = np.bincount(recording)
    n_recordings, longest = len(songs_per_recording), int(songs_per_recording.max())

    # Song-major layout (position, recording, state) with the longest recordings first, so that
    # the recordings that still have a song at a given position are always the first `active`.
    by_length = np.argsort(-songs_per_recording, kind='stable')
    column = np.empty(n_recordings, int)
    column[by_length] = np.arange(n_recordings)
    column_of_song = column[recording]
    padded = np.ones((longest, n_recordings, n_states))
    padded[position, column_of_song] = likelihood
    active = (songs_per_recording[by_length][None] > np.arange(longest)[:, None]).sum(1)

    # forward pass, rescaled at every song so that long recordings do not underflow
    forward = np.ones((longest, n_recordings, n_states))
    forward[0] = padded[0] / padded[0].sum(1, keepdims=True)
    for song in range(1, longest):
        n = active[song]
        unnormalised = (forward[song - 1, :n] @ transition) * padded[song, :n]
        forward[song, :n] = unnormalised / unnormalised.sum(1, keepdims=True)

    # backward pass (the transition matrix is symmetric); 1 after a recording's last song
    backward = np.ones((longest, n_recordings, n_states))
    for song in range(longest - 2, -1, -1):
        n = active[song + 1]
        message = (backward[song + 1, :n] * padded[song + 1, :n]) @ transition
        backward[song, :n] = message / message.sum(1, keepdims=True)

    posterior = (forward * backward)[position, column_of_song]  # (S, 5)
    return posterior / posterior.sum(1, keepdims=True)


def decode_recordings(probabilities, recording, position, unfinished, none, confusion, switch):
    """Run the model on the songs of many recordings.

    Args:
        probabilities: (S, 7) classifier probabilities of every song.
        recording, position: (S,) each song's recording and its place in it (see
            `forward_backward`).

    Returns a dict:
        `dialect_posterior` (R, 5): posterior of the recording's dialect (mean state posterior
            over its songs; with `switch` = 0 every song has the same posterior);
        `song_state` (S, 5): posterior of the singer's dialect for every song;
        `song_class` (S, 7): smoothed class probabilities of every song, i.e.
            P(class of the song | all songs of the recording).
    """
    emission = emission_matrix(unfinished, none, confusion)  # (5, 7)
    likelihood = probabilities @ emission.T  # (S, 5)
    song_state = forward_backward(likelihood, recording, position, switch)

    songs_per_recording = np.bincount(recording)
    dialect_posterior = np.zeros((len(songs_per_recording), song_state.shape[1]))
    np.add.at(dialect_posterior, recording, song_state)
    dialect_posterior /= songs_per_recording[:, None]

    # P(class, state | everything) = state posterior * P(class | state) * p(class) / likelihood
    song_class = probabilities * ((song_state / likelihood) @ emission)  # (S, 7)
    song_class /= song_class.sum(1, keepdims=True)
    return {
        'dialect_posterior': dialect_posterior,
        'song_state': song_state,
        'song_class': song_class,
    }


# ============================================================================================ data
def time_order(song_data, table_path):
    """Rank of every song of the archive in time, or None when the times are not available.

    The song archive has one row per row of the weak table it was built from
    (`evaluation/research_session/embed_songs.py`) but does not store the times itself.
    """
    path = workspace_path(table_path)
    if not os.path.exists(path):
        return None
    import pandas as pd

    table = pd.read_csv(path, keep_default_na=False, na_values=[''])
    table = table[(table.source == 'ncs') & table.label.str.contains('|', regex=False)]
    same_rows = len(table) == len(song_data['rec']) and np.array_equal(
        table.rec.values.astype(str), song_data['rec'].astype(str)
    )
    if not same_rows:
        return None
    return table.t0.values


def song_layout(bags, song_time=None):
    """Bags of songs -> flat arrays over the songs of all bags, each bag's songs in time order.

    Returns (song, recording, position): the row of every song in the archive, the index of its
    bag, and its place inside the bag.
    """
    song, recording, position = [], [], []
    for bag_index, (song_indices, _, _) in enumerate(bags):
        if song_time is not None:
            song_indices = song_indices[np.argsort(song_time[song_indices], kind='stable')]
        song.append(song_indices)
        recording.append(np.full(len(song_indices), bag_index))
        position.append(np.arange(len(song_indices)))
    return np.concatenate(song), np.concatenate(recording), np.concatenate(position)


# ====================================================================================== evaluation
def grid_points():
    """Every combination of `PARAMETER_GRID` as a list of dicts."""
    names = list(PARAMETER_GRID)
    return [dict(zip(names, values)) for values in itertools.product(*PARAMETER_GRID.values())]


def score_grid(probabilities, recording, position, labels):
    """Per grid point and recording: the predicted dialect and the log posterior of the true one.

    Returns (predicted, log_posterior_true), both (grid points, R).
    """
    points = grid_points()
    predicted = np.zeros((len(points), len(labels)), int)
    log_posterior_true = np.zeros((len(points), len(labels)))
    recordings = np.arange(len(labels))
    for index, parameters in enumerate(points):
        decoded = decode_recordings(probabilities, recording, position, **parameters)
        posterior = decoded['dialect_posterior']
        predicted[index] = posterior.argmax(1)
        log_posterior_true[index] = np.log(np.maximum(posterior[recordings, labels], 1e-300))
    return predicted, log_posterior_true


def choose_grid_point(predicted, log_posterior_true, labels, recordings):
    """Index of the best grid point on `recordings` (a boolean mask): highest accuracy, ties
    broken by the lower negative log posterior of the true dialect."""
    accuracy = (predicted[:, recordings] == labels[recordings]).mean(1)
    negative_log_posterior = -log_posterior_true[:, recordings].mean(1)
    best = np.lexsort((negative_log_posterior, -accuracy))[0]
    return int(best)


def paired_bootstrap(correct_a, correct_b, resamples=4000, seed=0):
    """Bootstrap over recordings of accuracy(b) - accuracy(a).

    Returns (difference, low, high, share of resamples with a difference <= 0): the observed
    difference, its 95 % percentile interval, and how often b is not better than a.
    """
    rng = np.random.default_rng(seed)
    difference = correct_b.astype(float) - correct_a.astype(float)
    drawn = rng.integers(len(difference), size=(resamples, len(difference)))
    resampled = difference[drawn].mean(1)
    low, high = np.percentile(resampled, [2.5, 97.5])
    return float(difference.mean()), float(low), float(high), float((resampled <= 0).mean())


def per_dialect_table(labels, baseline, hmm):
    """Text table: recordings, and the accuracy of both methods, for every true dialect."""
    lines = [f'{"dialect":8s}{"recordings":>11s}{"baseline":>10s}{"HMM":>8s}{"difference":>12s}']
    for dialect, name in enumerate(DIALECTS):
        chosen = labels == dialect
        baseline_accuracy = (baseline[chosen] == dialect).mean()
        hmm_accuracy = (hmm[chosen] == dialect).mean()
        lines.append(
            f'{name:8s}{chosen.sum():11d}{baseline_accuracy:10.3f}{hmm_accuracy:8.3f}'
            f'{hmm_accuracy - baseline_accuracy:+12.3f}'
        )
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--songs', default='final_combined', help='run of the song archive')
    parser.add_argument('--table', default='data/weak_v5.csv', help='weak table, for song times')
    parser.add_argument('--resamples', type=int, default=4000)
    parser.add_argument('--no-save', action='store_true', help='print only, write nothing')
    parser.add_argument('--out', default=None, help='result file (default: in results/)')
    arguments = parser.parse_args()

    # --- the recordings and labels of training/bird_level.py
    archive = np.load(f'{WS}/results/song_emb_{arguments.songs}.npz', allow_pickle=True)
    # plain string arrays: `collect_bags` compares them once per recording
    song_data = {
        'rec': archive['rec'].astype(str),
        'bag_label': archive['bag_label'].astype(str),
        'fold': archive['fold'],
        'prob': archive['prob'],
    }
    bags = collect_bags(song_data)
    labels = np.array([dialect for _, dialect, _ in bags])
    folds = np.array([fold for _, _, fold in bags])
    names = np.array([song_data['rec'][song_indices[0]] for song_indices, _, _ in bags])
    n_songs = np.array([len(song_indices) for song_indices, _, _ in bags])
    fold_numbers = sorted(set(folds.tolist()))
    print(
        f'{len(bags)} recordings with one dialect label, {n_songs.sum()} songs '
        f'(median {int(np.median(n_songs))} per recording), folds {fold_numbers}',
        flush=True,
    )

    song_time = time_order(song_data, arguments.table)
    if song_time is None:
        print(f'song times not available ({arguments.table}): songs kept in their stored order')
    song, recording, position = song_layout(bags, song_time)
    probabilities = song_data['prob'][song].astype(np.float64)  # (S, 7)

    # --- baseline: mean dialect probability over the songs called complete
    baseline = np.array(
        [mean_probability_baseline(song_data['prob'][song_indices]) for song_indices, _, _ in bags]
    )
    baseline_correct = baseline == labels

    # --- HMM: every grid point on every recording once, then choose per fold on the other folds
    points = grid_points()
    predicted, log_posterior_true = score_grid(probabilities, recording, position, labels)
    hmm = np.zeros(len(bags), int)
    chosen_per_fold = {}
    for fold in fold_numbers:
        best = choose_grid_point(predicted, log_posterior_true, labels, folds != fold)
        chosen_per_fold[fold] = points[best]
        hmm[folds == fold] = predicted[best, folds == fold]
        training_accuracy = (predicted[best, folds != fold] == labels[folds != fold]).mean()
        fold_accuracy = (predicted[best, folds == fold] == labels[folds == fold]).mean()
        print(
            f'fold {fold}: chosen on the other folds {points[best]} '
            f'(accuracy there {training_accuracy:.4f}); this fold: HMM {fold_accuracy:.4f}, '
            f'baseline {baseline_correct[folds == fold].mean():.4f} '
            f'({int((folds == fold).sum())} recordings)'
        )
    hmm_correct = hmm == labels

    # --- results
    print(
        f'\nbaseline (mean probability over complete songs): {baseline_correct.mean():.4f} '
        f'({baseline_correct.sum()} / {len(bags)})'
    )
    print(
        f'bout HMM, parameters cross-validated:            {hmm_correct.mean():.4f} '
        f'({hmm_correct.sum()} / {len(bags)})'
    )
    print()
    print(per_dialect_table(labels, baseline, hmm))

    difference, low, high, share_not_better = paired_bootstrap(
        baseline_correct, hmm_correct, arguments.resamples
    )
    only_hmm = int((hmm_correct & ~baseline_correct).sum())
    only_baseline = int((baseline_correct & ~hmm_correct).sum())
    print(
        f'\nHMM - baseline: {difference:+.4f}, 95 % interval [{low:+.4f}, {high:+.4f}] '
        f'(paired bootstrap over recordings, {arguments.resamples} resamples; '
        f'share of resamples with no gain {share_not_better:.3f})'
    )
    print(f'recordings only the HMM gets right: {only_hmm}; only the baseline: {only_baseline}')

    # --- not cross-validated, for scale only: the best single grid point on all recordings
    everything = np.ones(len(bags), bool)
    best_overall = choose_grid_point(predicted, log_posterior_true, labels, everything)
    grid_accuracy = (predicted == labels).mean(1)
    print(
        f'\n(not cross-validated, for scale: the best grid point on all recordings, '
        f'{points[best_overall]}, gives {grid_accuracy[best_overall]:.4f}; the {len(points)} '
        f'grid points range from {grid_accuracy.min():.4f} to {grid_accuracy.max():.4f}, '
        f'median {np.median(grid_accuracy):.4f})'
    )

    # --- smoothed per-song labels, with the parameters chosen without the song's recording
    file_class = np.array(DIALECT_IDX)[labels][recording]  # (S,) class of the file's dialect
    classifier_class = probabilities.argmax(1)  # (S,)
    smoothed_class = np.zeros_like(classifier_class)
    song_fold = folds[recording]
    for fold, parameters in chosen_per_fold.items():
        in_fold = song_fold == fold
        # recordings renumbered 0 .. within the fold
        _, fold_recording = np.unique(recording[in_fold], return_inverse=True)
        decoded = decode_recordings(
            probabilities[in_fold], fold_recording, position[in_fold], **parameters
        )
        smoothed_class[in_fold] = decoded['song_class'].argmax(1)
    print(
        '\nper-song labels (the file label is the only reference; it does not say which songs '
        'are complete):'
    )
    for title, song_class in (('classifier', classifier_class), ('smoothed', smoothed_class)):
        called_dialect = np.isin(song_class, DIALECT_IDX)
        agrees = (song_class == file_class) & called_dialect
        print(
            f'{title:11s} songs called a dialect: {called_dialect.sum():6d} of {len(song_class)}; '
            f'of them the file dialect: {agrees.sum() / called_dialect.sum():.4f}'
        )
    print(f'songs whose label changes: {int((classifier_class != smoothed_class).sum())}')

    if arguments.no_save:
        return
    result = {
        'songs': arguments.songs,
        'recordings': int(len(bags)),
        'mean_probability_accuracy': float(baseline_correct.mean()),
        'bout_hmm_accuracy': float(hmm_correct.mean()),
        'difference': difference,
        'difference_interval_95': [low, high],
        'bootstrap_resamples': arguments.resamples,
        'parameters_per_fold': {str(fold): chosen for fold, chosen in chosen_per_fold.items()},
        'songs_in_time_order': song_time is not None,
        'per_recording': [
            {
                'rec': str(names[index]),
                'fold': int(folds[index]),
                'label': DIALECTS[labels[index]],
                'songs': int(n_songs[index]),
                'baseline': DIALECTS[baseline[index]],
                'bout_hmm': DIALECTS[hmm[index]],
            }
            for index in range(len(bags))
        ],
    }
    path = arguments.out or f'{WS}/results/bout_hmm_{arguments.songs}.json'
    with open(path, 'w') as file:
        json.dump(result, file, indent=1)
    print(f'\nwrote {path}')


if __name__ == '__main__':
    main()
