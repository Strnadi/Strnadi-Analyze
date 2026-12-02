"""Clips whose label disagrees with their neighbours in the embedding: candidates for the next
round of the label audit.

    python -m evaluation.label_suspects <run> [<run seed 1> ...] [--neighbours 10] [--no-save]

The first audit looked at the clips on which the class predictions of several models contradicted
the label. This looks at the same question through the embedding instead of the class head: every
clip is embedded by the fold model that never saw its recording, and its label is compared with
the labels of its nearest neighbours among the other held-out clips of that fold (cosine
similarity, the clip's own recording left out so that a bird cannot vouch for itself). Several
runs (seeds) are averaged. A clip is a suspect when at most a fifth of the similarity-weighted
votes of its neighbours go to its own label.

Two readings of the result are printed:

1. **The method checked against the audit.** With the labels as they were BEFORE the audit
   (`label_original`), how many of the 225 clips the audit relabelled does the embedding flag,
   and what did the audit say about the clips it flags (relabelled / confirmed / never looked at)?
   The models were trained on the corrected labels of the OTHER recordings, never on the clip in
   question, but they did profit from the audit, so this is an optimistic check of the method,
   not an independent one.
2. **New suspects.** With the labels as they are now: the flagged clips, split into those the
   audit already confirmed (the embedding disagrees with a human decision; worth a second look
   only if many models agree) and those nobody has looked at. The second list is what the next
   audit round should view: `results/label_suspects_<run>.csv`, most suspicious first, with the
   neighbours' label and the class head's own answer.

This is one turn of the loop "label with the model, look at the disagreements, correct, retrain":
the list has to be viewed as spectrograms with context before any label is changed
(`docs/LABEL_AUDIT.md` describes how the first rounds were done).
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch

from config import CLASSES, WS
from evaluation.compression import clip_waveforms, spectrograms_of
from evaluation.report import load_run_predictions
from training.checkpoint import load_model


@torch.no_grad()
def held_out_embeddings(run, predictions, spectrograms):
    """(N, D) embeddings, each clip by the model of the fold it was held out of."""
    embeddings = None
    for fold in sorted(predictions.cv_fold.unique()):
        model = load_model(f'{WS}/runs/{run}/fold{fold}/model.pt').eval()
        rows = np.where((predictions.cv_fold == fold).values)[0]
        parts = [model(spectrograms[rows[i : i + 64]])['emb'] for i in range(0, len(rows), 64)]
        values = torch.cat(parts).numpy()
        if embeddings is None:
            embeddings = np.zeros((len(predictions), values.shape[1]), np.float32)
        embeddings[rows] = values
    return embeddings


def neighbour_votes(embeddings, labels, folds, groups, n_neighbours):
    """(N, classes): for every clip, the similarity-weighted share of each label among its
    nearest neighbours of the same fold that come from other recordings."""
    votes = np.zeros((len(labels), len(CLASSES)), np.float32)
    unit = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True).clip(1e-9)
    for fold in np.unique(folds):
        rows = np.where(folds == fold)[0]
        similarity = unit[rows] @ unit[rows].T
        same_recording = groups[rows][:, None] == groups[rows][None, :]
        similarity[same_recording] = -np.inf
        nearest = np.argsort(-similarity, axis=1)[:, :n_neighbours]
        for position, row in enumerate(rows):
            weights = similarity[position, nearest[position]].clip(0)
            np.add.at(votes[row], labels[rows[nearest[position]]], weights)
    return votes / votes.sum(1, keepdims=True).clip(1e-9)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('runs', nargs='+', help='runs of one experiment (its seeds)')
    parser.add_argument('--neighbours', type=int, default=10)
    parser.add_argument(
        '--own-share', type=float, default=0.2, help='suspect: own label gets at most this'
    )
    parser.add_argument('--audit', default='label_audit/clip_label_audit.csv')
    parser.add_argument('--no-save', action='store_true')
    arguments = parser.parse_args()
    torch.set_num_threads(int(os.environ.get('STRNADI_THREADS', 4)))

    predictions = load_run_predictions(arguments.runs[0]).reset_index(drop=True)
    names = np.asarray(predictions.name, dtype=object)
    labels_now = predictions.label.map(CLASSES.index).values
    labels_before = predictions.label_original.map(CLASSES.index).values
    folds = np.asarray(predictions.cv_fold)
    groups = np.asarray(
        predictions.grp, dtype=object
    )  # plain arrays: pandas string arrays are 1-D only
    print(f'{len(predictions)} clips; reading their audio ...', flush=True)
    first = load_model(f'{WS}/runs/{arguments.runs[0]}/fold0/model.pt')
    spectrograms = spectrograms_of(first, clip_waveforms(predictions))

    votes_now = np.zeros((len(names), len(CLASSES)), np.float32)
    votes_before = np.zeros_like(votes_now)
    head = np.zeros_like(votes_now)
    for run in arguments.runs:
        of_run = load_run_predictions(run).set_index('name').loc[names]
        assert (of_run.cv_fold.values == folds).all(), 'the runs must share their folds'
        embeddings = held_out_embeddings(run, predictions, spectrograms)
        votes_now += neighbour_votes(embeddings, labels_now, folds, groups, arguments.neighbours)
        votes_before += neighbour_votes(
            embeddings, labels_before, folds, groups, arguments.neighbours
        )
        head += of_run[[f'p_{name}' for name in CLASSES]].values
        print(f'{run}: embedded', flush=True)
    votes_now, votes_before, head = (
        x / len(arguments.runs) for x in (votes_now, votes_before, head)
    )

    rows = np.arange(len(names))
    audit = pd.read_csv(arguments.audit, keep_default_na=False).set_index('name')
    verdict = np.array([audit.verdict.get(name, 'not reviewed') for name in names])

    # --- 1. the method against the audit, on the labels as they were before it
    own_before = votes_before[rows, labels_before]
    flagged_before = own_before <= arguments.own_share
    relabelled = verdict == 'relabelled'
    print(f'\n1. Labels as before the audit ({len(names)} clips that are still in the table; the 147 '
          f'unjudgeable ones were removed from it):')  # fmt: skip
    print(f'   flagged by the embedding: {flagged_before.sum()}; of the {relabelled.sum()} clips the audit '
          f'relabelled it flags {int((flagged_before & relabelled).sum())} '
          f'({100 * (flagged_before & relabelled).sum() / relabelled.sum():.0f} %)')  # fmt: skip
    for kind in ('relabelled', 'confirmed', 'not reviewed'):
        print(f'   flagged and {kind}: {int((flagged_before & (verdict == kind)).sum())}')
    to_audit = (
        votes_before.argmax(1)[flagged_before & relabelled]
        == labels_now[flagged_before & relabelled]
    )
    print(f'   where it flags a relabelled clip, its neighbours name the label the audit chose in '
          f'{100 * to_audit.mean():.0f} % of them')  # fmt: skip

    # --- 2. suspects on the labels as they are now
    own_now = votes_now[rows, labels_now]
    flagged_now = own_now <= arguments.own_share
    table = pd.DataFrame(
        dict(
            name=names,
            label=predictions.label.values,
            neighbours_say=[CLASSES[i] for i in votes_now.argmax(1)],
            neighbours_share_for_label=own_now.round(3),
            neighbours_share_for_their_choice=votes_now.max(1).round(3),
            class_head_says=[CLASSES[i] for i in head.argmax(1)],
            class_head_probability_of_label=head[rows, labels_now].round(3),
            audit=verdict,
            fold=folds,
        )
    )[flagged_now].sort_values(['neighbours_share_for_label', 'class_head_probability_of_label'])
    new = table[table.audit == 'not reviewed']
    both = new[new.class_head_says != new.label]
    print(f'\n2. Labels as they are now: {len(table)} clips flagged; {int((table.audit == "confirmed").sum())} '
          f'of them were confirmed by the audit, {int((table.audit == "relabelled").sum())} carry a label the '
          f'audit gave, {len(new)} were never looked at.')  # fmt: skip
    print(f'   never looked at, and the class head contradicts the label too: {len(both)}')
    print('   never looked at, by label -> what the neighbours say:')
    print(
        new.groupby(['label', 'neighbours_say'])
        .size()
        .sort_values(ascending=False)
        .head(12)
        .to_string()
    )
    if not arguments.no_save:
        path = f'{WS}/results/label_suspects_{arguments.runs[0]}.csv'
        table.to_csv(path, index=False)
        print(f'\nwritten: {path} ({len(table)} rows, most suspicious first)')


if __name__ == '__main__':
    main()
