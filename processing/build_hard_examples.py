"""The audited clips with the hard ones marked to be drawn more often in training.

    python -m processing.build_hard_examples data/clips_audited_hard_v1.csv \\
        results/label_suspects_<run>.csv [more suspect lists ...] [--draws 3]

`evaluation/label_suspects.py` lists the clips whose label disagrees with their neighbours in
the embedding of the models that never saw them. Such a clip is one of two things: a wrong
label, which the audit corrects, or a right label that the models cannot yet place, a hard
example. The audit has told the two apart for most of them. This takes the second kind, the
flagged clips whose label a person has confirmed or set (`audit` is `confirmed` or
`relabelled`), and writes a copy of `data/clips_audited.csv` with a column `sw`, the sampling
weight `training/sampler.py` multiplies a row's chance of being drawn by: `--draws` for the
hard clips, 1 for all others. A clip nobody has looked at stays at 1: it may be a wrong label,
and drawing a wrong label three times as often teaches the wrong thing.

Nothing else changes (same rows, same folds), so a run trained on the new table is scored on
the same held-out clips as every other. A clip's mark comes from models of its own held-out
fold and is only used while it is a training clip of the other folds.
"""

import argparse

import pandas as pd

from config import workspace_path


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('out')
    parser.add_argument('suspects', nargs='+')
    parser.add_argument('--draws', type=float, default=3.0)
    parser.add_argument('--table', default='data/clips_audited.csv')
    arguments = parser.parse_args()

    clips = pd.read_csv(workspace_path(arguments.table), low_memory=False)
    assert 'sw' not in clips, 'the table already has sampling weights'
    hard = set()
    for path in arguments.suspects:
        suspects = pd.read_csv(workspace_path(path), keep_default_na=False)
        checked = suspects[suspects.audit.isin(['confirmed', 'relabelled'])]
        print(
            f'{path}: {len(suspects)} flagged, {len(checked)} of them with a label a person checked'
        )
        hard |= set(checked.name)
    is_hard = clips.name.isin(hard)
    assert is_hard.sum() == len(hard), 'a flagged clip is not in the table (or is there twice)'
    clips['sw'] = 1.0
    clips.loc[is_hard, 'sw'] = arguments.draws
    clips.to_csv(workspace_path(arguments.out), index=False)
    by_label = clips[is_hard].label.value_counts().to_dict()
    print(
        f'{arguments.out}: {len(clips)} clips, {int(is_hard.sum())} drawn {arguments.draws:g} times as often: {by_label}'
    )


if __name__ == '__main__':
    main()
