# %% [markdown]
# # efficient_34k_hard_examples
#
# `efficient_34k` with the clips its embedding cannot place drawn three times as often.
#
# **Question.** The embedding of the held-out models flags the clips whose label disagrees with
# their neighbours (`evaluation/label_suspects.py`). The audit corrected the wrong labels among
# them; what is left are about fifty clips whose label a person confirmed and which the models
# still put with another class: a faint ending, an unusual whistle. They are the hard examples
# of this data set, found by the model itself. Does drawing them more often teach the network
# their kind (the held-out clips of the same kind are what it would gain on), or are fifty
# clips in 3,597 too few to move anything (accept as a gain only above the spread of the three
# seeds of `efficient_34k`, 97.03 +- 0.15 %; look at BhBl, BlBh and "no song" as well, where
# most of the flagged clips are)?
#
# This is the second branch of the loop "label with the model, look at the disagreements": a
# disagreement is either a label to correct or an example to learn from.
#
# **Differs from `efficient_34k` in:** `labelled_table='data/clips_audited_hard_v1.csv'`, the same
# clips and folds with a sampling weight of 3 on the flagged clips with a checked label
# (`processing/build_hard_examples.py`).
#
# **Status:** written 2026-12-03, not trained.
#
# Run from the repository root with `python -m experiments.efficient_34k_hard_examples`.
# Training writes to `$STRNADI_WS/runs/efficient_34k_hard_examples/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
import dataclasses

from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import (
    settings as merged_settings,
)  # the recipe of the 0.19 M run
from model.strnadnet import StrnadNet
from training.fit import cross_validate

RUN = 'efficient_34k_hard_examples'


# %% Settings
settings = dataclasses.replace(merged_settings, labelled_table='data/clips_audited_hard_v1.csv')


# %% Model
def make_model():
    return StrnadNet(
        widths=(8, 16, 32, 64),
        d=32,
        emb_dim=32,
        n_temporal=2,
        separable=True,
        fold_profiles=2,
        head='factorized',
        drop=0.3,
        element_frames=True,
    )


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
