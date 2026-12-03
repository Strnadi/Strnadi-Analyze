# %% [markdown]
# # efficient_16k_long
#
# `efficient_16k` trained on a schedule of 60 epochs instead of 40. 15,803 parameters.
#
# **Question.** The schedule (40 epochs, cosine decay of the learning rate to zero, a fold
# stopped when its inner-validation loss has not improved for 8 epochs) was tuned on the 0.19 M
# network, whose folds keep the weights of epoch 20 to 35 and mostly stop early. The smaller
# networks keep later ones: `efficient_34k` those of epoch 24 to 35, and three of its fifteen
# folds ran to the last epoch; `efficient_16k` those of epoch 31 to 35, with four of five folds
# at the last epoch, where the learning rate is close to zero. If the
# smallest rungs of the ladder are cut short by the schedule, part of what they lose is not
# their size: does the 16 k network gain from a longer one (it has 97.08 % on one seed)?
#
# **Differs from `efficient_16k` in:** `epochs=60`, `early_stopping_patience=12` (the same share of the
# schedule as 8 of 40).
#
# **Status:** written 2026-12-03, not trained.
#
# Run from the repository root with `python -m experiments.efficient_16k_long`.
# Training writes to `$STRNADI_WS/runs/efficient_16k_long/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
import dataclasses

from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import (
    settings as merged_settings,
)  # the recipe of the 0.19 M run
from model.strnadnet import StrnadNet
from training.fit import cross_validate

RUN = 'efficient_16k_long'


# %% Settings
settings = dataclasses.replace(merged_settings, epochs=60, early_stopping_patience=12)


# %% Model
def make_model():
    return StrnadNet(
        widths=(8, 16, 24, 48),
        d=16,
        emb_dim=16,
        n_temporal=2,
        fold_profiles=1,
        separable=True,
        head='factorized',
        drop=0.3,
        element_frames=True,
    )


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
