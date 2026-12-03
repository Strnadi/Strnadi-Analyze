# %% [markdown]
# # efficient_19k
#
# A rung of the ladder below `efficient_39k`: as `efficient_22k` with one residual block per stage (the second block of stage 2 removed). 19,259 parameters.
#
# **Question.** How small can the redesigned network become before its quality drops? The body
# (separable blocks at the widths of the 0.19 M network) is what carries the accuracy; the parts
# after it were shrunk without loss so far (`efficient_34k`: 97.16 %, `efficient_25k`: 96.72 %,
# one seed each, against 96.90 +- 0.16 % for `efficient_39k`). Each rung takes one more thing away.
#
# **Differs from `efficient_39k` in:** `d=16, emb_dim=16, n_temporal=2, fold_profiles=1, depths=(1, 1, 1, 1)`.
#
# **Status:** written 2026-12-02; one of the five folds was trained when the GPU budget ran out. Not
# finished, no score.
#
# Run from the repository root with `python -m experiments.efficient_19k`.
# Training writes to `$STRNADI_WS/runs/efficient_19k/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import settings  # the recipe of the 0.19 M run, unchanged
from model.strnadnet import StrnadNet
from training.fit import cross_validate

RUN = 'efficient_19k'


# %% Model
def make_model():
    return StrnadNet(
        widths=(8, 16, 32, 64),
        depths=(1, 1, 1, 1),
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
