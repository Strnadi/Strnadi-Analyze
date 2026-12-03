# %% [markdown]
# # efficient_7k
#
# A rung of the ladder below `efficient_16k`: `widths=(8, 16, 16, 16), depths=(1, 1, 1, 1), n_temporal=1`. 7,003 parameters.
#
# **Question.** How small can the redesigned network become before its quality drops?
# `efficient_16k` (stages 8, 16, 24, 48; frame series 16; two temporal blocks; one frequency
# weighting per channel) still reaches 97.08 % on its first seed, where a frame series of 8
# (`efficient_19k_d8`: 96.02 %) is one step too far. This rung narrows the late stages of the
# body further.
#
# **Differs from `efficient_16k` in:** `widths=(8, 16, 16, 16), depths=(1, 1, 1, 1), n_temporal=1`.
#
# **Status:** written 2026-12-02, not trained.
#
# Run from the repository root with `python -m experiments.efficient_7k`.
# Training writes to `$STRNADI_WS/runs/efficient_7k/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import settings  # the recipe of the 0.19 M run, unchanged
from model.strnadnet import StrnadNet
from training.fit import cross_validate

RUN = 'efficient_7k'


# %% Model
def make_model():
    return StrnadNet(
        widths=(8, 16, 16, 16),
        depths=(1, 1, 1, 1),
        d=16,
        emb_dim=16,
        n_temporal=1,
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
