# %% [markdown]
# # efficient_16k
#
# A rung of the ladder below `efficient_39k`: as `efficient_18k` with stage 2 at 24 channels instead of 32. 15,803 parameters.
#
# **Question.** How small can the redesigned network become before its quality drops? The body
# (separable blocks at the widths of the 0.19 M network) is what carries the accuracy; the parts
# after it were shrunk without loss so far (`efficient_34k`: 97.16 %, `efficient_25k`: 96.72 %,
# one seed each, against 96.90 +- 0.16 % for `efficient_39k`). Each rung takes one more thing away.
#
# **Differs from `efficient_39k` in:** `widths=(8, 16, 24, 48), d=16, emb_dim=16, n_temporal=2, fold_profiles=1`.
#
# **Status:** trained 2026-12-02 and 03, three seeds: 97.08, 96.55 and 96.61 %, 96.75 +- 0.24 %
# against 97.03 +- 0.15 % of `efficient_34k` (-0.29 [-0.57, -0.01] on the same clips) and
# 96.96 +- 0.18 % of `merged_190k_tags` (-0.21 [-0.57, +0.14]). The first seed had flattered it:
# half the weights of `efficient_34k` for about a quarter of a point. `docs/SMALLEST_MODEL.md`
# has the table; `efficient_16k_long` asks whether the schedule is where the points went.
#
# Run from the repository root with `python -m experiments.efficient_16k`.
# Training writes to `$STRNADI_WS/runs/efficient_16k/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import settings  # the recipe of the 0.19 M run, unchanged
from model.strnadnet import StrnadNet
from training.fit import cross_validate

RUN = 'efficient_16k'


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
