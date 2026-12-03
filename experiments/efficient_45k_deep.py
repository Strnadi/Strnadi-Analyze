# %% [markdown]
# # efficient_45k_deep
#
# `efficient_34k` with a deeper body: two residual blocks in stages 1 and 3 as well. 44,603 parameters.
#
# **Question.** Separable blocks are cheap, so depth costs few weights: a second block in stages 1 and 3 adds ten thousand. The plain 0.19 M design has one block there because a plain block at 64 channels costs 74 thousand. Does the depth that the separable design can afford buy accuracy beyond the 0.19 M network (96.96 +- 0.22 %)?
#
# **Differs from `efficient_34k` in:** `depths=(1, 2, 2, 2)` instead of (1, 1, 2, 1).
#
# **Status:** trained 2026-12-02, one seed: 97.03 % against 96.96 +- 0.22 % of
# `merged_190k_tags` (three seeds). `docs/SMALLEST_MODEL.md` has the table.
#
# Run from the repository root with `python -m experiments.efficient_45k_deep`.
# Training writes to `$STRNADI_WS/runs/efficient_45k_deep/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import settings  # the recipe of the 0.19 M run, unchanged
from model.strnadnet import StrnadNet
from training.fit import cross_validate

RUN = 'efficient_45k_deep'


# %% Model
def make_model():
    return StrnadNet(
        widths=(8, 16, 32, 64),
        depths=(1, 2, 2, 2),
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
