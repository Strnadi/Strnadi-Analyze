# %% [markdown]
# # merged_12k_tags
#
# A further rung of the size ladder below `merged_25k_tags`: 11,539 parameters.
#
# **Question.** From 108 k down to 25 k parameters the accuracy does not move (96.66, 96.55,
# 96.69, 96.61 %, one seed each, against 96.96 +- 0.22 % at 0.19 M). Where does it break?
#
# **Differs from `merged_25k_tags` in:** `StrnadNet(widths=(2, 4, 8, 16), d=16, emb_dim=16,
# n_temporal=2)`. Same recipe.
#
# **Status:** trained on Modal 2026-12-02, one seed: 95.55 % against 96.96 +- 0.22 % of
# `merged_190k_tags` (three seeds). `docs/SMALLEST_MODEL.md` has the table.
#
# Run from the repository root with `python -m experiments.merged_12k_tags`.
# Training writes to `$STRNADI_WS/runs/merged_12k_tags/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import settings  # the recipe of the 0.19 M run, unchanged
from model.strnadnet import StrnadNet
from training.fit import cross_validate

RUN = 'merged_12k_tags'


# %% Model
def make_model():
    return StrnadNet(
        widths=(2, 4, 8, 16),
        d=16,
        emb_dim=16,
        n_temporal=2,
        head='factorized',
        drop=0.3,
        element_frames=True,
    )


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
