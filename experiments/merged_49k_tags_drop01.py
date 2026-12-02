# %% [markdown]
# # merged_49k_tags_drop01
#
# The 49 k network of the size ladder with less dropout.
#
# **Question.** The recipe was tuned on the 0.9 M and 0.19 M networks, where dropout 0.3 won.
# A network of a quarter of the size has less capacity to regularise away: the dense 49 k
# network loses about 0.3 points (`merged_49k_tags`, 96.69 %, one seed). Is part of that the
# dropout?
#
# **Differs from `merged_49k_tags` in:** `StrnadNet(drop=0.1)` instead of 0.3.
#
# **Status:** trained on Modal 2026-12-02, one seed: 96.41 % against 96.96 +- 0.22 % of
# `merged_190k_tags` (three seeds). `docs/SMALLEST_MODEL.md` has the table.
#
# Run from the repository root with `python -m experiments.merged_49k_tags_drop01`.
# Training writes to `$STRNADI_WS/runs/merged_49k_tags_drop01/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import settings  # the recipe of the 0.19 M run, unchanged
from model.strnadnet import StrnadNet
from training.fit import cross_validate

RUN = 'merged_49k_tags_drop01'


# %% Model
def make_model():
    return StrnadNet(
        widths=(4, 8, 16, 32),
        d=32,
        emb_dim=32,
        n_temporal=3,
        head='factorized',
        drop=0.1,
        element_frames=True,
    )


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
