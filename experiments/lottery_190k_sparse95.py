# %% [markdown]
# # lottery_190k_sparse95
#
# One-shot lottery ticket: 95 % of the weights of the 0.19 M network held at zero from the start.
#
# **Question.** `lottery_190k_sparse90` keeps the dense accuracy with a tenth of the weights (96.83 % against 96.96 +- 0.22 %, one seed). Where is the edge: do 9,400 weights still do?
#
# **Differs from `merged_190k_tags` in:** the weights: `tools.lottery_ticket.train_sparse(..., sparsity=0.95)`. Same recipe, same seed.
#
# **Status:** trained on Modal 2026-12-02, one seed: 96.27 % against 96.96 +- 0.22 % of
# `merged_190k_tags` (three seeds). `docs/SMALLEST_MODEL.md` has the table.
#
# Run from the repository root with `python -m experiments.lottery_190k_sparse95`.
# Training writes to `$STRNADI_WS/runs/lottery_190k_sparse95/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import settings  # the recipe and the seed of the dense run
from tools.lottery_ticket import train_sparse

RUN = 'lottery_190k_sparse95'
DENSE_RUN = 'merged_190k_tags'  # its fold models say which weights stay
SPARSITY = 0.95
RANDOM_MASK = False
MODEL_ARGUMENTS = dict(
    widths=(8, 16, 32, 64), d=64, emb_dim=64, head='factorized', drop=0.3, element_frames=True
)

# %% Train: every fold keeps the zeros of its own dense model, then evaluate
if __name__ == '__main__':
    train_sparse(RUN, DENSE_RUN, SPARSITY, settings, MODEL_ARGUMENTS, random_mask=RANDOM_MASK)
    summarize_run(RUN)
    plot_run(RUN)
