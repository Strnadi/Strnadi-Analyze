# %% [markdown]
# # lottery_190k_sparse70
#
# One-shot lottery ticket: 70 % of the weights of the 0.19 M network held at zero from the start.
#
# **Question.** Setting the smallest weights of the trained network to zero without retraining costs nothing at 30 %, 2 points at 50 % and everything at 70 % (`evaluation/compression.py`). Here every fold takes the zeros of its own trained `merged_190k_tags` model and trains again from the same initial weights with them held at zero (the lottery-ticket setting, one round). Does the sparse network reach the dense accuracy (97.0 %), and does it beat the same number of zeros placed at random?
#
# **Differs from `merged_190k_tags` in:** the weights: `tools.lottery_ticket.train_sparse(..., sparsity=0.7, random_mask=False)`. Same recipe, same seed.
#
# **Status:** trained on Modal 2026-12-02, one seed: 97.14 % against 96.96 +- 0.22 % of
# `merged_190k_tags` (three seeds). `docs/SMALLEST_MODEL.md` has the table.
#
# Run from the repository root with `python -m experiments.lottery_190k_sparse70`.
# Training writes to `$STRNADI_WS/runs/lottery_190k_sparse70/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import settings  # the recipe and the seed of the dense run
from tools.lottery_ticket import train_sparse

RUN = 'lottery_190k_sparse70'
DENSE_RUN = 'merged_190k_tags'  # its fold models say which weights stay
SPARSITY = 0.7
RANDOM_MASK = False
MODEL_ARGUMENTS = dict(
    widths=(8, 16, 32, 64), d=64, emb_dim=64, head='factorized', drop=0.3, element_frames=True
)

# %% Train: every fold keeps the zeros of its own dense model, then evaluate
if __name__ == '__main__':
    train_sparse(RUN, DENSE_RUN, SPARSITY, settings, MODEL_ARGUMENTS, random_mask=RANDOM_MASK)
    summarize_run(RUN)
    plot_run(RUN)
