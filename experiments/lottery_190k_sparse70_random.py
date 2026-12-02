# %% [markdown]
# # lottery_190k_sparse70_random
#
# The control of `lottery_190k_sparse70`: as many zeros per layer, at random positions.
#
# **Question.** If zeros at random positions train as well as the zeros chosen by the trained network's magnitudes, there is no winning ticket here, only a network that was larger than it needed to be.
#
# **Differs from `merged_190k_tags` in:** the weights: `tools.lottery_ticket.train_sparse(..., sparsity=0.7, random_mask=True)`. Same recipe, same seed.
#
# **Status:** trained on Modal 2026-12-02, one seed: 96.69 % against 96.96 +- 0.22 % of
# `merged_190k_tags` (three seeds). `docs/SMALLEST_MODEL.md` has the table.
#
# Run from the repository root with `python -m experiments.lottery_190k_sparse70_random`.
# Training writes to `$STRNADI_WS/runs/lottery_190k_sparse70_random/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import settings  # the recipe and the seed of the dense run
from tools.lottery_ticket import train_sparse

RUN = 'lottery_190k_sparse70_random'
DENSE_RUN = 'merged_190k_tags'  # its fold models say which weights stay
SPARSITY = 0.7
RANDOM_MASK = True
MODEL_ARGUMENTS = dict(
    widths=(8, 16, 32, 64), d=64, emb_dim=64, head='factorized', drop=0.3, element_frames=True
)

# %% Train: every fold keeps the zeros of its own dense model, then evaluate
if __name__ == '__main__':
    train_sparse(RUN, DENSE_RUN, SPARSITY, settings, MODEL_ARGUMENTS, random_mask=RANDOM_MASK)
    summarize_run(RUN)
    plot_run(RUN)
