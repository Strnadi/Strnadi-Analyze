# %% [markdown]
# # lottery_49k_sparse70
#
# One-shot lottery ticket on the 49 k network: 70 % of its weights held at zero from the start.
#
# **Question.** Narrowing the network and removing single weights both make it smaller; only the first makes it faster. The 0.19 M network keeps its accuracy with 90 % zeros (`lottery_190k_sparse90`), the dense 49 k network costs about 0.3 points (`merged_49k_tags`, 96.69 %). Do the two add up: a network with the compute of the 49 k one and 15 thousand weights that are not zero?
#
# **Differs from `merged_49k_tags` in:** the weights: `tools.lottery_ticket.train_sparse(..., sparsity=0.7)`. Same recipe, same seed.
#
# **Status:** trained on Modal 2026-12-02, one seed: 96.78 % (three seeds: 96.71 +- 0.06 %) against 96.96 +- 0.22 % of
# `merged_190k_tags` (three seeds). `docs/SMALLEST_MODEL.md` has the table.
#
# Run from the repository root with `python -m experiments.lottery_49k_sparse70`.
# Training writes to `$STRNADI_WS/runs/lottery_49k_sparse70/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import settings  # the recipe and the seed of the dense run
from tools.lottery_ticket import train_sparse

RUN = 'lottery_49k_sparse70'
DENSE_RUN = 'merged_49k_tags'  # its fold models say which weights stay
SPARSITY = 0.7
RANDOM_MASK = False
MODEL_ARGUMENTS = dict(
    widths=(4, 8, 16, 32),
    d=32,
    emb_dim=32,
    n_temporal=3,
    head='factorized',
    drop=0.3,
    element_frames=True,
)

# %% Train: every fold keeps the zeros of its own dense model, then evaluate
if __name__ == '__main__':
    train_sparse(RUN, DENSE_RUN, SPARSITY, settings, MODEL_ARGUMENTS, random_mask=RANDOM_MASK)
    summarize_run(RUN)
    plot_run(RUN)
