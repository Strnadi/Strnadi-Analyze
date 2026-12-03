# %% [markdown]
# # lottery_39k_sparse80
#
# One-shot lottery ticket on the redesigned 39 k network: 80 % of its weights held at zero.
#
# **Question.** `efficient_39k` keeps its accuracy with half of its weights removed (96.91 %) and
# loses a little with 70 % removed (96.72 %). Where does it break: 7,700 weights left?
#
# **Differs from `efficient_39k` in:** the weights: `tools.lottery_ticket.train_sparse(...,
# sparsity=0.8)`. Same recipe, same seed.
#
# **Status:** trained 2026-12-02, one seed: 96.22 % against 96.96 +- 0.22 % of
# `merged_190k_tags` (three seeds). `docs/SMALLEST_MODEL.md` has the table.
#
# Run from the repository root with `python -m experiments.lottery_39k_sparse80`.
# Training writes to `$STRNADI_WS/runs/lottery_39k_sparse80/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import settings  # the recipe and the seed of the dense run
from tools.lottery_ticket import train_sparse

RUN = 'lottery_39k_sparse80'
DENSE_RUN = 'efficient_39k'  # its fold models say which weights stay
SPARSITY = 0.8
RANDOM_MASK = False
MODEL_ARGUMENTS = dict(
    widths=(8, 16, 32, 64),
    d=32,
    emb_dim=32,
    separable=True,
    fold_profiles=2,
    head='factorized',
    drop=0.3,
    element_frames=True,
)

# %% Train: every fold keeps the zeros of its own dense model, then evaluate
if __name__ == '__main__':
    train_sparse(RUN, DENSE_RUN, SPARSITY, settings, MODEL_ARGUMENTS, random_mask=RANDOM_MASK)
    summarize_run(RUN)
    plot_run(RUN)
