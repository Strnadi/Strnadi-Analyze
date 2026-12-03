# %% [markdown]
# # lottery_39k_sparse50
#
# One-shot lottery ticket on the redesigned 39 k network: 50 % of its weights held at zero.
#
# **Question.** `efficient_39k` (depthwise-separable body at full width, factorised folding layer)
# reaches the 0.19 M network's accuracy with a fifth of its weights (97.00 %, one seed). The
# narrowed 49 k network kept its accuracy with 70 % of its weights removed
# (`lottery_49k_sparse70`). Does the redesigned one, which has less to give away: 19 thousand
# weights left?
#
# **Differs from `efficient_39k` in:** the weights: `tools.lottery_ticket.train_sparse(...,
# sparsity=0.5)`. Same recipe, same seed.
#
# **Status:** trained 2026-12-02, one seed: 96.91 % against 96.96 +- 0.22 % of
# `merged_190k_tags` (three seeds). `docs/SMALLEST_MODEL.md` has the table.
#
# Run from the repository root with `python -m experiments.lottery_39k_sparse50`.
# Training writes to `$STRNADI_WS/runs/lottery_39k_sparse50/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import settings  # the recipe and the seed of the dense run
from tools.lottery_ticket import train_sparse

RUN = 'lottery_39k_sparse50'
DENSE_RUN = 'efficient_39k'  # its fold models say which weights stay
SPARSITY = 0.5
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
