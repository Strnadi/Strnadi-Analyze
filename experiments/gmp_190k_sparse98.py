# %% [markdown]
# # gmp_190k_sparse98
#
# Gradual magnitude pruning to 98 % zeros in one training, 0.19 M network.
#
# **Question.** Gradual magnitude pruning holds 96.83 % with 95 % zeros (`gmp_190k_sparse95`,
# 9,400 weights, one seed). Where is its edge: do 3,700 weights still do?
#
# **Differs from `merged_190k_tags` in:** the model class, `CompressedStrnadNet(sparse_method='gmp', sparsity=0.98)`. `checkpoint_from_epoch=22`.
# Otherwise the same recipe and seed.
#
# **Status:** trained 2026-12-02, one seed: 93.38 % against 96.96 +- 0.22 % of
# `merged_190k_tags` (three seeds). `docs/SMALLEST_MODEL.md` has the table.
#
# Run from the repository root with `python -m experiments.gmp_190k_sparse98`.
# Training writes to `$STRNADI_WS/runs/gmp_190k_sparse98/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
import dataclasses

from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import settings as dense_settings  # the recipe of the 0.19 M run
from model.strnadnet_compressed import CompressedStrnadNet
from training.fit import cross_validate

RUN = 'gmp_190k_sparse98'

# %% Settings: the masks change until half of the training is over (epoch 20 of 40); no checkpoint is
# kept and nothing stops the training before the averaged weights have settled after that
settings = dataclasses.replace(dense_settings, checkpoint_from_epoch=22)


# %% Model
def make_model():
    return CompressedStrnadNet(
        sparse_method='gmp',
        sparsity=0.98,
        widths=(8, 16, 32, 64),
        d=64,
        emb_dim=64,
        head='factorized',
        drop=0.3,
        element_frames=True,
    )


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
