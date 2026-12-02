# %% [markdown]
# # gmp_49k_sparse70
#
# Gradual magnitude pruning to 70 % zeros in one training, 49 k network.
#
# **Question.** `lottery_49k_sparse70` (14 thousand weights in the fast 49 k network, 96.78 %) needs a dense training first. Does one training with gradual pruning give the same?
#
# **Differs from `merged_49k_tags` in:** the model class, `CompressedStrnadNet(sparse_method='gmp', sparsity=0.7)`. `checkpoint_from_epoch=22`.
# Otherwise the same recipe and seed.
#
# **Status:** trained on Modal 2026-12-02, one seed: 96.44 % against 96.96 +- 0.22 % of
# `merged_190k_tags` (three seeds). `docs/SMALLEST_MODEL.md` has the table.
#
# Run from the repository root with `python -m experiments.gmp_49k_sparse70`.
# Training writes to `$STRNADI_WS/runs/gmp_49k_sparse70/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
import dataclasses

from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import settings as dense_settings  # the recipe of the 0.19 M run
from model.strnadnet_compressed import CompressedStrnadNet
from training.fit import cross_validate

RUN = 'gmp_49k_sparse70'

# %% Settings: the masks change until half of the training is over (epoch 20 of 40); no checkpoint is
# kept and nothing stops the training before the averaged weights have settled after that
settings = dataclasses.replace(dense_settings, checkpoint_from_epoch=22)


# %% Model
def make_model():
    return CompressedStrnadNet(
        sparse_method='gmp',
        sparsity=0.7,
        widths=(4, 8, 16, 32),
        d=32,
        emb_dim=32,
        n_temporal=3,
        head='factorized',
        drop=0.3,
        element_frames=True,
    )


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
