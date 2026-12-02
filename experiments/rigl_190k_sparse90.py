# %% [markdown]
# # rigl_190k_sparse90
#
# RigL: sparse from the first step, 90 % zeros, 0.19 M network.
#
# **Question.** `lottery_190k_sparse90` keeps the dense accuracy with a tenth of the weights (96.83 %), but needs two trainings: the dense one that tells which weights to keep, then the sparse one. RigL never trains a dense network: every layer has a fixed number of weights (Erdos-Renyi-kernel shares), every 16 steps the smallest are dropped and as many are grown where the gradient is largest. `lottery_190k_sparse70_random` showed that zeros at random places cost 0.44 points against the ticket; does moving them during training close that gap?
#
# **Differs from `merged_190k_tags` in:** the model class, `CompressedStrnadNet(sparse_method='rigl', sparsity=0.9)`. `checkpoint_from_epoch=22`.
# Otherwise the same recipe and seed.
#
# **Status:** trained on Modal 2026-12-02, one seed: 96.61 % against 96.96 +- 0.22 % of
# `merged_190k_tags` (three seeds). `docs/SMALLEST_MODEL.md` has the table.
#
# Run from the repository root with `python -m experiments.rigl_190k_sparse90`.
# Training writes to `$STRNADI_WS/runs/rigl_190k_sparse90/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
import dataclasses

from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import settings as dense_settings  # the recipe of the 0.19 M run
from model.strnadnet_compressed import CompressedStrnadNet
from training.fit import cross_validate

RUN = 'rigl_190k_sparse90'

# %% Settings: the masks change until half of the training is over (epoch 20 of 40); no checkpoint is
# kept and nothing stops the training before the averaged weights have settled after that
settings = dataclasses.replace(dense_settings, checkpoint_from_epoch=22)


# %% Model
def make_model():
    return CompressedStrnadNet(
        sparse_method='rigl',
        sparsity=0.9,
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
