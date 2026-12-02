# %% [markdown]
# # gmp_190k_sparse90_lsq3
#
# Both at once: 90 % zeros by gradual magnitude pruning and 3-bit weights with learned steps, 0.19 M network.
#
# **Question.** The two compressions were so far measured apart. Together they leave 19 thousand weights of 3 bits: with one bit per weight for "zero or not", 30 kB before and about 20 kB after gzip. Does the accuracy survive both?
#
# **Differs from `merged_190k_tags` in:** the model class, `CompressedStrnadNet(sparse_method='gmp', sparsity=0.9, weight_bits=3, quantizer='lsq')`. `checkpoint_from_epoch=22`.
# Otherwise the same recipe and seed.
#
# **Status:** trained on Modal 2026-12-02, one seed: 96.39 % against 96.96 +- 0.22 % of
# `merged_190k_tags` (three seeds). `docs/SMALLEST_MODEL.md` has the table.
#
# Run from the repository root with `python -m experiments.gmp_190k_sparse90_lsq3`.
# Training writes to `$STRNADI_WS/runs/gmp_190k_sparse90_lsq3/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
import dataclasses

from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import settings as dense_settings  # the recipe of the 0.19 M run
from model.strnadnet_compressed import CompressedStrnadNet
from training.fit import cross_validate

RUN = 'gmp_190k_sparse90_lsq3'

# %% Settings: the masks change until half of the training is over (epoch 20 of 40); no checkpoint is
# kept and nothing stops the training before the averaged weights have settled after that
settings = dataclasses.replace(dense_settings, checkpoint_from_epoch=22)


# %% Model
def make_model():
    return CompressedStrnadNet(
        sparse_method='gmp',
        sparsity=0.9,
        weight_bits=3,
        quantizer='lsq',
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
