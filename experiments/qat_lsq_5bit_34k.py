# %% [markdown]
# # qat_lsq_5bit_34k
#
# Quantisation-aware training with learned steps: 5 bits per weight, the redesigned 34 k network.
#
# **Question.** Rounded to 5 bits after training, about twenty of 3,597 clips change their class
# in the 34 k networks: with no net loss in `efficient_34k` and with 0.37 points lost in its
# sibling with the tree trained in. A network trained on the 5-bit grid has no unrounded self to
# drift from: its cross-validated accuracy IS that of the file. Is that accuracy the one of
# `efficient_34k` (97.03 +- 0.15 %)? 21 kB of weights instead of 34 at 8 bits.
#
# **Differs from `efficient_34k` in:** the model class, `CompressedStrnadNet(weight_bits=5,
# quantizer='lsq', ...)` with the same shape. Same recipe, same seed.
#
# **Status:** written 2026-12-03, not trained.
#
# Run from the repository root with `python -m experiments.qat_lsq_5bit_34k`.
# Training writes to `$STRNADI_WS/runs/qat_lsq_5bit_34k/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import settings  # the recipe of the 0.19 M run, unchanged
from model.strnadnet_compressed import CompressedStrnadNet
from training.fit import cross_validate

RUN = 'qat_lsq_5bit_34k'


# %% Model
def make_model():
    return CompressedStrnadNet(
        weight_bits=5,
        quantizer='lsq',
        widths=(8, 16, 32, 64),
        d=32,
        emb_dim=32,
        n_temporal=2,
        separable=True,
        fold_profiles=2,
        head='factorized',
        drop=0.3,
        element_frames=True,
    )


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
