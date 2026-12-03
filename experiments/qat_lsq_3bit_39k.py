# %% [markdown]
# # qat_lsq_3bit_39k
#
# Quantisation-aware training with learned steps: 3 bits per weight, the redesigned 39 k network.
#
# **Question.** `efficient_39k` takes 4-bit weights without any retraining (96.94 %); rounded to
# 3 bits it loses 1.5 points. The narrowed 49 k network lost 0.7 points at 3 bits and 1.1 at 2
# bits even when trained with the rounding. Does the redesigned network, whose weights are fewer
# and each matter more, take 3 bits when trained with learned steps? 14 kB of weights.
#
# **Differs from `efficient_39k` in:** the model class, `CompressedStrnadNet(weight_bits=3,
# quantizer='lsq', ...)` with the same shape. Same recipe, same seed.
#
# **Status:** trained 2026-12-02, one seed: 96.27 % against 96.96 +- 0.22 % of
# `merged_190k_tags` (three seeds). `docs/SMALLEST_MODEL.md` has the table.
#
# Run from the repository root with `python -m experiments.qat_lsq_3bit_39k`.
# Training writes to `$STRNADI_WS/runs/qat_lsq_3bit_39k/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import settings  # the recipe of the 0.19 M run, unchanged
from model.strnadnet_compressed import CompressedStrnadNet
from training.fit import cross_validate

RUN = 'qat_lsq_3bit_39k'


# %% Model
def make_model():
    return CompressedStrnadNet(
        weight_bits=3,
        quantizer='lsq',
        widths=(8, 16, 32, 64),
        d=32,
        emb_dim=32,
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
