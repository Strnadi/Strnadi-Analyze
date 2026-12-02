# %% [markdown]
# # qat_w4a8_190k
#
# Quantisation-aware training of weights (4 bits) AND activations (8 bits), 0.19 M network.
#
# **Question.** A runtime that computes in 8-bit integers needs the activations on a grid too; converting the float network afterwards cost 0.22 points (`evaluation/compression.py`, calibrated int8). What does the network lose when it is trained with 8-bit activations (LSQ+, a learned step and offset behind every activation function) and 4-bit weights?
#
# **Differs from `merged_190k_tags` in:** the model class, `CompressedStrnadNet(weight_bits=4, quantizer='lsq', activation_bits=8)`.
# Otherwise the same recipe and seed.
#
# **Status:** trained on Modal 2026-12-02, one seed: 96.72 % against 96.96 +- 0.22 % of
# `merged_190k_tags` (three seeds). `docs/SMALLEST_MODEL.md` has the table.
#
# Run from the repository root with `python -m experiments.qat_w4a8_190k`.
# Training writes to `$STRNADI_WS/runs/qat_w4a8_190k/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import settings  # the recipe of the 0.19 M run, unchanged
from model.strnadnet_compressed import CompressedStrnadNet
from training.fit import cross_validate

RUN = 'qat_w4a8_190k'


# %% Model
def make_model():
    return CompressedStrnadNet(
        weight_bits=4,
        quantizer='lsq',
        activation_bits=8,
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
