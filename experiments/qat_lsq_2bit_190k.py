# %% [markdown]
# # qat_lsq_2bit_190k
#
# Quantisation-aware training with learned steps: 2 bits per weight, 0.19 M network.
#
# **Question.** Rounding the weights during training with the grid set by the largest weight of a channel costs 1.3 points at 2 bits (`compress_2bit_190k`, 95.66 %) and 0.3 at three values with a per-layer mean scale (`compress_ternary_190k`, 96.69 %). Learned step size quantisation trains the step of every output channel with the weights. Does 2 bits (four levels) then hold the dense accuracy (96.96 +- 0.22 %)?
#
# **Differs from `merged_190k_tags` in:** the model class, `CompressedStrnadNet(weight_bits=2, quantizer='lsq')`. Same
# recipe, same seed.
#
# **Status:** trained on Modal 2026-12-02, one seed: 96.91 % against 96.96 +- 0.22 % of
# `merged_190k_tags` (three seeds). `docs/SMALLEST_MODEL.md` has the table.
#
# Run from the repository root with `python -m experiments.qat_lsq_2bit_190k`.
# Training writes to `$STRNADI_WS/runs/qat_lsq_2bit_190k/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import settings  # the recipe of the 0.19 M run, unchanged
from model.strnadnet_compressed import CompressedStrnadNet
from training.fit import cross_validate

RUN = 'qat_lsq_2bit_190k'


# %% Model
def make_model():
    return CompressedStrnadNet(
        weight_bits=2,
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
