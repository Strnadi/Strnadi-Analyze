# %% [markdown]
# # qat_lsq_3bit_49k
#
# Quantisation-aware training with learned steps: 3 bits per weight, 49 k network.
#
# **Question.** As `qat_lsq_2bit_49k` with one bit more (18 kB); rounding the trained 49 k network to 3 bits without retraining costs 2.4 points.
#
# **Differs from `merged_49k_tags` in:** the model class, `CompressedStrnadNet(weight_bits=3, quantizer='lsq')`.
# Otherwise the same recipe and seed.
#
# **Status:** trained on Modal 2026-12-02, one seed: 96.22 % against 96.96 +- 0.22 % of
# `merged_190k_tags` (three seeds). `docs/SMALLEST_MODEL.md` has the table.
#
# Run from the repository root with `python -m experiments.qat_lsq_3bit_49k`.
# Training writes to `$STRNADI_WS/runs/qat_lsq_3bit_49k/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import settings  # the recipe of the 0.19 M run, unchanged
from model.strnadnet_compressed import CompressedStrnadNet
from training.fit import cross_validate

RUN = 'qat_lsq_3bit_49k'


# %% Model
def make_model():
    return CompressedStrnadNet(
        weight_bits=3,
        quantizer='lsq',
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
