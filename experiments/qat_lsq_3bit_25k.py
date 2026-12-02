# %% [markdown]
# # qat_lsq_3bit_25k
#
# Quantisation-aware training with learned steps: 3 bits per weight, 25 k network.
#
# **Question.** The dense ladder is flat down to 25 k parameters (`merged_25k_tags`, 96.61 %); rounding a network that small to 3 bits after training costs more than 2 points (49 k: 94.33 %). Does training with learned steps make 3 bits free? 25 k weights of 3 bits are 9 kB.
#
# **Differs from `merged_25k_tags` in:** the model class, `CompressedStrnadNet(weight_bits=3, quantizer='lsq')`. Same
# recipe, same seed.
#
# **Status:** trained on Modal 2026-12-02, one seed: 95.75 % against 96.96 +- 0.22 % of
# `merged_190k_tags` (three seeds). `docs/SMALLEST_MODEL.md` has the table.
#
# Run from the repository root with `python -m experiments.qat_lsq_3bit_25k`.
# Training writes to `$STRNADI_WS/runs/qat_lsq_3bit_25k/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import settings  # the recipe of the 0.19 M run, unchanged
from model.strnadnet_compressed import CompressedStrnadNet
from training.fit import cross_validate

RUN = 'qat_lsq_3bit_25k'


# %% Model
def make_model():
    return CompressedStrnadNet(
        weight_bits=3,
        quantizer='lsq',
        widths=(3, 6, 12, 24),
        d=24,
        emb_dim=24,
        n_temporal=2,
        head='factorized',
        drop=0.3,
        element_frames=True,
    )


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
