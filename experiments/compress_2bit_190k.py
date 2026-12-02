# %% [markdown]
# # compress_2bit_190k
#
# The 0.19 M network trained with 2-bit weights (three values per output channel).
#
# **Question.** Without retraining 4 bits per weight cost nothing, 3 bits 0.7 points, and 2 bits collapse to 28 % (`evaluation/compression.py`). Does training with the rounding recover 2 bits? Against `compress_ternary_190k` the difference is the scale: one per output channel, set by the largest weight, instead of one per layer set by the mean.
#
# **Differs from `merged_190k_tags` in:** `CompressedStrnadNet(weight_bits=2)`.
#
# **Status:** trained on Modal 2026-12-02, one seed: 95.66 % against 96.96 +- 0.22 % of
# `merged_190k_tags` (three seeds). `docs/SMALLEST_MODEL.md` has the table.
#
# Run from the repository root with `python -m experiments.compress_2bit_190k`.
# Training writes to `$STRNADI_WS/runs/compress_2bit_190k/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import settings  # the recipe is that of the dense run, unchanged
from model.strnadnet_compressed import CompressedStrnadNet
from training.fit import cross_validate

RUN = 'compress_2bit_190k'


# %% Model: the network of `merged_190k_tags` with compressed weights
def make_model():
    return CompressedStrnadNet(
        widths=(8, 16, 32, 64),
        d=64,
        emb_dim=64,
        head='factorized',
        drop=0.3,
        element_frames=True,
        weight_bits=2,
    )


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
