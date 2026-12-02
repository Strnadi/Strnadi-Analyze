# %% [markdown]
# # compress_ternary_190k
#
# The 0.19 M network trained with ternary weights: every weight is -a, 0 or +a (BitNet b1.58).
#
# **Question.** Rounded to three values after training, the network collapses (1.8 % on the held-out clips, `evaluation/compression.py`). Trained with the rounding in the forward pass and a straight-through gradient, how close does a ternary network of this size come to the 97.0 % of the dense one? Its weights would take 1.58 bits each: about 37 kB for the whole network.
#
# **Differs from `merged_190k_tags` in:** `CompressedStrnadNet(ternary='bitnet')`: one scale per layer (the mean magnitude). Activations and the front-end stay in floating point.
#
# **Status:** trained on Modal 2026-12-02, one seed: 96.69 % against 96.96 +- 0.22 % of
# `merged_190k_tags` (three seeds). `docs/SMALLEST_MODEL.md` has the table.
#
# Run from the repository root with `python -m experiments.compress_ternary_190k`.
# Training writes to `$STRNADI_WS/runs/compress_ternary_190k/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import settings  # the recipe is that of the dense run, unchanged
from model.strnadnet_compressed import CompressedStrnadNet
from training.fit import cross_validate

RUN = 'compress_ternary_190k'


# %% Model: the network of `merged_190k_tags` with compressed weights
def make_model():
    return CompressedStrnadNet(
        widths=(8, 16, 32, 64),
        d=64,
        emb_dim=64,
        head='factorized',
        drop=0.3,
        element_frames=True,
        ternary='bitnet',
    )


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
