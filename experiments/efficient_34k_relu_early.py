# %% [markdown]
# # efficient_34k_relu_early
#
# `efficient_34k` with ReLU in the stem and the first stage only.
#
# **Question.** The SiLU activations are a tenth of the time of one window, and nearly all of
# that is the three that work on the largest feature maps: the stem and the two of the first
# stage (`docs/SMALLEST_MODEL.md`, "Where the time goes"). Untrained copies: about 0.9 times
# the CPU time of one window in ONNX Runtime (0.88 to 1.00 over repeated runs), 0.92 times the
# graph after the STFT in TFLite. MobileNetV3 was built the same way (ReLU where the feature
# maps are large, the smooth activation in the deeper half; quoted from memory, to be checked
# before it is cited). Three of fourteen activations change, all on low-level features. Does
# the accuracy hold (accept if not worse than about -0.3 points on one seed, then three)?
#
# **Differs from `efficient_34k` in:** `activation='relu_early'`.
#
# **Status:** written 2026-12-03, not trained.
#
# Run from the repository root with `python -m experiments.efficient_34k_relu_early`.
# Training writes to `$STRNADI_WS/runs/efficient_34k_relu_early/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import settings  # the recipe of the 0.19 M run, unchanged
from model.strnadnet import StrnadNet
from training.fit import cross_validate

RUN = 'efficient_34k_relu_early'


# %% Model
def make_model():
    return StrnadNet(
        widths=(8, 16, 32, 64),
        d=32,
        emb_dim=32,
        n_temporal=2,
        separable=True,
        fold_profiles=2,
        head='factorized',
        drop=0.3,
        element_frames=True,
        activation='relu_early',
    )


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
