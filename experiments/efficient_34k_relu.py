# %% [markdown]
# # efficient_34k_relu
#
# `efficient_34k` with ReLU in place of every SiLU.
#
# **Question.** In ONNX Runtime ReLU everywhere buys what ReLU in the stem and the first stage
# buys (about 0.9 times the CPU time of a window). In TFLite it buys three times as much: 0.77
# times the graph after the STFT against 0.92, because the converter folds a ReLU into the
# convolution before it and leaves a pair of transpositions around every SiLU that follows a
# residual sum (`docs/SMALLEST_MODEL.md`, "The same changes in a phone's runtime"). Small
# networks often pay for a ReLU in accuracy. Does this one (accept if not worse than about -0.3
# points on one seed, then three)? `efficient_34k_relu_early` is the cautious half.
#
# **Differs from `efficient_34k` in:** `activation='relu'`.
#
# **Status:** written 2026-12-03, not trained.
#
# Run from the repository root with `python -m experiments.efficient_34k_relu`.
# Training writes to `$STRNADI_WS/runs/efficient_34k_relu/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import settings  # the recipe of the 0.19 M run, unchanged
from model.strnadnet import StrnadNet
from training.fit import cross_validate

RUN = 'efficient_34k_relu'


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
        activation='relu',
    )


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
