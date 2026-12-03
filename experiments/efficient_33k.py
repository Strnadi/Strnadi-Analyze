# %% [markdown]
# # efficient_33k
#
# `efficient_34k` with the first stage depthwise-separable too.
#
# **Question.** `separable=True` leaves the first stage as two plain 3x3 convolutions on 8
# channels: 1,152 weights, but on the largest feature map, 41 % of the multiply-adds of the
# network. Depthwise-separable like the other stages it has 272 weights and the network 24.5
# instead of 35.7 million multiply-adds. Whether that buys time depends on the runtime
# (untrained copies, CPU time of one window, `docs/SMALLEST_MODEL.md`): nothing in ONNX Runtime
# on a desktop processor (0.91 to 1.03 times), a tenth of the graph after the STFT in TFLite
# with XNNPACK (0.87 to 0.92 times). A phone itself was not measured.
#
# Accuracy never was. What is known about the early stages is that their width matters: 6 and
# 12 channels instead of 8 and 16 cost 0.6 points (`efficient_30k`), while narrowing the last
# two stages cost nothing (`efficient_16k`). A separable block keeps the width and removes the
# mixing of channels inside the 3x3 window. Does the accuracy hold (accept if not worse than
# about -0.3 points on one seed, then three)?
#
# **Differs from `efficient_34k` in:** `separable='all'` (880 weights fewer: 33,259).
#
# **Status:** written 2026-12-03, not trained.
#
# Run from the repository root with `python -m experiments.efficient_33k`.
# Training writes to `$STRNADI_WS/runs/efficient_33k/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import settings  # the recipe of the 0.19 M run, unchanged
from model.strnadnet import StrnadNet
from training.fit import cross_validate

RUN = 'efficient_33k'


# %% Model
def make_model():
    return StrnadNet(
        widths=(8, 16, 32, 64),
        d=32,
        emb_dim=32,
        n_temporal=2,
        separable='all',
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
