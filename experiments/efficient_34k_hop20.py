# %% [markdown]
# # efficient_34k_hop20
#
# `efficient_34k` on a spectrogram with a frame every 20 ms instead of every 10 ms.
#
# **Question.** For a network this small the spectrogram is the larger half of the work: in the
# compact graph of `efficient_34k` the STFT is 50 % of the time of one window, the mel bands and
# the median 10 %, the stem and the first stage, which work on the full spectrogram, 27 %, and
# everything after them 13 % (`docs/SMALLEST_MODEL.md`, "Where the time goes"). The first three
# scale with the number of frames. With a frame every 20 ms there are 200 instead of 400; the
# stem still halves them, so the frame series keeps its 100 frames of 40 ms and nothing after
# the first stage changes. Untrained copies through the same export: 0.56 to 0.63 times the CPU
# time of one window in ONNX Runtime, 0.35 to 0.38 in a TFLite build with the two-stage DFT.
#
# The earlier half-resolution runs lost 0.8 points with 64 mel bands AND 20 ms frames together
# (`docs/CONFOUNDED_COMPARISONS.md`, row 7); the bands alone cost a point on this network
# (`efficient_34k_mel64`), the time step alone was never measured. The step beyond it was: one
# time step of 40 ms from the spectrogram on costs half a point, all of it in the question
# whether a song is complete (`merged_34k_tags_tree_step40`). Is 20 ms enough for that question
# (accept if not worse than about -0.3 points on one seed, then three seeds; then the
# detector has to be trained on these frames and the songs of whole recordings checked)?
#
# **Differs from `efficient_34k` in:** `frontend=dict(hop=640)`; `time_strides=(1, 1, 1, 1)`, so that the frame
# series stays at 40 ms (the stem halves the time axis, the second stage no longer does);
# `time_mask_width=5`, the same 100 ms of the spectrogram masked as before.
#
# **Status:** trained 2026-12-03, three seeds (CPU): 96.75, 96.66 and 97.03 %, 96.81 +- 0.15 %
# against 97.03 +- 0.15 % for the three seeds of `efficient_34k` (-0.22 [-0.50, +0.05] on the same
# clips) and 96.96 +- 0.18 % for the three of `merged_190k_tags` (-0.15 [-0.47, +0.16]). Inside
# the rule and not free: the fast variant. The other outputs hold in all three (10 nearest
# neighbours 96.5 to 96.9 %, class from the tags 92.1 to 93.1 %, onsets 95 % within 0.1 s; 5-bit
# weights cost nothing). No detector on these frames (`detector_w16_hop20`), no all-data model
# and no whole recordings yet.
#
# Run from the repository root with `python -m experiments.efficient_34k_hop20`.
# Training writes to `$STRNADI_WS/runs/efficient_34k_hop20/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
import dataclasses

from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import (
    settings as merged_settings,
)  # the recipe of the 0.19 M run
from model.strnadnet import StrnadNet
from training.fit import cross_validate

RUN = 'efficient_34k_hop20'


# %% Settings
settings = dataclasses.replace(merged_settings, time_mask_width=5)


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
        frontend={'hop': 640},
        time_strides=(1, 1, 1, 1),
    )


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
