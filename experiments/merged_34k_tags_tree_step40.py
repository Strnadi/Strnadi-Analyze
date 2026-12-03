# %% [markdown]
# # merged_34k_tags_tree_step40
#
# The second merged model with one time step from the spectrogram to the outputs: 40 ms.
#
# **Question.** The network has three time steps inside: a spectrum every 10 ms, 20 ms after
# the stem, and 40 ms from the second stage on, which is the step of everything it gives out
# (frame series, temporal attention, element tags). The two fine steps exist for the stem and
# the first stage only, and that is where the time of a window goes: the spectrogram is 60 % of
# it, the stem and the first stage 27 % (`docs/SMALLEST_MODEL.md`, "Where the time goes").
# `efficient_34k_hop20` removes one of the three steps. This removes two: a spectrum
# every 40 ms, no layer strides in time, every feature map and every output has 100 frames, and
# frame i is the same 40 ms of the audio in all of them.
#
# A frame of 32 ms cannot be taken every 40 ms without skipping audio, so a frame is 64 ms
# under a Hann window (the overlap of 32 ms every 20 ms), and its spectrum is taken at the same
# 303 frequencies as before (`layers/stft_power.py`, `window`): the picture keeps its height
# and the filterbank its matrix, each bin is half as wide. What is given up is everything
# faster than a frame: a syllable of the first phrase (50 to 70 ms) is about one frame. What
# is gained is sharpness in frequency, which this task is known to use (96 instead of 128 mel
# bands cost 0.4 points), and time: a quarter of the frames for the STFT, the mel bands and the
# median, half of the work of the stem and the first stage. Untrained copies through the same
# export: 0.49 times the CPU time of one window (20 ms frames: 0.56 to 0.63). The weights are
# the same.
#
# Does `merged_34k_tags_tree` keep its accuracy, its tree and the onsets of its element tags
# (they are read at 40 ms as before, but from a picture that is blurrier in time) with one
# time step (accept if not worse than about -0.3 points on one seed, then three)?
#
# **Differs from `merged_34k_tags_tree` in:** `frontend=dict(hop=1280, window=2048)` (a frame
# of 64 ms every 40 ms); `stem_stride=(2, 1)` and `time_strides=(1, 1, 1, 1)` (no layer changes
# the time axis); `time_mask_width=2` (at most 80 ms of the spectrogram masked; 100 ms before).
#
# **Status:** done 2026-12-03 (one seed, CPU). 96.55 % against 97.03 % for
# `merged_34k_tags_tree`: -0.47 [-0.93, -0.03] on the same clips, a drop. The losses are
# complete songs called unfinished and the reverse (BhBl 88.6 to 83.5 %, Unfinished 98.5 to
# 98.0 %); the element onsets (95.9 % within 0.1 s), the class read from the tags (92.7 %) and
# the tree hold. Not taken further: no all-data model, no detector on these frames.
# `evaluation/element_frames.py` measures the two whistles on a 10 ms spectrogram; its
# "dialect right by measured step" is not valid for this model.
#
# Run from the repository root with `python -m experiments.merged_34k_tags_tree_step40`.
# Training writes to `$STRNADI_WS/runs/merged_34k_tags_tree_step40/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
import dataclasses

from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import (
    settings as merged_settings,
)  # the recipe of the first merge
from model.strnadnet_atlas import YELLOWHAMMER_BRANCH_CLASSES, YELLOWHAMMER_BRANCHES, StrnadNetAtlas
from training.fit import cross_validate

RUN = 'merged_34k_tags_tree_step40'

# %% Settings: the recipe of `merged_190k_tags`, the tree-embedding loss, time masks of two frames
settings = dataclasses.replace(merged_settings, atlas_weight=0.5, time_mask_width=2)


# %% Model
def make_model():
    return StrnadNetAtlas(
        tree=YELLOWHAMMER_BRANCHES,
        branch_classes=YELLOWHAMMER_BRANCH_CLASSES,
        widths=(8, 16, 32, 64),
        d=32,
        emb_dim=32,
        n_temporal=2,
        separable=True,
        fold_profiles=2,
        head='factorized',
        drop=0.3,
        element_frames=True,
        frontend={'hop': 1280, 'window': 2048},
        stem_stride=(2, 1),
        time_strides=(1, 1, 1, 1),
    )


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
