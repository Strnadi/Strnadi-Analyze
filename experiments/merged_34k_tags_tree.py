# %% [markdown]
# # merged_34k_tags_tree
#
# The second merged model: everything the size campaign of 2026-12-02 found to cost nothing, in one
# network of 34 thousand parameters, with the embedding laid out as a tree.
#
# **Question.** `merged_190k_tags` (0.19 M parameters, 96.96 +- 0.22 %) was the first merge:
# tuned combined recipe, element tags. Since then each of these was measured on its own
# (`docs/SMALLEST_MODEL.md`):
#
# - depthwise-separable residual blocks in stages 1 to 3 and a factorised folding layer, at the
#   body width of the 0.19 M network: the same accuracy with a fifth of the weights;
# - a frame series, temporal module and embedding of 32 numbers instead of 64, and two temporal
#   blocks instead of three: no loss (`efficient_34k`: 97.03 +- 0.15 %, three seeds), where one
#   step further (16 numbers, a narrower body) starts to cost the element onsets and the
#   embedding;
# - what was tried and left out, by measurement: narrower early stages, 96 or 64 mel bands, a
#   frame series of 8, more depth, more width, fewer than 4 to 5 bits per weight, more than half
#   of the weights at zero.
#
# What the small models do not have yet is a structured embedding. Fixed class directions cost
# the 0.19 M network 0.2 points and learned ones the plain 49 k network a quarter of a point, and
# both are flat: seven places side by side. In them the unfinished song ends up on its own, as
# far from the dialects as "no song" is (cosine -0.05 to -0.16 in `efficient_34k`), or even
# drifts towards "no song" (0.31 with learned places). But an unfinished song is a Yellowhammer
# by definition; what is unknown is its dialect.
#
# Here the embedding is a tree that says so (`model/strnadnet_atlas.py`): the five dialects are
# the leaves of the Yellowhammer branch, "no song" is another branch at least a right angle
# away, and the unfinished song is the Yellowhammer branch itself: its place is the centre of
# the dialects. A further species would be a further branch. Does `efficient_34k` take the tree
# without losing accuracy (accept if not worse than about -0.3 points on one seed, then three
# seeds), and does the tree come out: are the leaves in their bands, is an unfinished song
# nearer the centre than any dialect, a dialect nearer its leaf than the centre?
#
# One 4 s window then gives the class, the temporal attention, the element tags with their
# times, the embedding, and its place in the tree; `serving/export_compact.py` puts it behind
# `detector_shared_w16` in one graph of about 75 kB that reuses the spectrogram of the previous
# window. `merged_34k_tags_atlas` is the same with the unfinished song as a sixth leaf beside
# the dialects, for comparison.
#
# **Differs from `efficient_34k` in:** the model class (`StrnadNetAtlas` with
# `YELLOWHAMMER_BRANCHES`: the same network plus six leaf directions of 32 numbers) and
# `atlas_weight=0.5`.
#
# **Status:** done 2026-12-03 (one seed, CPU). Clips: 97.03 % (+0.06 [-0.36, +0.48] against
# the three seeds of `merged_190k_tags`, -0.01 [-0.37, +0.36] against those of `efficient_34k`);
# 10 nearest neighbours 96.97 %; terminal onsets 95.6 % within 0.1 s; the tree is there (species
# right by the nearest place 99.2 %, class 96.9 %, the unfinished song at 0.56 to every dialect).
# But the songs of whole recordings: 97.7 % with a detection against 99.4 % for `efficient_34k`,
# because the windows of a song no longer point at one moment (`docs/SMALLEST_MODEL.md`,
# section 14). Not the model to ship; the tree fitted on `efficient_34k` afterwards is.
#
# Run from the repository root with `python -m experiments.merged_34k_tags_tree`.
# Training writes to `$STRNADI_WS/runs/merged_34k_tags_tree/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
import dataclasses

from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import (
    settings as merged_settings,
)  # the recipe of the first merge
from model.strnadnet_atlas import YELLOWHAMMER_BRANCH_CLASSES, YELLOWHAMMER_BRANCHES, StrnadNetAtlas
from training.fit import cross_validate

RUN = 'merged_34k_tags_tree'

# %% Settings: the recipe of `merged_190k_tags` and the tree-embedding loss
settings = dataclasses.replace(merged_settings, atlas_weight=0.5)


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
    )


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
