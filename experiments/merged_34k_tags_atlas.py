# %% [markdown]
# # merged_34k_tags_atlas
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
# the 0.19 M network 0.2 points and learned ones the plain 49 k network a quarter of a point.
# Here the embedding is a tree (`model/strnadnet_atlas.py`): the Yellowhammer's dialects and its
# unfinished song are leaves of one cluster, "no song" is another cluster at least a right angle
# away, and a further species would be a further cluster. Does `efficient_34k` take the tree
# without losing accuracy (accept if not worse than about -0.3 points on one seed, then three
# seeds), and does the tree come out: are the leaves in their bands, and how often does the
# nearest leaf name the right species and the right class?
#
# One 4 s window then gives the class, the temporal attention, the element tags with their
# times, the embedding, and its place in the tree; `serving/export_compact.py` puts it behind
# `detector_shared_w16` in one graph of about 75 kB that reuses the spectrogram of the previous
# window.
#
# **Differs from `efficient_34k` in:** the model class (`StrnadNetAtlas`, the same network plus
# seven leaf directions of 32 numbers) and `atlas_weight=0.5`.
#
# **Status:** stopped at epoch 15 of 40 (2026-12-02) and not taken up again. Up to there its
# held-out accuracy followed `efficient_34k` within the spread of its seeds. The unfinished
# song was then made the Yellowhammer branch itself (`merged_34k_tags_tree`), and that model
# showed that a tree trained into the network costs the songs of whole recordings
# (`docs/SMALLEST_MODEL.md`, section 14); this reading of the tree was not needed to see it.
#
# Run from the repository root with `python -m experiments.merged_34k_tags_atlas`.
# Training writes to `$STRNADI_WS/runs/merged_34k_tags_atlas/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
import dataclasses

from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import (
    settings as merged_settings,
)  # the recipe of the first merge
from model.strnadnet_atlas import StrnadNetAtlas
from training.fit import cross_validate

RUN = 'merged_34k_tags_atlas'

# %% Settings: the recipe of `merged_190k_tags` and the tree-embedding loss
settings = dataclasses.replace(merged_settings, atlas_weight=0.5)


# %% Model
def make_model():
    return StrnadNetAtlas(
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
