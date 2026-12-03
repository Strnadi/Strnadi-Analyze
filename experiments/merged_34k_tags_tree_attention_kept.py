# %% [markdown]
# # merged_34k_tags_tree_attention_kept
#
# The second merged model with the tree loss kept away from the temporal attention.
#
# **Question.** `merged_34k_tags_tree` lost nothing on the clips (97.03 % against 97.03 +- 0.15 %
# for `efficient_34k`; embedding neighbours, element onsets and the tree itself as good or
# better), but it lost songs on whole recordings: the service finds songs by letting every
# window vote for the moment its temporal attention peaks (`serving/scan.py`), and with the
# all-data model 97.7 % of the 663 annotated songs of the held-out recordings got a detection,
# against 99.4 % for `efficient_34k` and 99.7 % for the 0.19 M model. Every song is still seen
# (some window names it in 99.8 %); what changed is where the windows point. The votes of one
# song are spread over 0.78 s instead of 0.47 s (median over the songs of nine recordings), so
# more detections land outside the tolerance around the annotated song.
#
# The tree loss is applied to the embedding, and the embedding is pooled from the frame series
# with the attention weights, so the loss trains those weights too: it wants an embedding that
# sits on a prescribed direction, which an average over more frames gives more reliably than a
# sharp look at the ending. Here the tree loss sees the same embedding pooled with the attention
# weights held fixed (`AtlasMixin.atlas_embedding`): it still shapes the frame series, the
# embedding layer and the leaves, and the attention is trained by the class alone, as in every
# model before. Does that give back the songs of whole recordings (accept at 99 % or more with
# a detection) without losing the clips or the tree?
#
# **Differs from `merged_34k_tags_tree` in:** `atlas_through_attention=False`.
#
# **Status:** done 2026-12-03 (one seed, CPU): it does not. The all-data model gives 96.1 % of
# the songs of the whole recordings a detection (97.7 % with the tree loss through the
# attention, 99.4 % for `efficient_34k`), the votes of one song spread over 1.3 s; clips
# 96.72 % (-0.31 [-0.74, +0.11] against `merged_34k_tags_tree`), the tree intact (species right
# 99.5 %, nearest place 97.1 %). The tree loss acts through the frame series, not through the
# attention weights (`docs/SMALLEST_MODEL.md`, section 14).
#
# Run from the repository root with `python -m experiments.merged_34k_tags_tree_attention_kept`.
# Training writes to `$STRNADI_WS/runs/merged_34k_tags_tree_attention_kept/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
import dataclasses

from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import (
    settings as merged_settings,
)  # the recipe of the first merge
from model.strnadnet_atlas import YELLOWHAMMER_BRANCH_CLASSES, YELLOWHAMMER_BRANCHES, StrnadNetAtlas
from training.fit import cross_validate

RUN = 'merged_34k_tags_tree_attention_kept'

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
        atlas_through_attention=False,
    )


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
