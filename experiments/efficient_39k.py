# %% [markdown]
# # efficient_39k
#
# A StrnadNet designed for few weights instead of narrowed: depthwise-separable residual blocks
# and a factorised folding layer, 38,587 parameters.
#
# **Question.** The small networks so far are the 0.19 M network with every layer narrowed
# (`merged_49k_tags`, `merged_25k_tags`), then pruned or rounded. The layers themselves were never
# redesigned: 3x3 convolutions that mix every channel with every channel hold more than half of
# the weights, and the layer that folds the remaining frequency bins into the frame series
# another sixth. Here the 3x3 convolutions of stages 1 to 3 work inside each channel and a 1x1
# convolution mixes the channels (`layers/separable_res_block.py`), and the folding layer first
# lets every channel weigh its own frequency bins (two weightings per channel) and then mixes
# the channels (`fold_profiles=2`). This one: the body of the 0.19 M network at full width, with a frame series and temporal module of half the width (32). The narrowed plain network of this size is `merged_49k_tags` (96.74 +- 0.07 %), whose body is half as wide.
#
# **Differs from `merged_190k_tags` in:** `StrnadNet(widths=(8, 16, 32, 64), d=32, emb_dim=32,
# separable=True, fold_profiles=2)`. Same recipe.
#
# **Status:** trained 2026-12-02, three seeds: 96.90 +- 0.16 % (97.00, 97.03, 96.66) against
# 96.96 +- 0.22 % of `merged_190k_tags` (three seeds). `docs/SMALLEST_MODEL.md` has the table.
#
# Run from the repository root with `python -m experiments.efficient_39k`.
# Training writes to `$STRNADI_WS/runs/efficient_39k/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import settings  # the recipe of the 0.19 M run, unchanged
from model.strnadnet import StrnadNet
from training.fit import cross_validate

RUN = 'efficient_39k'


# %% Model
def make_model():
    return StrnadNet(
        widths=(8, 16, 32, 64),
        d=32,
        emb_dim=32,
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
