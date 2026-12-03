# %% [markdown]
# # efficient_31k
#
# `efficient_39k` made smaller where its weights are now: a frame series, temporal module and embedding of 24 numbers instead of 32. 30,835 parameters.
#
# **Question.** `efficient_39k` (depthwise-separable body at the full width of the 0.19 M network,
# factorised folding layer, frame series of 32) reaches the 0.19 M network's accuracy with a fifth
# of its weights (97.00 %, one seed). Narrowing its body costs at once (`efficient_30k`: 96.44 %,
# `efficient_24k`: 96.08 %). What is left to shrink is everything after the body: 22 of its 39
# thousand weights are in the temporal module, the folding layer and the embedding. Does this cut
# hold the accuracy?
#
# **Differs from `efficient_39k` in:** `d=24, emb_dim=24`.
#
# **Status:** trained 2026-12-02, one seed: 96.69 % against 96.96 +- 0.22 % of
# `merged_190k_tags` (three seeds). `docs/SMALLEST_MODEL.md` has the table.
#
# Run from the repository root with `python -m experiments.efficient_31k`.
# Training writes to `$STRNADI_WS/runs/efficient_31k/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import settings  # the recipe of the 0.19 M run, unchanged
from model.strnadnet import StrnadNet
from training.fit import cross_validate

RUN = 'efficient_31k'


# %% Model
def make_model():
    return StrnadNet(
        widths=(8, 16, 32, 64),
        d=24,
        emb_dim=24,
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
