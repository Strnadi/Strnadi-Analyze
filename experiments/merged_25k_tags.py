# %% [markdown]
# # merged_25k_tags
#
# The tuned combined recipe with element tags on a network of 25,201 parameters.
#
# **Question.** With the tuned settings the 0.19 M network equals the 0.9 M one, and the element
# tags cost it nothing (`merged_190k_tags`: 96.96 +- 0.22 %). How far down does that hold? This is
# one step of a ladder (0.19 M, 108 k, 72 k, 49 k, 25 k parameters) at full input resolution; the
# earlier small networks either halved the resolution or had no tuned settings.
#
# **Differs from `merged_190k_tags` in:** the network: stage widths (3, 6, 12, 24), temporal width 24,
# a 24-number embedding, two temporal layers instead of three.
#
# **Status:** trained on Modal 2026-12-02, one seed: 96.61 % (three seeds: 96.52 +- 0.07 %) against 96.96 +- 0.22 % of
# `merged_190k_tags` (three seeds). `docs/SMALLEST_MODEL.md` has the table.
#
# Run from the repository root with `python -m experiments.merged_25k_tags`.
# Training writes to `$STRNADI_WS/runs/merged_25k_tags/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import settings  # the recipe of the 0.19 M run, unchanged
from model.strnadnet import StrnadNet
from training.fit import cross_validate

RUN = 'merged_25k_tags'


# %% Model
def make_model():
    return StrnadNet(
        widths=(3, 6, 12, 24),
        d=24,
        emb_dim=24,
        n_temporal=2,
        head='factorized',
        drop=0.3,
        element_frames=True,
    )


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
