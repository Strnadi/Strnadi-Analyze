# %% [markdown]
# # efficient_31k_one_profile
#
# `efficient_34k` with one weighting of the frequency bins per channel in the folding layer instead of two. 31,451 parameters.
#
# **Question.** The folding layer lets every channel take two weighted sums over its eight remaining frequency bins before the channels are mixed. Is one enough?
#
# **Differs from `efficient_34k` in:** `fold_profiles=1`.
#
# **Status:** trained 2026-12-02, one seed: 96.83 % against 96.96 +- 0.22 % of
# `merged_190k_tags` (three seeds). `docs/SMALLEST_MODEL.md` has the table.
#
# Run from the repository root with `python -m experiments.efficient_31k_one_profile`.
# Training writes to `$STRNADI_WS/runs/efficient_31k_one_profile/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import settings  # the recipe of the 0.19 M run, unchanged
from model.strnadnet import StrnadNet
from training.fit import cross_validate

RUN = 'efficient_31k_one_profile'


# %% Model
def make_model():
    return StrnadNet(
        widths=(8, 16, 32, 64),
        d=32,
        emb_dim=32,
        n_temporal=2,
        separable=True,
        fold_profiles=1,
        head='factorized',
        drop=0.3,
        element_frames=True,
    )


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
