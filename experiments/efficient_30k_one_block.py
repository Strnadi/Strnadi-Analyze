# %% [markdown]
# # efficient_30k_one_block
#
# `efficient_39k` with one temporal block instead of three. 29,691 parameters.
#
# **Question.** Two temporal blocks instead of three cost nothing (`efficient_34k`: 97.16 %, one
# seed, against 96.90 +- 0.16 % for `efficient_39k`). One block leaves the frame series 0.2 s of
# context on either side; the order of the last elements is then seen by the attentive pooling
# alone. Does it still hold?
#
# **Differs from `efficient_39k` in:** `n_temporal=1`.
#
# **Status:** trained 2026-12-02, one seed: 96.78 % against 96.96 +- 0.22 % of
# `merged_190k_tags` (three seeds). `docs/SMALLEST_MODEL.md` has the table.
#
# Run from the repository root with `python -m experiments.efficient_30k_one_block`.
# Training writes to `$STRNADI_WS/runs/efficient_30k_one_block/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import settings  # the recipe of the 0.19 M run, unchanged
from model.strnadnet import StrnadNet
from training.fit import cross_validate

RUN = 'efficient_30k_one_block'


# %% Model
def make_model():
    return StrnadNet(
        widths=(8, 16, 32, 64),
        d=32,
        emb_dim=32,
        n_temporal=1,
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
