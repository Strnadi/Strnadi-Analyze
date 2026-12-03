# %% [markdown]
# # efficient_34k_mel96
#
# `efficient_34k` on a spectrogram of 96 mel bands instead of 128.
#
# **Question.** With the weights shrunk, what is left of the cost of a window is arithmetic that
# grows with the size of the spectrogram: the body works on 128 bands x 400 frames, and the
# median over time is taken for every band. Fewer bands cut both in proportion. The bands span
# 1.5 to 11 kHz either way; with 96 they are 1.3 times as wide. Does the dialect, which is
# a difference in pitch of the last elements, survive the coarser frequency axis?
#
# **Differs from `efficient_34k` in:** `frontend=dict(n_bins=96)`.
#
# **Status:** trained 2026-12-02, one seed: 96.52 % against 96.96 +- 0.22 % of
# `merged_190k_tags` (three seeds). `docs/SMALLEST_MODEL.md` has the table.
#
# Run from the repository root with `python -m experiments.efficient_34k_mel96`.
# Training writes to `$STRNADI_WS/runs/efficient_34k_mel96/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import settings  # the recipe of the 0.19 M run, unchanged
from model.strnadnet import StrnadNet
from training.fit import cross_validate

RUN = 'efficient_34k_mel96'


# %% Model
def make_model():
    return StrnadNet(
        frontend=dict(n_bins=96),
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
