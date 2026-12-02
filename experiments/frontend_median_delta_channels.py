# %% [markdown]
# # frontend_median_delta_channels
#
# The reference front-end with the first and second time derivatives added as channels.
#
# **Question.** Do derivative channels help or hurt when nothing else changes? In
# `frontend_delta_channels` they came together with the loss of the per-frequency median
# subtraction (see `frontend_db_no_median`). Here the reference spectrogram is kept as it is and
# its derivatives along time are appended (`layers/log_median_delta_norm.py`), so reference ->
# this run is the effect of the derivative channels on the front-end that is actually used.
#
# **Differs from `strnadnet_audited_labels` (the reference) in:**
# `frontend=dict(norm='median_delta')`.
#
# **Status:** written 2026-11-29, not trained.
#
# Run from the repository root with `python -m experiments.frontend_median_delta_channels`.
# Training writes to `$STRNADI_WS/runs/frontend_median_delta_channels/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from model.strnadnet import StrnadNet
from training.fit import cross_validate
from training.settings import TrainSettings

# %% Settings (everything not listed keeps its default from training/settings.py)
RUN = 'frontend_median_delta_channels'

settings = TrainSettings(
    # data
    labelled_table='data/clips_audited.csv',
    extra_tables={
        'data/weak_v5.csv': 0.35,
        'data/cf_v4.csv': 0.08,
        'data/vizann_v1.csv': 0.07,
    },
    noise_bank='data/noise_bank_clean.npy',
    eval_window='center',
    # optimisation
    epochs=25,
    samples_per_epoch=6144,
    batch_size=48,
    learning_rate=0.002,
    # waveform augmentation
    noise_probability=0.5,
    snr_reference='band',
    splice_probability=0.3,
)


# %% Model
def make_model():
    return StrnadNet(head='factorized', frontend=dict(norm='median_delta'))


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
