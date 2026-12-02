# %% [markdown]
# # frontend_db_no_median
#
# The dB spectrogram of `frontend_delta_channels` without its derivative channels: the default
# network with no per-frequency median subtraction.
#
# **Question.** `frontend_delta_channels` scored 93.1 % against 96.0-96.5 % for the reference and
# was read as "derivative channels hurt". But that front-end differs from the reference in two
# ways at once: it adds the two derivative channels, and it replaces the log spectrogram with the
# per-frequency median removed by a dB picture scaled to [0, 1] per clip, with no median removal.
# This run makes the second change alone. Reference -> this run is the cost of dropping the
# median subtraction (steady noise and device colouration stay in the picture); this run ->
# `frontend_delta_channels` is the effect of the derivative channels themselves.
#
# The four corners: reference (median, no derivatives), this run (dB, no derivatives),
# `frontend_delta_channels` (dB, derivatives), `frontend_median_delta_channels` (median,
# derivatives).
#
# **Differs from `strnadnet_audited_labels` (the reference) in:** `frontend=dict(norm='db')`.
# **Differs from `frontend_delta_channels` in:** no derivative channels.
#
# **Status:** written 2026-11-29, not trained.
#
# Run from the repository root with `python -m experiments.frontend_db_no_median`.
# Training writes to `$STRNADI_WS/runs/frontend_db_no_median/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from model.strnadnet import StrnadNet
from training.fit import cross_validate
from training.settings import TrainSettings

# %% Settings (everything not listed keeps its default from training/settings.py)
RUN = 'frontend_db_no_median'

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
    return StrnadNet(head='factorized', frontend=dict(norm='db'))


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
