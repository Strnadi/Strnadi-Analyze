# %% [markdown]
# # detector_band_tcn_shared_frames
#
# The 8-thousand-parameter song detector, trained on the classifier's own STFT frames.
#
# **Question.** `detector_band_tcn_scan_labels` computes its own STFT at 20 ms steps. Its frames
# lie 5 ms away from every second 10 ms frame of the classifier, and feeding it those instead
# moved its answer by up to 0.13, so a graph that holds both networks computes two spectrograms
# for a window with a song. This detector takes the classifier's STFT (same window, same bins,
# 10 ms steps) and averages its frames in pairs before its 40 coarse bands. Everything after
# that is the same network. Does it find the songs as well (the scan-label detector lost none of
# the annotated songs as a gate and passed half of the windows)? If so, detector and classifier
# share one spectrogram: `serving/export_gated.py --shared-stft`.
#
# **Differs from `detector_band_tcn_scan_labels` in:** `BandTCN(hop=320, frame_pool=2)`.
#
# **Status:** trained on Modal 2026-12-02, one seed: area under the ROC curve 0.991 on the held-out
# clips; as a gate on whole recordings 99.7 % of the songs found, 53 % of the windows passed on. `docs/SMALLEST_MODEL.md` has the table.
#
# Run from the repository root with `python -m experiments.detector_band_tcn_shared_frames`.
# Training writes to `$STRNADI_WS/runs/detector_band_tcn_shared_frames/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from model.band_tcn import BandTCN
from training.fit import cross_validate
from training.settings import TrainSettings

# %% Settings (everything not listed keeps its default from training/settings.py)
RUN = 'detector_band_tcn_shared_frames'

settings = TrainSettings(
    # data
    labelled_table='data/detector_clips.csv',
    extra_tables={'data/detector_extra.csv': 0.3, 'data/detector_scan.csv': 0.5},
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
    return BandTCN(hop=320, frame_pool=2)


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
