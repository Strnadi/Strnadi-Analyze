# %% [markdown]
# # detector_w16_hop20
#
# The small song detector on 20 ms STFT frames, for a classifier that has no 10 ms frames.
#
# **Question.** `detector_shared_w16` reads the classifier's spectrogram: it averages two of the
# classifier's 10 ms frames into each of its 20 ms frames, so that one STFT serves both. The fast
# variant of the classifier (`efficient_34k_hop20`, a frame every 20 ms: 0.6 times the time for
# 0.2 points) has no 10 ms frames. Its detector takes the 20 ms frames as they are. Is it the
# same detector (area under the ROC curve 0.992 on held-out clips, 99.7 % of the songs of whole
# recordings behind the gate with 53 % of the windows passed on)?
#
# **Differs from `detector_shared_w16` in:** `BandTCN(hop=640, frame_pool=1)`: the STFT of
# `efficient_34k_hop20`, no averaging of frames. 2,848 parameters.
#
# **Status:** written 2026-12-03, not trained.
#
# Run from the repository root with `python -m experiments.detector_w16_hop20`.
# Training writes to `$STRNADI_WS/runs/detector_w16_hop20/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from experiments.detector_band_tcn_shared_frames import settings  # tables and recipe unchanged
from model.band_tcn import BandTCN
from training.fit import cross_validate

RUN = 'detector_w16_hop20'


# %% Model
def make_model():
    return BandTCN(hop=640, frame_pool=1, width=16)


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
