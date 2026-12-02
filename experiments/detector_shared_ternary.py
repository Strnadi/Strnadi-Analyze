# %% [markdown]
# # detector_shared_ternary
#
# The shared-frame song detector made smaller: ternary weights.
#
# **Question.** The detector of `detector_band_tcn_shared_frames` has 7,968 parameters. Its job
# is only "is a Yellowhammer singing in this window?", and it gates the classifier, so what
# counts is how many annotated songs survive the gate and how many windows it passes
# (`evaluation/detector_gate.py`), not its accuracy on clips. How much smaller can it be?
#
# **Differs from `detector_band_tcn_shared_frames` in:** `BandTCN(ternary='bitnet')`: 7,968 parameters, each -a, 0 or +a (1.58 bits).
#
# **Status:** trained on Modal 2026-12-02, one seed: area under the ROC curve 0.979 on the held-out
# clips. `docs/SMALLEST_MODEL.md` has the table.
#
# Run from the repository root with `python -m experiments.detector_shared_ternary`.
# Training writes to `$STRNADI_WS/runs/detector_shared_ternary/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from experiments.detector_band_tcn_shared_frames import settings  # tables and recipe unchanged
from model.band_tcn import BandTCN
from training.fit import cross_validate

RUN = 'detector_shared_ternary'


# %% Model
def make_model():
    return BandTCN(hop=320, frame_pool=2, ternary='bitnet')


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
