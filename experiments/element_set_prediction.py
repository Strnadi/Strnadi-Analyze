# %% [markdown]
# # element_set_prediction
#
# The elements of a song as a set: every element one answer with a name, a start and an end.
#
# **Question.** The per-frame tags (`element_frames_from_tones`) give every 40 ms frame a name; the
# elements are then cut out of the tag sequence by rule: which gaps are closed, and at which
# probability level a boundary is put (`losses.element_ctc.decode_frame_tags`,
# `refine_boundaries`, levels chosen on annotated songs). Here the network gives the elements
# directly, as in the DETR object detector: a small transformer decoder with 8 learned queries
# reads StrnadNet's frame series, and every query answers with an element name (or "no element")
# and a box, centre and length in the window. Queries and true spans are paired with the
# Hungarian algorithm, then trained with cross-entropy on the name and L1 + overlap on the span
# (`losses/element_set.py`). The spans are the same ones the tags were trained on
# (`data/element_spans_from_tones.csv`, built from the clip label and the spectrogram). Are the
# starts and ends closer to the ornithologists' times than those of the tags, without the
# decoding rules, is the class read from the set as accurate, and does the class head keep the
# accuracy of `final_combined`?
#
# **Differs from `final_combined` in:** the model `ElementSetStrnadNet` (StrnadNet plus the set
# decoder, +0.15 M parameters), the table `data/element_spans_from_tones.csv` with 15 % of the
# draws (the share taken from `data/weak_v5.csv`, as in `element_frames_from_tones`) and
# `element_set_loss_weight=1.0`. The loss weight and the decoder size are first guesses, not
# tuned.
#
# **Status:** written 2026-11-29, not trained. The loss and the trainer path are checked on
# synthetic data only (`tests/test_training.py`). To score a trained run against the expert
# timing, give `evaluation/element_frames.py` the decoder of this model in place of its own:
# `model.strnadnet_element_set.runs_of` has the arguments and the result of
# `evaluation.element_frames.runs_of`.
#
# **Needs.** `data/element_spans_from_tones.csv` (`processing/build_element_spans_from_tones.py`).
#
# Run from the repository root with `python -m experiments.element_set_prediction`.
# Training writes to `$STRNADI_WS/runs/element_set_prediction/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from model.strnadnet_element_set import ElementSetStrnadNet
from training.fit import cross_validate
from training.settings import TrainSettings

# %% Settings (everything not listed keeps its default from training/settings.py)
RUN = 'element_set_prediction'

settings = TrainSettings(
    # data
    labelled_table='data/clips_audited.csv',
    extra_tables={
        'data/element_spans_from_tones.csv': 0.15,
        'data/weak_v5.csv': 0.25,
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
    snr_reference='ending',
    snr_db_range=(6.0, 26.0),
    splice_probability=0.3,
    treble_cut_probability=0.25,
    # auxiliary losses
    element_set_loss_weight=1.0,
)


# %% Model
def make_model():
    return ElementSetStrnadNet(head='factorized', n_queries=8)


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
