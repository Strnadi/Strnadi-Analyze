# %% [markdown]
# # mean_teacher_sed
#
# Mean-teacher consistency on unlabelled songs, with the per-frame song activity trained along:
# the standard recipe of sound-event detection (DCASE task 4 baseline).
#
# **Question.** FixMatch on the unlabelled songs gave nothing (`history_fixmatch_unlabelled`:
# -0.001 macro-F1). It trains on the teacher's hard label, and only on the songs where the
# teacher is confident. The mean teacher (Tarvainen & Valpola 2017) uses every unlabelled song
# and the whole prediction: the student, given the strongly augmented view, is pulled towards
# what the average of its own past weights predicts for the weak view, by the mean squared error
# between the class probabilities and between the per-frame song activity. With the strong frame
# loss on the rows that carry a song span and the weak clip labels on the rest, this is the
# recipe the sound-event-detection baselines are built on. The caveat written under the FixMatch
# result holds here as well: the teacher is the model itself, so it can only make the model
# agree with itself across augmentations. Does that raise the accuracy over `final_combined` by
# more than the spread of three seeds, and does the per-frame song activity get sharper (the
# output used to find songs in a recording)?
#
# **Differs from `final_combined` in:** `unlabelled_table='data/unlabeled_v4.csv'` (75,427 songs
# nobody labelled: the pool FixMatch used, in its current version), `mean_teacher_weight=2.0`
# ramped up over 5 epochs, `fixmatch_weight=0.0` (the unlabelled songs are used by the mean
# teacher only) and `frame_loss_weight=1.0`. The consistency weight is the DCASE baseline's, not
# tuned here. Every step runs the network on a second batch of the same size: about twice the
# compute of `final_combined`.
#
# **To be confirmed by the owner before training.** The rule of this project is "no distillation
# from another model". The teacher here is not another model: it is the exponential moving
# average of this model's own weights during this training, the copy the trainer already
# maintains, evaluates and saves (`training/ema.py`; FixMatch used the same copy to label). No
# other network, checkpoint or pretrained weight takes part. It is still a teacher-student
# loss, so whether it is within the rule is the owner's decision, not this script's.
#
# **Status:** written 2026-11-29, not trained. The loss and the trainer path are checked on
# synthetic data only (`tests/test_training.py`).
#
# **Needs.** `data/unlabeled_v4.csv` (`processing/build_unlabeled.py`). The frame loss has
# targets only on rows with the columns `song_t0` / `song_t1` (tables written by
# `processing/build_weak_set.py`; the research session's `weak_v5.csv` has none) and on "None"
# clips; rows without them are ignored by it.
#
# Run from the repository root with `python -m experiments.mean_teacher_sed`.
# Training writes to `$STRNADI_WS/runs/mean_teacher_sed/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from model.strnadnet import StrnadNet
from training.fit import cross_validate
from training.settings import TrainSettings

# %% Settings (everything not listed keeps its default from training/settings.py)
RUN = 'mean_teacher_sed'

settings = TrainSettings(
    # data
    labelled_table='data/clips_audited.csv',
    extra_tables={
        'data/weak_v5.csv': 0.35,
        'data/cf_v4.csv': 0.08,
        'data/vizann_v1.csv': 0.07,
    },
    unlabelled_table='data/unlabeled_v4.csv',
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
    frame_loss_weight=1.0,
    mean_teacher_weight=2.0,
    mean_teacher_rampup_epochs=5,
    fixmatch_weight=0.0,
)


# %% Model
def make_model():
    return StrnadNet(head='factorized')


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
