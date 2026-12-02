# %% [markdown]
# # head_relational
#
# The dialect read from the last two elements of the song and the difference between them.
#
# **Question.** A dialect is an ordered pair of terminal elements, but the clip embedding the
# head reads is a pooled summary of all frames. `RelationalStrnadNet` keeps the factorised
# output and takes only the dialect factor from two attention pools on the frame series: one for
# the last terminal element, one that a soft mask allows to look only earlier, and an MLP on
# [last, previous, previous - last]. Does stating the comparison explicitly lower the dialect
# confusions (BhBl / BlBh above all), and do the two attention maps land on the two elements
# without ever being told where they are?
#
# **Differs from `final_combined` in:** the model (`RelationalStrnadNet`, 0.96 M parameters:
# the same body, p(song) and p(complete) from the clip embedding as before, q(dialect) from the
# relational head). The recipe is unchanged; the weak-label loss uses the same three factors.
#
# **Status:** written 2026-11-29, not trained.
#
# Run from the repository root with `python -m experiments.head_relational`.
# Training writes to `$STRNADI_WS/runs/head_relational/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from model.strnadnet_relational import RelationalStrnadNet
from training.fit import cross_validate
from training.settings import TrainSettings

# %% Settings (everything not listed keeps its default from training/settings.py)
RUN = 'head_relational'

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
    snr_reference='ending',
    snr_db_range=(6.0, 26.0),
    splice_probability=0.3,
    treble_cut_probability=0.25,
)


# %% Model
def make_model():
    return RelationalStrnadNet()


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
