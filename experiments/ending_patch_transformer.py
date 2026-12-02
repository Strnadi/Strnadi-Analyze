# %% [markdown]
# # ending_patch_transformer
#
# The detect-then-zoom network with a transformer on fine patches of the song-ending crop.
#
# **Question.** `ending_zoom` reads the 1.8 s around the end of the song at 27 Hz / 5 ms with a
# CNN. The dialect is a relation between two short elements (which whistle is higher, which
# element comes second), and a convolution only sees both through a growing local window. Does a
# small transformer on tall-thin patches of the same crop (4 bins x 2 frames = 109 Hz x 10 ms,
# 64 x 180 tokens, attention along time and along frequency, positions that keep absolute
# frequency) lower the dialect confusions and the missed faint endings, next to the same
# convolutional coarse branch?
#
# **Differs from `final_combined` in:** the model (`EndingPatchTransformer`, 1.03 M parameters,
# 2.7 G multiply-adds per window against 1.1 G: a coarse StrnadNet with stage widths
# 16, 32, 64, 96 plus the transformer on the crop). It takes the waveform itself, so the trainer
# applies no spectrogram masking. The recipe is unchanged.
#
# **Status:** written 2026-11-29, not trained. The transformer starts from random weights;
# initialisation from a pretrained audio transformer is not implemented. The existing
# `ending_zoom` run had the ending-referenced noise but not the treble-cut counterfactuals, so
# this run compares cleanly with `final_combined` only; transformer against zoom CNN needs
# `ending_zoom` on this recipe as well.
#
# Run from the repository root with `python -m experiments.ending_patch_transformer`.
# Training writes to `$STRNADI_WS/runs/ending_patch_transformer/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from model.ending_patch_transformer import EndingPatchTransformer
from training.fit import cross_validate
from training.settings import TrainSettings

# %% Settings (everything not listed keeps its default from training/settings.py)
RUN = 'ending_patch_transformer'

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
    return EndingPatchTransformer()


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
