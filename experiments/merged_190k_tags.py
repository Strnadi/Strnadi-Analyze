# %% [markdown]
# # merged_190k_tags
#
# First step of the merged model: the smallest network with the tuned combined recipe, plus the
# per-frame element tags.
#
# **Question.** The per-frame tags cost the classifier nothing on the 0.9 M network with the
# reference optimisation settings (`element_frames_from_tones`: 96.8 %, +0.06 points against the
# combined recipe). They were never trained on the 0.19 M network (frame series 64 wide instead
# of 160) nor with the tuned settings. Does the small network keep its accuracy
# (`final_combined_190k_tuned`: 96.91 +- 0.15 %, 105-115 errors of 3,597), and are its tags as
# good (terminal onset within 0.1 s of the ornithologists' time for 96 % of the held-out focal
# songs, right number of terminal elements for 95 %)?
#
# This run exists so that a loss of accuracy in `merged_190k_tags_fixed_directions` can be
# attributed: tags first, the fixed class directions second.
#
# **Differs from `final_combined_190k_tuned` in:** `StrnadNet(element_frames=True)`, the table
# `data/element_spans_from_tones.csv` with 15 % of the draws (taken from the weak songs, as in
# `element_frames_from_tones`) and `element_loss_weight=1.0`.
#
# **Status:** written 2026-11-29, not trained. Three seeds (`STRNADI_SEED=0|1|2`), then
# `python -m evaluation.element_frames merged_190k_tags` and the paired bootstrap over recordings
# against the three seeds of `final_combined_190k_tuned`.
#
# Run from the repository root with `python -m experiments.merged_190k_tags`.
# Training writes to `$STRNADI_WS/runs/merged_190k_tags/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from model.strnadnet import StrnadNet
from training.fit import cross_validate
from training.settings import TrainSettings

# %% Settings (everything not listed keeps its default from training/settings.py)
RUN = 'merged_190k_tags'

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
    # optimisation (the hyper-parameter search winner, as in `final_combined_190k_tuned`)
    epochs=40,
    samples_per_epoch=6144,
    batch_size=96,
    learning_rate=0.005,
    weight_decay=0.1,
    ema_decay=0.995,
    early_stopping_patience=8,
    # waveform augmentation (the combined recipe)
    noise_probability=0.5,
    snr_reference='ending',
    snr_db_range=(6.0, 26.0),
    speed_jitter=0.04,
    splice_probability=0.3,
    treble_cut_probability=0.25,
    # auxiliary losses
    element_loss_weight=1.0,
)


# %% Model
def make_model():
    return StrnadNet(
        widths=(8, 16, 32, 64),
        d=64,
        emb_dim=64,
        head='factorized',
        drop=0.3,
        element_frames=True,
    )


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
