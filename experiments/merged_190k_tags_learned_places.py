# %% [markdown]
# # merged_190k_tags_learned_places
#
# The merged 0.19 M model with class places in the embedding that are LEARNED and only kept
# apart, instead of fixed.
#
# **Question.** `merged_190k_tags_fixed_directions` pulls every class towards a direction that is
# a constant of the code: 96.73 +- 0.22 % against 96.96 +- 0.22 % without (-0.19 points
# [-0.46, +0.09], three seeds). The fixed directions are orthogonal by decree, so the embedding
# may not say that BhBl and BlBh are more alike than BhBl and "None". Here the class places are
# parameters (`model/strnadnet_places.py`, `losses/learned_places.py`): they start at the fixed
# directions, move with the data, and a penalty keeps every pair at least 60 degrees apart. Is
# the small cost gone, and how far do the places move between two seeds (after the rotation of
# `losses.learned_places.align`, and on the 2-D read-out `place_coordinates`)?
#
# **Differs from `merged_190k_tags_fixed_directions` in:** the model class (`StrnadNetPlaces`),
# `learned_places_weight=0.5` instead of `prototype_loss_weight=0.5`.
#
# **Status:** trained on Modal 2026-12-02, one seed: 96.83 % against 96.96 +- 0.22 % of
# `merged_190k_tags` (three seeds). `docs/SMALLEST_MODEL.md` has the table.
#
# Run from the repository root with `python -m experiments.merged_190k_tags_learned_places`.
# Training writes to `$STRNADI_WS/runs/merged_190k_tags_learned_places/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from model.strnadnet_places import StrnadNetPlaces
from training.fit import cross_validate
from training.settings import TrainSettings

# %% Settings (everything not listed keeps its default from training/settings.py)
RUN = 'merged_190k_tags_learned_places'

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
    learned_places_weight=0.5,
)


# %% Model
def make_model():
    return StrnadNetPlaces(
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
