# %% [markdown]
# # merged_49k_tags_learned_places
#
# The 49 k network with learned class places in its embedding.
#
# **Question.** On the 0.19 M network learned class places cost nothing (96.83 %, one seed) and
# give the best embedding of the three variants (10 nearest neighbours: 96.94 % against 96.75 %
# without places and 96.78 % with fixed ones). Does the 49 k network, whose embedding has 32
# numbers instead of 64, take them as well? If so, the model to ship gets a map that stays in
# place for free.
#
# **Differs from `merged_49k_tags` in:** the model class (`StrnadNetPlaces`) and
# `learned_places_weight=0.5`.
#
# **Status:** trained 2026-12-02, one seed: 96.50 % against 96.96 +- 0.22 % of
# `merged_190k_tags` (three seeds). `docs/SMALLEST_MODEL.md` has the table.
#
# Run from the repository root with `python -m experiments.merged_49k_tags_learned_places`.
# Training writes to `$STRNADI_WS/runs/merged_49k_tags_learned_places/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from model.strnadnet_places import StrnadNetPlaces
from training.fit import cross_validate
from training.settings import TrainSettings

# %% Settings (everything not listed keeps its default from training/settings.py)
RUN = 'merged_49k_tags_learned_places'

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
        widths=(4, 8, 16, 32),
        d=32,
        emb_dim=32,
        head='factorized',
        drop=0.3,
        element_frames=True,
    )


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
