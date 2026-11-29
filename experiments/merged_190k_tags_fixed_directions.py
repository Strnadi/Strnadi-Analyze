# %% [markdown]
# # merged_190k_tags_fixed_directions
#
# The merged model: everything that was measured to help or to cost nothing, in one network of
# 0.19 M parameters.
#
# **Question.** Each of these was tried alone, never together:
#
# - the combined recipe (noise level set by the song ending, treble-cut counterfactuals):
#   +0.59 points over the reference, three seeds;
# - the tuned optimisation settings: +0.28 points on top, three seeds; with them the 0.19 M
#   network equals the 0.9 M one (`final_combined_190k_tuned`: 96.91 +- 0.15 %);
# - per-frame element tags (`element_frames_from_tones`): no cost, element onsets to 0.016 s;
# - fixed class directions for the embedding (`embedding_fixed_prototypes`): no cost (-0.14
#   points, two seeds), and a 2-D map that stays in place across retrainings.
#
# One 4 s window then gives the class, the temporal attention (used to find songs in a
# recording), the embedding with its place on the fixed map, and every element with its start
# and end. Do the three losses get along in a network this small: is the accuracy still that of
# `final_combined_190k_tuned`, are the tags as good as on the 0.9 M network, and is the map as
# stable (median distance of the same clip between two trainings 0.042)?
#
# Left out on purpose, by measurement: frequency-dynamic convolutions, a GRU and the ending zoom
# (no gain, about twice the compute), the CTC token output (-0.75 points; the tags replace it),
# the flat and the cosine-margin class heads (both worse than the factorised head).
#
# **Differs from `merged_190k_tags` in:** `prototype_loss_weight=0.5`.
# **Differs from `final_combined_190k_tuned` in:** `StrnadNet(element_frames=True)`, the table
# `data/element_spans_from_tones.csv` with 15 % of the draws, `element_loss_weight=1.0` and
# `prototype_loss_weight=0.5`. The loss weights are those of the single-addition experiments;
# they were not tuned together.
#
# **Status:** written 2026-11-29, not trained. Three seeds (`STRNADI_SEED=0|1|2`), then
#
#     python -m evaluation.element_frames merged_190k_tags_fixed_directions
#     python -m evaluation.embedding_stability merged_190k_tags_fixed_directions merged_190k_tags_fixed_directions_s1
#
# and the paired bootstrap over recordings against the three seeds of `final_combined_190k_tuned`
# (accept if not worse than about -0.3 points). If it is worse, `merged_190k_tags` says whether
# the tags or the fixed directions are the cause.
#
# Run from the repository root with `python -m experiments.merged_190k_tags_fixed_directions`.
# Training writes to `$STRNADI_WS/runs/merged_190k_tags_fixed_directions/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from model.strnadnet import StrnadNet
from training.fit import cross_validate
from training.settings import TrainSettings

# %% Settings (everything not listed keeps its default from training/settings.py)
RUN = 'merged_190k_tags_fixed_directions'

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
    prototype_loss_weight=0.5,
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
