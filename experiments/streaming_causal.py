# %% [markdown]
# # streaming_causal
#
# The network for live feedback on a phone: every frame decided from the past only.
#
# **Question.** `CausalStrnadNet` has the shape of the reference network, but its convolutions
# and temporal module look only backwards, its noise floor is tracked from the past instead of a
# median over the window, and its pooling is a running one, so there is a class decision after
# every 40 ms frame with no look-ahead (0.000 s; the delay is the frame itself). What does that
# cost on whole 4 s windows, where the standard network sees both sides of every frame?
#
# **Differs from `final_combined` in:** the model (`CausalStrnadNet(head='factorized')`,
# 0.90 M parameters, the same count as the reference). The recipe is unchanged. The class loss
# reaches the last frame only, so this run measures the clip decision; how early the running
# decision becomes right is to be read from `running_logits` afterwards.
#
# **Status:** written 2026-11-29, not trained. If it loses, the first thing to separate is the
# front-end: `CausalStrnadNet(frontend=dict(norm='median'))` puts the (non-causal) median back
# and leaves everything else causal.
#
# Run from the repository root with `python -m experiments.streaming_causal`.
# Training writes to `$STRNADI_WS/runs/streaming_causal/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from model.strnadnet_causal import CausalStrnadNet
from training.fit import cross_validate
from training.settings import TrainSettings

# %% Settings (everything not listed keeps its default from training/settings.py)
RUN = 'streaming_causal'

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
    return CausalStrnadNet(head='factorized')


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
