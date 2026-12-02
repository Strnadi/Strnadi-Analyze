# %% [markdown]
# # pretrained_eat_finetune
#
# EAT-base (Efficient Audio Transformer, self-supervised on AudioSet for 30 epochs, 90 M parameters)
# fine-tuned end to end, with the shared sequence head on its patch grid.
#
# **Question.** Does a transformer pretrained on general audio without labels (EAT: masked
# prediction of a teacher's features) beat StrnadNet from scratch under the combined recipe? Its 16
# x 16 patches leave 8 frequency positions and one frame per 80 ms of our clip at half speed.
#
# **Differs from `final_combined` in:** the model, `PretrainedAudioTemporal(encoder='eat',
# rate='half_speed', head='factorized')` instead of `StrnadNet(head='factorized')`, and
# `backbone_lr_factor=0.1` (the pretrained encoder learns at a tenth of the head's rate). Because
# the model takes the waveform, the trainer's spectrogram augmentation does not reach it. The
# encoder was trained at 16 kHz and gets the clip at half speed (`rate='half_speed'`: the 32 kHz
# samples are read as 16 kHz, so nothing above 8 kHz is lost; `rate='resample'` is the alternative).
#
# **Status:** written 2026-11-29, not trained.
#
# **Before the first run.** The settings are copied from `final_combined` and are not tuned for an
# encoder of this size. The encoder's learning rate is 0.002 x 0.1 = 2e-4, while fine-tuning recipes
# for such encoders usually use 1e-5 to 1e-4. The trainer runs models that take the waveform in
# float32 (no mixed precision), so a batch of 48 may not fit the GPU; the model's own
# `mixed_precision=True` exists but is untested (no GPU where this was written).
#
# **Licence of the checkpoint:** MIT (`worstchan/EAT-base_epoch30_pretrain`, revision `6eb95936`).
#
# **Verified** (2026-11-29 and 2026-12-02, real pretrained weights, CPU,
# `python -m tests.check_pretrained_audio eat`):
# - weights loaded with no parameter missing and none unused. `from_pretrained` of transformers 5.24
#   fails on this repository's code (`'EATModel' object has no attribute 'all_tied_weights_keys'`),
#   so the module builds the model from the repository's code and loads `model.safetensors` itself;
# - two random 4 s clips give `logits (2, 7)`, `emb (2, 128)`, `att (2, 50)`, `frames (2, 192, 50)`;
#   the frame series into the head is (2, 6144, 50), 80 ms per frame (`rate='resample'`: 25 frames);
# - one backward pass: finite non-zero gradients in 149 of 149 trainable encoder parameter tensors
#   (the fixed position embedding is the 150th);
# - 89.97 M (encoder, 4.72 M of it the fixed position table) + 1.68 M (head) = 91.65 M parameters;
#   0.7 s per clip on one CPU thread (about 6 s while the machine was heavily loaded);
# - the fbank computed inside the model differs from the recipe of the model card (torchaudio Kaldi
#   fbank, zero-padded) by at most 3.2e-4;
# - noise bursts at 0.5 ... 3.5 s change the frame series at the matching times (correlation 1.000,
#   largest deviation 0.04 s). A delayed clip does NOT simply give a delayed series (relative
#   difference 0.52 against 0.58 in place): EAT writes the absolute position into every token.
#
# **Needs.** `pip install transformers timm` (loading runs the Python code stored in the Hugging
# Face repository, pinned to the revision that was read); a 0.36 GB download on first use; the
# tables and the noise bank of `final_combined`.
#
# Run from the repository root with `python -m experiments.pretrained_eat_finetune`.
# Training writes to `$STRNADI_WS/runs/pretrained_eat_finetune/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from model.pretrained_audio_temporal import PretrainedAudioTemporal
from training.fit import cross_validate
from training.settings import TrainSettings

# %% Settings (everything not listed keeps its default from training/settings.py)
RUN = 'pretrained_eat_finetune'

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
    backbone_lr_factor=0.1,  # the pretrained encoder learns at a tenth of this rate
    # waveform augmentation
    noise_probability=0.5,
    snr_reference='ending',
    snr_db_range=(6.0, 26.0),
    splice_probability=0.3,
    treble_cut_probability=0.25,
)


# %% Model
def make_model():
    return PretrainedAudioTemporal(encoder='eat', rate='half_speed', head='factorized')


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
