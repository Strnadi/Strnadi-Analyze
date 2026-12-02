# %% [markdown]
# # pretrained_bird_mae_finetune
#
# Bird-MAE-Base (ViT-B masked autoencoder pretrained on bird recordings at 32 kHz, 85 M parameters)
# fine-tuned end to end, with the shared sequence head on its patch grid.
#
# **Question.** Does self-supervised pretraining on bird sound itself (BirdSet / Xeno-canto, masked
# autoencoder) give a better starting point for dialects than training StrnadNet from scratch?
# Bird-MAE works at our 32 kHz, so the whole song band is seen at its true pitch; its patches leave
# 8 frequency positions and one frame per 160 ms.
#
# **Differs from `final_combined` in:** the model, `PretrainedAudioTemporal(encoder='bird_mae',
# head='factorized')` instead of `StrnadNet(head='factorized')`, and `backbone_lr_factor=0.1` (the
# pretrained encoder learns at a tenth of the head's rate). Because the model takes the waveform,
# the trainer's spectrogram augmentation does not reach it.
#
# **Status:** written 2026-11-29, not trained.
#
# **Before the first run.** The settings are copied from `final_combined` and are not tuned for an
# encoder of this size. The encoder's learning rate is 0.002 x 0.1 = 2e-4, while fine-tuning recipes
# for such encoders usually use 1e-5 to 1e-4. The trainer runs models that take the waveform in
# float32 (no mixed precision), so a batch of 48 may not fit the GPU; the model's own
# `mixed_precision=True` exists but is untested (no GPU where this was written).
#
# **Licence of the checkpoint:** none stated: neither the model card
# (`DBD-research-group/Bird-MAE-Base`, revision `6cc416d1`) nor the authors' GitHub repository
# carries a licence, so ask the authors before any use beyond research. The card also warns: "There
# might be some error in the models, we have to check it."
#
# **Verified** (2026-11-29 and 2026-12-02, real pretrained weights, CPU,
# `python -m tests.check_pretrained_audio bird_mae`):
# - weights loaded with no parameter missing and none unused. `from_pretrained` of transformers 5.24
#   fails on this repository's code (`'BirdMAEModel' object has no attribute
#   'all_tied_weights_keys'`), so the module builds the model from the repository's code and loads
#   `model.safetensors` itself;
# - two random 4 s clips give `logits (2, 7)`, `emb (2, 128)`, `att (2, 25)`, `frames (2, 192, 25)`;
#   the frame series into the head is (2, 6144, 25), 160 ms per frame;
# - one backward pass: finite non-zero gradients in 149 of 149 trainable encoder parameter tensors
#   (the fixed position embedding is the 150th);
# - 85.45 M (encoder, 0.20 M of it the fixed position table) + 1.68 M (head) = 87.13 M parameters;
#   0.3 s per clip on one CPU thread (2.3 s while the machine was heavily loaded);
# - the fbank computed inside the model differs from `BirdMAEFeatureExtractor` by at most 1.4e-4
#   (float32 rounding), and on a full 5.12 s spectrogram our re-implementation of the forward pass
#   (needed because the original insists on 512 frames and returns one pooled vector) reproduces the
#   output of the last transformer block of the unmodified model exactly (difference 0.0);
# - noise bursts at 0.5 ... 3.5 s change the frame series at the matching times (correlation 1.000,
#   largest deviation 0.06 s).
#
# **Needs.** `pip install transformers` (loading runs the Python code stored in the Hugging Face
# repository, pinned to the revision that was read); a 0.34 GB download on first use; the tables and
# the noise bank of `final_combined`.
#
# Run from the repository root with `python -m experiments.pretrained_bird_mae_finetune`.
# Training writes to `$STRNADI_WS/runs/pretrained_bird_mae_finetune/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from model.pretrained_audio_temporal import PretrainedAudioTemporal
from training.fit import cross_validate
from training.settings import TrainSettings

# %% Settings (everything not listed keeps its default from training/settings.py)
RUN = 'pretrained_bird_mae_finetune'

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
    return PretrainedAudioTemporal(encoder='bird_mae', head='factorized')


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
