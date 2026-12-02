# %% [markdown]
# # pretrained_convnext_birdset_finetune
#
# ConvNeXt-Base trained on BirdSet XCL (supervised, 9,736 bird species of Xeno-canto, 32 kHz, 88 M
# parameters) fine-tuned end to end, with the shared sequence head on its last feature map.
#
# **Question.** Does a large CNN that already separates thousands of bird species help with dialects
# of one species, compared with StrnadNet from scratch? The price is time resolution: the last
# feature map has 4 frequency positions and one frame per 320 ms (13 frames for 4 s).
#
# **Differs from `final_combined` in:** the model,
# `PretrainedAudioTemporal(encoder='convnext_birdset', head='factorized')` instead of
# `StrnadNet(head='factorized')`, and `backbone_lr_factor=0.1` (the pretrained encoder learns at a
# tenth of the head's rate). Because the model takes the waveform, the trainer's spectrogram
# augmentation does not reach it.
#
# **Status:** written 2026-11-29, not trained.
#
# **Before the first run.** The settings are copied from `final_combined` and are not tuned for an
# encoder of this size. The encoder's learning rate is 0.002 x 0.1 = 2e-4, while fine-tuning recipes
# for such encoders usually use 1e-5 to 1e-4. The trainer runs models that take the waveform in
# float32 (no mixed precision), so a batch of 48 may not fit the GPU; the model's own
# `mixed_precision=True` exists but is untested (no GPU where this was written).
#
# **Licence of the checkpoint:** none stated on the model card
# (`DBD-research-group/ConvNeXT-Base-BirdSet-XCL`, revision `136d36f4`); the BirdSet code repository
# is BSD-3-Clause, and the related AudioProtoPNet checkpoint of the same group is CC-BY-NC-4.0. Ask
# the authors before any use beyond research.
#
# **Verified** (2026-11-29 and 2026-12-02, real pretrained weights, CPU,
# `python -m tests.check_pretrained_audio convnext_birdset`):
# - weights loaded with no parameter missing (only the 9,736-class classifier of the checkpoint is
#   unused);
# - two random 4 s clips give `logits (2, 7)`, `emb (2, 128)`, `att (2, 13)`, `frames (2, 192, 13)`;
#   the frame series into the head is (2, 4096, 13), 320 ms per frame (0.15 s of silence is appended
#   so the stride of 32 does not drop the end of the clip);
# - one backward pass: finite non-zero gradients in 340 of 340 encoder parameter tensors;
# - 87.56 M (encoder) + 1.29 M (head) = 88.85 M parameters; 0.3 s per clip on one CPU thread
#   (about 3 s while the machine was heavily loaded);
# - the mel picture computed inside the model differs from the recipe of the model card (torchaudio)
#   by at most 1.4e-4;
# - a clip delayed by one frame gives the same series one frame later (relative difference 0.12,
#   against 1.08 for the series left in place), so the last axis is time. Localisation is COARSE: 50
#   ms noise bursts at 0.5 ... 3.5 s moved the series most in the frames centred at 0.48, 0.80,
#   1.44, 2.08, 2.40, 3.04, 3.04 s (largest deviation 0.46 s). With `encoder_stages=3` (twice the
#   frames) the same bursts changed most of the clip's frames, so that option does not sharpen it.
#
# **Needs.** `pip install transformers`; a 0.39 GB download from Hugging Face on first use; the
# tables and the noise bank of `final_combined`.
#
# Run from the repository root with `python -m experiments.pretrained_convnext_birdset_finetune`.
# Training writes to `$STRNADI_WS/runs/pretrained_convnext_birdset_finetune/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from model.pretrained_audio_temporal import PretrainedAudioTemporal
from training.fit import cross_validate
from training.settings import TrainSettings

# %% Settings (everything not listed keeps its default from training/settings.py)
RUN = 'pretrained_convnext_birdset_finetune'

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
    return PretrainedAudioTemporal(encoder='convnext_birdset', head='factorized')


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
