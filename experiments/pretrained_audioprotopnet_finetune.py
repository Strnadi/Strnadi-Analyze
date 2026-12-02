# %% [markdown]
# # pretrained_audioprotopnet_finetune
#
# The ConvNeXt-Base backbone of AudioProtoPNet-20 (trained on BirdSet XCL with a prototype
# classifier, 32 kHz, 88 M parameters) fine-tuned end to end, with the shared sequence head on its
# last feature map.
#
# **Question.** AudioProtoPNet's backbone was trained so that single positions of its feature map
# match prototypes of bird vocalisations, on a finer spectrogram (256 mel bins, 8 ms hop) than the
# plain BirdSet ConvNeXt. Are such features a better start for dialects than StrnadNet from scratch?
# The last feature map has 8 frequency positions and one frame per 256 ms (16 frames for 4 s).
#
# **Differs from `final_combined` in:** the model,
# `PretrainedAudioTemporal(encoder='audioprotopnet', head='factorized')` instead of
# `StrnadNet(head='factorized')`, and `backbone_lr_factor=0.1` (the pretrained encoder learns at a
# tenth of the head's rate). Because the model takes the waveform, the trainer's spectrogram
# augmentation does not reach it. Only the backbone is used: the prototype layer (20 prototypes for
# each of 9,736 species, 199 M parameters, 194,720 output channels) is the classifier of the
# original task and too wide to serve as a feature map.
#
# **Status:** written 2026-11-29, not trained.
#
# **Before the first run.** The settings are copied from `final_combined` and are not tuned for an
# encoder of this size. The encoder's learning rate is 0.002 x 0.1 = 2e-4, while fine-tuning recipes
# for such encoders usually use 1e-5 to 1e-4. The trainer runs models that take the waveform in
# float32 (no mixed precision), so a batch of 48 may not fit the GPU; the model's own
# `mixed_precision=True` exists but is untested (no GPU where this was written).
#
# **Licence of the checkpoint:** CC-BY-NC-4.0, non-commercial
# (`DBD-research-group/AudioProtoPNet-20-BirdSet-XCL`, revision `128ce477`).
#
# **Verified** (2026-11-29 and 2026-12-02, real pretrained weights, CPU,
# `python -m tests.check_pretrained_audio audioprotopnet`):
# - the backbone's weights loaded with no parameter missing; unused in the checkpoint are the three
#   tensors of the prototype head (`head.prototype_vectors`, `head.last_layer.weight`,
#   `head.last_layer.bias`). The backbone is built as a plain `transformers` ConvNeXt, so none of
#   the repository's own Python code is run;
# - two random 4 s clips give `logits (2, 7)`, `emb (2, 128)`, `att (2, 16)`, `frames (2, 192, 16)`;
#   the frame series into the head is (2, 8192, 16), 256 ms per frame (0.09 s of silence is appended
#   so the stride of 32 does not drop the end of the clip);
# - one backward pass: finite non-zero gradients in 340 of 340 encoder parameter tensors;
# - 87.56 M (encoder) + 2.07 M (head) = 89.63 M parameters; 0.8 s per clip on one CPU thread
#   (6-7 s while the machine was heavily loaded);
# - the mel picture computed inside the model differs from `AudioProtoNetFeatureExtractor` by at
#   most 9.0e-5;
# - a clip delayed by two frames gives the same series two frames later (relative difference 0.35,
#   against 0.92 for the series left in place), so the last axis is time. Localisation is COARSE: 50
#   ms noise bursts at 0.5 ... 3.5 s moved the series most in the frames centred at 1.15, 0.90,
#   0.90, 1.66, 2.69, 3.20, 3.20 s (largest deviation 0.65 s).
#
# **Needs.** `pip install transformers`; a 1.15 GB download from Hugging Face on first use (the file
# includes the unused prototype layer); the tables and the noise bank of `final_combined`.
#
# Run from the repository root with `python -m experiments.pretrained_audioprotopnet_finetune`.
# Training writes to `$STRNADI_WS/runs/pretrained_audioprotopnet_finetune/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from model.pretrained_audio_temporal import PretrainedAudioTemporal
from training.fit import cross_validate
from training.settings import TrainSettings

# %% Settings (everything not listed keeps its default from training/settings.py)
RUN = 'pretrained_audioprotopnet_finetune'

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
    return PretrainedAudioTemporal(encoder='audioprotopnet', head='factorized')


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
