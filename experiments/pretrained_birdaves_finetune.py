# %% [markdown]
# # pretrained_birdaves_finetune
#
# BirdAVES-biox-base (Earth Species Project: HuBERT base trained without labels on animal sound and
# Xeno-canto, 94 M parameters) fine-tuned end to end, with the shared sequence head on its frame
# series.
#
# **Question.** BirdAVES reads the raw waveform (no spectrogram) and returns one frame per 20 ms, 10
# ms of our clip at half speed: the finest time axis of the pretrained encoders. Does a waveform
# model pretrained on bird sound beat StrnadNet from scratch on dialects? The older AVES-bio is the
# same architecture; BirdAVES is the base-size model trained on birds.
#
# **Differs from `final_combined` in:** the model, `PretrainedAudioTemporal(encoder='birdaves',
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
# **Licence of the checkpoint:** none stated for the weights (`birdaves-biox-base.torchaudio.pt` on
# the Earth Species Project's public storage, linked from the README of
# github.com/earthspecies/aves); the AVES code repository is MIT. Ask the authors before any use
# beyond research.
#
# **Verified** (2026-11-29 and 2026-12-02, real pretrained weights, CPU,
# `python -m tests.check_pretrained_audio birdaves`):
# - weights loaded with no parameter missing and none unused (into
#   `torchaudio.models.wav2vec2_model` built from the published configuration);
# - two random 4 s clips give `logits (2, 7)`, `emb (2, 128)`, `att (2, 399)`, `frames (2, 192,
#   399)`; the frame series into the head is (2, 768, 399), 10 ms per frame (`rate='resample'`: 199
#   frames);
# - one backward pass: finite non-zero gradients in 210 of 210 encoder parameter tensors (the
#   encoder has a 5 % layer drop in training mode, which can leave one layer without gradient in a
#   pass);
# - 94.37 M (encoder) + 0.65 M (head) = 95.02 M parameters; 1.3 s per clip on one CPU thread
#   (about 9 s while the machine was heavily loaded);
# - there is no preprocessing to compare: the encoder is fed the waveform unchanged, as in the
#   reference code;
# - noise bursts at 0.5 ... 3.5 s change the frame series at the matching times (correlation 1.000,
#   largest deviation 0.02 s).
#
# **Needs.** `pip install torchaudio`; a 0.36 GB download on first use, into torch's own cache
# (`~/.cache/torch/hub/checkpoints`), not the Hugging Face one; the tables and the noise bank of
# `final_combined`.
#
# Run from the repository root with `python -m experiments.pretrained_birdaves_finetune`.
# Training writes to `$STRNADI_WS/runs/pretrained_birdaves_finetune/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from model.pretrained_audio_temporal import PretrainedAudioTemporal
from training.fit import cross_validate
from training.settings import TrainSettings

# %% Settings (everything not listed keeps its default from training/settings.py)
RUN = 'pretrained_birdaves_finetune'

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
    return PretrainedAudioTemporal(encoder='birdaves', rate='half_speed', head='factorized')


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
