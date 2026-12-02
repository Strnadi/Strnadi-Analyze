# %% [markdown]
# # pretrained_beats_finetune
#
# BEATs as released by the Earth Species Project (esp-aves2-sl-beats-all: BEATs pretrained on
# AudioSet, then trained with labels on bioacoustic recordings and AudioSet; 90 M parameters)
# fine-tuned end to end, with the shared sequence head on its patch grid.
#
# **Question.** Does a BEATs encoder that was post-trained on animal sound (Xeno-canto, iNaturalist,
# Watkins, Animal Sound Archive) give a better start for dialects than StrnadNet from scratch? Its
# 16 x 16 patches leave 8 frequency positions and one frame per 80 ms of our clip at half speed.
# Microsoft's own BEATs checkpoints are offered only through OneDrive share links (a scripted
# request from the machine this was written on got HTTP 403); this one downloads from Hugging Face.
#
# **Differs from `final_combined` in:** the model, `PretrainedAudioTemporal(encoder='beats',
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
# **Licence of the checkpoint:** CC-BY-NC-SA-4.0, non-commercial and share-alike
# (`EarthSpeciesProject/esp-aves2-sl-beats-all`, revision `054a6466`). The BEATs code (Microsoft,
# inside the `avex` package) is MIT.
#
# **Verified** (2026-11-29 and 2026-12-02, real pretrained weights, CPU,
# `python -m tests.check_pretrained_audio beats`):
# - weights loaded: every learned parameter of the encoder is in the checkpoint (reported missing
#   are only the two constant buffers of the spectrogram, `fbank.window` and `fbank.mel_fb`); unused
#   is the 12,806-class head of the supervised post-training (`classifier.weight`,
#   `classifier.bias`);
# - two random 4 s clips give `logits (2, 7)`, `emb (2, 128)`, `att (2, 50)`, `frames (2, 192, 50)`;
#   the frame series into the head is (2, 6144, 50), 80 ms per frame (`rate='resample'`: 25 frames);
# - one backward pass: finite gradients; non-zero in 239 of 239 encoder parameter tensors, or in 220
#   when the encoder's layer drop (5 %, active in training mode) skips one of the 12 layers in that
#   pass;
# - 90.31 M (encoder) + 1.68 M (head) = 91.99 M parameters; 1.0 s per clip on one CPU thread
#   (7-8 s while the machine was heavily loaded);
# - the fbank the encoder computes itself equals torchaudio's Kaldi fbank with the original BEATs
#   recipe exactly (difference 0.0);
# - noise bursts at 0.5 ... 3.5 s change the frame series at the matching times (correlation 1.000,
#   largest deviation 0.04 s).
#
# **Needs.** `pip install avex` (Python 3.11 or newer; next to the PyTorch CPU wheel index uv needs
# `--index-strategy unsafe-best-match`, because that index carries an old tqdm); a 0.40 GB download
# from Hugging Face on first use; the tables and the noise bank of `final_combined`.
#
# Run from the repository root with `python -m experiments.pretrained_beats_finetune`.
# Training writes to `$STRNADI_WS/runs/pretrained_beats_finetune/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from model.pretrained_audio_temporal import PretrainedAudioTemporal
from training.fit import cross_validate
from training.settings import TrainSettings

# %% Settings (everything not listed keeps its default from training/settings.py)
RUN = 'pretrained_beats_finetune'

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
    return PretrainedAudioTemporal(encoder='beats', rate='half_speed', head='factorized')


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
