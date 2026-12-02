# %% [markdown]
# # pretrained_ast_finetune
#
# AST (Audio Spectrogram Transformer: ViT-B fine-tuned on AudioSet, 86 M parameters) fine-tuned end
# to end, with the shared sequence head on its patch grid.
#
# **Question.** Does a transformer pretrained on general audio (AudioSet, supervised), fine-tuned on
# our clips, beat the from-scratch StrnadNet under the combined recipe? AST keeps 12 frequency
# positions and one frame per 50 ms of the clip, so the pitch and the order of the ending reach the
# head.
#
# **Differs from `final_combined` in:** the model, `PretrainedAudioTemporal(encoder='ast',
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
# **Licence of the checkpoint:** BSD-3-Clause (`MIT/ast-finetuned-audioset-10-10-0.4593`, revision
# `f826b80d`).
#
# **Verified** (2026-11-29 and 2026-12-02, real pretrained weights, CPU,
# `python -m tests.check_pretrained_audio ast`):
# - weights loaded with no parameter missing (only the 527-class AudioSet classifier of the
#   checkpoint is unused);
# - two random 4 s clips give `logits (2, 7)`, `emb (2, 128)`, `att (2, 79)`, `frames (2, 192, 79)`;
#   the frame series into the head is (2, 9216, 79), 50 ms per frame (`rate='resample'`: 39 frames);
# - one backward pass: finite non-zero gradients in 199 of 199 encoder parameter tensors;
# - 86.19 M (encoder) + 2.27 M (head) = 88.46 M parameters; 1.7 s per clip on one CPU thread
#   (11-13 s while the machine was heavily loaded);
# - the fbank computed inside the model differs from `ASTFeatureExtractor` by at most 1.5e-4
#   (float32 rounding), and on a full 10.24 s spectrogram the wrapped encoder returns exactly the
#   tokens of the unmodified `ASTModel` (difference 0.0);
# - noise bursts at 0.5 ... 3.5 s change the frame series at the matching times (correlation 1.000,
#   largest deviation 0.02 s).
#
# **Needs.** `pip install transformers`; a 0.35 GB download from Hugging Face on first use; the
# tables and the noise bank of `final_combined`.
#
# Run from the repository root with `python -m experiments.pretrained_ast_finetune`.
# Training writes to `$STRNADI_WS/runs/pretrained_ast_finetune/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from model.pretrained_audio_temporal import PretrainedAudioTemporal
from training.fit import cross_validate
from training.settings import TrainSettings

# %% Settings (everything not listed keeps its default from training/settings.py)
RUN = 'pretrained_ast_finetune'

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
    return PretrainedAudioTemporal(encoder='ast', rate='half_speed', head='factorized')


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
