# %% [markdown]
# # efficient_34k_codecs
#
# `efficient_34k` trained with phone-codec round trips on some of its clips.
#
# **Question.** On clean clips and under everything a phone ordinarily does to audio the small
# network stands where the 0.19 M network stands. Where the audio is damaged badly it gives up
# more: under MP3 at 32 kbit/s it falls to 90.9 % where the large one keeps 92.4 % (-1.5 points
# [-2.3, -0.8]), and both lose about five points there (`docs/SMALLEST_MODEL.md`, section 15,
# "The audio made worse"). Neither was trained on coded audio: the recipe has
# `codec_probability=0`. With a random codec (AAC, Opus or MP3 at 16 to 64 kbit/s,
# `augment/codec_roundtrip.py`) on 15 % of the training clips, does the small network keep its
# clean accuracy (accept if not worse than about 0.3 points) and lose less under the codecs and
# the noise (`evaluation/stress_test.py` and its longer form with codecs)?
#
# **Differs from `efficient_34k` in:** `codec_probability=0.15`.
#
# **Needs.** ffmpeg, or the `imageio-ffmpeg` package, where the training runs: without it the
# augmentation silently returns the clip unchanged.
#
# **Status:** written 2026-12-03, not trained.
#
# Run from the repository root with `python -m experiments.efficient_34k_codecs`.
# Training writes to `$STRNADI_WS/runs/efficient_34k_codecs/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
import dataclasses

from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import (
    settings as merged_settings,
)  # the recipe of the 0.19 M run
from model.strnadnet import StrnadNet
from training.fit import cross_validate

RUN = 'efficient_34k_codecs'


# %% Settings
settings = dataclasses.replace(merged_settings, codec_probability=0.15)


# %% Model
def make_model():
    return StrnadNet(
        widths=(8, 16, 32, 64),
        d=32,
        emb_dim=32,
        n_temporal=2,
        separable=True,
        fold_profiles=2,
        head='factorized',
        drop=0.3,
        element_frames=True,
    )


# %% Train: one model per fold (recording-grouped cross-validation), then evaluate
if __name__ == '__main__':
    cross_validate(RUN, make_model, settings)
    summarize_run(RUN)
    plot_run(RUN)
