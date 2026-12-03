# %% [markdown]
# # qat_lsq_4bit_34k
#
# Quantisation-aware training with learned steps: 4 bits per weight, the redesigned 34 k network.
#
# **Question.** Rounded to 4 bits after training, `efficient_34k` loses 0.4 points (96.75 against
# 97.16 %), and the bits that cost nothing are the 8 its file now has. Training with the
# rounding was only tried where it was hopeless: 3 bits cost 0.7 points on the 39 k network, 2
# bits 1.8. Four bits are one step back from that edge. Does the network keep its accuracy when
# it is trained on a 4-bit grid with learned steps (accept if not worse than about -0.3 points
# on one seed, then three)? 17 kB of weights instead of 34.
#
# **Differs from `efficient_34k` in:** the model class, `CompressedStrnadNet(weight_bits=4,
# quantizer='lsq', ...)` with the same shape. Same recipe, same seed.
#
# **Status:** written 2026-12-03, not trained.
#
# Run from the repository root with `python -m experiments.qat_lsq_4bit_34k`.
# Training writes to `$STRNADI_WS/runs/qat_lsq_4bit_34k/` (TensorBoard: `tb/` in every fold directory).

# %% Imports
from evaluation.report import plot_run, summarize_run
from experiments.merged_190k_tags import settings  # the recipe of the 0.19 M run, unchanged
from model.strnadnet_compressed import CompressedStrnadNet
from training.fit import cross_validate

RUN = 'qat_lsq_4bit_34k'


# %% Model
def make_model():
    return CompressedStrnadNet(
        weight_bits=4,
        quantizer='lsq',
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
