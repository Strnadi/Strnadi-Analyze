# The smallest model that is still accurate (campaign of 2026-12-02)

Question: how few weights, how few bits per weight, how small a file and how little arithmetic
does the dialect classifier need, with element tags kept? Baseline: `merged_190k_tags`, 0.19 M
parameters, 96.96 +- 0.22 % (three seeds; seed 0: 97.16 %). Everything is scored on the 3,597
held-out clips of the final label table, every clip by the fold model that never saw its
recording; differences are paired bootstraps over recordings against the three baseline seeds.
Rows marked "one seed" have a seed-to-seed spread of about 0.2 points on top of their interval.

`docs/SMALLER_AND_FASTER.md` has what was measured before any retraining.

## 1. Fewer weights

### A narrower network (fast: the arithmetic shrinks with it)

| Run | Parameters | Accuracy | Against the baseline |
|---|---|---|---|
| `merged_190k_tags` (three seeds) | 190 k | 96.96 +- 0.22 % | |
| `merged_108k_tags` | 108 k | 96.66 % | -0.30 [-0.67, +0.07] |
| `merged_72k_tags` | 72 k | 96.55 % | -0.41 [-0.80, -0.02] |
| `merged_49k_tags` | 49 k | 96.69 % | -0.27 [-0.65, +0.09] |
| `merged_25k_tags` | 25 k | 96.61 % | -0.35 [-0.79, +0.07] |
| `merged_12k_tags` | 12 k | 95.55 % | -1.41 [-1.93, -0.92] |
| `merged_5k_tags` | 5 k | 94.86 % | -2.10 [-2.74, -1.47] |
| `merged_49k_tags_drop01` (49 k, dropout 0.1 instead of 0.3) | 49 k | 96.41 % | -0.55 [-0.98, -0.12] |

From 108 k down to 25 k parameters nothing changes: about 0.3 points below the 0.19 M network,
whatever the width. Below 25 k the dense network breaks: 1.4 points at 12 k, 2.1 at 5 k. Less dropout does not
help the small network (the tuned 0.3 stays).

### The same network with most weights at zero (small file, same arithmetic)

| Run | Weights that are not zero | Accuracy | Against the baseline |
|---|---|---|---|
| `lottery_190k_sparse70` | 57 k of 190 k | 97.14 % | +0.18 [-0.15, +0.49] |
| `lottery_190k_sparse70_random` (zeros at random places) | 57 k | 96.69 % | -0.27 [-0.66, +0.10] |
| `lottery_190k_sparse90` | 19 k | 96.83 % | -0.13 [-0.48, +0.20] |
| `lottery_190k_sparse95` | 9.4 k | 96.27 % | -0.69 [-1.17, -0.20] |
| `lottery_49k_sparse50` | 24 k of 49 k | 96.75 % | -0.21 [-0.61, +0.18] |
| `lottery_49k_sparse70` | 14 k of 49 k | 96.78 % | -0.19 [-0.64, +0.26] |

A lottery ticket: every fold takes the zeros of its own trained dense model (the smallest
weights over all layers) and trains again from the same initial weights with them held at zero.
The ticket beats the same number of zeros at random places by 0.44 points [+0.05, +0.85]: which
weights survive matters. Zeros at random places give what a narrower network gives (96.7 %).

### Finding the zeros during one training (`layers/compressed_weight.py`, `SparseSchedule`)

| Run | Method | Accuracy | Against the baseline |
|---|---|---|---|
| `gmp_190k_sparse90` | gradual magnitude pruning, 90 % | training | |
| `gmp_190k_sparse95` | gradual magnitude pruning, 95 % | training | |
| `acdc_190k_sparse90` | alternating compressed / decompressed, 90 % | training | |
| `rigl_190k_sparse90` | RigL (sparse from the first step), 90 % | training | |
| `gmp_49k_sparse70` | gradual magnitude pruning, 70 %, 49 k network | training | |

## 2. Fewer bits per weight

### Training with the rounding (quantisation-aware training)

| Run | Weights | Accuracy | Against the baseline |
|---|---|---|---|
| `compress_2bit_190k` | 2 bits, grid set by the largest weight of a channel | 95.66 % | -1.30 [-1.84, -0.80] |
| `compress_ternary_190k` | three values, scale = mean magnitude of the layer (BitNet b1.58) | 96.69 % | -0.27 [-0.70, +0.16] |
| `qat_lsq_ternary_190k` | three values, learned step per channel (LSQ) | 96.44 % | -0.52 [-0.98, -0.09] |
| `qat_lsq_2bit_190k` | 2 bits (four levels), learned step | 96.91 % | -0.05 [-0.42, +0.33] |
| `qat_lsq_3bit_25k` | 3 bits, learned step, 25 k network | 95.75 % | -1.21 [-1.76, -0.69] |
| `qat_lsq_2bit_25k` | 2 bits, learned step, 25 k network | 95.13 % | -1.83 [-2.41, -1.26] |
| `qat_w4a8_190k` | 4-bit weights AND 8-bit activations (LSQ+) | training | |
| `qat_lsq_2bit_49k` | 2 bits, learned step, 49 k network | training | |
| `qat_lsq_3bit_49k` | 3 bits, learned step, 49 k network | training | |
| `gmp_190k_sparse90_lsq3` | 90 % zeros and 3 bits together | training | |

### Rounding a finished network (no retraining)

| Network | float | 5 bits | 4 bits | 3 bits |
|---|---|---|---|---|
| `merged_190k_tags` | 97.16 | | 97.25 | 96.47 |
| `merged_108k_tags` | 96.66 | 96.72 | 96.72 | 95.72 |
| `merged_72k_tags` | 96.55 | 96.66 | 96.72 | 95.36 |
| `merged_49k_tags` | 96.69 | 96.72 | 96.58 | 94.33 |
| `lottery_190k_sparse70` | 97.14 | 96.97 | 97.08 | 96.72 |
| `lottery_190k_sparse90` | 96.83 | 96.89 | 96.72 | 96.44 |
| `merged_25k_tags` | 96.61 | 96.52 | 96.44 | 92.69 |
| `lottery_49k_sparse70` | 96.78 | 96.72 | 96.61 | 95.69 |
| `compress_ternary_190k` (already three values) | 96.69 | 96.69 | 96.69 | 96.69 |

Four bits cost nothing on any of them (within 0.1 points, four clips); the smaller the network
the more the third bit costs; the sparse networks tolerate it best.

### Rounding and pruning a finished network with calibration data (`evaluation/calibrated_compression.py`)

No retraining, 128 unlabelled training clips per fold: Wanda, SparseGPT, GPTQ, and BatchNorm
statistics re-estimated afterwards. `merged_190k_tags`, seed 0 (97.16 %):

| Change | Weight by weight | With calibration data |
|---|---|---|
| 50 % zeros | 95.08 % (one threshold over all layers) | 96.30 % (SparseGPT); 95.47 % (Wanda); 95.77 % (magnitude, even shares, statistics re-estimated) |
| 70 % zeros | 37.53 % | 94.66 % (SparseGPT); 89.32 % (Wanda); 92.27 % (magnitude + statistics) |
| 80 % zeros | | 87.13 % (SparseGPT) |
| 3 bits | 96.47 % | 96.27 % (GPTQ) |
| three values | 27.91 % | 94.47 % (GPTQ) |
| 50 % zeros and 4 bits | | 96.25 % (SparseGPT) |
| 70 % zeros and 4 bits | | 92.72 % (SparseGPT) |

Looking at what each layer is fed turns a collapse into a loss of 2 to 3 points (70 % zeros:
37.5 -> 94.7 %; three values: 27.9 -> 94.5 %), and half of that gain at 70 % zeros is the
re-estimated BatchNorm statistics alone. Where plain rounding already works (3 bits) it adds
nothing. Training with the constraint stays far ahead: 90 % zeros at 96.8 %, three values at
96.7 %.

## 3. A smaller file and less arithmetic for the same network (`serving/export_compact.py`)

One file, waveform in, answers out. None of these steps changes an answer (checked against the
PyTorch model: largest difference of a class probability 3e-9 without rounding).

| Step | What it removes |
|---|---|
| The STFT as a two-stage transform (1,024 = 32 x 32: a grouped convolution over blocks of 32 samples, then one matrix product for the ten columns that reach a kept bin), every table computed in the graph | 2.5 MB of stored kernels; 248 -> 42 million multiply-adds; 5.8 -> 1.8 ms |
| The filterbank stored as its non-zero entries | 150 kB |
| Weights on a grid stored as packed integers with a scale per channel (five three-valued weights or two 4-bit weights per byte); a pruned network as one bit per weight plus its non-zero values | 4 bytes per weight -> 0.2 to 0.5 |
| The median over time as an unsorted selection; average pooling off the runtime's slow path | 1.8 -> 0.9 ms and 0.7 ms |
| Tensor names shortened | about 20 kB |

Measured so far (one thread of a loaded x86 server; the times are for comparison with each other):

| Graph, waveform in | File | gzip | One window |
|---|---|---|---|
| 0.19 M, ordinary export (`serving/export_onnx.py`) | 3.43 MB | | 11.6 ms |
| 0.19 M, compact, float weights | 0.77 MB | 0.71 MB | 8.8 ms |
| 0.19 M, compact, 4-bit weights | 128 kB | 98 kB | 8.8 ms |
| 0.19 M with 90 % zeros, compact, 4-bit weights | 67 kB | 40 kB | as the 0.19 M |
| 49 k, compact, 4-bit weights | 52 kB | 36 kB | 4.4 ms |
| detector and 0.19 M classifier, gated, ordinary (`serving/export_gated.py`) | 3.55 MB | | 3.4 ms closed, 15.3 ms open |
| `detector_shared_w16` (8 bits) and 0.19 M classifier (4 bits), gated, compact, one spectrogram | 152 kB | 111 kB | 2.0 ms closed, 6.7 ms open |

On 400 real windows (all 64 "no song" clips and 336 others) the last graph names the class the
float models name on every window, and its gate never closes on a window the classifier would
have named a song. Of what remains of a 49 k graph, about half is not weights: 13 kB of graph
structure, 9 kB of biases and scales, 5 kB of filterbank.

## 4. The detector (`model/band_tcn.py`, on the classifier's frames)

`BandTCN(hop=320, frame_pool=2)` reads the classifier's STFT (10 ms frames, same window and
bins) and averages pairs of frames, so one spectrogram serves both networks. Held-out clips
(3,533 with a song, 64 without):

| Detector | Parameters | Area under the ROC curve | Songs missed when 16 of the 64 empty clips pass |
|---|---|---|---|
| `detector_band_tcn_scan_labels` (own STFT, 20 ms frames; the one in use) | 7,968 | 0.988 | 15 |
| `detector_band_tcn_shared_frames` | 7,968 | 0.991 | 12 |
| `detector_shared_w16` | 2,848 | 0.992 | 24 |
| `detector_shared_w8` | 1,248 | 0.983 | 18 |
| `detector_shared_ternary` (three-valued weights) | 7,968 | 0.979 | 21 |
| `detector_shared_w16_ternary` | 2,848 | 0.983 | 40 |

Reading the classifier's frames costs the detector nothing, and a third of its parameters do
the same job. With 64 empty clips these numbers cannot rank the first three; the detector is so
small (2,848 weights of 4 bits are 1.4 kB) that making it smaller buys nothing.

As a gate on whole recordings (the held-out Vizina males, 663 annotated songs; the detector
scans, the classifier `merged_190k_tags/final` sees only the flagged windows and one on either
side; threshold 0.5):

| Detector | Songs found | Labelled right | Windows passed to the classifier |
|---|---|---|---|
| none (classifier on every window) | 99.7 % | 99.2 % | 100 % |
| `detector_band_tcn_scan_labels` (own STFT) | 99.7 % | 99.2 % | 53 % |
| `detector_band_tcn_shared_frames` | 99.7 % | 99.2 % | 53 % |
| `detector_shared_w16` | 99.7 % | 99.2 % | 53 % |
| `detector_shared_w8` | 99.7 % | 99.2 % | 56 % |

No song is lost by any of them. `detector_shared_w16` (2,848 parameters) is the one to use;
`runs/detector_shared_w16/final` is trained on all data (`tools/train_final.py`). Its weights
are stored with 8 bits: at 4 bits its answer moved by up to 0.38 on single windows, at 8 bits by
at most 0.01, and the difference is one kilobyte.

## 5. Class places in the embedding that find themselves (`losses/learned_places.py`)

`merged_190k_tags_learned_places`: the class directions are parameters that start at the fixed
ones and are only forbidden to come closer than 60 degrees. 96.83 % (-0.13 [-0.51, +0.22], one
seed), against 96.73 +- 0.22 % with fixed directions. The places moved about 28 degrees from
their start; the only two that approached each other are "None" and "Unfinished" (cosine 0.31),
the dialects moved slightly apart (cosines -0.03 to -0.16). The limit of 60 degrees was never
reached. Between two folds the same class still points the same way (cosine 0.82 without any
alignment), because every training starts from the same layout. `losses/species_atlas.py`
(`LearnedSpeciesAtlas`) is the same for several species: classes of a species stay neighbours,
species stay more than a right angle apart, nothing else is prescribed.

## 6. What to ship

Not decided: the scheduled-sparsity runs, the 2- and 3-bit runs on the 49 k network and the
second and third seeds of the candidates are still training. What the single seeds say so far:

- **Accuracy first:** the 0.19 M network with 2-bit weights trained with learned steps
  (`qat_lsq_2bit_190k`, 96.91 %, 47 kB of weights) or with 90 % of its weights removed
  (`lottery_190k_sparse90`, 96.83 %, 19 k weights) loses nothing that can be measured. Neither
  is faster than the dense 0.19 M network.
- **Size and speed first:** the 49 k network with 70 % of its weights removed
  (`lottery_49k_sparse70`, 96.78 %; 96.61 % with 4-bit weights): 14 thousand weights, half the
  arithmetic of the 0.19 M network.
- Below about 15 thousand weights that are not zero, or below 25 thousand in a dense network,
  accuracy falls, and a network of 25 k does not take fewer than 4 bits.
- The detector: `detector_shared_w16`.
