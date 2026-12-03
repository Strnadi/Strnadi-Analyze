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
| `merged_49k_tags` (three seeds) | 49 k | 96.74 +- 0.07 % | -0.22 [-0.49, +0.05] |
| `merged_25k_tags` (three seeds) | 25 k | 96.52 +- 0.07 % | -0.44 [-0.78, -0.13] |
| `merged_12k_tags` | 12 k | 95.55 % | -1.41 [-1.93, -0.92] |
| `merged_5k_tags` | 5 k | 94.86 % | -2.10 [-2.74, -1.47] |
| `merged_49k_tags_drop01` (49 k, dropout 0.1 instead of 0.3) | 49 k | 96.41 % | -0.55 [-0.98, -0.12] |

From 108 k down to 25 k parameters nothing changes: about 0.3 points below the 0.19 M network,
whatever the width. Below 25 k the dense network breaks: 1.4 points at 12 k, 2.1 at 5 k. Less dropout does not
help the small network (the tuned 0.3 stays).

### A network designed for few weights (`separable`, `fold_profiles` of `model/strnadnet.py`)

Everything above narrows or thins the same design. Where its weights are says what to redesign:
the 3x3 convolutions that mix every channel with every channel hold 110 of the 190 thousand, the
layer that folds the remaining frequency bins into the frame series another 33 thousand (and at
95 % zeros the pruning keeps 630 of those 33 thousand). Here the 3x3 convolutions of stages 1 to
3 work inside each channel and a 1x1 convolution mixes the channels
(`layers/separable_res_block.py`), and the folding layer first lets every channel weigh its own
frequency bins and then mixes the channels. One seed each:

| Run | Body widths | Frame series | Parameters | Accuracy | Against the baseline |
|---|---|---|---|---|---|
| `efficient_60k` | 12, 24, 48, 96 | 32 | 60 k | 96.86 % | -0.10 [-0.50, +0.28] |
| `efficient_39k` (three seeds) | 8, 16, 32, 64 (as the 0.19 M network) | 32 | 38.6 k | 96.90 +- 0.16 % | -0.06 [-0.35, +0.22] |
| `efficient_30k` | 6, 12, 24, 48 | 32 | 30 k | 96.44 % | -0.52 [-0.96, -0.10] |
| `efficient_24k` | 4, 8, 16, 32 (as the 49 k network) | 32 | 24 k | 96.08 % | -0.88 [-1.37, -0.42] |
| `efficient_34k` (three seeds) | 8, 16, 32, 64; two temporal blocks instead of three | 32 | 34 k | 97.03 +- 0.15 % | +0.07 [-0.24, +0.39] |
| `efficient_45k_deep` | 8, 16, 32, 64; two blocks in stages 1 to 3; two temporal blocks | 32 | 45 k | 97.03 % | +0.06 [-0.30, +0.45] |
| `efficient_88k` | 8, 16, 32, 64 | 64 | 88 k | 96.89 % | -0.07 [-0.45, +0.29] |
| `efficient_31k` | 8, 16, 32, 64 | 24 | 31 k | 96.69 % | -0.27 [-0.67, +0.12] |
| `efficient_31k_one_profile` | 8, 16, 32, 64; two temporal blocks; one frequency weighting per channel | 32 | 31 k | 96.83 % | -0.13 [-0.55, +0.27] |
| `efficient_30k_one_block` | 8, 16, 32, 64; one temporal block | 32 | 30 k | 96.78 % | -0.19 [-0.61, +0.24] |
| `efficient_25k` | 8, 16, 32, 64 | 16 | 25 k | 96.72 % | -0.24 [-0.69, +0.18] |

The body has to keep the width of the 0.19 M network; then it can be made of separable
convolutions at an eighth of the weights. Narrowing a separable body costs more than narrowing
a plain one (24 k: 96.08 % against 96.52 % for `merged_25k_tags`), and widening it adds nothing.
`efficient_39k` is the 0.19 M network's accuracy with a fifth of its weights: three seeds give
97.00, 97.03 and 96.66 %, and against the narrowed 49 k network it is +0.16 [-0.11, +0.43].
With half of its weights removed it keeps 96.91 % (`lottery_39k_sparse50`, 19 thousand left),
with 70 % removed 96.72 % (`lottery_39k_sparse70`, 12 thousand left).
Its other outputs hold as well (10 nearest neighbours in the embedding 96.91 %, class read from
the element tags 93.9 %, onset of the terminal elements 18 ms median error), and 4-bit weights
cost it nothing (96.94 %; 3 bits: 95.41 %). Inverted-residual blocks (`dw=True`, the MobileNet
block that widens the channels inside) were sized and not trained: fewer multiply-adds, but
slower on a CPU than the plain blocks.

### The same network with most weights at zero (small file, same arithmetic)

| Run | Weights that are not zero | Accuracy | Against the baseline |
|---|---|---|---|
| `lottery_190k_sparse70` | 57 k of 190 k | 97.14 % | +0.18 [-0.15, +0.49] |
| `lottery_190k_sparse70_random` (zeros at random places) | 57 k | 96.69 % | -0.27 [-0.66, +0.10] |
| `lottery_190k_sparse90` | 19 k | 96.83 % | -0.13 [-0.48, +0.20] |
| `lottery_190k_sparse95` | 9.4 k | 96.27 % | -0.69 [-1.17, -0.20] |
| `lottery_49k_sparse50` | 24 k of 49 k | 96.75 % | -0.21 [-0.61, +0.18] |
| `lottery_49k_sparse70` (three seeds) | 14 k of 49 k | 96.71 +- 0.06 % | -0.25 [-0.57, +0.06] |

A lottery ticket: every fold takes the zeros of its own trained dense model (the smallest
weights over all layers) and trains again from the same initial weights with them held at zero.
The ticket beats the same number of zeros at random places by 0.44 points [+0.05, +0.85]: which
weights survive matters. Zeros at random places give what a narrower network gives (96.7 %).

### Finding the zeros during one training (`layers/compressed_weight.py`, `SparseSchedule`)

| Run | Method | Accuracy | Against the baseline |
|---|---|---|---|
| `gmp_190k_sparse90` | gradual magnitude pruning, 90 % | 96.78 % | -0.19 [-0.57, +0.19] |
| `gmp_190k_sparse95` (three seeds) | gradual magnitude pruning, 95 % | 96.62 +- 0.18 % | -0.34 [-0.66, -0.03] |
| `gmp_190k_sparse97` | gradual magnitude pruning, 97 % (5,600 weights) | 95.69 % | -1.27 [-1.80, -0.77] |
| `gmp_190k_sparse98` | gradual magnitude pruning, 98 % (3,700 weights) | 93.38 % | -3.58 [-4.30, -2.87] |
| `acdc_190k_sparse90` | alternating compressed / decompressed, 90 % | 96.02 % | -0.94 [-1.44, -0.48] |
| `rigl_190k_sparse90` | RigL (sparse from the first step), 90 % | 96.61 % | -0.35 [-0.76, +0.04] |
| `gmp_49k_sparse70` | gradual magnitude pruning, 70 %, 49 k network | 96.44 % | -0.52 [-0.96, -0.11] |

Gradual magnitude pruning reaches the lottery ticket at 90 % zeros in one training (96.78
against 96.83 %) and goes further than the one-shot ticket: at 95 % zeros (9,400 weights) three
seeds give 96.62 +- 0.18 % (96.83, 96.64, 96.39), where the ticket falls to 96.27 %. That is a
third of a point below the 0.19 M network, just outside its interval, and the same as the 49 k
network with 70 % zeros (difference -0.09 [-0.40, +0.21]). At 97 % zeros it breaks (95.69 %; 98 %: 93.38 %):
the edge of this network is about ten thousand weights. RigL, which never trains a dense
network, is close behind at 90 % (96.61 %); AC/DC is not (96.02 %). On the 49 k network the
order is the other way round (ticket 96.78 %, gradual pruning 96.44 %, one seed each).

Scheduled sparsity needs two things from the trainer, both found the hard way: while the zeros
are still being placed the validated network is not the one that will be shipped, so no
checkpoint may be kept and early stopping must not fire before the schedule has ended
(`checkpoint_from_epoch`; without it gradual pruning scored 78 %); and the network is evaluated
at exactly the final share of zeros only from then on.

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
| `qat_w4a8_190k` | 4-bit weights AND 8-bit activations (LSQ+) | 96.72 % | -0.24 [-0.62, +0.13] |
| `qat_lsq_2bit_49k` | 2 bits, learned step, 49 k network | 95.89 % | -1.07 [-1.56, -0.61] |
| `qat_lsq_3bit_49k` | 3 bits, learned step, 49 k network | 96.22 % | -0.74 [-1.23, -0.27] |
| `gmp_190k_sparse90_lsq3` | 90 % zeros and 3 bits together | 96.39 % | -0.57 [-1.01, -0.16] |

Learned steps are what makes two bits work: 96.91 % on the 0.19 M network, against 95.66 %
with the grid set by the largest weight. Three values are no better with a learned step than
with BitNet's layer mean. The small networks do not take few bits: at 49 k, 3 bits cost 0.7 and
2 bits 1.1 points; at 25 k, 1.2 and 1.8. Zeros and few bits together (90 % and 3 bits) cost
0.6. Training with 8-bit activations as well as 4-bit weights costs nothing that can be
measured (96.72 %, -0.24 [-0.62, +0.13]).

### The integer graph (`evaluation/integer_graph.py`)

A runtime that computes in 8-bit integers needs every tensor on a grid, also the ones no
training touched (the outputs of the convolutions before their activation, the sums of the
residual branches). ONNX Runtime's converter calibrates those on 256 training clips per fold;
the grids the network was trained with (the step of every output channel of every weight, the
step and zero point of every activation) are handed to it instead of being calibrated. All five
folds, network after the spectrogram:

| Graph | Accuracy | File |
|---|---|---|
| `qat_w4a8_190k`, the simulation it was trained in | 96.72 % | |
| `qat_w4a8_190k`, 8-bit integer graph, learned grids | 96.78 % | 375 kB |
| `qat_w4a8_190k`, 8-bit integer graph, the converter's own grids | 96.64 % | 375 kB |
| `merged_190k_tags` (trained without any rounding), float | 97.16 % | 791 kB |
| `merged_190k_tags`, 8-bit integer graph, calibration only | 97.16 % | 343 kB |
| `lottery_49k_sparse70` (trained without any rounding), float | 96.78 % | |
| `lottery_49k_sparse70`, 8-bit integer graph, calibration only | 96.78 % | 192 kB |

The integer graph gives what the simulation promised, and it is executed with integer kernels
(25 integer convolutions, integer sigmoid, add, multiply, pooling; the logarithm, the median and
the statistics pooling stay in floating point). Two things were learnt on the way. The learned
clipping of the activations has to stay in the graph that is converted: without it the
converter calibrates everything downstream on values the network never passed on, and the
result is 10 %. And at 8 bits no training with rounding is needed at all: the ordinary networks
convert without losing a clip. Training with the rounding is what the 4-bit weights need, not
the integers. On this x86 processor the integer graph is no faster than the float one (6.4 to
6.9 against 6.8 ms): its use is hardware that has no floating point.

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
| `lottery_49k_sparse70` (seeds 0 / 1 / 2) | 96.78 / 96.72 / 96.66 | 96.72 / 96.66 / 96.72 | 96.61 / 96.66 / 96.25 | 95.69 / 96.27 / 95.86 |
| `compress_ternary_190k` (already three values) | 96.69 | 96.69 | 96.69 | 96.69 |

Five bits cost nothing on any of them. Four bits cost nothing on the larger ones and up to 0.4
points on the small ones (one seed of the sparse 49 k network, the 25 k network); the smaller the
network the more the third bit costs.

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

Final models (trained on all data), one thread of a loaded x86 server; the times are for
comparison with each other. "One window" is waveform in, answers out:

| Graph, waveform in | File | gzip | One window |
|---|---|---|---|
| 0.19 M, ordinary export (`serving/export_onnx.py`) | 3.43 MB | | 11.6 ms |
| 0.19 M, compact, float weights | 0.77 MB | 0.71 MB | 6.4 ms |
| 0.19 M, compact, 4-bit weights | 128 kB | 112 kB | 6.4 ms |
| 49 k, compact, 4-bit weights | 52 kB | 38 kB | 4.8 ms |
| 49 k with 70 % zeros, compact, 5-bit weights | 44 kB | 30 kB | 5.0 ms |
| 25 k, compact, 5-bit weights | 42 kB | 29 kB | 5.2 ms |
| detector and 0.19 M classifier, gated, ordinary (`serving/export_gated.py`) | 3.55 MB | | 3.4 ms closed, 15.3 ms open |
| `detector_shared_w16` (8 bits) and 0.19 M classifier (4 bits), gated, compact | 152 kB | 111 kB | 2.0 ms closed, 7.1 ms open |
| `detector_shared_w16` (8 bits) and 49 k classifier with 70 % zeros (5 bits), gated, compact | 65 kB | 40 kB | 2.1 ms closed, 5.3 ms open |

On 400 real windows (all 64 "no song" clips and 336 others) every compact graph names the class
the float models name on every window, and the gate never closes on a window the classifier
would have named a song.

Two things the table says beyond size. The network is no longer where the time goes: of the
5 ms of a 49 k graph, 1.8 are the spectrogram and 0.9 the median over time, so a network of a
quarter of the size is only a fifth faster, and the 25 k network is not faster at all on this
processor. And below 50 k parameters the file is mostly not weights: 13 kB of graph structure,
9 kB of biases and scales and 5 kB of filterbank stay whatever the network.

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
species stay more than a right angle apart, nothing else is prescribed. `NestedAtlas` in the
same file takes a tree of any depth (species -> dialect -> individual): every leaf is one
direction of the whole embedding, and how far apart two leaves must be depends only on where
their branches part, so species are clusters and dialects clusters inside them. Checked on
synthetic embeddings only: there is no second species in the workspace.

## 6. Do the small models keep the other outputs?

The class is one output of five; the others were checked for the candidates.

**The embedding** (every clip embedded by the fold model that never saw its recording; the class
of its 10 nearest neighbours from other recordings):

| Run | Embedding | Class head | 10 nearest neighbours | macro-F1 |
|---|---|---|---|---|
| `merged_190k_tags` | 64 numbers | 97.16 % | 96.75 % | 90.9 |
| `merged_190k_tags_fixed_directions` | 64 | 96.47 % | 96.78 % | 92.0 |
| `merged_190k_tags_learned_places` | 64 | 96.83 % | 96.94 % | 92.1 |
| `merged_49k_tags` | 32 | 96.69 % | 96.83 % | 91.6 |
| `lottery_49k_sparse70` | 32 | 96.78 % | 96.75 % | 91.9 |
| `merged_25k_tags` | 24 | 96.61 % | 96.11 % | 89.8 |
| `lottery_190k_sparse90` | 64 | 96.83 % | 96.50 % | 90.6 |
| `gmp_190k_sparse95` | 64 | 96.83 % | 96.19 % | 90.7 |

The 49 k network's embedding of 32 numbers is as good as the 0.19 M network's of 64, with or
without the zeros. Heavy pruning of the large network and the 25 k network cost the embedding
more than they cost the class head. Class places (fixed or learned) make the embedding better
than the plain one on the 0.19 M network; on the 49 k network, whose embedding has 32 numbers,
learned places cost the class head a quarter of a point (`merged_49k_tags_learned_places`:
96.50 %, one seed, against 96.74 +- 0.07 %), so they are left out of the small models.
`efficient_39k`: 10 nearest neighbours 96.91 %, the best plain embedding of the table.

**Element tags and whole recordings** (`lottery_49k_sparse70` against `merged_190k_tags`): class
read from the tags alone 92.8 against 94.2 %; onset of the terminal elements 19 against 18 ms
median error, 95.8 against 96.3 % within 0.1 s; on the 663 annotated songs of the held-out
recordings 99.5 against 99.7 % found and 98.8 against 99.2 % of those labelled right.

## 7. More accurate instead of smaller: three small networks averaged

From the held-out predictions of the seeds that exist (no new training):

| Averaged | Weights in all | Accuracy | Against one 0.19 M network |
|---|---|---|---|
| 3 x `merged_190k_tags` | 570 k | 97.30 % | +0.34 [+0.13, +0.56] |
| 3 x `merged_49k_tags` | 146 k | 97.30 % | +0.34 [+0.03, +0.67] |
| 3 x `lottery_49k_sparse70` | 43 k not zero | 97.05 % | +0.09 [-0.25, +0.44] |
| 3 x `merged_25k_tags` | 74 k | 97.08 % | +0.12 [-0.27, +0.49] |
| 3 x `gmp_190k_sparse95` | 28 k not zero | 96.94 % | -0.02 [-0.39, +0.34] |

Three 49 k networks averaged are as accurate as three 0.19 M networks averaged, a third of a
point above one 0.19 M network, with fewer weights than it. `serving/export_compact.py` takes
several classifiers and gives them one spectrogram (filterbank, logarithm and median computed
once).

## 8. A window every 0.4 s: the streaming graph (`serving/export_compact.py --advance-seconds`)

A service or a phone that listens moves the 4 s window on by 0.4 s. A frame of the spectrogram
that lies wholly inside the window is the same frame, 40 places earlier, in the next window:
356 of the 400 frames. The streaming graph takes the frames of the previous call
(`previous_power`) and returns its own (`power_state`); it computes the two frames at the left
end and the 42 at the right end and takes the rest. `fresh` = true for the first window of a
stream computes everything. The frames are kept before the window is scaled to its peak (the
scale is applied to the power afterwards), so a peak that moves needs no correction.

Checked on 150 consecutive windows of a held-out recording against the ordinary graph on the
same samples: the gate takes the same decision on every window, the largest difference of a
class probability is 8e-7. Measured in alternation on a busy machine, the 49 k classifier with
70 % zeros behind `detector_shared_w16`: a window without a song 1.5 ms instead of 3.0, a window
with a song 6.2 instead of 8.8.

## 9. The designs that had not been trained

Against their own reference, the 0.9 M network on the combined recipe (`final_combined`, three
seeds 96.74 +- 0.05 %), one seed each:

| Run | What it changes | Accuracy | Against `final_combined` |
|---|---|---|---|
| `head_relational` | the dialect is read by a head that compares the last two elements | 96.33 % | -0.41 [-0.86, +0.06] |
| `streaming_causal` | every layer sees only the past (a decision that can be read at any moment) | 96.19 % | -0.55 [-1.04, -0.04] |
| `element_set_prediction` | the elements of a window predicted as a set by a decoder | 96.02 % | -0.71 [-1.22, -0.26] |

None helps the class decision. The causal variant pays half a point for never looking ahead,
which is the price of a running decision; the set decoder's own output (the elements with their
times) has not been compared with the per-frame tags. `mean_teacher_sed` was not trained: its
consistency loss follows a teacher (the model's own averaged weights), which the project's rule
against distillation may or may not cover, and that is for the owner to say.

## 10. Shrinking until the quality drops

Each axis was taken one step at a time until something measurable was lost. "Drop" for a single
seed means more than half a point below the baseline (the seeds of one recipe spread by about
0.2); candidates near the edge get three seeds. The rungs marked "training" were
cut off when the GPU budget ran out and are being finished on a CPU.

| Axis | Last step that holds | First step that drops |
|---|---|---|
| Width of the plain network | 49 k: 96.74 +- 0.07 % | 25 k: 96.52 +- 0.07 % (-0.44 [-0.78, -0.13]) |
| Redesigned network, body | `efficient_16k` (stages 8, 16, 24, 48): 97.08 % (one seed; its other two seeds and the rungs of 13, 11, 9 and 7 thousand: training) | stages 6, 12, 24, 48: 96.44 %; 4, 8, 16, 32: 96.08 % |
| Redesigned network, frame series and embedding | 16 numbers: 96.72 % (`efficient_25k`), 97.08 % (`efficient_16k`) | 8 numbers: 96.02 % (`efficient_19k_d8`) |
| Redesigned network, temporal blocks | two: 97.03 +- 0.15 % (`efficient_34k`, three seeds); one: 96.78 % | |
| Zeros in the plain 0.19 M network | 90 % (lottery ticket 96.83 %, gradual pruning 96.78 %); 95 %: 96.62 +- 0.18 % (three seeds, -0.34 [-0.66, -0.03]) | 97 %: 95.69 %; 98 %: 93.38 % |
| Zeros in the redesigned 39 k network | 50 %: 96.91 %; 70 %: 96.72 % | 80 %: 96.22 % (-0.74 [-1.24, -0.25]) |
| Bits per weight, no retraining | 4 on the plain networks and `efficient_39k`; 5 on `efficient_34k` (4 bits: 96.75 against 97.16 %); 6 on `efficient_16k` (5 bits: 96.80 against 97.08 %) | 3 bits: -1.5 to -5.7 points |
| Bits per weight, trained with the rounding | 2 bits on the plain 0.19 M network (96.91 %) | 3 bits on the 49 k network (96.22 %) and on `efficient_39k` (96.27 %, -0.69 [-1.15, -0.24]); 2 bits on `efficient_39k`: 95.33 % |
| Bits per layer chosen from calibration clips (`evaluation/mixed_precision.py`) | none below a uniform 4 bits | 4.2 bits on average: -0.31; 3.1 bits: -2.28 |
| Mel bands of the spectrogram | 128 | 96: 96.52 % (-0.44 [-0.87, -0.02]); 64: 95.94 % (-1.02 [-1.57, -0.49]) |
| Median over time on fewer frames (no retraining) | every frame | every second frame: another class on 0.3 % of the clips |
| Detector | 1,248 parameters: every annotated song still found, 56 % of the windows passed (2,848 parameters: 53 %) | 688 and 468 parameters: training |

What the table says:

- **The smaller the network, the more bits its weights need.** 190 thousand weights take 2 bits
  when trained with the rounding; 34 thousand need 5 and 15 thousand need 6 without retraining,
  and training with the rounding does not get the small ones to 3. Weights times bits has a
  floor of its own: 0.19 M x 2 bits is 47 kB, 34 k x 5 bits is 20 kB, 15 k x 6 bits is 11 kB.
- **The redesigned network has little left to prune.** The plain 0.19 M network gives up 90 to
  95 % of its weights; the redesigned 39 k one gives up half (19 thousand left) and loses at 80 %
  (8 thousand left). Both end at ten to twenty thousand weights that are not zero: that, not a
  share, is what the task needs.
- **What cannot go:** the width of the first stages of the body, a frame series of at least 16
  numbers, 128 mel bands, the exact median.
- **The other outputs give way before the class does.** At 16 k the class head still holds
  (97.08 %), but the element onsets are less exact (94.1 % within 0.1 s against 95.3 % at 34 k
  and 96.3 % for the 0.19 M network; median error 21 against 18 ms) and the embedding of 16
  numbers is a little worse (10 nearest neighbours 96.58 % against 96.83 % at 34 k).

### Arithmetic, not only bytes

Multiply-adds of the convolutions for one 4 s window (the weights are counted once however often
they are used, the arithmetic is not):

| Network | Weights | Multiply-adds |
|---|---|---|
| `merged_190k_tags` | 190 k | 135 M |
| `merged_49k_tags` | 49 k | 34 M |
| `efficient_39k` / `efficient_34k` | 39 k / 34 k | 36 M |
| `efficient_25k` / `efficient_22k` | 25 k / 22 k | 35 M |
| `efficient_16k` | 16 k | 29 M |
| `efficient_11k` / `efficient_7k` | 11 k / 7 k | 24 M / 22 M |
| `efficient_34k` on 64 mel bands (loses a point) | 34 k | 18 M |
| the spectrogram: every frame / the 44 new frames of the streaming graph | | 42 M / 4.6 M |
| detector, width 32 / 16 / 8 | 8.0 k / 2.8 k / 1.2 k | 0.5 M / 0.2 M / 0.1 M |

The redesign cut the arithmetic of the network by a factor of 3.7 (135 to 36 M), and the
streaming graph that of the spectrogram by nine. Below 34 thousand weights the arithmetic hardly
moves (36 to 29 M at 16 k, 22 M at 7 k): what is left is the stem and the first stage, which work
on the full spectrogram, and those are the layers that cannot be narrowed without losing
accuracy. So the rungs below `efficient_34k` buy bytes, not time.

A pruned network buys bytes only. Its zeros are left out of the file, but when the graph is
loaded the weights are unpacked into ordinary dense tensors (five bits or a bitmap become 32-bit
floats again) and every zero is multiplied like any other weight: the same arithmetic and the
same memory as the network before pruning. Only a narrower or redesigned network saves both.

The detector's width is a trade between the two as well. With the classifier at 36 M
multiply-adds and the streaming spectrogram at 4.6 M, a window costs on average 4.6 + 0.2 +
0.53 x 36 = 24 M behind the detector of width 16 (it passes 53 % of the windows of the held-out
recordings) and 4.6 + 0.1 + 0.56 x 36 = 25 M behind the one of width 8 (56 %): the smaller
detector saves 1,600 weights (under 2 kB) and costs more arithmetic than it saves, because the
windows it passes needlessly are the expensive ones.

### Where the time goes

Multiply-adds are counted, time is measured, and for a network this small they part. The
compact graph of `efficient_34k`, one window, one thread, the time of every node (the machine
was busy, so these are shares, not milliseconds):

| Part of the graph | Share of the time |
|---|---|
| STFT power, 400 frames | 50 % |
| mel bands, logarithm, median over time | 10 % |
| the stem and the first stage (8 channels on 64 x 200) | 27 %: convolutions 9, SiLU 9, changes of memory layout 6, the residual sum 3 |
| everything after the first stage | 13 % |

The spectrogram is the larger half, as the multiply-adds said (42 M against 36 M). Inside the
network they mislead: the first stage has 41 % of the network's multiply-adds, but its three
convolutions are a tenth of the time, and computing x * sigmoid(x) on the same feature maps
costs as much as they do. These changes were timed before any training, on untrained copies of
the network through the same export (CPU time of the thread, in alternation):

| Change | Multiply-adds of the network | Time of one window | |
|---|---|---|---|
| the first stage depthwise-separable too (`separable='all'`) | 35.7 to 24.5 M | 0.91 to 1.03 x | `efficient_33k`: no time gained in this runtime, which says nothing about a phone's or about accuracy |
| ReLU for SiLU everywhere (`activation='relu'`) | the same | 0.86 to 0.94 x | `efficient_34k_relu` |
| ReLU in the stem and the first stage only, 3 of 14 activations (`activation='relu_early'`) | the same | 0.88 to 1.00 x | `efficient_34k_relu_early` |
| a frame every 20 ms: 200 frames, the stem still halves them, so the frame series keeps its 40 ms | 27.4 M, and half the spectrogram | 0.56 to 0.63 x | `efficient_34k_hop20`: trained, loses about 0.3 points (below) |
| one time step, 40 ms: a frame of 64 ms every 40 ms, no layer strides in time | 27.4 M, and a quarter of the frames | 0.49 x | `merged_34k_tags_tree_step40`: trained, loses half a point (below) |

The ranges are repeated runs on a busy machine: differences of five hundredths are noise, so
the separable first stage gains nothing here and a ReLU about a tenth. These are times in ONNX
Runtime on a desktop processor; whether a change keeps the accuracy is what the experiments
named in the last column are for.

**One time step.** The network has three inside: a spectrum every 10 ms, 20 ms after the stem,
40 ms from the second stage on, which is the step of everything it gives out. The fine steps
serve the stem and the first stage only, and they are what makes the spectrogram and those two
the larger part of the time. With a spectrum every 40 ms nothing in the network changes the
time axis: every feature map and every output has 100 frames, and frame i is the same 40 ms of
audio in all of them. A frame of 32 ms cannot be taken every 40 ms without skipping audio, so
the frame is 64 ms under a Hann window, with its spectrum taken at the same 303 frequencies
(`layers/stft_power.py`, `window`: the windowed frame is folded onto 1,024 samples before the
DFT, which gives exactly every second bin of the DFT of the whole frame). The picture keeps
its height and the filterbank its matrix; each bin is half as wide, and nothing faster than a
frame is left. The streaming graph then computes 12 of 100 frames per window.

Trained (`merged_34k_tags_tree_step40`, one seed), it is the first of these changes to cost
something: 96.55 % against 97.03 % for the same model with its three steps, -0.47 [-0.93,
-0.03] on the same clips (-0.48 [-0.89, -0.10] against the three seeds of `efficient_34k`).
43 clips are lost and 26 gained, and the losses are the question whether a song is complete:
XB and BhBl called unfinished (14 clips), unfinished songs called "no song" or a dialect (14);
BhBl falls from 88.6 to 83.5 %, the unfinished song from 98.5 to 98.0 %. The 10 nearest
neighbours in the embedding fall with the head (96.55 against 96.97 %). What needs no fine
time step is everything read per frame: the onsets of the terminal elements (95.9 % within
0.1 s, median error 20 ms; 95.6 % and 19 ms before), the class read from the tags alone (92.7
against 92.4 %) and the tree (the same places, species right 99.2 %). So the decision of the
dialect survives frames of 64 ms and the decision "is there an ending" does not: half the time
of a window for half a point, which is a drop by this document's rule.

A frame every 20 ms is the step in between, and it lands in between
(`efficient_34k_hop20`, one seed): 96.75 % against 97.16 % for the same seed of `efficient_34k`
(-0.42 [-0.86, +0.00] on the same clips) and 97.03 +- 0.15 % for its three seeds (-0.29
[-0.69, +0.09]). The 10 nearest neighbours fall a little (96.66 against 96.83 %), the tags and
their onsets hold (class from the tags 92.8 %, onsets 94.9 % within 0.1 s, 18 ms). With 10, 20
and 40 ms giving 97.0, 96.75 and 96.55 % the time step has a price that grows with it; 20 ms
is at the edge of what one seed can tell from nothing, and two more seeds would decide whether
0.6 times the time is worth about 0.3 points. It is not taken as free.

The streaming graph (section 8) recomputes a ninth of the STFT; there the stem and the first
stage are about half of what is left, and the two changes that touch them weigh more.

### The same changes in a phone's runtime

ONNX Runtime on a desktop processor is not what a phone runs. The same untrained copies as
float32 TFLite files (`serving/export_tflite.py`), run by the TFLite interpreter with its
XNNPACK delegate on one thread; CPU time of one window against the unchanged network, 600
rounds in alternation. It is still this x86 machine: a phone itself has not been measured.

| Change | The graph after the STFT | The whole graph, STFT as one convolution per bin |
|---|---|---|
| the first stage depthwise-separable too | 0.90 x (0.87 and 0.92 in two runs) | 1.01 x |
| ReLU everywhere | 0.77 x | 0.94 x |
| ReLU in the stem and the first stage only | 0.92 x (0.89 and 0.93) | 0.98 x |
| a frame every 20 ms | 0.59 x | 0.58 x |
| 20 ms frames and ReLU everywhere | 0.45 x | 0.55 x |
| all three | 0.41 x | 0.51 x |

- The runtime decides. A separable first stage, worth nothing in ONNX Runtime, is a tenth of
  the network here; a ReLU everywhere is a quarter, three times what the early ReLU alone
  gives, where ONNX Runtime saw no difference between the two. Part of that is the converter:
  it folds a ReLU into the convolution before it and leaves a pair of transpositions around
  every SiLU that follows a residual sum (11 transpositions in the SiLU graph, 3 in the ReLU
  one).
- In the whole graph almost none of it shows, because the STFT written as one convolution per
  bin (two convolutions of 1,024 taps for 303 bins) is 65 % of the time. On a phone the
  spectrogram matters more than anything inside the network.
- The median over time is the second surprise: TFLite computes it with a top-k that XNNPACK
  does not take over, 3.5 ms of the 17 ms after the STFT, more than the convolutions of the
  first stage. Fewer frames shrink it with everything else.

So the ordinary export can now write the STFT as the two-stage DFT of the compact export
(`serving/export_onnx.py --split-stft`, `layers/stft_power.py`): the same numbers to 6e-8, and
a file of 0.6 instead of 2.8 MB because the kernels are no longer stored. The whole graph in
TFLite again, against the unchanged network with the convolution STFT:

| Frames | STFT as convolutions | two-stage DFT |
|---|---|---|
| every 10 ms (today) | 1.00 x | 0.76 x |
| every 20 ms | 0.60 x | 0.35 to 0.38 x |
| every 20 ms, ReLU everywhere, separable first stage | 0.53 x | 0.28 x |
| one time step of 40 ms | 0.71 x | 0.25 x |

- With the convolution STFT the 40 ms step is slower than 20 ms frames, because its kernels
  are 2,048 taps; with the two-stage DFT it is the fastest, a quarter of today's graph, and
  the STFT is 17 % of what is left (the median 13 %, the network 63 %).
- The layout matters to the converter. With the frames last, as ONNX Runtime likes it (0.9 x
  there), TFLite has to turn the largest tensor of the graph around between the two stages,
  which at 400 frames cost more than both stages together (0.89 x instead of 0.76 x);
  `--split-stft=frames` avoids it, and gains nothing in ONNX Runtime. At 200 and 100 frames
  the two layouts are the same in TFLite.
- At 10 ms frames the part before the network is still 70 to 80 % of the TFLite graph after
  the change: fewer frames are what a phone build needs most.

### The phone build (`serving/export_tflite.py`)

Until 2026-12-03 a TFLite build was a conversion of the ordinary ONNX export and nothing of
this document existed for it. It is now built on its own terms, in one command from the
checkpoints, and has what the ONNX builds have:

| | ONNX (`export_compact.py`) | TFLite (`export_tflite.py`) |
|---|---|---|
| Outputs | probs, emb, att, elements, atlas | the same |
| Detector in front of the classifier | an `If` inside the graph | entry points of one file: `spectrogram`, `detect`, `classify_spectrogram`; the app skips the last when p_song is below the threshold |
| Frames reused between windows | `previous_power` / `power_state` | `spectrogram_next(waveform, state)`: 44 of 400 frames computed |
| The whole thing in one call | the ungated graph | `classify` |
| Spectrogram | two-stage DFT, tables computed in the graph | TFLite's own FFT (RFFT2D): no tables, the model's STFT to 3e-6 |
| File | 86 kB (8-bit packed weights) | 707 kB, float32 |
| Checked against PyTorch | `--check-windows`, `--check-recording` | `tests/check_tflite.py` (real clips), `tests/check_tflite_export.py` (no data) |

`export/strnadi_merged_34k.tflite` (with `strnadi_merged_34k.json`: labels, tags, the places of
the tree, shapes, threshold, advance) is the model of section 11. On 400 clips and 150
consecutive windows of a recording:

- `classify` gives PyTorch's class on every clip and its tree place on every clip; the outputs
  differ by at most 1e-4 (the convolution-STFT build before: up to 0.008);
- `spectrogram` + `classify_spectrogram` give exactly what `classify` gives; `detect` makes the
  PyTorch detector's decision on every clip (p_song within 1e-6);
- `spectrogram_next` gives exactly the frames of `spectrogram` on every one of the 150 windows;
- digital silence, a single click, noise at 1e-7 and a half-silent window give finite outputs
  and PyTorch's class.

CPU time on one thread (this machine, busy; XNNPACK): `classify` 20 ms; through
`spectrogram_next` and `detect`, 3.7 ms for a window the detector rejects and 14 ms for one it
passes; without the reuse of frames 13 and 23 ms. A phone has not been timed.

What the build taught:

- **There is no half-precision build, and the one recommended until now was wrong.** A float16
  file gives NaN for digital silence, a click, or a window that is silent in part: the
  normalisation takes log(band + 1e-8), and 1e-8 is zero in half precision. It agreed with
  PyTorch on every recorded clip because a recording is never exactly silent; an app will send
  silence. The checks now include such windows. The network's weights alone would bear half
  precision (a class probability moves by 0.002); the STFT would not (its tables or its window
  in half precision move a probability by 0.06 to 0.11), and a TFLite file is converted as a
  whole.
- **The STFT should be the runtime's own.** As converted convolutions it is 2.4 MB of kernels,
  65 % of the time, and not the model's STFT (a probability moves by up to 0.008). As the
  two-stage DFT it is exact and 281 kB of tables. Written with `tf.signal.rfft` it is exact,
  34 kB, and takes the time of the two-stage DFT.
- **The converter turns outputs around.** onnx2tf moves channels to the last axis and left the
  element tags as (frames, tags). The exporter compares every converted output with ONNX
  Runtime and restores the order of the ONNX graph, and stops if neither order agrees.
- **Where the 707 kB are:** the mel filterbank (155 kB, stored once for both networks), the
  frequency-coordinate map the converter folds into a full constant (205 kB), the classifier's
  weights (137 kB) and the graphs of five entry points. Nothing is stored twice.

Not done for the phone: 8-bit weights (the dynamic-range file of the old conversion changes
the class of 7 clips in 400; full-integer quantisation needs calibration), a median that the
XNNPACK delegate takes over (TFLite's top-k is a fifth of the network's time), and a
measurement on a phone.

## 11. What to ship

**`efficient_34k` with the tree read out of its embedding, behind `detector_shared_w16`, 8-bit
weights, in one compact graph** (`runs/efficient_34k/final` with `tree_readout.pt`,
`runs/detector_shared_w16/final`):

| File (`export/`) | Size | Check |
|---|---|---|
| `strnadi_compact_gated_merged_34k.onnx`, the two in one graph | 86 kB (63 kB gzipped) | 400 windows: the class of the unrounded model on every one; the gate closes on no window the classifier calls a song |
| `strnadi_compact_stream_gated_merged_34k.onnx`, reusing the frames of the window before | 92 kB (64 kB) | 150 consecutive windows: the ordinary graph to 4e-7 |
| `strnadi_compact_merged_34k.onnx`, without the detector | 66 kB (53 kB) | 400 windows: the class of the unrounded model on every one |
| `strnadi_merged_34k.tflite` (+ `.json`), the phone build: entry points for the spectrogram (also from the frames of the window before), the detector and the classifier | 707 kB, float32 | 400 clips and 150 consecutive windows: every entry point as PyTorch (section "The phone build") |

**The service runs these files as they are** (`serving/pipeline.py`, since 2026-12-03):
MODEL_PATH is the one graph, no DETECTOR_PATH. A graph with the detector inside has an
optional input `open` that runs the classifier whatever the detector says; with it the service
keeps its gate (flagged windows and one on either side) and passes the spectrogram frames from
window to window, its scan step being the 0.4 s the graphs were exported with. The same network
at 5 bits is `strnadi_compact_stream_gated_efficient_34k.onnx` (77 kB) and at 8 bits without
the tree `strnadi_compact_stream_gated_efficient_34k_8bit.onnx` (88 kB). Each of the three went
through:

- `tests/check_serving_logic.py`, without a model: 945 simulated recordings (every boundary
  length, every pattern of detector answers over 1 to 6 windows, songs anywhere in 4 to 30 s)
  answered through a stand-in one-file graph exactly as through a detector and a classifier,
  the stand-in refusing a state that is not that of the window one step earlier;
- `tests/check_serving_one_file.py`, real graphs: against the service with separately exported
  graphs of the same rounded weights, the same segments, labels, element sequences and windows
  classified on 5 recordings (149 segments), on 384 clips of 64 awkward lengths from one sample
  to 7 s, and on silence, a click, a constant, NaN and full-scale noise; probabilities differ
  by 1e-6;
- `tests/check_serving.py` (33 awkward inputs), `tests/check_service_http.py` (17 uploads, no
  5xx), `tests/check_service_on_clips.py` and `tests/check_service_on_recordings.py`:

| Through the service: 25 held-out recordings, 627 annotated songs | Songs with a segment | Of those, right label | Segments on no annotated song, per minute | Windows the classifier saw |
|---|---|---|---|---|
| the model in use: `merged_190k_tags` behind the 8 k detector | 99.5 % | 97.4 % | 1.26 | 55 % |
| `efficient_34k`, unrounded, behind `detector_shared_w16` (two graphs) | 99.0 % | 96.8 % | 1.34 | 55 % |
| one file, 5-bit weights, frames reused | 99.0 % | 96.9 % | 1.39 | 55 % |
| one file, 8-bit weights, frames reused | 98.9 % | 97.1 % | 1.32 | 55 % |
| one file, 8-bit weights and the tree, frames reused | 98.9 % | 97.1 % | 1.32 | 55 % |

On clips of one window, the service's most common input, the 5-bit and the 8-bit file put a
segment on the song for 98.9 and 99.1 % of 658 clips of 3.5 s and for 98.6 and 98.3 % of 656
clips of 4 s, with the right label on 98.8 to 98.9 % of those; 95 % of 220 clips cut between
songs get no segment.

So the rounding and the one file cost nothing: the three files stand where the unrounded
network stands. What the table also shows is the network against the larger one in the
service: three songs of 627 fewer with a segment and two to four fewer right labels. That is
within what 627 songs can tell apart, and it is the number to look at before the smaller model
replaces the larger one.

It is the smallest network for which nothing that was measured on the clips is lost, with every
output the larger one has and one more:

| | The model in use (`merged_190k_tags`, ordinary export, 8 k detector) | `efficient_34k` with the tree read-out |
|---|---|---|
| Accuracy on held-out clips (three seeds) | 96.96 +- 0.22 % | 97.03 +- 0.15 % (+0.07 [-0.24, +0.39]) |
| Weights of the classifier | 190 k | 34 k, and 1,248 of the read-out |
| Bits per weight | 32 | 8 |
| Detector | 7,968 parameters, its own spectrogram | 2,848 parameters, the classifier's spectrogram |
| One file with both | 3.55 MB | 86 kB (63 kB gzipped) |
| 10 nearest neighbours in the embedding | 96.75 % (64 numbers) | 96.83 % (32 numbers) |
| Element tags: class read from the tags alone | 94.2 % | 92.9 % |
| Element tags: onset of the terminal elements, median error; within 0.1 s | 18 ms; 96.3 % | 20 ms; 95.3 % |
| Songs of whole recordings with a detection; of those labelled right | 99.7 %; 99.2 % | 99.4 %; 99.4 % |
| Place in the tree (species; class by the nearest place) | none | 99.3 %; 96.7 % (section 14) |

The weights are 8 bits wide and not 5 as first chosen. At 5 bits nineteen of 3,597 clips change
their class in this network; they happened to cancel, and in its sibling with the tree trained
in they did not (section 14). At 8 bits four change, and the file is 14 kB larger than
`strnadi_compact_gated_efficient_34k.onnx` (72 kB, 5 bits, no read-out), which stays in
`export/` for whoever needs the bytes.

Times are not in the table: the machine was busy when the last models were exported. Measured
in alternation on the same windows, the redesigned 39 k network (a little larger than this one)
took 7.4 ms for one window against 9.2 ms for the 0.19 M network in the same compact export, and
its streaming graph behind the detector 1.0 ms for a window without a song and 5.6 ms for one
with, against 2.0 and 7.4 ms for the ordinary compact graph and 3.4 and 15.3 ms for the graph of
`serving/export_gated.py`.

Other points of the same curve, each exported:

| If what matters most is | Model | Accuracy | Weights | File |
|---|---|---|---|---|
| accuracy | three `merged_49k_tags` averaged (`export/strnadi_compact_gated_3x49k.onnx`) | 97.30 % | 146 k | 178 kB with the detector |
| the smallest file | `lottery_49k_sparse70` (`export/strnadi_compact_gated_49k_sparse70.onnx`) | 96.71 +- 0.06 % (three seeds) | 14 k not zero | 65 kB with the detector |
| the fewest weights | `gmp_190k_sparse95` (`export/strnadi_compact_190k_sparse95.onnx`) | 96.62 +- 0.18 % (three seeds) | 9.4 k not zero | 65 kB |
| integer arithmetic only | `qat_w4a8_190k` or any of the float models through `evaluation/integer_graph.py` (`export/strnadi_int8_*.onnx`) | as in floating point | | 192 to 375 kB |

`efficient_39k` (96.90 +- 0.16 %, three seeds; `export/strnadi_compact_gated_efficient_39k.onnx`,
79 kB) is the same design with a third temporal block: the choice if the element onsets matter
more than five thousand weights (onsets 95.8 % within 0.1 s; class from the tags 93.9 %; whole
recordings 99.8 % of the songs found, 98.6 % of those labelled right, behind the detector the
same).

Not done: the rungs still training (the table above); the all-data model and whole-recording
check of anything below `efficient_34k`; the second and third seeds of the single-seed rows; the
patch-transformer design (`ending_patch_transformer`, paused at epoch 13 of 40: about 100 minutes
of GPU per fold); fine-tuning a pretrained encoder (section 12 ranks them frozen);
`mean_teacher_sed`, which waits for the owner's word on the distillation rule.

## 12. The pretrained encoders, frozen (`tools/probe_pretrained.py`)

Fine-tuning an encoder of 90 million weights over five folds costs GPU hours; ranking them
frozen costs none. Every encoder is run once over the 3,597 clips; a linear probe is trained on
the mean and maximum over time of its features, and a small temporal head (bottleneck, two
dilated convolutions, attentive statistics pooling; three seeds) on its frame series through a
fixed random projection to 1,024 numbers. Same folds as everything else; only the hand-labelled
clips of four folds, no weak labels, no augmentation. `logmel` is the control: the same two
probes on our own spectrogram.

| Encoder (frozen) | Linear probe | Temporal probe | macro-F1 | BhBl / BlBh recall |
|---|---|---|---|---|
| Bird-MAE | 88.57 % | 94.48 +- 0.36 % | 83.1 | 69 / 47 % |
| AudioProtoPNet | 91.63 % | 94.33 +- 0.06 % | 82.8 | 78 / 32 % |
| ConvNeXt-BirdSet | 90.96 % | 94.05 +- 0.09 % | 85.6 | 81 / 57 % |
| BEATs | 85.49 % | 91.19 +- 0.19 % | 75.7 | 55 / 28 % |
| `logmel` (no encoder) | 66.89 % | 88.22 +- 0.21 % | 65.8 | 53 / 8 % |

BirdAVES, EAT, Dasheng and AST: being probed.

The birdsong encoders put the temporal probe six points above the plain spectrogram and a
linear probe twenty points above it: they know a good deal about this task before seeing it.
None reaches what the small network trained on this data does (96.96 %), but they are frozen
and see a twentieth of the training material. Two cautions for anyone who fine-tunes one: the
recall of the two rare dialects is what separates them (BlBh between 28 and 57 %), not the
headline number; and the image the experiments run in on Modal has to be extended first
(`STRNADI_MODAL_EXTRA_PIP="transformers einops torchaudio"`).

## 13. Looking at the tree (`evaluation/atlas_views.py`)

    python -m evaluation.atlas_views <run> [--fold 0 | --final] [--colour source|recording|correct|longitude]
                                     [--cut BhBl,BlBh[,XB]] [--zoom yellowhammer[/BhBl]] [--separate]

One sheet per model, `figs/atlas_<run>_<fold or final>.png`, from the whole to the detail. Every
panel is a flat cut, two fixed directions of the embedding taken from the tree, so a clip keeps
its place when clips are added and two pictures of the same cut can be laid over each other
(a UMAP map bends the space and is refitted for every picture):

- **the tree**: the cosines between the leaves, grouped by species;
- **level 0**: every clip on the plane that separates the species;
- **level 1**: one panel per species, its clips on the plane of its leaves, coloured by class;
- **level 2**: one panel per class, its clips on the two main directions of what is left of them
  once the tree is taken out, coloured by source, recording, right / wrong or longitude: where a
  further level of the tree (recordings, places, individuals) would show before it is trained;
- **cuts** through any two or three leaves (`--cut BhBl,BlBh`): the clips between two leaves on
  such a cut are the confusions.

Five leaves span four directions, so no single plane keeps them all apart: a species with five
or more leaves gets a second level-1 panel, the third and fourth direction of its leaves, on
which the leaves that fall together on the first one part. A class that is a whole branch (the
unfinished song: section 14) is drawn as a diamond at the centre of its branch, the leaves as
stars around it; the dashed circle is the unit sphere the embeddings lie on, cut by the plane
of the picture (a clip on the rim lies in that plane, a clip near the middle of the circle
points out of it).

Every panel says how much of what it is meant to show is visible on it (the share of clips whose
5 nearest neighbours on the picture have their label): on the all-data `efficient_34k`, 99.8 %
for the species on level 0 and 97.5 % for the class on level 1. The leaves are the model's own
tree, its learned or fixed class places (`--places`), or, for a model trained with none, the
class centres of the clips shown; so it draws every model of this repository, also those trained
before the tree existed.

## 14. The second merge: `merged_34k_tags_tree`

Everything above that cost nothing, in one network: the redesigned body of `efficient_34k`
(34 thousand weights, 36 M multiply-adds), the element tags, and an embedding laid out as a
tree (`model/strnadnet_atlas.py`, trained with `atlas_weight=0.5`). The tree has two species,
the Yellowhammer with its five dialects as leaves and "no song"; the places are learned, only
the distances are prescribed. The unfinished song is not a leaf: it is a Yellowhammer by
definition and of no dialect, so its place is the Yellowhammer branch itself, the centre of
the dialects (`merged_34k_tags_atlas`, paused at epoch 15, is the other reading, a sixth leaf).

One seed, held-out clips, each scored by the fold model that never saw its recording:

| | `merged_190k_tags` (three seeds) | `efficient_34k` (three seeds) | `merged_34k_tags_tree` |
|---|---|---|---|
| Accuracy | 96.96 +- 0.22 % | 97.03 +- 0.15 % | 97.03 % (+0.06 [-0.36, +0.48] and -0.01 [-0.37, +0.36]) |
| macro-F1 | 92.4 | 92.4 | 92.7 |
| 10 nearest neighbours in the embedding | 96.75 % | 96.83 % | 96.97 % |
| Element tags: class read from the tags alone | 94.2 % | 92.9 % | 92.4 % |
| Element tags: onset of the terminal elements, median error; within 0.1 s | 18 ms; 96.3 % | 20 ms; 95.3 % | 19 ms; 95.6 % |

**The tree** (`evaluation/atlas_readout.py`, `figs/atlas_merged_34k_tags_tree_fold0.png`). Read
on its own, without the class head, the nearest place names the right species for 99.2 % of the
clips and the right class for 96.9 % (the head: 97.0 %; the two agree on 99.0 %). A clip is at
cosine 0.94 to its own place (median), 0.58 to the nearest other place of its species and -0.01
to another species. The centre, the unfinished song, is at 0.56 to every dialect; "no song" at
0.02 or less to everything. By class the nearest place is right for BC 96.5, BE 97.7, BhBl
91.1, BlBh 84.1, Unfinished 97.7, XB 97.5 and "no song" 84.4 %. One thing is not as
prescribed: the dialect leaves end at 0.15 to one another, a little further apart than their
band (0.2 to 0.5) allows. The classification pushes them apart and the band's penalty is soft;
the nesting holds (0.15 inside the species, 0.02 across).

**Bits.** Rounding is where this model differs from `efficient_34k`, and less than it seems.
The five fold models, nearest rounding, all layers:

| Bits | `efficient_34k`: accuracy; clips that change class | `merged_34k_tags_tree` |
|---|---|---|
| as trained | 97.16 % | 97.03 % |
| 8 | 97.11 %; 4 | 97.03 %; 2 |
| 7 | 97.16 %; 2 | 96.97 %; 6 |
| 6 | 97.16 %; 13 | 96.80 %; 15 |
| 5 | 97.19 %; 19 | 96.66 %; 23 |
| 4 | 96.75 %; 39 | 96.75 %; 31 |

At 5 bits about twenty clips in 3,597 change their class in either network. In `efficient_34k`
as many went right as wrong, which is why section 10 calls 5 bits free; here most went wrong.
The honest reading is that 5 bits move the answer of half a percent of the clips and the net
effect is anywhere within +-0.4 points; at 8 bits two to four clips move. Rounding with a look
at data (`evaluation/calibrated_compression.py`) helps a little and not enough: GPTQ 96.91 %
(6 clips) at 6 bits, 96.75 % (13) at 5, 96.36 % (42) at 4, and re-estimating the BatchNorm
statistics on 128 clips costs a point at any width. So the exported files have 8-bit weights,
11 kB more than 5-bit ones:

| File (`export/`) | Size | Check |
|---|---|---|
| `strnadi_compact_merged_34k_tree.onnx` | 65 kB (52 kB gzipped) | 400 windows: the class of the unrounded model on every one |
| `strnadi_compact_gated_merged_34k_tree.onnx`, behind `detector_shared_w16` | 85 kB (61 kB) | the same; the gate closes on no window the classifier calls a song |
| `strnadi_compact_stream_gated_merged_34k_tree.onnx`, reusing the frames of the window before | 90 kB (63 kB) | 150 consecutive windows: the ordinary graph to 3e-7 |

Each has a fifth output, `atlas`: the cosine of the embedding to the seven places (metadata
`atlas_places`). They are graphs of the network with the tree trained in, kept for looking at
that tree; they are not the ones to ship, for the reason that follows.

**What it lost: the songs of whole recordings.** On the clips nothing is lost. On the 663
annotated songs of the held-out recordings, with the model trained on all data:

| | `merged_190k_tags` | `efficient_34k` | `merged_34k_tags_tree` |
|---|---|---|---|
| Songs some window calls a song | | 99.8 % | 99.8 % |
| Songs with a detection, as the service finds them | 99.7 % | 99.4 % | 97.7 % |
| Of those, labelled right | 99.2 % | 99.4 % | 98.9 % |
| Detections that match no annotated song, per minute | | 1.4 | 2.0 |

The service finds songs by letting every window vote for the moment its temporal attention
peaks (`serving/scan.py`). The windows of the tree model see the song as before and point
less sharply at its ending: the votes of one song are spread over 0.78 s instead of 0.47 s
(median over the songs of nine recordings), and more detections land outside the tolerance
around the annotated song. It is the tree and not the training run: three fold models of the
tree run spread their votes over 0.99 to 1.24 s and give 92 to 94 % of the songs a detection,
three fold models of `efficient_34k`, one of each seed, 0.53 to 0.65 s and 98.5 to 100 % (five
recordings, 137 songs; the two groups do not overlap). The tree loss is applied to the
embedding, which is pooled with the attention weights, so it trains them too, and an embedding
that has to sit on a prescribed direction is served better by an average over more frames than
by a sharp look at the ending.

That explanation did not survive its test. `merged_34k_tags_tree_attention_kept` is the same
model with the tree loss kept away from the attention weights (`atlas_through_attention=False`:
the loss sees the same embedding pooled with the weights held fixed). Its all-data model gives
96.1 % of the 663 songs a detection, fewer than before, with the votes of one song spread over
1.3 s; on the clips it is at 96.72 % (-0.31 [-0.74, +0.11] against the tree model on the same
clips), with the tree intact (species right 99.5 %, the nearest place right for 97.1 %). So
the loss does not act through the attention weights; it must act through the frame series
they are computed from. A reading that fits, and was not tested: with a place for "a
Yellowhammer of no dialect" in the embedding, every frame of the first phrase is evidence for
it, and nothing pushes the attention to the one moment where the ending is or is missing. What
is certain is that where the attention peaks was never trained: the service has been using a
by-product of the classification, and a different objective gives a different by-product.

**The tree without retraining the network.** The places can be fitted afterwards instead: a
linear map of the embedding of the finished network (32 x 32 weights and a bias) and the leaf
places, trained with the same loss on the clips of the training folds, the network untouched
(`model/tree_readout.py`, `tools/fit_tree_readout.py`; fitting takes seconds). On
`efficient_34k`, held-out clips:

| | Tree trained into the network (`merged_34k_tags_tree`) | Tree fitted on `efficient_34k` afterwards |
|---|---|---|
| Species right by the nearest place | 99.2 % | 99.4 % |
| Class right by the nearest place (by the class head) | 96.9 % (97.0 %) | 96.7 to 96.8 % (97.2 %) |
| A clip to its own place; to the nearest other of its species; to another species | 0.94; 0.58; -0.01 | 0.99; 0.58; 0.01 |
| The centre (unfinished) to a dialect; dialects to one another | 0.56; 0.15 | 0.56; 0.14 |
| BhBl / BlBh / "no song" right by the nearest place | 91 / 84 / 84 % | 80 to 82 / 78 to 84 / 77 % |
| Songs of whole recordings with a detection | 97.7 % | 99.4 % (the network is not changed) |

The same geometry and the same species read-out; the rare classes are read less well from a
map that was fitted afterwards (drawing them more often while fitting helps BlBh, 84 %, and
not BhBl; a small non-linear map does not help: 96.4 to 96.5 %). It costs nothing anywhere
else, because nothing else changes, and a further species is a refit of a thousand weights.
That is the form in which the tree goes into the model that ships (section 11): `efficient_34k`
with the read-out of its all-data model (`runs/efficient_34k/final/tree_readout.pt`) as the
output `atlas` of the exported graph (`serving/export_compact.py --tree-readout`). In the
8-bit graph the nearest place is the one PyTorch gives on every one of 400 windows (cosines
within 0.025) and is the place of the class the head names on 99.8 % of them.
`evaluation/atlas_views.py` draws a model with a read-out beside it in the space of that tree
(`figs/atlas_efficient_34k_final.png`).

Training the tree into the network gives a better-ordered embedding (10 nearest neighbours
96.97 against 96.83 %) and would need the songs of whole recordings found by something other
than the peak of the attention. The obvious candidate does not do it as it is: letting every
window vote for the end of what its element tags mark, in place of the peak of its attention,
finds 80 to 82 % of the songs with any of the three models (nine recordings), so that would be
a piece of work on the service of its own.

Still open: a way for the service to find songs that does not lean on the attention, which
would make the tree-trained network usable; the read-out for the second and third seed of
`efficient_34k`; the variants of section "Where the time goes"
still to be trained (20 ms frames, ReLU, a separable first stage), now on `efficient_34k`
itself so that one that holds can be shipped. Not pursued: further seeds and the pruned half
of the tree-trained model.
