# Smaller and faster: what was measured on 2026-12-02

All numbers are on the 3,597 held-out clips of the final label table, every clip scored by the
fold model that never saw its recording. Model: `merged_190k_tags` (0.19 M parameters, tuned
combined recipe with per-frame element tags; three seeds 96.96 +- 0.22 %, the seed used below
97.16 %). Tools: `evaluation/compression.py`, `serving/export_gated.py`.

## Without any retraining

| Change to the trained network | Accuracy | Errors | Change |
|---|---|---|---|
| none (float32) | 97.16 % | 102 | |
| weights rounded to 8 / 6 / 4 bits | 97.19 / 97.19 / 97.25 % | 101 / 101 / 99 | none |
| weights rounded to 3 bits | 96.47 % | 127 | -0.70 |
| weights rounded to 2 bits | 27.91 % | 2,593 | collapse |
| ternary weights | 1.78 % | 3,533 | collapse |
| 30 % of the weights set to zero | 97.14 % | 103 | none |
| 50 % | 95.08 % | 177 | -2.09 |
| 70 % and more | below 40 % | | collapse |

| Graph of the network (after the STFT) | File | Accuracy | One window, one thread (x86 server) |
|---|---|---|---|
| float32 | 0.78 MB | 97.16 % | 4.4 ms |
| float16 | 0.42 MB | 97.16 % (identical answers) | 4.7 ms |
| int8, ranges found at run time | 0.27 MB | 97.19 % | 25.5 ms |
| int8, calibrated on 256 training clips | 0.34 MB | 96.94 % (-0.22, 8 more errors) | 8.1 ms |

- **float16 is free**: half the file, the same answers. It is the format to ship.
- **int8 buys size, not speed, on this processor**: both 8-bit graphs are slower than float32
  (ONNX Runtime's integer convolutions on a network this small). On a phone's ARM processor the
  order may be the other way round; that has to be timed there.
- **Four bits per weight are enough** with no retraining: 187 k weights x 4 bits = 94 kB.
  `serving/export_compact.py` writes such a file (weights as packed integers that the graph
  unpacks when it is loaded).
- Below four bits and above 30 % zeros the network has to be TRAINED with the constraint, or
  compressed with a look at calibration data: `docs/SMALLEST_MODEL.md` has both.

The spectrogram front-end is not in these graphs: it stays in floating point (a power spectrum
spans ten orders of magnitude before its logarithm). In the one-file graphs of
`serving/export_onnx.py` the STFT kernel is 2.5 MB, three times the network;
`serving/export_compact.py` computes the same spectrogram with nothing stored and a sixth of the
arithmetic (`docs/SMALLEST_MODEL.md`, section 3).

## Detector and classifier in one graph

`python -m serving.export_gated <detector.onnx> <classifier.onnx> <out.onnx>`: the 8-thousand-
parameter detector runs first; the classifier (and its STFT) sit in the `then` branch of an `If`
and are not evaluated when the detector hears no song.

| | Separate files | One gated graph |
|---|---|---|
| Size | 2.58 + 3.43 = 6.0 MB | 3.55 MB (the STFT kernel is stored once) |
| A window without a song | detector, then nothing | 3.4 ms |
| A window with a song | | 15.3 ms |
| The classifier alone, every window | 13.6 ms | |

Checked on 400 real windows (all 64 "no song" clips and 336 others): where the gate opens the
outputs equal the classifier's own to the last bit; the gate stayed closed on 2 windows the
classifier alone would have named a song.

Limits: `If` takes one condition per call, so the saving exists for one window per call (a phone
listening live), not for the service's batched scan, which gates per window in Python and
computes the STFT once for all windows. In this graph the two STFTs (20 ms frames for the
detector, 10 ms for the classifier) are both computed for a window with a song. A detector
trained on the classifier's frames now exists (`detector_shared_w16`), and
`serving/export_compact.py --detector` puts it and the classifier behind one spectrogram:
152 kB, 2.0 ms closed, 6.7 ms open (`docs/SMALLEST_MODEL.md`, sections 3 and 4).

## The detector as a song / no-song classifier

Held-out clips, threshold 0.5 (3,533 clips with a song, 64 without; the "without" numbers rest on
64 clips):

| Detector | song -> song | song -> none | none -> song | none -> none | Recall | Specificity |
|---|---|---|---|---|---|---|
| 8 k, trained on the classifier's scan | 3,508 | 25 | 10 | 54 | 99.3 % | 84 % |
| 8 k, human + BirdNET labels | 3,464 | 69 | 7 | 57 | 98.0 % | 89 % |
| 44 k, trained on the classifier's scan | 3,508 | 25 | 10 | 54 | 99.3 % | 84 % |
| 44 k, human + BirdNET labels | 3,488 | 45 | 6 | 58 | 98.7 % | 91 % |
| 112 k BC-ResNet, human + BirdNET labels | 3,486 | 47 | 11 | 53 | 98.7 % | 83 % |

More than half of the songs each detector misses are "Unfinished" ones (14 of 25 for the first
row). At threshold 0.3 the first detector misses 15 songs and passes 16 of the 64 empty clips.

## Suspect labels by embedding (`evaluation/label_suspects.py`)

Every clip embedded by the fold model that never saw it (three seeds of
`merged_190k_tags_fixed_directions`), its label compared with its ten nearest neighbours from
other recordings.

- **On the labels as they were before the audit** the embedding flags 255 clips; 200 of them
  are among the 225 the audit relabelled (89 % of those found), 50 the audit confirmed, 5 it
  never saw. For 99 % of the flagged-and-relabelled clips the neighbours name the label the audit
  chose. (Optimistic: the models were trained on the audited labels of the other recordings.)
- **On the labels as they are now** it flags 60 clips: 49 the audit confirmed against the models
  (the hard cases stay hard), 5 with a label the audit gave, and **6 that nobody has looked at**
  (2 BhBl, 2 XB, 1 BlBh whose neighbours are Unfinished, 1 Unfinished among BlBh). List:
  `results/label_suspects_merged_190k_tags_fixed_directions.csv`.

So this route agrees with the audit and finds little that is new: on the labelled clips the loop
"model disagrees -> look -> correct -> retrain" has nearly run out. Its next turn needs new
clips (the machine-labelled songs and the new data set), not another pass over these.
