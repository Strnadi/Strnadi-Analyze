"""End-to-end check of the service pipeline on a real annotated recording (needs the workspace and an exported
model): runs `serving.pipeline.SongClassifier` on ~90 s of a held-out Vizina male and prints its segments next to
the annotated songs, plus the edge cases the old runner crashed on (silence, a clip shorter than one window).

    python -m serving.export_onnx <run_dir> model.onnx
    python -m tests.check_serving model.onnx [detector.onnx]

Then the same service is given inputs nobody sends on purpose: every awkward length (nothing, one
sample, one sample either side of each number of windows), silence, a click, a constant, a square
wave at full scale, NaN and infinity, integer and 64-bit samples, a thousand times too loud or
too quiet. Each answer must pass `tests.check_serving_logic.check_answer`: it can be sent as JSON,
every time lies inside the recording, the window counts add up. With a detector the list is run
again with the gate on.
"""

import os
import sys
import numpy as np
import pandas as pd
from config import WS, CLASSES, SR
from serving.pipeline import SongClassifier
from tests.check_serving_logic import HOP, WIN, check_answer


def awkward_inputs(clf, y):
    """Unusual inputs the service must answer, each checked with `check_answer`."""
    rng = np.random.default_rng(0)
    lengths = [0, 1, 2, 320, 1024, SR // 2, SR, int(3.5 * SR), WIN - 1, WIN, WIN + 1]
    lengths += [WIN + HOP - 1, WIN + HOP, WIN + HOP + 1, WIN + 2 * HOP, 5 * SR, 8 * SR + 17]
    cases = {f'the first {n} samples': y[:n] for n in lengths}
    cases |= {f'the last {n} samples': y[len(y) - n :] for n in (int(3.5 * SR), WIN, WIN + HOP)}
    time = np.arange(6 * SR) / SR
    with_gap = y[: 8 * SR].copy()
    with_gap[3 * SR : 4 * SR] = 0  # a second of digital silence inside
    broken = y[: 6 * SR].copy()
    broken[SR : SR + 100] = np.nan
    broken[2 * SR] = np.inf
    broken[3 * SR] = -np.inf
    click = np.zeros(5 * SR, np.float32)
    click[2 * SR] = 1.0
    cases |= {
        'digital silence, 4 s': np.zeros(WIN, np.float32),
        'digital silence, 10 s': np.zeros(10 * SR, np.float32),
        'faint noise': rng.normal(0, 1e-5, 6 * SR).astype(np.float32),
        'a constant': np.full(5 * SR, 0.3, np.float32),
        'one click in silence': click,
        'a square wave at full scale': np.sign(np.sin(2 * np.pi * 5000 * time)).astype(np.float32),
        'a second of digital silence inside': with_gap,
        'NaN and infinity inside': broken,
        'only NaN': np.full(WIN, np.nan, np.float32),
        '16-bit integers': (y[: 6 * SR] * 32767).astype(np.int16),
        '64-bit samples': y[: 6 * SR].astype(np.float64),
        'a thousand times too loud': y[: 6 * SR] * 1000,
        'a million times too quiet': y[: 6 * SR] * 1e-6,
    }
    for name, samples in cases.items():
        try:
            answer = clf.classify(samples, tags=True)
            check_answer(answer, len(samples), tags=True)
        except Exception as error:
            raise AssertionError(f'{name}: {type(error).__name__}: {error}') from error
        if 'silence' in name or name in ('a constant', 'only NaN', 'the first 0 samples'):
            assert answer['segments'] == [], (name, answer['segments'])

    # loudness does not matter: the graph normalises every window
    def songs_of(samples):
        return [(s['label'], round(s['ending'], 1)) for s in clf.classify(samples)['segments']]

    reference = songs_of(y[: 30 * SR])
    assert reference, 'the excerpt should hold songs'
    assert songs_of(y[: 30 * SR] * 1000) == reference == songs_of(y[: 30 * SR] * 1e-3)
    assert songs_of((y[: 30 * SR] * 32767).astype(np.int16)) == reference
    # the entry point takes one channel
    try:
        clf.classify(np.stack([y[:WIN], y[:WIN]]))
    except ValueError:
        pass
    else:
        raise AssertionError('two channels were accepted as a mono waveform')
    return len(cases)


def main():
    # the options of `serving/app.py`, from the same environment variables
    options = {
        'voting': os.environ.get('SONG_VOTING', 'peak'),
        'require_elements': os.environ.get('REQUIRE_ELEMENTS', '0') not in ('0', '', 'false'),
    }
    clf = SongClassifier(sys.argv[1], CLASSES, threads=2, **options)
    V = pd.read_csv(f'{WS}/data/vizina_eval.csv', dtype={'indiv': str})
    V = V[V.split == 'test']
    npy, g = max(V.groupby('npy'), key=lambda kv: len(kv[1]))
    g = g.sort_values('t0')
    lo = max(0.0, g.t0.iloc[0] - 3)
    hi = lo + 90
    y = np.asarray(np.load(npy, mmap_mode='r')[int(lo * SR) : int(hi * SR)], np.float32) / 32768
    out = clf.classify(y)
    truth = g[(g.t1 <= hi)]
    print(f'annotated songs in the excerpt: {len(truth)} ({truth.label.value_counts().to_dict()})')
    print(f'pipeline segments: {len(out["segments"])}, representant {out["representantId"]}')
    hit = 0
    for r in truth.itertuples():
        m = [
            s
            for s in out['segments']
            if min(s['interval'][1], r.t1 - lo) - max(s['interval'][0], r.t0 - lo)
            >= 0.5 * (r.t1 - r.t0)
        ]
        hit += bool(m)
        print(
            f'  {r.t0 - lo:6.1f}-{r.t1 - lo:6.1f} s  {r.label:10s} -> {m[0]["label"] if m else "missed"}'
        )
    print(f'detected {hit} of {len(truth)}')
    seg = out['segments'][0] if out['segments'] else None
    # the keys of the first contract are always there; newer graphs add to them (pipeline.response)
    assert seg is None or (
        abs(sum(seg['fullPredictions'].values()) - 1) < 1e-3
        and {'interval', 'label', 'isRepresentant', 'fullPredictions'} <= set(seg)
    )
    silence = clf.classify(np.zeros(5 * SR, np.float32))  # silence: no crash, empty result
    assert silence['representantId'] == -1 and silence['segments'] == []
    assert isinstance(clf.classify(y[:SR])['segments'], list)  # shorter than one window
    exact = clf.classify(y[: 4 * SR])  # exactly one window
    assert isinstance(exact['segments'], list) and exact['duration'] == 4.0
    print('serving ok')
    print(f'{awkward_inputs(clf, y)} awkward inputs answered soundly without a detector')
    if len(sys.argv) > 2:
        gated = SongClassifier(
            sys.argv[1], CLASSES, threads=2, detector_path=sys.argv[2], **options
        )
        print(f'{awkward_inputs(gated, y)} awkward inputs answered soundly with the detector gate')


if __name__ == '__main__':
    main()
