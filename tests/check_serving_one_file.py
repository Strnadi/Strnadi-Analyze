"""The service with ONE graph that holds the detector and the classifier gives the answers of the
service with the two graphs side by side.

    python -m tests.check_serving_one_file <one_file.onnx> <classifier.onnx> <detector.onnx> [n_recordings, default 5]

    one_file.onnx    serving/export_compact.py <classifier.pt> ... --detector <detector.pt>
                     --round-bits N [--advance-seconds 0.4]
    classifier.onnx  serving/export_onnx.py <classifier.pt> ... --network-only --round-bits=N
    detector.onnx    serving/export_onnx.py <detector.pt> ... --network-only --round-bits=8

`serving/pipeline.py` runs a one-file graph one window at a time, opens its gate for the windows
beside a flagged one and hands it the spectrogram frames of the window before
(`SongClassifier.gated_windows`). `tests/check_serving_logic.py` shows on stand-ins that this is
the same scan and the same gate for every length and every pattern of detector answers. This is
the same statement about real graphs and real audio. The two services hold the same rounded
weights, so what comes back should differ by rounding in the arithmetic and by nothing else:

1. whole recordings of the held-out Vizina males: the same segments with the same labels, element
   sequences and intervals, the same windows classified; how far probabilities, element times,
   embeddings and tags are apart;
2. clips cut from them at every awkward length (one sample either side of each number of windows,
   3.5 s, shorter than a window), starting inside and outside songs;
3. what nobody records and an app will send: nothing, one sample, digital silence, a click, a
   constant, NaN, full-scale noise.

Every answer also has to pass `tests.check_serving_logic.check_answer`. Needs the workspace.
"""

import sys
import time

import numpy as np

from config import CLASSES
from serving.pipeline import SongClassifier
from tests.check_serving_logic import boundary_lengths, check_answer

SR = 32000


class Differences:
    """Compares two answers of the service; remembers the largest numeric differences."""

    def __init__(self):
        self.worst = {'probability': 0.0, 'time': 0.0, 'embedding': 0.0, 'tag': 0.0}
        self.answers = self.segments = 0

    def compare(self, first, second, what):
        self.answers += 1
        assert first['scan'] == second['scan'], (what, first['scan'], second['scan'])
        assert len(first['segments']) == len(second['segments']), (what, 'number of segments')
        assert first['representantId'] == second['representantId'], what
        for a, b in zip(first['segments'], second['segments']):
            self.segments += 1
            assert a['label'] == b['label'], (what, a['label'], b['label'])
            assert a.get('elementSequence') == b.get('elementSequence'), what
            assert a.get('intervalSource') == b.get('intervalSource'), what
            assert a.get('labelFromElements') == b.get('labelFromElements'), what
            times = [abs(x - y) for x, y in zip(a['interval'], b['interval'])]
            for one, other in zip(a.get('elements', []), b.get('elements', [])):
                assert one['name'] == other['name'], what
                times += [abs(one['start'] - other['start']), abs(one['end'] - other['end'])]
            self.worst['time'] = max(self.worst['time'], *times)
            self.worst['probability'] = max(
                self.worst['probability'],
                *(abs(a['fullPredictions'][name] - b['fullPredictions'][name]) for name in CLASSES),
            )
            if 'embedding' in a:
                difference = np.abs(np.asarray(a['embedding']) - np.asarray(b['embedding'])).max()
                self.worst['embedding'] = max(self.worst['embedding'], float(difference))
        assert ('tags' in first) == ('tags' in second), what
        if first.get('tags'):
            ours, theirs = (np.asarray(x['tags']['probabilities']) for x in (first, second))
            assert ours.shape == theirs.shape, (what, ours.shape, theirs.shape)
            self.worst['tag'] = max(self.worst['tag'], float(np.abs(ours - theirs).max()))

    def close(self):
        """The differences are those of arithmetic, not of another answer."""
        limits = {'probability': 2e-3, 'time': 2e-3, 'embedding': 2e-2, 'tag': 2e-3}
        for name, limit in limits.items():
            assert self.worst[name] <= limit, (name, self.worst[name], limit)

    def __str__(self):
        return ', '.join(f'{name} {value:.1e}' for name, value in self.worst.items())


def main():
    from training.data import read_table

    one_file_path, classifier_path, detector_path = sys.argv[1:4]
    n_recordings = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    one = SongClassifier(one_file_path, CLASSES, threads=2)
    two = SongClassifier(classifier_path, CLASSES, threads=2, detector_path=detector_path)
    assert one.one_file and not two.one_file
    kind = 'keeps the frames of the window before' if one.state_shape else 'computes every frame'
    print(f'{one_file_path}: one graph with the detector inside, {kind}')

    songs = read_table('data/vizina_eval.csv')
    songs = songs[songs.split == 'test']
    recordings = sorted(songs.npy.unique())[:n_recordings]

    # --- 1. whole recordings
    differences = Differences()
    seconds, minutes, windows, classified = [0.0, 0.0], 0.0, 0, 0
    audio_of = {}
    for npy in recordings:
        audio = np.load(npy).astype(np.float32) / 32768.0
        audio_of[npy] = audio
        minutes += len(audio) / SR / 60
        answers = []
        for index, service in enumerate((one, two)):
            started = time.perf_counter()
            answers.append(service.classify(audio, tags=True))
            seconds[index] += time.perf_counter() - started
            check_answer(answers[-1], len(audio), tags=True)
        differences.compare(*answers, npy)
        windows += one.last_scan['windows']
        classified += one.last_scan['classified']
    differences.close()
    print(
        f'1. {len(recordings)} recordings, {minutes:.0f} min, {differences.segments} segments: the '
        f'same segments, labels, element sequences and windows classified ({classified} of '
        f'{windows}); largest differences: {differences}'
    )
    print(
        f'   seconds per minute of audio (2 threads, in turns): one file {seconds[0] / minutes:.2f}, '
        f'two graphs {seconds[1] / minutes:.2f}'
    )

    # --- 2. clips of every awkward length, cut where a song ends and where none is
    differences = Differences()
    lengths = [n for n in boundary_lengths() if n > 0]
    generator = np.random.default_rng(0)
    for npy in recordings[:3]:
        audio = audio_of[npy]
        endings = songs[songs.npy == npy].t1.values
        for n_samples in lengths:
            # a clip that ends 0.6 s after an annotated song, and one from anywhere
            ending = float(generator.choice(endings)) + 0.6
            starts = [
                int(ending * SR) - n_samples,
                int(generator.integers(0, len(audio) - n_samples)),
            ]
            for start in starts:
                start = max(0, min(start, len(audio) - n_samples))
                clip = audio[start : start + n_samples]
                answers = [service.classify(clip, tags=True) for service in (one, two)]
                check_answer(answers[0], len(clip), tags=True)
                differences.compare(*answers, (npy, start, n_samples))
    differences.close()
    print(
        f'2. {differences.answers} clips of {len(lengths)} lengths from {lengths[0]} samples to '
        f'{lengths[-1] / SR:.1f} s: the same answers ({differences.segments} segments); largest '
        f'differences: {differences}'
    )

    # --- 3. inputs nobody records
    differences = Differences()
    awkward = {
        'nothing': np.zeros(0, np.float32),
        'one sample': np.full(1, 0.3, np.float32),
        'silence, 4 s': np.zeros(4 * SR, np.float32),
        'silence, 10 s': np.zeros(10 * SR, np.float32),
        'a click': np.eye(1, 6 * SR, 3 * SR, dtype=np.float32)[0],
        'a constant': np.full(5 * SR, 0.25, np.float32),
        'noise at full scale': generator.uniform(-1, 1, 7 * SR).astype(np.float32),
        'NaN and infinity': np.where(
            generator.random(5 * SR) < 0.01, np.nan, generator.normal(0, 0.1, 5 * SR)
        ).astype(np.float32),
        'half silent': np.concatenate([np.zeros(3 * SR), generator.normal(0, 0.1, 3 * SR)]).astype(
            np.float32
        ),
    }
    for name, audio in awkward.items():
        answers = [service.classify(audio, tags=True) for service in (one, two)]
        check_answer(answers[0], len(audio), tags=True)
        differences.compare(*answers, name)
    differences.close()
    print(f'3. {", ".join(awkward)}: the same answers; largest differences: {differences}')
    print('the one graph answers as the two graphs do')


if __name__ == '__main__':
    main()
