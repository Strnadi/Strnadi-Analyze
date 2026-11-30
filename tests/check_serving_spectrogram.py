"""The spectrogram the service computes once per scan is the one the model computes per window.

    python -m tests.check_serving_spectrogram
    python -m tests.check_serving_spectrogram <waveform.onnx> <network.onnx> [n_recordings, default 3] [detector_waveform.onnx detector_network.onnx]

`serving/spectrogram.py` gives the windows of a scan slices of one shared STFT. Without arguments
this compares it, on noise with a loud click, with `layers/stft_power.py` run on every window
alone: windows that overlap, windows far apart, the first and the last window of a recording, a
window whose start is not a whole frame, and both hops in use (10 ms classifier, 20 ms detector).

With a graph exported twice, with and without `--network-only`, it also runs the whole service
on held-out recordings with each and compares what comes back: the same segments, and how far the
probabilities, element times and embeddings are apart. With a detector, also exported both ways,
the same comparison is made with the gate on. The two kinds take turns on every recording, so the
seconds per minute of audio printed for each were measured under the same load.
"""

import sys
import time

import numpy as np
import torch

from config import CLASSES
from layers.stft_power import StftPower
from serving.spectrogram import windows_power

WINDOW = 128000


def check_against_layer():
    rng = np.random.default_rng(0)
    samples = (rng.normal(0, 0.05, 32000 * 30)).astype(np.float32)
    samples[200000:200040] = 0.9  # a click: the loudest sample differs from window to window
    last = len(samples) - WINDOW
    worst = 0.0
    for hop, bins in ((320, (48, 353)), (640, (0, 513))):
        layer = StftPower(1024, hop, *bins).eval()
        scan = [index * 12800 for index in range(20)]  # 0.4 s apart: frames are shared
        apart = [12800 * 40, last - last % hop]  # far from the others
        unaligned = [12800 * 3 + 7, last]  # not a whole frame: computed alone
        starts = scan + apart + unaligned
        ours = windows_power(samples, starts, WINDOW, 1024, hop, bins)
        assert ours.shape == (len(starts), WINDOW // hop, bins[1] - bins[0]), ours.shape
        assert ours.flags.c_contiguous and ours.dtype == np.float32
        for index, start in enumerate(starts):
            window = torch.from_numpy(samples[start : start + WINDOW])
            window = window / window.abs().max().clamp_min(1e-6) * 0.5
            with torch.no_grad():
                theirs = layer(window[None])[0].numpy()
            # compared as the network sees it: on the log scale, where it has any energy
            difference = np.abs(np.log(ours[index].T + 1e-8) - np.log(theirs + 1e-8))
            worst = max(worst, float(difference.max()))
            assert difference.max() < 1e-3, (hop, start, float(difference.max()))
    print(
        f'shared STFT equals the layer on every window; largest difference of the log power {worst:.1e}'
    )


def check_service(waveform_path, network_path, n_recordings, detector_paths=(None, None)):
    from serving.pipeline import SongClassifier
    from training.data import read_table

    songs = read_table('data/vizina_eval.csv')
    recordings = sorted(songs[songs.split == 'test'].npy.unique())[:n_recordings]
    pair = [
        SongClassifier(path, CLASSES, threads=4, detector_path=detector_path)
        for path, detector_path in zip((waveform_path, network_path), detector_paths)
    ]
    kinds = [classifier.feed['input'] for classifier in pair]
    assert kinds == ['waveform', 'power'], f'expected a waveform and a network-only graph: {kinds}'
    if pair[0].detector:
        kinds = [classifier.detector_feed['input'] for classifier in pair]
        assert kinds == ['waveform', 'power'], f'detectors in the wrong order: {kinds}'
    seconds, minutes, windows, classified = [0.0, 0.0], 0.0, 0, [0, 0]
    n_segments, worst = 0, {'probability': 0.0, 'element time': 0.0, 'embedding': 0.0, 'tag': 0.0}
    for npy in recordings:
        audio = np.load(npy).astype(np.float32) / 32768.0
        minutes += len(audio) / 32000 / 60
        answers = []
        for index, classifier in enumerate(pair):
            started = time.perf_counter()
            answers.append(classifier.classify(audio, tags=True))
            seconds[index] += time.perf_counter() - started
            classified[index] += classifier.last_scan['classified']
        windows += pair[0].last_scan['windows']
        first, second = answers
        assert len(first['segments']) == len(second['segments']), 'different number of segments'
        assert first['representantId'] == second['representantId']
        for a, b in zip(first['segments'], second['segments']):
            n_segments += 1
            assert a['label'] == b['label'], (a['label'], b['label'])
            assert a.get('elementSequence') == b.get('elementSequence')
            assert np.allclose(a['interval'], b['interval'], atol=2e-3), (
                a['interval'],
                b['interval'],
            )
            worst['probability'] = max(
                worst['probability'],
                max(
                    abs(a['fullPredictions'][name] - b['fullPredictions'][name]) for name in CLASSES
                ),
            )
            for one, other in zip(a.get('elements', []), b.get('elements', [])):
                worst['element time'] = max(
                    worst['element time'],
                    abs(one['start'] - other['start']),
                    abs(one['end'] - other['end']),
                )
            if 'embedding' in a:
                difference = np.abs(np.asarray(a['embedding']) - np.asarray(b['embedding'])).max()
                worst['embedding'] = max(worst['embedding'], float(difference))
        if first.get('tags'):
            difference = np.abs(
                np.asarray(first['tags']['probabilities'])
                - np.asarray(second['tags']['probabilities'])
            ).max()
            worst['tag'] = max(worst['tag'], float(difference))
    gate = 'with the detector gate' if pair[0].detector else 'without a detector'
    print(
        f'{len(recordings)} recordings, {minutes:.0f} min, {n_segments} segments, {gate}: same '
        'segments, labels and element sequences; largest differences: '
        + ', '.join(f'{name} {value:.1e}' for name, value in worst.items())
    )
    print(
        f'  seconds per minute of audio (4 threads, in turns on this machine): waveform graphs '
        f'{seconds[0] / minutes:.2f}, network-only graphs {seconds[1] / minutes:.2f} '
        f'(x{seconds[0] / seconds[1]:.2f}); windows classified {classified[0] / windows:.3f} / '
        f'{classified[1] / windows:.3f} of {windows}'
    )
    return seconds[1] / minutes


def main():
    check_against_layer()
    if len(sys.argv) > 2:
        n_recordings = int(sys.argv[3]) if len(sys.argv) > 3 else 3
        check_service(sys.argv[1], sys.argv[2], n_recordings)
        if len(sys.argv) > 5:
            check_service(sys.argv[1], sys.argv[2], n_recordings, sys.argv[4:6])


if __name__ == '__main__':
    main()
