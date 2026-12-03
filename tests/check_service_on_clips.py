"""The service on short clips: recordings of one window, and of a few.

    python -m tests.check_service_on_clips <model.onnx> [detector.onnx] [every n-th song, default 1]

A clip library holds thousands of 4 s clips and some of 3.5 s; each is one window for the service.
Revision 470256b returned nothing for them (one window cannot reach the vote a song needs) and
crashed on them with a detector gate (the mask of windows was three long for one window). This
cuts such clips from the held-out Vizina males and runs `SongClassifier.classify`, what
`/classify` runs, on each:

    song clips      a clip of each length that ends 0.6 s after an annotated song: is there a
                    segment that covers the song, and does it carry the song's label?
    quiet clips     4 s from the middle of a gap of at least 8 s between annotated songs. Not
                    every song is annotated, so "no segment" is expected for most, not all.

Checked on every answer: no segment and no element reaches outside the clip.
"""

import os
import sys

import numpy as np

from config import CLASSES
from serving.pipeline import SR, SongClassifier
from training.data import read_table

LENGTHS = (3.5, 4.0, 4.4, 4.8, 5.2, 6.0, 8.0)  # seconds: 1, 1, 2, 3, 4, 6 and 11 windows
AFTER_SONG = 0.6  # the clip ends this long after the song (the quiet last element is inside)


def inside(answer, duration):
    """Every interval and element of the answer lies in [0, duration]."""
    spans = [segment['interval'] for segment in answer['segments']]
    spans += [(element['start'], element['end']) for element in answer.get('elements', [])]
    spans += [
        (element['start'], element['end'])
        for segment in answer['segments']
        for element in segment.get('elements', [])
    ]
    return all(-1e-6 <= start <= end <= duration + 1e-6 for start, end in spans)


def main():
    arguments = [argument for argument in sys.argv[1:]]
    model_path = arguments[0]
    detector = arguments[1] if len(arguments) > 1 and not arguments[1].isdigit() else None
    step = int(arguments[-1]) if arguments[-1].isdigit() else 1
    classifier = SongClassifier(
        model_path,
        CLASSES,
        threads=4,
        detector_path=detector,
        voting=os.environ.get('SONG_VOTING', 'peak'),
        require_elements=os.environ.get('REQUIRE_ELEMENTS', '0') not in ('0', '', 'false'),
    )
    print('with the detector gate' if detector else 'without a detector')

    songs = read_table('data/vizina_eval.csv')
    songs = songs[songs.split == 'test'].sort_values(['npy', 't0'])
    audio = {npy: np.load(npy, mmap_mode='r') for npy in songs.npy.unique()}

    def clip(npy, start, seconds):
        first = int(round(start * SR))
        return np.asarray(audio[npy][first : first + int(round(seconds * SR))], np.float32) / 32768

    all_inside = True
    for seconds in LENGTHS:
        n_clips, found, right, windows = 0, 0, 0, set()
        # the one-window lengths on every song, the longer ones on a sample
        for song in songs.iloc[:: step if seconds <= 4.0 else 3 * step].itertuples():
            start = song.t1 + AFTER_SONG - seconds
            if start < 0 or (start + seconds) * SR > len(audio[song.npy]):
                continue
            answer = classifier.classify(clip(song.npy, start, seconds))
            all_inside &= inside(answer, seconds)
            windows.add(answer['scan']['windows'])
            n_clips += 1
            song_start, song_end = max(song.t0 - start, 0.0), song.t1 - start
            for segment in answer['segments']:
                overlap = min(segment['interval'][1], song_end) - max(
                    segment['interval'][0], song_start
                )
                if overlap >= 0.5 * (song_end - song_start):
                    found += 1
                    right += segment['label'] == song.label
                    break
        print(
            f'{seconds:.1f} s clips ({sorted(windows)} windows): {n_clips} with a song, segment '
            f'on the song {found / n_clips:.3f}, right label of those {right / max(found, 1):.3f}'
        )

    n_quiet, empty = 0, 0
    for npy, group in songs.groupby('npy'):
        ends, starts = group.t1.to_numpy()[:-1], group.t0.to_numpy()[1:]
        for gap_start, gap_end in zip(ends, starts):
            if gap_end - gap_start < 8.0:
                continue
            answer = classifier.classify(clip(npy, (gap_start + gap_end) / 2 - 2.0, 4.0))
            all_inside &= inside(answer, 4.0)
            n_quiet += 1
            empty += not answer['segments']
    print(f'4.0 s clips between songs: {n_quiet}, without a segment {empty / max(n_quiet, 1):.3f}')

    silence = classifier.classify(np.zeros(4 * SR, np.float32))
    assert silence['segments'] == [], 'a segment in digital silence'
    assert all_inside, 'a segment or an element reaches outside its clip'
    print('no segment or element outside its clip; silence gives no segment')


if __name__ == '__main__':
    main()
