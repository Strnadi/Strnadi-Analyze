"""End-to-end check of the service code on whole recordings with annotated songs.

    python -m tests.check_service_on_recordings <model.onnx> [n_recordings, default 25] [min element confidence, default 0] [detector.onnx]

Runs `serving.pipeline.SongClassifier.classify`, exactly what `/classify` runs, on recordings of
the held-out Vizina males and compares the returned segments with the ornithologists' annotation:
how many annotated songs get a segment, and how many of those segments carry the right label.
(The same test with the PyTorch model on all recordings: `evaluation/whole_recording.py`.)

With a graph that tags elements, the elements the service returns for each song are compared
with the ornithologists' times as well: the start of the terminal part, the song's start and end,
and the number of terminal elements. These come from the tag track stitched over the whole
recording, not from single windows as in `evaluation/element_frames.py`.

`SONG_VOTING=curve` in the environment runs the service with curve voting (`serving/scan.py`), as
it does for `serving/app.py`.
"""

import os
import sys
import time

import numpy as np

from config import CLASSES
from serving.pipeline import SongClassifier
from training.data import read_table


def main():
    model_path = sys.argv[1]
    n_recordings = int(sys.argv[2]) if len(sys.argv) > 2 else 25
    min_element = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    detector = sys.argv[4] if len(sys.argv) > 4 else None
    classifier = SongClassifier(
        model_path,
        CLASSES,
        threads=4,
        min_element_confidence=min_element,
        detector_path=detector,
        voting=os.environ.get('SONG_VOTING', 'peak'),
        require_elements=os.environ.get('REQUIRE_ELEMENTS', '0') not in ('0', '', 'false'),
    )
    windows, classified, seconds = 0, 0, 0.0
    print(
        f'scanning with attention voting ({classifier.voting})'
        if classifier.has_attention
        else 'segmenter fallback'
    )

    songs = read_table('data/vizina_eval.csv')
    songs = songs[songs.split == 'test']
    recordings = sorted(songs.npy.unique())[:n_recordings]

    def compare_elements(segment, song):
        """One annotated song against the elements the service returned for it."""
        measured.append(segment['intervalSource'] == 'elements')
        terminals = [element for element in segment['elements'] if element['name'] != 'phrase']
        count_right.append(len(terminals) == int(is_true(song.has_d1)) + int(is_true(song.has_d2)))
        from_elements_right.append(segment['labelFromElements'] == song.label)
        if segment['elementsAgree'] is not None:
            agree.append(segment['elementsAgree'])
            if segment['elementsAgree']:
                right_when_agreeing.append(segment['label'] == song.label)
        if segment['intervalSource'] != 'elements':
            return
        if segment['elements'][0]['name'] == 'phrase':
            timing['song start'].append(segment['interval'][0] - song.t0)
        if terminals and np.isfinite(float(song.term_t0)):
            timing['terminal onset'].append(terminals[0]['start'] - float(song.term_t0))
            timing['song end'].append(segment['interval'][1] - song.t1)

    n_songs, found, right, extra, minutes = 0, 0, 0, 0, 0.0
    timing = {'terminal onset': [], 'song start': [], 'song end': []}
    count_right, measured, agree, right_when_agreeing, from_elements_right = [], [], [], [], []

    def is_true(value):
        return str(value).strip().lower() in ('true', '1', '1.0')

    for npy in recordings:
        audio = np.load(npy).astype(np.float32) / 32768.0
        minutes += len(audio) / 32000 / 60
        started = time.perf_counter()
        segments = classifier.classify(audio)['segments']
        seconds += time.perf_counter() - started
        windows += classifier.last_scan['windows']
        classified += classifier.last_scan['classified']
        used = np.zeros(len(segments), bool)
        for song in songs[songs.npy == npy].itertuples():
            n_songs += 1
            for index, segment in enumerate(segments):
                start, end = segment['interval']
                overlap = min(end, song.t1) - max(start, song.t0)
                if overlap >= 0.5 * (song.t1 - song.t0) and not used[index]:
                    used[index] = True
                    found += 1
                    # "Unknown" is a dialect the service was not sure enough to name
                    right += segment['label'] == song.label
                    if 'elements' in segment:
                        compare_elements(segment, song)
                    break
        extra += int((~used).sum())

    print(f'{len(recordings)} recordings, {minutes:.0f} min, {n_songs} annotated songs')
    print(f'annotated songs with a segment: {found / n_songs:.3f}')
    print(f'of those, right label: {right / max(found, 1):.3f}')
    print(f'segments matching no annotated song: {extra / minutes:.2f} per minute')
    print(
        f'windows the classifier saw: {classified / windows:.3f} of {windows}; '
        f'{seconds / minutes:.2f} s per minute of audio (4 threads, this machine as loaded as it was)'
    )
    if not measured:
        return
    print(f'songs whose interval is measured from their elements: {np.mean(measured):.3f}')
    print(f'right number of terminal elements: {np.mean(count_right):.3f}')
    print(f'class spelled by the elements is right: {np.mean(from_elements_right):.3f}')
    print(
        f'classifier and elements agree: {np.mean(agree):.3f}; '
        f'right label when they agree: {np.mean(right_when_agreeing):.3f}'
    )
    for name, errors in timing.items():
        errors = np.asarray(errors)
        print(
            f'{name}: median error {np.median(errors):+.3f} s, median absolute error '
            f'{np.median(np.abs(errors)):.3f} s, within 0.1 s {np.mean(np.abs(errors) <= 0.1):.3f}, '
            f'within 0.2 s {np.mean(np.abs(errors) <= 0.2):.3f} ({len(errors)} songs)'
        )


if __name__ == '__main__':
    main()
