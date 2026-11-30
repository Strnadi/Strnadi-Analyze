"""The service's logic on simulated recordings of every length, without a model.

    python -m tests.check_serving_logic [seed, default 0]

Two errors on short clips reached a pushed revision (470256b): one window returned no song, and
one or two windows crashed the detector gate. Both sit in the code between the model and the
answer, which no test exercised for unusual lengths. This runs that code (`serving/pipeline.py`,
`serving/scan.py`, `serving/elements.py`) with stand-ins for the two ONNX graphs, so thousands of
recordings take seconds and need no model file.

The stand-in classifier hears what a scripted recording holds: a window names a song's class when
the song's ending lies in the window, says "Unfinished" for a song that runs out of the window,
and "None" otherwise; its attention peaks at the ending and its tags follow the song's elements.
The stand-in detector fires on every window that holds a part of a song. Each window finds out
where it is from the audio itself (sample i has the value (i + 1) / 2**24).

Checked:

1. `check_answer` on every answer: it can be sent as JSON, every time lies inside the recording,
   probabilities are probabilities, the representant is a named dialect, the window counts add up.
2. Every length from nothing to 7 s in steps that hit each boundary (one sample either side of
   every number of windows), with and without the gate, with a song and without.
3. Every pattern of detector answers for scans of 1 to 6 windows.
4. A song is found wherever it lies: at the very start, in the middle, and ending up to 0.3 s
   before the recording does, in recordings of 4 s to 30 s; and nothing is found in a recording
   without a song.

`check_answer` is also used on real answers (`tests/check_serving.py`).
"""

import itertools
import json
import sys

import numpy as np

from config import CLASSES
from serving import elements as song_elements

SR, WIN, HOP = 32000, 128000, 12800
FRAMES, FRAME_SECONDS = 100, 0.04
SCALE = 2.0**-24  # sample i of a simulated recording is (i + 1) * SCALE: exact in float32
DIALECTS = [name for name in CLASSES if name not in ('None', 'Unfinished')]
#: seconds from a song's start to (the start, the end) of each element of its class
ELEMENTS = {
    'BC': [('phrase', 0.0, 1.6), ('B', 1.65, 1.95), ('C', 2.0, 2.4)],
    'BE': [('phrase', 0.0, 1.6), ('B', 1.65, 1.95), ('E', 2.0, 2.4)],
    'BhBl': [('phrase', 0.0, 1.6), ('Bh', 1.65, 1.95), ('Bl', 2.0, 2.4)],
    'BlBh': [('phrase', 0.0, 1.6), ('Bl', 1.65, 1.95), ('Bh', 2.0, 2.4)],
    'XB': [('phrase', 0.0, 1.6), ('X', 1.65, 1.95), ('B', 2.0, 2.4)],
    'Unfinished': [('phrase', 0.0, 1.6), ('B', 1.65, 1.95)],
}
BEFORE_END = 0.3  # the attention peaks this long before the song's last sample


# ----------------------------------------------------------------------------- invariants
def check_answer(answer, n_samples, labels=CLASSES, tags=False):
    """Everything that must hold for any answer of `SongClassifier.classify`, whatever the audio.

    Raises AssertionError naming what is wrong.
    """
    duration = n_samples / SR
    json.dumps(answer, allow_nan=False)  # numpy numbers, NaN and infinity cannot be sent
    assert abs(answer['duration'] - duration) < 1e-9, ('duration', answer['duration'], duration)
    scan = answer['scan']
    expected_windows = 1 if n_samples < WIN else len(np.arange(0, duration - 4 + 1e-6, 0.4))
    assert scan['windows'] == expected_windows, ('windows', scan, expected_windows)
    assert 0 <= scan['classified'] <= scan['windows'], scan

    def inside(start, end, what):
        assert -1e-9 <= start <= end <= duration + 1e-9, (what, start, end, duration)

    def ordered(items, key, what):
        times = [key(item) for item in items]
        assert times == sorted(times), (what, times)

    segments = answer['segments']
    ordered(segments, lambda segment: segment['ending'], 'segments out of order')
    named = [index for index, segment in enumerate(segments) if segment['label'] in DIALECTS]
    representant = answer['representantId']
    assert (representant == -1) == (not named), ('representant', representant, named)
    for index, segment in enumerate(segments):
        inside(*segment['interval'], 'segment')
        inside(segment['ending'], segment['ending'], 'ending')
        assert segment['intervalSource'] in ('elements', 'ending', 'segmenter'), segment
        assert segment['label'] in [*DIALECTS, 'Unfinished', 'Unknown'], segment['label']
        predictions = segment['fullPredictions']
        assert list(predictions) == list(labels), predictions
        assert all(0 <= value <= 1 for value in predictions.values()), predictions
        assert abs(sum(predictions.values()) - 1) < 1e-3, predictions
        assert abs(segment['confidence'] - max(predictions.values())) < 1e-6, segment
        assert isinstance(segment['isRepresentant'], bool)
        assert segment['isRepresentant'] or index != representant
        assert not segment['isRepresentant'] or segment['label'] in DIALECTS, segment
        if 'elements' in segment:
            ordered(segment['elements'], lambda element: element['start'], 'elements of a song')
            for element in segment['elements']:
                inside(element['start'], element['end'], 'element of a song')
                assert 0 <= element['confidence'] <= 1, element
            names = [element['name'] for element in segment['elements']]
            assert segment['elementSequence'] == ' '.join(names), segment
            assert segment['elementsAgree'] in (True, False, None)
            assert (segment['labelFromElements'] is None) == (segment['elementsAgree'] is None)
        if 'embedding' in segment:
            assert np.all(np.isfinite(segment['embedding'])), 'embedding'
    if representant != -1:
        assert representant in named and segments[representant]['isRepresentant']
    ordered(answer.get('elements', []), lambda element: element['start'], 'elements')
    for element in answer.get('elements', []):
        inside(element['start'], element['end'], 'element')
    if tags and 'tags' in answer:
        rows = np.asarray(answer['tags']['probabilities'], float)
        rows = rows.reshape(-1, len(answer['tags']['names']))  # an empty recording has no rows
        assert len(rows) == int(np.ceil(duration / answer['tags']['frameSeconds'])), len(rows)
        assert np.all((rows >= 0) & (rows <= 1)) and np.allclose(rows.sum(1), 1, atol=0.02)


# ----------------------------------------------------------------------------- stand-ins
class Named:
    def __init__(self, name):
        self.name = name


class NoMetadata:
    custom_metadata_map = {}


class Song:
    """A scripted song: its class and where it starts; elements and ending follow from those."""

    def __init__(self, start, label):
        self.start, self.label = start, label
        self.elements = [(name, start + a, start + b) for name, a, b in ELEMENTS[label]]
        self.end = self.elements[-1][2]
        self.attention = self.end - BEFORE_END


class Recording:
    """A simulated recording: `n_samples` of audio that tell every window where it starts."""

    def __init__(self, n_samples, songs=()):
        self.n_samples, self.songs = n_samples, list(songs)
        self.audio = ((np.arange(n_samples) + 1) * SCALE).astype(np.float32)

    def start_of(self, window):
        """Start of a window in seconds, read back from its first sample."""
        start = int(round(float(window[0]) / SCALE)) - 1
        if not 0 <= start <= max(self.n_samples - WIN, 0):
            start = 0  # an empty recording is all padding
        return start / SR

    def heard(self, start):
        """The song a window starting at `start` is about, and whether its ending is inside."""
        audible = [
            song
            for song in self.songs
            if min(song.end, start + 4.0, self.n_samples / SR) - max(song.start, start) >= 0.3
        ]
        last = min(start + 4.0, self.n_samples / SR)  # the window hears nothing past the audio
        complete = [song for song in audible if start <= song.attention < last]
        if complete:
            return complete[-1], True
        return (audible[-1], False) if audible else (None, False)


class Classifier:
    """Stand-in for the classifier graph (outputs probs, att, emb, elements)."""

    outputs = ['probs', 'emb', 'att', 'elements']

    def __init__(self, recording):
        self.recording = recording
        self.calls = 0

    def get_inputs(self):
        return [Named('waveform')]

    def get_outputs(self):
        return [Named(name) for name in self.outputs]

    def get_modelmeta(self):
        return NoMetadata()

    def window(self, start):
        song, complete = self.recording.heard(start)
        label = 'None' if song is None else song.label if complete else 'Unfinished'
        probabilities = np.full(len(CLASSES), 0.1 / (len(CLASSES) - 1))
        probabilities[CLASSES.index(label)] = 0.9
        attention = np.full(FRAMES, 1e-3)
        # a song that runs out of the window: the attention sits on the window's edge
        peak = (song.attention - start) if complete else 3.96 if song else 2.0
        attention[int(np.clip(peak / FRAME_SECONDS, 0, FRAMES - 1))] = 1.0
        tags = np.full((len(song_elements.TAGS), FRAMES), 0.06 / (len(song_elements.TAGS) - 1))
        frame_tag = np.zeros(FRAMES, int)
        centres = start + (np.arange(FRAMES) + 0.5) * FRAME_SECONDS
        for one in self.recording.songs:
            for name, first, end in one.elements:
                frame_tag[(centres >= first) & (centres < end)] = song_elements.TAGS.index(name)
        frame_tag[centres >= self.recording.n_samples / SR] = 0  # padding is background
        tags[frame_tag, np.arange(FRAMES)] = 0.94
        embedding = np.full(8, 0.0 if song is None else 1.0 + self.recording.songs.index(song))
        return {'probs': probabilities, 'att': attention, 'emb': embedding, 'elements': tags}

    def run(self, outputs, feed):
        (windows,) = feed.values()
        assert windows.dtype == np.float32 and windows.shape[1:] == (WIN,), windows.shape
        assert len(windows) > 0, 'a graph was run on no windows'
        self.calls += len(windows)
        rows = [self.window(self.recording.start_of(window)) for window in windows]
        return [np.stack([row[name] for row in rows]).astype(np.float32) for name in outputs]


class Detector(Classifier):
    """Stand-in for the detector: fires on a window with a part of a song, or as `fires` says."""

    outputs = ['probs', 'emb', 'att']

    def __init__(self, recording, fires=None):
        super().__init__(recording)
        self.fires = fires  # per window of the scan, or None for the honest detector

    def window(self, start):
        if self.fires is None:
            fires = self.recording.heard(start)[0] is not None
        else:
            fires = self.fires[min(int(round(start * SR / HOP)), len(self.fires) - 1)]
        probabilities = np.full(len(CLASSES), 0.0)
        probabilities[CLASSES.index('None')] = 0.05 if fires else 0.95
        probabilities[CLASSES.index('Unfinished')] = 0.95 if fires else 0.05
        return {'probs': probabilities, 'att': np.zeros(FRAMES), 'emb': np.zeros(8)}


def service(recording, gate=False, fires=None):
    """`SongClassifier` on the stand-ins (its own constructor, with the sessions swapped)."""
    import onnxruntime

    from serving.pipeline import SongClassifier

    sessions = {'classifier': Classifier(recording), 'detector': Detector(recording, fires)}
    real = onnxruntime.InferenceSession
    onnxruntime.InferenceSession = lambda path, *_, **__: sessions[path]
    try:
        classifier = SongClassifier(
            'classifier', CLASSES, detector_path='detector' if gate else None
        )
    finally:
        onnxruntime.InferenceSession = real
    classifier.stand_ins = sessions
    return classifier


def classify(recording, gate=False, fires=None, tags=False):
    classifier = service(recording, gate, fires)
    answer = classifier.classify(recording.audio, tags=tags)
    check_answer(answer, recording.n_samples, tags=tags)
    # the window counts the answer reports are the windows the graphs really saw
    seen = classifier.stand_ins['classifier'].calls
    assert answer['scan']['classified'] <= seen <= answer['scan']['classified'] + 1, (
        'classifier windows',
        answer['scan'],
        seen,
    )
    return answer


def found(answer, song, n_samples):
    """The segment that covers `song` (at least half of what the recording holds of it)."""
    start, end = max(song.start, 0.0), min(song.end, n_samples / SR)
    for segment in answer['segments']:
        overlap = min(segment['interval'][1], end) - max(segment['interval'][0], start)
        if overlap >= 0.5 * (end - start):
            return segment
    return None


# ----------------------------------------------------------------------------- the checks
def boundary_lengths():
    """Numbers of samples that sit on and beside every boundary the code has."""
    lengths = {0, 1, 2, 319, 320, 321, 1023, 1024, 1025, SR // 2, SR, int(3.5 * SR)}
    for windows in range(1, 9):  # one sample either side of each number of windows
        edge = WIN + (windows - 1) * HOP
        lengths |= {edge - 1, edge, edge + 1, edge + HOP // 2, edge + 1280, edge + 1281}
    lengths |= {WIN - 1280, WIN - 1279, WIN + 39, WIN + 40, WIN + 41}  # frames of 40 ms
    return sorted(lengths)


def check_lengths():
    n_answers = 0
    for n_samples in boundary_lengths():
        duration = n_samples / SR
        for label, gate in itertools.product(['BC', 'Unfinished', None], [False, True]):
            # a song that ends 0.3 s before the recording does, or as early as the recording allows
            songs = [] if label is None else [Song(max(duration - 0.3 - 2.4, 0.0), label)]
            recording = Recording(n_samples, songs)
            answer = classify(recording, gate, tags=True)
            n_answers += 1
            if label is None:
                assert answer['segments'] == [], (n_samples, gate, answer['segments'])
                assert answer['scan']['classified'] == (0 if gate else answer['scan']['windows'])
                continue
            song = songs[0]
            whole = song.end <= duration
            if duration - song.start < 0.3:  # nothing of the song is audible
                continue
            segment = found(answer, song, n_samples)
            assert segment is not None, (n_samples, label, gate, answer['segments'])
            expected = label if whole and song.attention < duration else 'Unfinished'
            assert segment['label'] == expected, (n_samples, gate, segment['label'], expected)
        # a song that the recording cuts off: its phrase runs to the last sample, so times that
        # are rounded or counted in frames press against the end (`check_answer` holds them)
        for into_song, gate in itertools.product([0.2, 1.0, 1.8, 2.2], [False, True]):
            if duration <= into_song:
                continue
            cut = classify(
                Recording(n_samples, [Song(duration - into_song, 'BC')]), gate, tags=True
            )
            n_answers += 1
            assert len(cut['segments']) <= 1, (n_samples, into_song, gate, cut['segments'])
            if cut['segments'] and into_song < 2.1:  # the ending is past the recording
                assert cut['segments'][0]['label'] == 'Unfinished', cut['segments'][0]
    print(
        f'lengths: {n_answers} recordings of 0 to {boundary_lengths()[-1] / SR:.1f} s; a song '
        'that ends 0.3 s before the recording does, a song the recording cuts off, no song; '
        'gate on and off'
    )


def check_gate_patterns():
    n_answers = 0
    for windows in range(1, 7):
        n_samples = WIN + (windows - 1) * HOP
        recording = Recording(n_samples, [Song(0.8, 'BE')])
        for fires in itertools.product([False, True], repeat=windows):
            answer = classify(recording, gate=True, fires=fires)
            n_answers += 1
            kept = [
                any(fires[max(0, index - 1) : index + 2]) for index in range(windows)
            ]  # a window that fires, and its neighbours
            assert answer['scan'] == {'windows': windows, 'classified': sum(kept)}, (
                fires,
                answer['scan'],
            )
            if not any(fires):
                assert answer['segments'] == [] and 'tags' not in answer
            if all(fires):  # nothing was withheld: the answer of the service without a gate
                plain = classify(recording, gate=False)
                assert answer['segments'] == plain['segments'], fires
    print(f'gate: {n_answers} patterns of detector answers over scans of 1 to 6 windows')


def check_positions(rng):
    """A song is found wherever it lies in a recording of any length."""
    n_songs = 0
    for _ in range(400):
        n_samples = int(rng.integers(WIN, 30 * SR))
        if rng.random() < 0.3:  # often a length on a window boundary
            n_samples = WIN + int(rng.integers(0, 40)) * HOP + int(rng.integers(-1, 2))
        duration = n_samples / SR
        # songs at least 2 s apart; the first may start before the recording, the last may end
        # as late as 0.3 s before the recording does
        songs, start = [], float(rng.choice([-1.2, 0.0, rng.uniform(0, 3)]))
        while start + 2.4 <= duration - 0.3:
            label = str(rng.choice(list(ELEMENTS)))
            songs.append(Song(start, label))
            start = songs[-1].end + rng.uniform(2.0, 9.0)
        if songs and rng.random() < 0.5:  # the last one flush against the allowed end
            last = Song(duration - 0.3 - 2.4, songs[-1].label)
            if len(songs) == 1 or last.start - songs[-2].end >= 2.0:
                songs[-1] = last
        recording = Recording(n_samples, songs)
        for gate in (False, True):
            answer = classify(recording, gate, tags=bool(rng.random() < 0.2))
            for song in songs:
                if song.attention < 0.6:
                    continue  # its ending is in the first half second: no window can hold it well
                segment = found(answer, song, n_samples)
                assert segment is not None, (
                    n_samples,
                    gate,
                    song.start,
                    song.label,
                    answer['segments'],
                )
                assert segment['label'] == song.label, (
                    n_samples,
                    gate,
                    song.label,
                    segment['label'],
                )
                if song.start >= 0:
                    assert segment['labelFromElements'] == song.label, segment
                    assert abs(segment['interval'][0] - song.start) < 0.1, (segment, song.start)
                    assert abs(segment['interval'][1] - song.end) < 0.1, (segment, song.end)
                n_songs += 1
            assert len(answer['segments']) <= len(songs), (n_samples, gate, answer['segments'])
    print(
        f'positions: {n_songs} songs found, each with its class and its interval, in 400 '
        'recordings of 4 to 30 s (start, middle, 0.3 s before the end)'
    )


def check_short_clips():
    """The cases of the report: clips of one window (4 s, 3.5 s), and of two."""
    for seconds, gate in itertools.product([3.5, 4.0, 4.4], [False, True]):
        n_samples = int(seconds * SR)
        song = Song(seconds - 0.4 - 2.4, 'BhBl')
        answer = classify(Recording(n_samples, [song]), gate, tags=True)
        (segment,) = answer['segments']
        assert segment['label'] == 'BhBl' and segment['intervalSource'] == 'elements', segment
        assert segment['interval'][1] <= seconds and abs(segment['interval'][1] - song.end) < 0.05
        empty = classify(Recording(n_samples), gate, tags=True)
        assert empty['segments'] == [] and empty['representantId'] == -1
    # a clip that ends in the middle of a song: reported, as unfinished, and ending with the clip
    cut = classify(Recording(4 * SR, [Song(2.5, 'BC')]))
    (segment,) = cut['segments']
    assert segment['label'] == 'Unfinished' and segment['interval'][1] <= 4.0, segment
    print(
        'short clips: 3.5 s, 4 s and 4.4 s with a song give one segment inside the clip, '
        'without a song none, gate on and off'
    )


def main():
    rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    check_short_clips()
    check_lengths()
    check_gate_patterns()
    check_positions(rng)


if __name__ == '__main__':
    main()
