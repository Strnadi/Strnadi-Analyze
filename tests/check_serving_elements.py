"""The service's element decoding agrees with the evaluation's, and stitching is sound.

    python -m tests.check_serving_elements

`serving/elements.py` repeats the decoding rules of `losses/element_ctc.py` without torch (the
service image has none). This runs both on the same random tag tracks and compares them, then
checks the pieces only the service has: a track stitched from overlapping windows equals the
track the windows were cut from, and elements are grouped into songs with the class their ending
spells. Two rules that broke on short clips are checked as well: no element past the end of the
recording, and the mask of the detector gate for scans of one and two windows.
"""

import numpy as np

from losses.element_ctc import FRAME_TAGS, STRNADI_GRAMMAR, canonical_elements, decode_frame_tags
from losses.element_ctc import refine_boundaries as reference_refine
from serving import elements


def random_track(rng, n_frames=400):
    """A tag track with plausible structure: stretches of one tag with soft edges and noise."""
    logits = rng.normal(0, 0.6, (n_frames, len(FRAME_TAGS)))
    frame = 0
    while frame < n_frames:
        length = int(rng.integers(2, 40))
        logits[frame : frame + length, int(rng.integers(0, len(FRAME_TAGS)))] += rng.uniform(1, 6)
        frame += length
    smooth = np.stack([np.convolve(column, np.ones(3) / 3, mode='same') for column in logits.T], 1)
    exponent = np.exp(smooth - smooth.max(1, keepdims=True))
    return exponent / exponent.sum(1, keepdims=True)


def main():
    assert elements.TAGS == FRAME_TAGS, 'the service and the trainer name the tags differently'
    rng = np.random.default_rng(0)
    n_runs = 0
    for _ in range(200):
        track = random_track(rng)
        tags = track.argmax(1)
        runs = elements.decode_runs(tags)
        assert runs == decode_frame_tags(tags), 'runs differ'
        ours = elements.refine_boundaries(track, runs)
        theirs = reference_refine(track, runs)
        assert all(a[0] == b[0] and np.allclose(a[1:], b[1:]) for a, b in zip(ours, theirs))
        names = [name for name, _, _ in runs]
        assert elements.canonical(names) == canonical_elements(names)
        n_runs += len(runs)
    print(f'decoding: {n_runs} elements in 200 random tracks, same as losses/element_ctc.py')

    # the table: every ending of the trainer's grammar gets the same class from the service
    endings = [(), ('B',), ('X',), ('C',), ('B', 'B'), ('X', 'B', 'C'), ('Bh', 'Bl'), ('Bl', 'Bh')]
    endings += [tuple(ending) for ending in STRNADI_GRAMMAR.dialects.values()]
    for ending in endings:
        expected = STRNADI_GRAMMAR.class_of_song(canonical_elements(list(ending)))
        assert elements.class_of_ending(ending) == expected, (ending, expected)
    print(f"table: {len(endings)} endings get the class of the trainer's grammar")

    # stitching: windows cut from one track, every 10 frames, give that track back
    track = random_track(rng, 1000)
    starts = np.arange(0, 1000 - 100 + 1, 10) * elements.FRAME_SECONDS
    windows = np.stack([track[int(round(s / elements.FRAME_SECONDS)) :][:100].T for s in starts])
    assert np.allclose(elements.stitch(windows, starts, 1000), track)
    uncovered = elements.stitch(windows[:3], starts[:3], 1000)[500]
    assert uncovered[0] == 1 and uncovered[1:].sum() == 0, 'a frame no window covers is background'
    print('stitching: overlapping windows of one track give the track back')

    # grouping: phrase B C | pause | phrase (dropout) phrase B | far-away lone C
    def element(name, start, end):
        return {'name': name, 'start': start, 'end': end, 'confidence': 0.9}

    songs = elements.group_songs(
        [
            element('phrase', 1.0, 2.5),
            element('B', 2.6, 3.0),
            element('C', 3.6, 4.1),
            element('phrase', 9.0, 9.8),
            element('phrase', 10.0, 10.6),
            element('B', 10.7, 11.1),
            element('C', 14.0, 14.4),
        ]
    )
    assert [song['label'] for song in songs] == ['BC', 'Unfinished', 'other'], songs
    assert [(song['start'], song['end']) for song in songs] == [
        (1.0, 4.1),
        (9.0, 11.1),
        (14.0, 14.4),
    ]
    print('grouping: three songs, labelled BC, Unfinished and other')

    # a recording that ends inside a frame: no element is reported past its last sample
    track = np.zeros((88, len(elements.TAGS)))
    track[:, 0] = 1.0
    track[60:, :] = 0.0
    track[60:, elements.TAGS.index('B')] = 1.0  # a B that runs to the last frame (3.48-3.52 s)
    (last,) = elements.track_elements(track, duration=3.5)
    assert last['name'] == 'B' and last['end'] == 3.5, last
    assert elements.track_elements(track)[0]['end'] == 3.52
    # ... also when the recording is a sample short of a round time (3.99996875 s rounds to 4.0)
    full = np.zeros((100, len(elements.TAGS)))
    full[:, elements.TAGS.index('phrase')] = 1.0
    (whole,) = elements.track_elements(full, duration=127999 / 32000)
    assert whole['end'] == 127999 / 32000, whole
    print('duration: an element in the last frame ends with the recording')

    # the detector gate keeps every window that fires and its two neighbours, for any number of
    # windows (one and two windows crashed the service once: the mask came back three long)
    from serving.pipeline import SongClassifier

    for n_windows in range(0, 7):
        for code in range(2**n_windows):
            fires = np.array([bool(code >> bit & 1) for bit in range(n_windows)], bool)
            keep = SongClassifier.with_neighbours(fires)
            expected = [any(fires[max(0, index - 1) : index + 2]) for index in range(n_windows)]
            assert keep.shape == fires.shape and keep.tolist() == expected, (fires, keep)
    print('gate: the mask of windows is as long as the scan for 0 to 6 windows')


def check_one_song_one_segment():
    """Two detections inside one tagged song are one song: the one at its end stays."""
    from types import SimpleNamespace

    from serving.pipeline import SongClassifier

    names, frame = elements.TAGS, elements.FRAME_SECONDS

    def track_of(spans, seconds):
        track = np.full((int(seconds / frame), len(names)), 0.02 / (len(names) - 1))
        track[:, 0] = 0.98
        for name, start, end in spans:
            rows = slice(int(round(start / frame)), int(round(end / frame)))
            track[rows] = 0.02 / (len(names) - 1)
            track[rows, names.index(name)] = 0.98
        return track

    def detection(ending, label):
        probabilities = np.full(7, 0.01)
        probabilities[['BC', 'BE', 'BhBl', 'BlBh', 'None', 'Unfinished', 'XB'].index(label)] = 0.94
        return {
            'interval': (max(0.0, ending - 3.0), ending + 0.4),
            'interval_source': 'ending',
            'ending': ending,
            'probabilities': probabilities,
            'label': label,
        }

    service = SimpleNamespace(
        tags=names, frame_seconds=frame, min_element=0.0, require_elements=False
    )
    attach = lambda songs, track, seconds: SongClassifier.attach_elements(  # noqa: E731
        service, songs, track, seconds
    )
    song = [('phrase', 2.0, 3.6), ('Bh', 3.7, 4.1), ('Bl', 4.2, 4.6)]

    # windows that held only the song's start voted early, as "Unfinished"; windows that held
    # all of it voted at its end: one song, the one at the end, with the elements
    songs = [detection(2.8, 'Unfinished'), detection(4.4, 'BhBl')]
    attach(songs, track_of(song, 10.0), 10.0)
    assert [one['label'] for one in songs] == ['BhBl'], songs
    assert (
        songs[0]['sequence'] == ['phrase', 'Bh', 'Bl'] and songs[0]['interval_source'] == 'elements'
    )
    assert abs(songs[0]['interval'][0] - 2.0) < 0.05 and abs(songs[0]['interval'][1] - 4.6) < 0.05

    # the same two in the other order of strength change nothing: the end decides
    songs = [detection(4.4, 'BhBl'), detection(2.8, 'Unfinished')][::-1]
    attach(songs, track_of(song, 10.0), 10.0)
    assert [one['label'] for one in songs] == ['BhBl']

    # a detection well outside the song is another song and stays, without elements
    songs = [detection(4.4, 'BhBl'), detection(7.9, 'Unfinished')]
    attach(songs, track_of(song, 12.0), 12.0)
    assert [one['label'] for one in songs] == ['BhBl', 'Unfinished'] and songs[1]['elements'] == []

    # two songs with a detection each keep their own elements
    second = [(name, start + 5.0, end + 5.0) for name, start, end in song]
    songs = [detection(4.4, 'BhBl'), detection(9.4, 'BhBl')]
    attach(songs, track_of(song + second, 14.0), 14.0)
    assert [one['sequence'] for one in songs] == [['phrase', 'Bh', 'Bl']] * 2
    assert abs(songs[1]['interval'][0] - 7.0) < 0.05

    # a "song" too long to be one (a distant phrase run into the next song): both detections stay
    long_song = [('phrase', 1.0, 5.6), ('Bh', 5.7, 6.1)]
    songs = [detection(2.6, 'Unfinished'), detection(6.0, 'XB')]
    attach(songs, track_of(long_song, 10.0), 10.0)
    assert [one['label'] for one in songs] == ['Unfinished', 'XB'], songs
    assert songs[0]['elements'] == [] and songs[1]['sequence'][0] == 'phrase'

    # no detection, no tagged song: nothing to do
    songs = []
    attach(songs, track_of([], 5.0), 5.0)
    songs = [detection(2.0, 'Unfinished')]
    attach(songs, track_of([], 5.0), 5.0)
    assert len(songs) == 1 and songs[0]['elements'] == []
    # with `require_elements` a detection the tag track shows nothing for is not a song
    service.require_elements = True
    songs = [detection(4.4, 'BhBl'), detection(7.9, 'Unfinished')]
    attach(songs, track_of(song, 12.0), 12.0)
    assert [one['label'] for one in songs] == ['BhBl'], songs
    # the window to cut holds the ending of a "song" measured longer than a song can be
    from serving.pipeline import ONE_SONG_SECONDS
    from serving.scan import centred_window

    first, last = centred_window(max(1.0, 6.1 - ONE_SONG_SECONDS), 6.1, 30.0)
    assert first <= 6.1 - ONE_SONG_SECONDS and last >= 6.1 + 0.2, (first, last)
    assert np.allclose(
        centred_window(2.0, 4.6, 30.0), (1.3, 5.3)
    )  # an ordinary song: in the middle
    assert np.allclose(
        centred_window(0.2, 2.0, 3.5), (0.0, 3.5)
    )  # a recording shorter than the window
    assert np.allclose(centred_window(27.5, 29.8, 30.0), (26.0, 30.0))  # at the end: moved inside
    print('one song, one segment: of two detections inside a tagged song the one at its end stays')


if __name__ == '__main__':
    main()
    check_one_song_one_segment()
