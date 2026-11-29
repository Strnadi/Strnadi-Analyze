"""The service's element decoding agrees with the evaluation's, and stitching is sound.

    python -m tests.check_serving_elements

`serving/elements.py` repeats the decoding rules of `losses/element_ctc.py` without torch (the
service image has none). This runs both on the same random tag tracks and compares them, then
checks the pieces only the service has: a track stitched from overlapping windows equals the
track the windows were cut from, and elements are grouped into songs with the class their ending
spells.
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


if __name__ == '__main__':
    main()
