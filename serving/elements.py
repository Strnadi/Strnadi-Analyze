"""Song elements of a whole recording, from the model's per-frame tags. numpy only.

A model trained with `element_frames=True` returns, besides the class of a 4 s window, a tag for
every 40 ms frame of it: background, phrase, B, C, E, L, H, X (`elements`, (n_tags, 100) per
window). The service scans a recording with overlapping windows, so every moment is tagged by
about ten of them. Here those are put together:

1. `stitch`: one continuous track of tag probabilities for the recording, the average over the
   windows that cover each frame. A frame near a window's edge counts less: the network has heard
   little of what surrounds it there.
2. `decode_runs` and `refine_boundaries`: the track as elements with a start and an end. The same
   rules as `losses/element_ctc.py` (`decode_frame_tags`, `refine_boundaries`), which the
   evaluation uses on single windows; `tests/check_serving_elements.py` compares the two.
3. `group_songs`: elements grouped into songs (a song starts at its phrase), each with the class
   its ending spells out in the project's table: `B C` is BC, a lone `B` is Unfinished, anything
   the table does not know is `other`.

Nothing here knows the classifier's answer; the pipeline compares the two readings.
"""

import numpy as np

FRAME_SECONDS = 0.04
#: Tag order of the `elements` output when the graph does not name it in its metadata
#: (`losses.element_ctc.FRAME_TAGS`).
TAGS = ['bg', 'phrase', 'B', 'C', 'E', 'L', 'H', 'X', 'Bh', 'Bl']
SONG_START = 'phrase'
#: The project's table: every dialect written as its ending (L / H: a second whistle lower /
#: higher than the B before it).
DIALECT_ENDINGS = {
    'BC': ('B', 'C'),
    'BE': ('B', 'E'),
    'BhBl': ('B', 'L'),
    'BlBh': ('B', 'H'),
    'XB': ('X', 'B'),
}
INCOMPLETE, OTHER = 'Unfinished', 'other'
#: An element's boundary is where its probability crosses this level: (start, end) for the phrase
#: and for the terminal elements (chosen on expert-timed songs, losses/element_ctc.py).
BOUNDARY_LEVELS = {'phrase': (0.8, 0.8), 'terminal': (0.2, 0.2)}


def edge_weight(n_frames, frame_seconds=FRAME_SECONDS, edge_seconds=0.6):
    """Weight of each frame of a window: 1 in the middle, falling towards both edges."""
    position = (np.arange(n_frames) + 0.5) * frame_seconds
    from_edge = np.minimum(position, n_frames * frame_seconds - position)
    return np.clip(from_edge / edge_seconds, 0.05, 1.0)


def stitch(window_tags, starts, n_frames, frame_seconds=FRAME_SECONDS):
    """Per-window tag probabilities -> one track for the recording.

    Args:
        window_tags: (W, n_tags, F) tag probabilities of every window.
        starts: (W,) start time of every window, seconds.
        n_frames: length of the track in frames.

    Returns:
        (n_frames, n_tags) probabilities. A frame no window covers is background.
    """
    n_tags, frames_per_window = window_tags.shape[1], window_tags.shape[2]
    total = np.zeros((n_frames, n_tags))
    weight_sum = np.zeros(n_frames)
    weight = edge_weight(frames_per_window, frame_seconds)
    for tags, start in zip(window_tags, starts):
        first = int(round(start / frame_seconds))
        count = min(frames_per_window, n_frames - first)
        if count <= 0:
            continue
        total[first : first + count] += tags[:, :count].T * weight[:count, None]
        weight_sum[first : first + count] += weight[:count]
    track = total / np.maximum(weight_sum, 1e-9)[:, None]
    track[weight_sum == 0, 0] = 1.0
    return track


def decode_runs(tags, names=TAGS, min_frames=2, max_gap=2):
    """Per-frame tag indices (T,) -> runs [(name, first_frame, end_frame), ...].

    Background and runs shorter than `min_frames` are dropped; two runs of one name at most
    `max_gap` frames apart are one element with a short dropout; a `B` run that touches a `Bh` or
    `Bl` run is the same whistle, named before and after the model heard what follows.
    """
    tags = np.asarray(tags)
    runs, run_start = [], 0
    for frame in range(1, len(tags) + 1):
        if frame == len(tags) or tags[frame] != tags[run_start]:
            if tags[run_start] != 0 and frame - run_start >= min_frames:
                runs.append((names[tags[run_start]], run_start, frame))
            run_start = frame
    if max_gap <= 0:
        return runs

    joined = []
    for name, start, end in runs:
        if joined and start - joined[-1][2] <= max_gap:
            previous_name, previous_start, _ = joined[-1]
            pair = {previous_name, name}
            if previous_name == name:
                joined[-1] = (name, previous_start, end)
                continue
            if 'B' in pair and pair & {'Bh', 'Bl'} and start - joined[-1][2] <= 1:
                joined[-1] = ((pair - {'B'}).pop(), previous_start, end)
                continue
        joined.append((name, start, end))
    return joined


def refine_boundaries(probabilities, runs, names=TAGS, levels=BOUNDARY_LEVELS, reach=8):
    """Move every run's boundaries to where its probability crosses its level.

    Returns [(name, start, end), ...] in frames with sub-frame precision (frame f covers
    [f, f + 1); the crossing is interpolated between frame centres). Which elements there are
    does not change.
    """
    probabilities = np.asarray(probabilities, dtype=np.float64)
    n_frames = len(probabilities)
    refined = []
    for name, first, end in runs:
        curve = probabilities[:, names.index(name)]
        start_level, end_level = levels['phrase' if name == SONG_START else 'terminal']
        start, finish = float(first), float(end)
        crossings = [
            frame + 0.5 + (start_level - curve[frame]) / (curve[frame + 1] - curve[frame])
            for frame in range(max(0, first - reach), min(n_frames - 1, first + reach))
            if curve[frame] < start_level <= curve[frame + 1]
        ]
        if crossings:
            start = min(crossings, key=lambda time: abs(time - first))
        crossings = [
            frame + 0.5 + (curve[frame] - end_level) / (curve[frame] - curve[frame + 1])
            for frame in range(max(0, end - reach), min(n_frames - 1, end + reach))
            if curve[frame] >= end_level > curve[frame + 1]
        ]
        if crossings:
            finish = min(crossings, key=lambda time: abs(time - end))
        refined.append((name, start, max(start, finish)))
    return refined


def canonical(names):
    """Element names for the table: the direct whistle names `Bh Bl` -> `B L`, `Bl Bh` -> `B H`;
    a `Bh` or `Bl` that is not the second of such a pair -> `B`."""
    result = []
    for index, name in enumerate(names):
        previous = names[index - 1] if index else None
        if name == 'Bl' and previous == 'Bh':
            result.append('L')
        elif name == 'Bh' and previous == 'Bl':
            result.append('H')
        else:
            result.append('B' if name in ('Bh', 'Bl') else name)
    return result


def class_of_ending(ending, dialects=None):
    """The class an ending spells: a dialect, `Unfinished` for the start of one, else `other`."""
    dialects = DIALECT_ENDINGS if dialects is None else dialects
    ending = tuple(canonical(list(ending)))
    for name, defined in dialects.items():
        if ending == tuple(defined):
            return name
    prefixes = {
        tuple(defined[:length]) for defined in dialects.values() for length in range(len(defined))
    }
    return INCOMPLETE if ending in prefixes else OTHER


def track_elements(
    track,
    names=TAGS,
    frame_seconds=FRAME_SECONDS,
    min_confidence=0.0,
    min_refined_share=0.5,
    duration=None,
):
    """The tag track of a recording -> its elements, in time order.

    Returns a list of dicts: `name`, `start`, `end` (seconds) and `confidence` (the mean
    probability of the tag over the frames of its run).

    - `min_refined_share`: when moving the boundaries to the probability levels would leave less
      than this share of the run, the run keeps its arg-max boundaries. A faint phrase holds the
      0.8 level only for a moment, and its "refined" span was then a tenth of a second.
    - `min_confidence`: a run below it is not reported. Off by default: on the held-out
      recordings 0.5 changed nothing for the better (elements counted right 94.9 % without it,
      94.3 % with it).
    - `duration`: length of the recording in seconds. No element is reported past it (the last
      frame may reach up to one frame beyond the last sample).
    """
    limit = np.inf if duration is None else duration
    runs = decode_runs(track.argmax(1), names)
    elements = []
    for (name, first, end), (_, start, finish) in zip(runs, refine_boundaries(track, runs, names)):
        confidence = float(track[first:end, names.index(name)].mean())
        if confidence < min_confidence:
            continue
        if finish - start < min_refined_share * (end - first):
            start, finish = float(first), float(end)
        elements.append(
            {
                'name': name,
                # rounded first: rounding a time just under the limit could lift it over
                'start': min(round(start * frame_seconds, 3), limit),
                'end': min(round(finish * frame_seconds, 3), limit),
                'confidence': round(confidence, 3),
            }
        )
    return elements


def group_songs(elements, max_gap=1.5, phrase_gap=0.4, dialects=None):
    """Elements -> songs. A song starts at its phrase and holds the elements that follow it.

    - A terminal element more than `max_gap` seconds after the element before it does not belong
      to that song (the quiet C of BC follows its B by up to 1.1 s; songs are seconds apart).
    - Two phrase runs less than `phrase_gap` seconds apart, with nothing between them, are one
      phrase with a dropout.
    - Elements before the first phrase are the ending of a song whose start the recording missed.

    Returns a list of dicts: `start`, `end` (seconds), `elements` (the dicts of
    `track_elements`), `sequence` (the element names) and `label` (the class the ending spells).
    """
    songs = []
    for element in elements:
        current = songs[-1] if songs else None
        gap = element['start'] - current[-1]['end'] if current else None
        if element['name'] == SONG_START:
            only_phrase = (
                current is not None and len(current) == 1 and current[0]['name'] == SONG_START
            )
            if only_phrase and gap < phrase_gap:
                current[0] = {
                    **current[0],
                    'end': element['end'],
                    'confidence': round(min(current[0]['confidence'], element['confidence']), 3),
                }
            else:
                songs.append([element])
        elif current is None or gap > max_gap:
            songs.append([element])
        else:
            current.append(element)

    grouped = []
    for song in songs:
        names = [element['name'] for element in song]
        ending = [name for name in names if name != SONG_START]
        grouped.append(
            {
                'start': song[0]['start'],
                'end': song[-1]['end'],
                'elements': song,
                'sequence': names,
                'label': class_of_ending(ending, dialects),
            }
        )
    return grouped
