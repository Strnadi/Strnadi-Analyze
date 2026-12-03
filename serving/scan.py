"""Find the songs of a recording from overlapping windows ("attention voting"). numpy only.

The model classifies 4 s windows. A recording is scanned with a window every `hop_seconds`; every
window that hears a song votes for the moment where its temporal attention peaks, which is where
the model believes the song's ending is. Windows that see the same song vote for the same moment,
so each song is a peak of the vote curve. A song's class probabilities are the weighted mean of
the windows that voted for it.

Why not "the most confident window": a window that cuts the ending of a complete song shows an
unfinished song, and says so with high confidence, out-voting the windows that see the ending. On
whole recordings of held-out males that rule recognises 57 % of the complete BhBl songs; the
weighted mean recognises 98.5 % with the same model, and the vote curve finds 99.5 % of all
annotated songs (docs/RESULTS.md, "From windows to songs").

Near the end of a recording fewer windows can see a song: no window reaches past the last sample.
A song that ends 0.6 s before the recording does collects about 1.4 votes where 7 are possible in
the middle, and a fixed threshold of 1.5 lost one such song in four (and four in five of those
that end 0.2 s before the recording does). The vote a peak needs is therefore the same share of
what was possible at that moment (`possible_votes`); where every window exists it is unchanged.
On clips of 4.4 to 12 s cut from held-out recordings so that they end 0.2 / 0.6 / 1.0 s after a
song, 97.7 / 99.1 / 99.5 % of the songs are found (before: 18.9 / 74 / 94.5 %), with the same
share of right labels; on the whole recordings nothing changes (99.5 % found, 97.4 % right).

**Curve voting** (`detect_songs(..., attention=...)`, the service's `voting='curve'`). One vote at
the attention's peak throws away the rest of the curve. When the attention of a model is broad, or
has two humps, the peaks of the windows that see one song scatter and the votes do not pile up;
a window whose attention is spread over two seconds still casts its whole vote at one moment.
With the whole curve every frame of a window votes for its own moment with its share of the
attention: windows that agree roughly still add up, and a vague window spreads its vote thin. A one-hot
attention gives exactly the single vote at the peak. A song's vote is then spread over the
width of the attention, so its peak is lower than a pile of single votes, and a song needs
less of it: three quarters (`CURVE_VOTE`), the largest of the shares tried with which none of
the three models loses a song against the peak rule. On the 26 whole recordings of the held-out males
(663 annotated songs, 143 minutes, a window every 0.4 s), songs found / of those labelled right /
detections per minute that match no annotated song:

    model (trained on all data)      peak of the attention      curve, 0.75 of the vote
    merged_190k_tags                 99.7 %  99.2 %  1.40       99.7 %  99.4 %  1.25
    efficient_34k                    99.2 %  99.2 %  1.48       99.8 %  99.4 %  1.16
    merged_34k_tags_tree             97.3 %  98.3 %  1.99       99.5 %  98.5 %  1.30

The annotation holds the songs of the focal male only. Of the 206 detections of `efficient_34k`
beside them, the 0.19 M network has one at the same moment for 125; curve voting keeps 88 % of
those and 48 % of the 81 others: what it drops is mostly what a second model does not hear
either, and a tenth of the faint songs both hear (docs/SMALLEST_MODEL.md, section 15).

Used by the service (`serving/pipeline.py`), by the evaluation on whole recordings
(`evaluation/whole_recording.py`) and by the harvest of new songs
(`processing/harvest_songs_by_scan.py`).
"""

import numpy as np

WINDOW_SECONDS = 4.0
CURVE_VOTE = 0.75  # the share of the peak rule's vote that a song needs under curve voting


def centred_window(start, end, duration, seconds=WINDOW_SECONDS):
    """The window of `seconds` with a song in its middle: where to cut a clip of the song.

    A window placed from the song's ending alone cuts a long song at its start, and a wrong
    ending cuts any song. Placed on the middle of the measured song (`start` to `end`, seconds)
    it has room on both sides: the annotated songs are 2.2 s long at the median and under 3.25 s
    for 99 of 100. Near an end of the recording the window is moved inside it; a recording
    shorter than the window is returned whole.

    Returns (first, last) in seconds.
    """
    first = (start + end) / 2 - seconds / 2
    first = min(max(first, 0.0), max(duration - seconds, 0.0))
    return first, min(first + seconds, duration)


def centred_weight(attention_peak):
    """How much a window's vote counts, from where its attention peaks inside the window.

    1 when the peak (the song's ending) is 1.2-3.2 s into the window, so that the whole song is
    inside; falling to 0 at 0.2 s and at 3.9 s, where the song is cut by the window's edge.
    """
    rising = np.clip((attention_peak - 0.2) / 1.0, 0, 1)
    falling = np.clip((3.9 - attention_peak) / 0.7, 0, 1)
    return np.minimum(rising, falling)


def possible_votes(starts, hop_seconds, n_bins):
    """The vote a song ending at each moment of the vote curve could collect.

    Returns:
        possible: (n_bins,) the sum of the weights of the scanned windows that hold the moment,
            as if each heard the song with certainty.
        full: the same sum in the middle of a long recording, where no window is missing.
    """
    reach = int(np.ceil(WINDOW_SECONDS / hop_seconds))
    # weight of the vote of a window that starts j hops before the moment
    per_offset = centred_weight(np.arange(reach + 1) * hop_seconds)
    scanned = np.zeros(n_bins)
    scanned[np.round(np.asarray(starts) / hop_seconds).astype(int)] = 1
    return np.convolve(scanned, per_offset)[:n_bins], float(per_offset.sum())


def detect_songs(
    starts,
    probabilities,
    attention_peak,
    hop_seconds,
    none_index,
    min_votes=None,
    extra=None,
    attention=None,
):
    """Find the songs in a scanned recording.

    Args:
        starts: (W,) start time of every window, seconds.
        probabilities: (W, n_classes) class probabilities of every window.
        attention_peak: (W,) time inside each window where the temporal attention is highest.
        hop_seconds: distance between window starts.
        none_index: index of the "no song" class.
        min_votes: total vote weight a peak needs where no window is missing; default
            0.6 / hop_seconds (three full-weight windows at a 0.2 s hop), with `attention`
            `CURVE_VOTE` times that. Near the start and the
            end of the recording, where fewer windows hold a moment, a peak needs the same share
            of the votes that are possible there.
        extra: (W, D) further outputs of every window (its embedding, ...), or None.
        attention: None, or (W, T) the whole temporal attention of every window (every row sums
            to 1). Then every frame of a window votes for its own moment with its share of the
            attention ("curve voting", see the module's text) and `attention_peak` is not used.

    Returns:
        list of (ending time in seconds, class index, class probabilities) per detected song.
        The class is the most likely one other than "no song"; the probabilities are the weighted
        mean over the song's windows and still include "no song". With `extra`, every tuple has a
        fourth item: the mean of `extra` over the same windows with the same weights.
    """
    if min_votes is None:
        min_votes = 0.6 / hop_seconds * (1.0 if attention is None else CURVE_VOTE)
    starts = np.asarray(starts, float)
    p_song = 1 - probabilities[:, none_index]
    hears = p_song * (p_song > 0.5)
    n_bins = int(np.ceil((starts[-1] + WINDOW_SECONDS) / hop_seconds)) + 1
    if attention is None:
        # one vote per window, at the moment its attention peaks
        bins = np.round((starts + attention_peak) / hop_seconds).astype(int)
        casts = [(bins, hears * centred_weight(attention_peak))]
    else:
        # every frame votes for its own moment; a window reaches only a dozen moments of the
        # vote curve, so its frames are first summed per moment: (W, moments it reaches)
        inside = np.arange(attention.shape[1]) * (WINDOW_SECONDS / attention.shape[1])
        first_bin = np.floor(starts / hop_seconds).astype(int)
        reached = np.round((starts[:, None] + inside[None, :]) / hop_seconds).astype(int)
        reached -= first_bin[:, None]
        per_moment = np.zeros((len(starts), int(reached.max()) + 1))
        frame_votes = hears[:, None] * attention * centred_weight(inside)[None, :]
        np.add.at(per_moment, (np.arange(len(starts))[:, None], reached), frame_votes)
        # (a window that does not reach the last of these moments has no vote for it: the index
        # is only kept inside the curve)
        casts = [
            (np.minimum(first_bin + moment, n_bins - 1), column)
            for moment, column in enumerate(per_moment.T)
        ]

    votes = np.zeros(n_bins)
    class_votes = np.zeros((n_bins, probabilities.shape[1]))
    extra_votes = None if extra is None else np.zeros((n_bins, extra.shape[1]))
    for bins, weights in casts:
        votes += np.bincount(bins, weights=weights, minlength=n_bins)
        np.add.at(class_votes, bins, probabilities * weights[:, None])
        if extra is not None:
            np.add.at(extra_votes, bins, extra * weights[:, None])

    half_width = max(1, int(round(0.4 / hop_seconds)))  # ~0.8 s: one song's votes form one bump
    kernel = np.ones(2 * half_width + 1)
    kernel[[0, -1]] = 0.5
    smoothed = np.convolve(votes, kernel, mode='same')
    smoothed_classes = np.stack(
        [np.convolve(column, kernel, mode='same') for column in class_votes.T], axis=1
    )

    if extra is not None:
        smoothed_extra = np.stack(
            [np.convolve(column, kernel, mode='same') for column in extra_votes.T], axis=1
        )
    # what a peak needs: `min_votes` where every window exists, less in proportion at the edges
    possible, full = possible_votes(starts, hop_seconds, n_bins)
    needed = min_votes * possible / full

    detections = []
    reach = int(round(1.0 / hop_seconds))  # a peak must be the highest point within +-1 s
    for index in np.flatnonzero((smoothed >= needed) & (smoothed > 0)):
        neighbourhood = smoothed[max(0, index - reach) : index + reach + 1]
        time = index * hop_seconds
        if smoothed[index] < neighbourhood.max() or (
            detections and time - detections[-1][0] <= 1.0
        ):
            continue
        mean_probabilities = smoothed_classes[index] / smoothed_classes[index].sum()
        song_classes = mean_probabilities.copy()
        song_classes[none_index] = 0
        detection = (time, int(song_classes.argmax()), mean_probabilities)
        if extra is not None:
            detection += (smoothed_extra[index] / smoothed[index],)
        detections.append(detection)
    return detections
