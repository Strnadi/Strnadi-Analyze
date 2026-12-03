"""Song-level inference on a whole recording, with no torch dependency (numpy + scipy + onnxruntime).

    find the songs -> one label per song -> the `/classify` response

With a model exported since 2026-11-24 (its graph also returns the temporal attention):

1. The recording is scanned with a 4 s window every 0.4 s.
2. Songs are the peaks of the "attention vote" curve (serving/scan.py); each song's class
   probabilities are the weighted mean of the windows that voted for it.
3. A dialect below `min_confidence` is reported as "Unknown".

On whole recordings of held-out males this finds 99.5 % of the annotated songs and recognises
97.5 % of the complete BhBl songs. The logic it replaces (4 s windows every 0.5 s, keep the most
confident of overlapping windows) recognises 57 % with the same model, because a window that cuts
a song's ending is confidently "Unfinished" (docs/RESULTS.md, "From windows to songs").

With an older graph (no attention output) the previous method is used: song events from the
tonal-SNR segmenter (`processing/segment.py`), each classified from 3 windows starting
0.6 / 0.4 / 0.2 s before its onset. It finds 87.5 % of the songs.

Further outputs of the graph are used when it has them (`serving/export_onnx.py`):

- `elements`, the per-frame element tags of a model trained with `element_frames=True`. The
  windows' tags are stitched into one track for the recording and decoded into elements with a
  start and an end (`serving/elements.py`). A detected song then gets the elements that belong
  to it, its measured interval (start of the phrase to the end of the last element, instead of a
  fixed span around the ending) and the class its ending spells out, a second reading next to
  the classifier's.
- `emb`, the embedding: a song's embedding is the mean over the windows that voted for it.
  Meaningful for a graph of ONE model; the embeddings of several fold models averaged into one
  graph are not comparable with each other.
- `map`, the place on the fixed map (models trained with fixed class directions).

A recording of one window (4.4 s or shorter) is not scanned: there is nothing to vote on, and a
single window can never reach the vote a song needs. It is the clip the model was trained on, so
its class is the window's class (`SongClassifier.scan`).

A graph exported with `--network-only` takes the STFT power of a window instead of its waveform.
The STFT is then computed here, once for all the overlapping windows of a scan
(`serving/spectrogram.py`), instead of ten times over inside the graph; the answers are the same.
The classifier and the detector may each be of either kind. This is also what makes the detector
gate pay: a waveform detector spends as long on its own STFT as it saves the classifier.

A graph of `serving/export_compact.py` that holds the detector and the classifier in one file
is run one window at a time, the detector inside the graph deciding whether the classifier runs
(`SongClassifier.gated_windows`). The scan, the gate (flagged windows and one on either side) and
everything after them are the same, so the answers are those of the two graphs run separately.
Such a graph may also keep the spectrogram frames of the window before
(`--advance-seconds 0.4`, the hop of the scan): its state is passed from call to call here.

Digital silence in the upload is filled with background noise, as in training. The model is an ONNX
graph exported by `serving/export_onnx.py`; peak normalisation is inside the graph (for a
network-only graph: applied to the power here).
"""

import numpy as np
from processing.audio_repair import background_noise, fill_zero_runs
from processing.segment import segment_songs
from serving import elements as song_elements
from serving.scan import centred_window, detect_songs
from serving.spectrogram import windows_power

SR, WIN = 32000, 128000
OFFSETS = (-0.6, -0.4, -0.2)
TAIL_AFTER_END = 1.1  # seconds a window should keep after the detected song end
SCAN_HOP = 0.4  # seconds between windows of the scan (0.2 and 0.4 find the same songs)
SONG_BEFORE_ENDING, SONG_AFTER_ENDING = 3.0, 0.4  # the reported interval around a detected ending
# A song measured from its elements must be at least this long to replace that interval: when the
# tags catch only a fragment of a faint song, the fragment is not the song. With 0.8 s, 623 of 627
# annotated songs of the held-out recordings keep a segment that covers them (624 with the fixed
# spans alone, 612 without this rule); the value was chosen on those recordings.
MIN_MEASURED_SONG = 0.8
# A song whose first element starts, or whose last one ends, this close to an end of the recording
# is taken to be cut by it. On 4 s clips of the held-out songs (the 0.19 M network behind its
# detector): no clip that holds its song whole is marked at its end and 2 % at its start; of the
# clips that end in the middle of the song 95 % are marked, of those that end 0.2 s or 0.5 s before
# it does 90 and 83 %, of those that start in its middle or 0.5 s into it 82 and 97 %. With 0.06 s,
# one frame and a half, it was 85, 80, 40, 38 and 59 %: the tags fade towards the edge of a window.
CUT_SLACK = 0.15
ONE_SONG_SECONDS = (
    3.5  # a tagged "song" longer than this is two songs run together (99 % are under 3.25 s)
)


class SongClassifier:
    def __init__(
        self,
        model_path,
        labels,
        threads=4,
        min_confidence=0.6,
        min_representant=0.65,
        min_element_confidence=0.0,
        detector_path=None,
        detector_threshold=0.5,
        voting='peak',
        require_elements=False,
    ):
        import onnxruntime as ort

        assert voting in ('peak', 'curve'), voting
        # how a window votes for a song's ending (`serving/scan.py`): once, where its attention
        # peaks, or with every frame of its attention curve
        self.voting = voting
        # With a graph that tags elements: report a song only where the tag track holds at least
        # one element of it. The class head and the tags are two outputs of one network; a
        # detection without a single tagged element is one of them hearing a song the other does
        # not. On the held-out recordings 25 of 787 segments of the 0.19 M network are of that
        # kind and one of them is an annotated song (of 627).
        self.require_elements = require_elements

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(model_path, so, providers=['CPUExecutionProvider'])
        self.labels = list(labels)
        self.min_conf, self.min_rep = min_confidence, min_representant
        self.min_element = min_element_confidence
        self.dialects = [l for l in self.labels if l not in ('None', 'Unfinished')]
        # graphs exported since 2026-11-24 also return the temporal attention: scan with them
        self.outputs = [output.name for output in self.sess.get_outputs()]
        self.has_attention = 'att' in self.outputs
        self.has_elements = 'elements' in self.outputs
        self.has_embedding = 'emb' in self.outputs
        self.has_map = 'map' in self.outputs
        # the export names the tags and the frame length in the graph's metadata
        metadata = self.sess.get_modelmeta().custom_metadata_map
        self.tags = metadata['tags'].split(',') if metadata.get('tags') else song_elements.TAGS
        self.frame_seconds = float(metadata.get('frame_seconds', song_elements.FRAME_SECONDS))
        self.embedding_models = int(metadata.get('models', 1))
        # a graph with a tree (`serving/export_compact.py --tree-readout`, or a tree trained in)
        # returns `atlas`, the cosine of the window's embedding to every place of the tree; the
        # metadata names the places, e.g. "yellowhammer/BC" or "no song/None"
        places = metadata.get('atlas_places') if 'atlas' in self.outputs else None
        self.tree_places = places.split(',') if places else None
        # optional gate: a much smaller detector scans, the classifier only sees what it flags
        self.detector = (
            ort.InferenceSession(detector_path, so, providers=['CPUExecutionProvider'])
            if detector_path
            else None
        )
        self.detector_threshold = detector_threshold
        self.last_scan = None
        self.feed = self._feed_of(self.sess)
        self.detector_feed = self._feed_of(self.detector) if self.detector else None
        # a graph with its detector inside (`serving/export_compact.py --detector`), perhaps one
        # that keeps the spectrogram of the window before (`--advance-seconds`)
        inputs = {value.name: value for value in self.sess.get_inputs()}
        # an input with a default (`open`) is listed apart from the inputs that must be fed
        optional = getattr(self.sess, 'get_overridable_initializers', list)()
        inputs.update({value.name: value for value in optional})
        self.one_file = 'classified' in self.outputs
        self.state_shape = None
        if self.one_file:
            if detector_path:
                raise ValueError('the graph has its detector inside: give no DETECTOR_PATH with it')
            if 'open' not in inputs or not self.has_attention:
                raise ValueError(
                    'a gated graph of an earlier layout (no `open` input): export it again'
                )
            # the threshold is the one the graph was exported with
            self.detector_threshold = float(metadata.get('gate_threshold', detector_threshold))
            if 'previous_power' in inputs:
                advance = int(metadata.get('advance_samples', 0))
                if advance != int(round(SCAN_HOP * SR)):
                    raise ValueError(
                        f'the graph reuses the frames of a window {advance} samples earlier; '
                        f'the scan steps by {int(round(SCAN_HOP * SR))}: export it with '
                        f'--advance-seconds {SCAN_HOP}'
                    )
                self.state_shape = [int(size) for size in inputs['previous_power'].shape]

    @staticmethod
    def _feed_of(session):
        """What a graph is fed: {'input': 'waveform'}, or for a network-only graph
        {'input': 'power', 'n_fft', 'hop', 'bins'}: the STFT it was trained on, from its metadata."""
        metadata = session.get_modelmeta().custom_metadata_map
        name = session.get_inputs()[0].name
        # a graph exported for one window per call (`serving/export_compact.py --one-window`)
        first_size = (getattr(session.get_inputs()[0], 'shape', None) or [None])[0]
        one_window = {'batch': 1} if first_size == 1 else {}
        if name != 'power':
            return {'input': name, **one_window}
        if int(metadata.get('window_samples', WIN)) != WIN:
            raise ValueError(f'the graph was exported for windows of another length than {WIN}')
        if 'bin_lo' not in metadata:
            raise ValueError('a network-only graph of an earlier layout: export it again')
        return {
            'input': name,
            'n_fft': int(metadata['n_fft']),
            'hop': int(metadata['hop']),
            'bins': (int(metadata['bin_lo']), int(metadata['bin_hi'])),
            **one_window,
        }

    def _run(self, session, feed, y, sample_starts, outputs, batch):
        """Run a graph on the windows of `y` that start at `sample_starts`; one array per output.

        Windows are cut batch by batch (a long recording is never copied whole); for a
        network-only graph the batch's STFT frames are computed once and shared.
        """
        collected = [[] for _ in outputs]
        batch = min(batch, feed.get('batch', batch))
        for first in range(0, len(sample_starts), batch):
            starts = sample_starts[first : first + batch]
            if feed['input'] == 'power':
                data = windows_power(y, starts, WIN, feed['n_fft'], feed['hop'], feed['bins'])
            else:
                data = np.stack([y[start : start + WIN] for start in starts]).astype(np.float32)
            for store, values in zip(collected, session.run(outputs, {feed['input']: data})):
                store.append(values)
        return [np.concatenate(values) for values in collected]

    @staticmethod
    def _padded(y):
        """A recording shorter than one window is padded as in training: with its own background,
        never with zeros."""
        if len(y) >= WIN:
            return y
        return np.concatenate([y, background_noise(y, WIN - len(y))]).astype(np.float32)

    @staticmethod
    def _sample_starts(y, starts):
        """Start times in seconds -> first samples of whole windows inside `y`."""
        return [max(0, min(int(round(time * SR)), len(y) - WIN)) for time in starts]

    def songs(self, y):
        segs, _ = segment_songs(y, hi=10, lo=4, max_gap=0.3, min_dur=0.4, max_dur=6.0)
        events = []
        for s0, s1, _ in segs:  # merge pieces of one song (gap < 0.6 s, total <= 4 s)
            if events and s0 - events[-1][1] < 0.6 and s1 - events[-1][0] <= 4.0:
                events[-1][1] = s1
            else:
                events.append([s0, s1])
        return [(s0, s1) for s0, s1 in events if s1 - s0 >= 0.6]

    @staticmethod
    def window_start(onset, end, offset):
        """Start of a 4 s window for a song detected at [onset, end].

        Normally `onset + offset` (0.6 / 0.4 / 0.2 s of lead-in). The detected end is often the B
        element; the quiet terminal C / E element follows up to 1.1 s later (research log 17.4).
        For a long song the window therefore starts later, so that it still reaches
        `end + TAIL_AFTER_END`, but never later than 0.1 s before the onset.
        """
        latest_useful = min(end + TAIL_AFTER_END - WIN / SR, onset - 0.1)
        return max(onset + offset, latest_useful)

    def classify(self, y, tags=False, embeddings=True):
        """y: mono float32 waveform at 32 kHz. Returns the `/classify` response dict.

        With a model that returns its attention, songs are found by scanning the recording
        (serving/scan.py); older graphs fall back to the energy segmenter with three aligned
        windows per song.

        Args:
            tags: True adds the continuous tag track of the recording to the response
                (`tags.probabilities`, one row per 40 ms frame); it is large.
            embeddings: False leaves the songs' embeddings out of the response.
        """
        # Digital silence (decoder delay, zero padding) is filled like in training: a black block
        # after a song reads as "no ending".
        y = np.asarray(y, np.float32)
        if y.ndim != 1:
            raise ValueError(f'a mono waveform is expected, got an array of shape {y.shape}')
        # a float file may hold NaN or infinity; they would spread through every window they touch
        y = fill_zero_runs(np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0))
        track = None
        if self.has_attention:
            songs, track = self.scan(y)
        else:
            songs = self.segment_and_classify(y)
        return self.response(songs, len(y) / SR, track, tags, embeddings)

    def scan(self, y):
        """Songs found by attention voting, and the tag track of the recording.

        Returns:
            songs: list of dicts with `interval`, `probabilities`, `ending` and, when the graph
                has the outputs, `embedding`, `map`, `elements`, `sequence`,
                `label_from_elements` and `interval_source`.
            track: (frames, n_tags) tag probabilities of the whole recording, or None.
        """
        recording_seconds = len(y) / SR
        y = self._padded(y)
        starts = np.arange(0, len(y) / SR - WIN / SR + 1e-6, SCAN_HOP)
        sample_starts = self._sample_starts(y, starts)
        wanted = ['probs', 'att'] + [
            name
            for name, there in (
                ('emb', self.has_embedding),
                ('map', self.has_map),
                ('atlas', self.tree_places is not None),
                ('elements', self.has_elements),
            )
            if there
        ]
        none_index = self.labels.index('None')
        if self.one_file:
            keep, collected = self.gated_windows(y, sample_starts, wanted)
        else:
            keep = self.flagged_windows(y, sample_starts, none_index)
        self.last_scan = {'windows': len(sample_starts), 'classified': int(keep.sum())}
        if not keep.any():
            return [], None
        if not self.one_file:
            kept_starts = [start for start, kept in zip(sample_starts, keep) if kept]
            collected = dict(
                zip(wanted, self._run(self.sess, self.feed, y, kept_starts, wanted, 32))
            )
        window_tags = collected.pop('elements', None)
        if not keep.all():
            # a window the detector did not flag holds no song: class "None", no vote
            for name, values in collected.items():
                full = np.zeros((len(sample_starts),) + values.shape[1:], values.dtype)
                if name == 'probs':
                    full[:, none_index] = 1
                full[keep] = values
                collected[name] = full
        probabilities, attention = collected['probs'], collected['att']
        attention_peak = attention.argmax(1) * (WIN / SR / attention.shape[1])

        # the windows' embeddings, map places and places in the tree are averaged per song like
        # their class votes
        extra_names = [name for name in ('emb', 'map', 'atlas') if name in collected]
        extra = (
            np.concatenate([collected[name] for name in extra_names], 1) if extra_names else None
        )

        if len(starts) == 1:
            # One window: nothing to vote on, and one vote can never reach the vote a song needs
            # (0.6 / SCAN_HOP = 1.5 windows). The window is the clip the model was trained on, so
            # it is a song when the window hears one, by the rule that lets a window vote.
            hears_song = 1 - probabilities[0, none_index] > 0.5
            detections = [(float(attention_peak[0]), None, probabilities[0])] if hears_song else []
            if hears_song and extra is not None:
                detections[0] += (extra[0],)
        else:
            detections = detect_songs(
                starts,
                probabilities,
                attention_peak,
                SCAN_HOP,
                none_index,
                extra=extra,
                attention=attention if self.voting == 'curve' else None,
            )
        songs = []
        for detection in detections:
            # the attention of a padded clip may peak in the padding: the song ends with the audio
            ending, mean_probabilities = min(detection[0], recording_seconds), detection[2]
            # a detection asserts a song: report its most likely class other than "None"
            song_probabilities = mean_probabilities.copy()
            song_probabilities[none_index] = 0
            song_probabilities /= song_probabilities.sum()
            song = {
                'interval': (
                    max(0.0, ending - SONG_BEFORE_ENDING),
                    min(recording_seconds, ending + SONG_AFTER_ENDING),
                ),
                'interval_source': 'ending',
                'ending': float(ending),
                'probabilities': song_probabilities,
            }
            if extra is not None:
                position = 0
                for name in extra_names:
                    width = collected[name].shape[1]
                    key = {'emb': 'embedding', 'map': 'map', 'atlas': 'tree'}[name]
                    song[key] = detection[3][position : position + width]
                    position += width
            songs.append(song)

        track = None
        if self.has_elements:
            track = self.tag_track(
                y, starts[keep], window_tags, tail=bool(keep[-1]), seconds=recording_seconds
            )
            self.attach_elements(songs, track, recording_seconds)
        return songs, track

    def flagged_windows(self, y, sample_starts, none_index):
        """Which windows the classifier has to look at: all of them without a detector; with
        one, those where it hears a song (`1 - p(None)` at or above the threshold) and one
        window on either side, so that the vote curve of a song stays whole."""
        if self.detector is None:
            return np.ones(len(sample_starts), bool)
        probabilities = self._run(
            self.detector, self.detector_feed, y, sample_starts, ['probs'], 64
        )
        fires = 1 - probabilities[0][:, none_index] >= self.detector_threshold
        return self.with_neighbours(fires)

    def gated_window(self, y, start, outputs, state=None, gate_open=False):
        """One window through a graph that holds the detector and the classifier.

        Args:
            state: the `power_state` of the call for the window one scan step earlier, for a
                graph that reuses its frames; None computes every frame.
            gate_open: True runs the classifier whatever the detector says.

        Returns {output name: value} for `outputs`, `p_song`, `classified` and, for a graph that
        reuses frames, `power_state`.
        """
        names = ['p_song', 'classified', *outputs]
        feed = {
            'waveform': y[start : start + WIN][None].astype(np.float32),
            'open': np.array(bool(gate_open)),
        }
        if self.state_shape is not None:
            names.append('power_state')
            fresh = state is None
            feed['previous_power'] = np.zeros(self.state_shape, np.float32) if fresh else state
            feed['fresh'] = np.array(fresh)
        return dict(zip(names, self.sess.run(names, feed)))

    def gated_windows(self, y, sample_starts, wanted):
        """The windows of a scan through a graph that holds the detector and the classifier, one
        call per window.

        The gate is the one of `flagged_windows`: the classifier looks at the windows in which
        the detector hears a song and at one window on either side. The window after a flagged
        one is asked for with the gate open when its turn comes. The window before one was
        passed over when its turn came, so it is run once more with the gate open (every frame
        computed: it is not the window the state belongs to).

        Returns:
            keep: (windows,) bool, the windows the classifier looked at.
            collected: {output name: values of those windows, in their order}.
        """
        step = int(round(SCAN_HOP * SR))
        fires = np.zeros(len(sample_starts), bool)
        rows, state, previous_start = {}, None, None
        for index, start in enumerate(sample_starts):
            # the state is the one of the window exactly one step earlier, or there is none
            follows = previous_start is not None and start - previous_start == step
            values = self.gated_window(
                y,
                start,
                wanted,
                state=state if follows else None,
                gate_open=index > 0 and fires[index - 1],
            )
            state, previous_start = values.get('power_state'), start
            # the comparison the graph makes (single precision)
            fires[index] = np.float32(values['p_song'][0]) >= np.float32(self.detector_threshold)
            if bool(values['classified']):  # only what is asked for: the state is large
                rows[index] = {name: values[name] for name in wanted}
        keep = self.with_neighbours(fires)
        if not keep.any():
            return keep, {}
        for index in np.flatnonzero(keep):
            if index not in rows:
                again = self.gated_window(y, sample_starts[index], wanted, gate_open=True)
                rows[index] = {name: again[name] for name in wanted}
        collected = {
            name: np.concatenate([rows[index][name] for index in np.flatnonzero(keep)])
            for name in wanted
        }
        return keep, collected

    @staticmethod
    def with_neighbours(fires):
        """The windows that fire and one window on either side of each: as long as `fires`,
        also for one or two windows (`np.convolve(..., mode='same')` returns three values then)."""
        keep = fires.copy()
        keep[1:] |= fires[:-1]
        keep[:-1] |= fires[1:]
        return keep

    def tag_track(self, y, starts, window_tags, tail=True, seconds=None):
        """One continuous track of tag probabilities for the recording (serving/elements.py).

        The scan stops at the last whole window; when the recording goes on after it, one more
        window that ends with the recording covers the rest (for the tags only: the song scan is
        left exactly as it was evaluated).

        `seconds` is the length of the recording when `y` was padded to one window: the track
        ends with the recording, not with the padding.
        """
        seconds = len(y) / SR if seconds is None else seconds
        n_frames = int(np.ceil(seconds / self.frame_seconds))
        last_start = (len(y) - WIN) / SR
        if tail and last_start - starts[-1] > self.frame_seconds:
            if self.one_file:
                last = self.gated_window(y, len(y) - WIN, ['elements'], gate_open=True)
                tail_tags = last['elements']
            else:
                tail_tags = self._run(self.sess, self.feed, y, [len(y) - WIN], ['elements'], 1)[0]
            window_tags = np.concatenate([window_tags, tail_tags])
            starts = np.append(starts, last_start)
        return song_elements.stitch(window_tags, starts, n_frames, self.frame_seconds)

    def attach_elements(self, songs, track, duration=None):
        """Give every detected song the elements that belong to it, and one segment to a song.

        The tag track is decoded into songs of its own (phrase, then terminal elements). A
        detection belongs to the one its ending falls into (with 0.5 s of slack; the attention
        peaks at the last element), else to the nearest one within a second. Its interval is
        then the measured one: start of the first element to the end of the last, unless that
        is shorter than `MIN_MEASURED_SONG` (the fixed span around the ending is kept then).

        Two detections may fall into one tagged song: windows that hold only its first second
        or two see a song without an ending and vote, as "Unfinished", for a moment early in
        it, beside the windows that hold all of it. They are the same song. The detection
        nearest to the song's end, where the attention of a window that holds the whole song
        peaks, is the song; the others are removed from `songs`. Before this, the earlier
        one took the elements: on the held-out recordings 25 of 625 annotated songs had two
        segments, and for 10 the one with the elements said "Unfinished" over elements that
        spell BhBl while the other said BhBl. A tagged "song" longer than `ONE_SONG_SECONDS`
        is two songs the tags ran together (a distant male's phrase into the next song); its
        detections are all kept, the one nearest its end with the elements.
        """
        tagged = song_elements.group_songs(
            song_elements.track_elements(
                track, self.tags, self.frame_seconds, self.min_element, duration=duration
            )
        )

        def distance(song, candidate):
            if candidate['start'] - 0.5 <= song['ending'] <= candidate['end'] + 0.5:
                return 0.0
            return min(
                abs(song['ending'] - candidate['start']), abs(song['ending'] - candidate['end'])
            )

        # every detection's tagged song: the nearest one within a second, or none
        nearest = []
        for song in songs:
            best = min(
                range(len(tagged)), key=lambda index: distance(song, tagged[index]), default=None
            )
            nearest.append(
                best if best is not None and distance(song, tagged[best]) <= 1.0 else None
            )

        same_song = set()  # detections that are another view of a song already reported
        owner = {}  # tagged song -> the detection that carries its elements
        for index in set(nearest) - {None}:
            match = tagged[index]
            mine = [position for position, best in enumerate(nearest) if best == index]
            from_end = lambda position: abs(songs[position]['ending'] - match['end'])  # noqa: E731
            owner[index] = min(mine, key=from_end)
            if match['end'] - match['start'] <= ONE_SONG_SECONDS:
                inside = [position for position in mine if distance(songs[position], match) == 0]
                same_song.update(position for position in inside if position != owner[index])

        # a detection that lost its tagged song to another and is not that song takes the nearest
        # tagged song nobody has, as before
        for position, song in enumerate(songs):
            if nearest[position] is None or owner[nearest[position]] == position:
                continue
            nearest[position] = None
            free = [index for index in range(len(tagged)) if index not in owner]
            if position in same_song or not free:
                continue
            best = min(free, key=lambda index: distance(song, tagged[index]))
            if distance(song, tagged[best]) <= 1.0:
                nearest[position], owner[best] = best, position

        for position, song in enumerate(songs):
            index = nearest[position]
            if index is None:
                song.update(elements=[], sequence=[], label_from_elements=None)
                continue
            match = tagged[index]
            song.update(
                elements=match['elements'],
                sequence=match['sequence'],
                label_from_elements=match['label'],
            )
            if match['end'] - match['start'] >= MIN_MEASURED_SONG:
                song.update(interval=(match['start'], match['end']), interval_source='elements')
        songs[:] = [
            song
            for position, song in enumerate(songs)
            if position not in same_song and (song['elements'] or not self.require_elements)
        ]

    def segment_and_classify(self, y):
        """Songs from the energy segmenter, each classified from three aligned windows."""
        events = self.songs(y)
        if not events:
            return []
        starts = [self.window_start(s0, s1, o) for s0, s1 in events for o in OFFSETS]
        y = self._padded(y)
        P = self._run(self.sess, self.feed, y, self._sample_starts(y, starts), ['probs'], 16)[0]
        P = P.reshape(len(events), len(OFFSETS), -1).mean(1)
        return [
            {'interval': event, 'interval_source': 'segmenter', 'probabilities': probabilities}
            for event, probabilities in zip(events, P)
        ]

    def response(self, songs, duration=None, track=None, tags=False, embeddings=True):
        """The `/classify` response for the songs of `scan` or `segment_and_classify`.

        Contract (2026-11-29; the keys of the earlier contract are all still there):

            {"representantId": int,              # index into segments, -1 if none
             "duration": seconds,
             "model": {"labels", "outputs", "tags", "frameSeconds", "embeddingSize", "treePlaces"},
             "scan": {"windows": int, "classified": int},   # fewer classified with a detector gate
             "segments": [{
                 "interval": [start_s, end_s],   # measured from the elements when they were found
                 "intervalSource": "elements" | "ending" | "segmenter",
                 "window": [start_s, end_s],     # the 4 s with the song in their middle: the clip
                                                 # to cut (the whole recording when it is shorter;
                                                 # the last 3.5 s of a "song" longer than that)
                 "cutAtStart": bool | null,      # the song runs into the start / the end of the
                 "cutAtEnd": bool | null,        # recording: a part of it is not in the audio
                                                 # (null when the song could not be measured)
                 "ending": seconds,              # where the windows' attention agreed the song ends
                 "label": str,                   # class, or "Unknown" for a dialect below the threshold
                 "confidence": float,
                 "isRepresentant": bool,
                 "fullPredictions": {label: probability},
                 "elements": [{"name", "start", "end", "confidence"}],
                 "elementSequence": "phrase B C",
                 "labelFromElements": str | null,  # the class the elements spell; "other" if unknown
                 "elementsAgree": bool | null,     # the two readings name the same class
                 "embedding": [float],             # unless embeddings=False
                 "mapPosition": [x, y],            # graphs with the fixed map
                 "tree": {"place": "yellowhammer/BC",   # graphs with a tree: the nearest place,
                          "species": "yellowhammer",    # the branch it is on, and the cosine
                          "similarity": {place: cosine}}}],   # of the song to every place
             "elements": [...],                    # every element of the recording, in time order
             "tags": {"frameSeconds", "names", "probabilities"}}   # only with tags=True
        """
        model = {'labels': self.labels, 'outputs': getattr(self, 'outputs', ['probs'])}
        if getattr(self, 'has_elements', False):
            model.update(tags=self.tags, frameSeconds=self.frame_seconds)
        result = {'representantId': -1, 'duration': duration, 'model': model, 'segments': []}
        if getattr(self, 'last_scan', None):
            result['scan'] = self.last_scan  # windows scanned, and how many the classifier saw

        segments = []
        for song in songs:
            p = song['probabilities']
            best = int(p.argmax())
            label = named = self.labels[best]
            if label == 'None':
                continue
            if label in self.dialects and p[best] < self.min_conf:
                label = 'Unknown'
            segment = {
                'interval': [float(song['interval'][0]), float(song['interval'][1])],
                'intervalSource': song.get('interval_source', 'ending'),
                'label': label,
                'confidence': float(p[best]),
                'fullPredictions': {l: float(v) for l, v in zip(self.labels, p)},
            }
            if 'ending' in song:
                segment['ending'] = song['ending']
            if duration is not None:
                start, end = segment['interval']
                # A measured "song" longer than a song can be has another sound run into its
                # start (a distant male's phrase, another bird's trill): the window then goes on
                # its last seconds, where the ending is. Centred on all of it, the window cut the
                # ending of 7 to 9 of 620 annotated songs; so placed, of 0 to 2.
                first, last = centred_window(max(start, end - ONE_SONG_SECONDS), end, duration)
                # (rounded first: rounding a time just under the duration could lift it over)
                segment['window'] = [round(float(first), 3), min(round(float(last), 3), duration)]
                # A song whose first element is running when the recording starts, or whose last
                # one when it ends, is cut by the recording. Its label says what is audible: an
                # "Unfinished" with `cutAtEnd` may have its ending outside the audio.
                measured = segment['intervalSource'] == 'elements'
                segment['cutAtStart'] = start <= CUT_SLACK if measured else None
                segment['cutAtEnd'] = end >= duration - CUT_SLACK if measured else None
            if 'elements' in song:
                from_elements = song['label_from_elements']
                segment.update(
                    elements=song['elements'],
                    elementSequence=' '.join(song['sequence']),
                    labelFromElements=from_elements,
                    elementsAgree=None if from_elements is None else from_elements == named,
                )
            if embeddings and 'embedding' in song:
                segment['embedding'] = [round(float(value), 5) for value in song['embedding']]
                model['embeddingSize'] = len(song['embedding'])
            if 'map' in song:
                segment['mapPosition'] = [round(float(value), 4) for value in song['map']]
            if 'tree' in song:
                # the places are paths, species first; the nearest one is where the song sits
                place = self.tree_places[int(np.argmax(song['tree']))]
                cosines = [round(float(value), 4) for value in song['tree']]
                segment['tree'] = {
                    'place': place,
                    'species': place.split('/')[0],
                    'similarity': dict(zip(self.tree_places, cosines)),
                }
                model['treePlaces'] = self.tree_places
            segments.append(segment)

        dialect = [i for i, s in enumerate(segments) if s['label'] in self.dialects]
        rep = max(dialect, key=lambda i: segments[i]['confidence']) if dialect else -1
        for i, s in enumerate(segments):
            s['isRepresentant'] = i == rep or (
                rep != -1
                and s['label'] == segments[rep]['label']
                and s['confidence'] >= self.min_rep
            )
        result.update(representantId=rep, segments=segments)

        if track is not None:
            result['elements'] = song_elements.track_elements(
                track, self.tags, self.frame_seconds, self.min_element, duration=duration
            )
            if tags:
                result['tags'] = {
                    'frameSeconds': self.frame_seconds,
                    'names': self.tags,
                    'probabilities': np.round(track, 3).tolist(),
                }
        return result
