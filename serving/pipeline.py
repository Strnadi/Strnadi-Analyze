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

Digital silence in the upload is filled with background noise, as in training. The model is an ONNX
graph exported by `serving/export_onnx.py`; peak normalisation is inside the graph.
"""

import numpy as np
from processing.audio_repair import background_noise, fill_zero_runs
from processing.segment import segment_songs
from serving import elements as song_elements
from serving.scan import detect_songs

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
    ):
        import onnxruntime as ort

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
        # optional gate: a much smaller detector scans, the classifier only sees what it flags
        self.detector = (
            ort.InferenceSession(detector_path, so, providers=['CPUExecutionProvider'])
            if detector_path
            else None
        )
        self.detector_threshold = detector_threshold
        self.last_scan = None

    def _windows(self, y, starts):
        if (
            len(y) < WIN
        ):  # same rule as training: pad with the recording's own background, never zeros
            y = np.concatenate([y, background_noise(y, WIN - len(y))])
        out = []
        for t in starts:
            i0 = max(0, min(int(round(t * SR)), len(y) - WIN))
            out.append(y[i0 : i0 + WIN])
        return np.stack(out).astype(np.float32)

    def _predict(self, X, bs=16):
        return np.concatenate(
            [self.sess.run(['probs'], {'waveform': X[i : i + bs]})[0] for i in range(0, len(X), bs)]
        )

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
        y = fill_zero_runs(np.asarray(y, np.float32))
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
        duration = max(len(y), WIN) / SR
        starts = np.arange(0, duration - WIN / SR + 1e-6, SCAN_HOP)
        windows = self._windows(y, starts)
        wanted = ['probs', 'att'] + [
            name
            for name, there in (
                ('emb', self.has_embedding),
                ('map', self.has_map),
                ('elements', self.has_elements),
            )
            if there
        ]
        none_index = self.labels.index('None')
        keep = self.flagged_windows(windows, none_index)
        self.last_scan = {'windows': len(windows), 'classified': int(keep.sum())}
        collected = {name: [] for name in wanted}
        kept_windows = windows[keep]
        for first in range(0, len(kept_windows), 16):
            batch = self.sess.run(wanted, {'waveform': kept_windows[first : first + 16]})
            for name, values in zip(wanted, batch):
                collected[name].append(values)
        if not keep.any():
            return [], None
        collected = {name: np.concatenate(values) for name, values in collected.items()}
        window_tags = collected.pop('elements', None)
        if not keep.all():
            # a window the detector did not flag holds no song: class "None", no vote
            for name, values in collected.items():
                full = np.zeros((len(windows),) + values.shape[1:], values.dtype)
                if name == 'probs':
                    full[:, none_index] = 1
                full[keep] = values
                collected[name] = full
        probabilities, attention = collected['probs'], collected['att']
        attention_peak = attention.argmax(1) * (WIN / SR / attention.shape[1])

        # the windows' embeddings and map places are averaged per song like their class votes
        extra_names = [name for name in ('emb', 'map') if name in collected]
        extra = (
            np.concatenate([collected[name] for name in extra_names], 1) if extra_names else None
        )

        songs = []
        for detection in detect_songs(
            starts, probabilities, attention_peak, SCAN_HOP, none_index, extra=extra
        ):
            ending, mean_probabilities = detection[0], detection[2]
            # a detection asserts a song: report its most likely class other than "None"
            song_probabilities = mean_probabilities.copy()
            song_probabilities[none_index] = 0
            song_probabilities /= song_probabilities.sum()
            song = {
                'interval': (
                    max(0.0, ending - SONG_BEFORE_ENDING),
                    min(len(y) / SR, ending + SONG_AFTER_ENDING),
                ),
                'interval_source': 'ending',
                'ending': float(ending),
                'probabilities': song_probabilities,
            }
            if extra is not None:
                position = 0
                for name in extra_names:
                    width = collected[name].shape[1]
                    song['embedding' if name == 'emb' else 'map'] = detection[3][
                        position : position + width
                    ]
                    position += width
            songs.append(song)

        track = None
        if self.has_elements:
            track = self.tag_track(y, starts[keep], window_tags, tail=bool(keep[-1]))
            self.attach_elements(songs, track)
        return songs, track

    def flagged_windows(self, windows, none_index):
        """Which windows the classifier has to look at: all of them without a detector; with
        one, those where it hears a song (`1 - p(None)` at or above the threshold) and one
        window on either side, so that the vote curve of a song stays whole."""
        if self.detector is None:
            return np.ones(len(windows), bool)
        p_song = np.concatenate(
            [
                1
                - self.detector.run(['probs'], {'waveform': windows[first : first + 64]})[0][
                    :, none_index
                ]
                for first in range(0, len(windows), 64)
            ]
        )
        fires = p_song >= self.detector_threshold
        return np.convolve(fires, np.ones(3), mode='same') > 0

    def tag_track(self, y, starts, window_tags, tail=True):
        """One continuous track of tag probabilities for the recording (serving/elements.py).

        The scan stops at the last whole window; when the recording goes on after it, one more
        window that ends with the recording covers the rest (for the tags only: the song scan is
        left exactly as it was evaluated).
        """
        n_frames = int(np.ceil(max(len(y), WIN) / SR / self.frame_seconds))
        last_start = max(len(y), WIN) / SR - WIN / SR
        if tail and last_start - starts[-1] > self.frame_seconds:
            tail = self.sess.run(['elements'], {'waveform': self._windows(y, [last_start])})[0]
            window_tags = np.concatenate([window_tags, tail])
            starts = np.append(starts, last_start)
        return song_elements.stitch(window_tags, starts, n_frames, self.frame_seconds)

    def attach_elements(self, songs, track):
        """Give every detected song the elements that belong to it.

        The tag track is decoded into songs of its own (phrase, then terminal elements). A
        detection takes the one its ending falls into (with 0.5 s of slack; the attention peaks
        at the last element), else the nearest one within a second. Its interval is then the
        measured one: start of the first element to the end of the last, unless that is shorter
        than `MIN_MEASURED_SONG` (the fixed span around the ending is kept then).
        """
        tagged = song_elements.group_songs(
            song_elements.track_elements(track, self.tags, self.frame_seconds, self.min_element)
        )
        taken = set()
        for song in songs:
            ending = song['ending']

            def distance(index):
                candidate = tagged[index]
                if candidate['start'] - 0.5 <= ending <= candidate['end'] + 0.5:
                    return 0.0
                return min(abs(ending - candidate['start']), abs(ending - candidate['end']))

            free = [index for index in range(len(tagged)) if index not in taken]
            best = min(free, key=distance) if free else None
            if best is None or distance(best) > 1.0:
                song.update(elements=[], sequence=[], label_from_elements=None)
                continue
            taken.add(best)
            match = tagged[best]
            song.update(
                elements=match['elements'],
                sequence=match['sequence'],
                label_from_elements=match['label'],
            )
            if match['end'] - match['start'] >= MIN_MEASURED_SONG:
                song.update(interval=(match['start'], match['end']), interval_source='elements')

    def segment_and_classify(self, y):
        """Songs from the energy segmenter, each classified from three aligned windows."""
        events = self.songs(y)
        if not events:
            return []
        starts = [self.window_start(s0, s1, o) for s0, s1 in events for o in OFFSETS]
        P = self._predict(self._windows(y, starts)).reshape(len(events), len(OFFSETS), -1).mean(1)
        return [
            {'interval': event, 'interval_source': 'segmenter', 'probabilities': probabilities}
            for event, probabilities in zip(events, P)
        ]

    def response(self, songs, duration=None, track=None, tags=False, embeddings=True):
        """The `/classify` response for the songs of `scan` or `segment_and_classify`.

        Contract (2026-11-29; the keys of the earlier contract are all still there):

            {"representantId": int,              # index into segments, -1 if none
             "duration": seconds,
             "model": {"labels", "outputs", "tags", "frameSeconds", "embeddingSize"},
             "scan": {"windows": int, "classified": int},   # fewer classified with a detector gate
             "segments": [{
                 "interval": [start_s, end_s],   # measured from the elements when they were found
                 "intervalSource": "elements" | "ending" | "segmenter",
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
                 "mapPosition": [x, y]}],          # graphs with the fixed map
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
                track, self.tags, self.frame_seconds, self.min_element
            )
            if tags:
                result['tags'] = {
                    'frameSeconds': self.frame_seconds,
                    'names': self.tags,
                    'probabilities': np.round(track, 3).tolist(),
                }
        return result
