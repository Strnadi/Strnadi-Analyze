"""Look at what the service answers: spectrograms of annotated songs with its segments on them.

    python -m evaluation.service_sheets <model.onnx> [--detector detector.onnx] [--voting curve]
                                        [--require-elements] [--recordings 25]
                                        [--out figs/service_<model name>] [--answers answers.json]

`tests/check_service_on_recordings.py` counts: songs with a segment, right labels, segments
beside the songs. Counts do not say why a song is missed or mislabelled, and they can mislead
(the reported start of a song is "late" against the annotation for half of the songs; drawn, it
sits on the first visible syllable and the annotators' boxes start early). This runs the same
service code, `serving.pipeline.SongClassifier.classify`, on the whole recordings of the
held-out Vizina males and draws the songs:

- above each spectrogram, on rows of their own: the ornithologists' song, and every segment whose
  voted ending falls from a second before the song to 0.6 s after it, with its label, its
  confidence, the elements it carries, and a tick at the ending the windows voted for;
- inside the top edge of the picture: the elements of the segment that carries the song;
- below: the 4 s window the service reports for that segment (centred on the measured song) and,
  for comparison, a window placed from its ending alone (3.2 s before it, 0.8 s after), each
  marked "holds the song" or "cuts the song".

Sheets written (`<out>_<name>.png`, up to eight songs each):

    random          songs drawn at random: what an ordinary answer looks like
    wrong_label     songs whose segment names another class than the annotation
    two_segments    songs with more than one segment near them
    no_segment      annotated songs without a segment
    window_misses   songs the reported window does not hold whole

The counts of the test are printed too, with how often each window holds the whole song. One
held-out "song" is annotated 20 s long; it is counted as the test counts it (a song without a
segment) and not drawn. The
answers can be kept (`--answers`: written if the file is missing, read if it is there), so that
a sheet can be drawn again without running the service. Needs the workspace.
"""

import argparse
import json
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from scipy.signal import spectrogram

from config import CLASSES, workspace_path
from serving.pipeline import SR, SongClassifier
from training.data import read_table

INK, MUTED = '#1f1f1f', '#6b6b6b'
# one colour per kind of span; every span is also named beside its row
COLOURS = {
    'annotated song': '#257de0',
    'reported segment': '#f47230',
    'window the service reports': '#00b894',
    'window from the ending alone': '#f2a600',
}
SHOWN_SECONDS = 7.2
TOLERANCE = 0.05  # seconds a window may miss an annotated edge by and still hold the song
LONGEST_SONG = 10.0  # an annotation longer than this is a slip of the table, not a song


def answers_of(arguments, recordings):
    """{recording: answer of the service}, from `--answers` when that file exists."""
    if arguments.answers and os.path.exists(arguments.answers):
        with open(arguments.answers) as file:
            return json.load(file)
    service = SongClassifier(
        arguments.model,
        CLASSES,
        threads=arguments.threads,
        detector_path=arguments.detector,
        voting=arguments.voting,
        require_elements=arguments.require_elements,
    )
    answers = {}
    for npy in recordings:
        audio = np.load(npy).astype(np.float32) / 32768.0
        answer = service.classify(audio, embeddings=False)
        answer.pop('elements', None)  # every element again, in time order: not needed here
        answers[npy] = answer
    if arguments.answers:
        with open(arguments.answers, 'w') as file:
            json.dump(answers, file)
    return answers


def covers(segment, song):
    """The test's rule: the segment holds at least half of the annotated song."""
    overlap = min(segment['interval'][1], song.t1) - max(segment['interval'][0], song.t0)
    return overlap >= 0.5 * (song.t1 - song.t0)


def near(answer, song):
    """Segments whose voted ending falls from 1 s before the song to 0.6 s after it."""
    return [s for s in answer['segments'] if song.t0 - 1.0 <= s['ending'] <= song.t1 + 0.6]


def window_from_ending(segment, duration):
    first = float(np.clip(segment['ending'] - 3.2, 0, max(duration - 4.0, 0)))
    return first, min(first + 4.0, duration)


def holds(window, song):
    return window[0] <= song.t0 + TOLERANCE and window[1] >= song.t1 - TOLERANCE


def draw_song(ax, npy, song, answer):
    """One annotated song: its spectrogram and what the service reports around it."""
    first = max((song.t0 + song.t1) / 2 - SHOWN_SECONDS / 2, 0)
    audio = np.load(npy, mmap_mode='r')
    wave = np.asarray(audio[int(first * SR) : int((first + SHOWN_SECONDS) * SR)], np.float32)
    frequency, _, power = spectrogram(wave, SR, nperseg=1024, noverlap=1024 - 320, window='hann')
    band = (frequency >= 1500) & (frequency <= 11000)
    level = 10 * np.log10(power[band] + 1e-12)
    level = level - np.median(level, 1, keepdims=True)  # each band's hum out, as the model does
    last = first + len(wave) / SR
    ax.imshow(level, origin='lower', aspect='auto', cmap='Greys', vmin=2, vmax=34,
              extent=[first, last, 1.5, 11.0], interpolation='bilinear')  # fmt: skip

    row_height = 0.95

    def span(kind, start, end, y, note=None):
        start, end = max(start, first), min(end, last)  # what of it is in the picture
        if end <= start:
            return
        ax.add_patch(Rectangle((start, y), end - start, row_height * 0.5,
                               facecolor=COLOURS[kind], edgecolor='none', clip_on=False))  # fmt: skip
        ax.text(first - 0.08, y + row_height * 0.25, kind, ha='right', va='center', fontsize=7.5,
                color=INK, clip_on=False)  # fmt: skip
        if note:
            ax.text(first + SHOWN_SECONDS + 0.05, y + row_height * 0.25, note, ha='left',
                    va='center', fontsize=7.5, color=INK, clip_on=False)  # fmt: skip

    # the segment that holds the song (the one the counts are about), then the others near it
    carrying = next((s for s in answer['segments'] if covers(s, song)), None)
    segments = [s for s in near(answer, song) if s is not carrying][:2]
    segments = ([carrying] if carrying is not None else []) + segments
    for row, segment in enumerate(segments):
        y = 11.25 + row * row_height
        start, end = segment['interval']
        elements = segment.get('elementSequence') if segment.get('elements') else None
        note = f'{segment["label"]} {segment["confidence"]:.2f}  '
        note += f'({elements})' if elements else '(no elements)'
        span('reported segment', start, end, y, note)
        if first <= segment['ending'] <= last:
            ax.plot([segment['ending']] * 2, [y - 0.08, y + row_height * 0.5 + 0.08], color=INK,
                    linewidth=1.6, clip_on=False)  # fmt: skip
    span('annotated song', song.t0, song.t1, 11.25 + max(len(segments), 1) * row_height, song.label)
    if carrying is not None:
        for row, (kind, window) in enumerate(
            (
                ('window the service reports', carrying['window']),
                ('window from the ending alone', window_from_ending(carrying, answer['duration'])),
            )
        ):
            note = 'holds the song' if holds(window, song) else 'cuts the song'
            span(kind, window[0], window[1], 1.5 - (2.0 + row) * row_height, note)
        for element in carrying.get('elements', []):
            width = element['end'] - element['start']
            ax.add_patch(Rectangle((element['start'], 10.25), width, 0.7, facecolor='#ffffff',
                                   edgecolor=MUTED, linewidth=0.8, alpha=0.9))  # fmt: skip
            ax.text(element['start'] + width / 2, 10.6, element['name'], ha='center',
                    va='center', fontsize=7, color=INK)  # fmt: skip
    for edge in (song.t0, song.t1):
        ax.axvline(edge, color=COLOURS['annotated song'], linewidth=1.0)
    ticks = np.arange(np.ceil(first), last, 1.0)
    ax.set_xlim(first, first + SHOWN_SECONDS)
    ax.set_ylim(1.5, 11.0)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f'{tick - song.t0:+.0f}' for tick in ticks])
    ax.set_yticks([2, 4, 6, 8, 10])
    ax.tick_params(labelsize=7, colors=MUTED, length=2)
    for side in ax.spines.values():
        side.set_color('#c9c9c9')
    name = os.path.basename(npy)[:32]
    ax.set_title(f'{name} @ {song.t0:.1f} s', fontsize=8.5, color=INK, loc='left', pad=62)


def draw_sheet(chosen, answers, title, path):
    """Up to eight songs, two to a row."""
    if not chosen:
        return
    lines = int(np.ceil(len(chosen) / 2))
    figure, axes = plt.subplots(lines, 2, figsize=(19, 4.6 * lines), squeeze=False)
    for ax, (npy, song) in zip(axes.ravel(), chosen):
        draw_song(ax, npy, song, answers[npy])
    for ax in axes.ravel()[len(chosen) :]:
        ax.axis('off')
    height = 4.6 * lines
    figure.suptitle(title, fontsize=11, color=INK, x=0.01, ha='left', y=1 - 0.1 / height)
    handles = [Rectangle((0, 0), 1, 1, facecolor=colour) for colour in COLOURS.values()]
    figure.legend(handles, list(COLOURS), loc='upper right', ncol=4, fontsize=8, frameon=False)
    figure.text(
        0.01,
        0.1 / height,
        'x: seconds from the annotated start of the song; y: kHz. Dark tick on a segment: its '
        'ending as the windows voted it. Boxes inside the top edge: the elements of the segment '
        'that holds the song.',
        fontsize=7.5,
        color=MUTED,
    )
    figure.subplots_adjust(left=0.105, right=0.86, top=1 - 1.2 / height, bottom=0.95 / height,
                           hspace=1.15, wspace=0.62)  # fmt: skip
    figure.savefig(path, dpi=100, facecolor='#ffffff')
    plt.close(figure)
    print(f'written: {path} ({len(chosen)} songs)')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('model')
    parser.add_argument('--detector')
    parser.add_argument('--voting', choices=['peak', 'curve'], default='peak')
    parser.add_argument('--require-elements', action='store_true')
    parser.add_argument('--recordings', type=int, default=25)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--out')
    parser.add_argument(
        '--answers', help='keep the answers in this JSON file, or read them from it'
    )
    parser.add_argument('--seed', type=int, default=0)
    arguments = parser.parse_args()
    name = os.path.splitext(os.path.basename(arguments.model))[0]
    out = arguments.out or workspace_path(f'figs/service_{name}')

    songs = read_table('data/vizina_eval.csv')
    songs = songs[songs.split == 'test']
    recordings = sorted(songs.npy.unique())[: arguments.recordings]
    answers = answers_of(arguments, recordings)

    kinds = {key: [] for key in ('random', 'wrong_label', 'two_segments', 'no_segment', 'window_misses')}  # fmt: skip
    n_songs = found = right = beside = 0
    minutes = 0.0
    in_window = {'reported': 0, 'ending': 0}
    for npy in recordings:
        answer = answers[npy]
        minutes += answer['duration'] / 60
        used = set()
        for song in songs[songs.npy == npy].itertuples():
            n_songs += 1
            if song.t1 - song.t0 > LONGEST_SONG:
                print(f'not a song: {os.path.basename(npy)} @ {song.t0:.1f} s is annotated '
                      f'{song.t1 - song.t0:.0f} s long (counted as the test counts it, not drawn)')  # fmt: skip
                found_one = any(covers(segment, song) for segment in answer['segments'])
                assert not found_one, 'a segment that holds half of it?'
                continue
            kinds['random'].append((npy, song))
            if len(near(answer, song)) > 1:
                kinds['two_segments'].append((npy, song))
            match = next(
                (index for index, segment in enumerate(answer['segments'])
                 if index not in used and covers(segment, song)),
                None,
            )  # fmt: skip
            if match is None:
                kinds['no_segment'].append((npy, song))
                continue
            used.add(match)
            segment = answer['segments'][match]
            found += 1
            right += segment['label'] == song.label
            if segment['label'] != song.label:
                kinds['wrong_label'].append((npy, song))
            in_window['reported'] += holds(segment['window'], song)
            in_window['ending'] += holds(window_from_ending(segment, answer['duration']), song)
            if not holds(segment['window'], song):
                kinds['window_misses'].append((npy, song))
        beside += len(answer['segments']) - len(used)

    print(f'{len(recordings)} recordings, {minutes:.0f} min, {n_songs} annotated songs')
    print(f'annotated songs with a segment: {found / n_songs:.3f}')
    print(f'of those, right label: {right / max(found, 1):.3f} ({found - right} wrong)')
    print(f'segments matching no annotated song: {beside / minutes:.2f} per minute')
    print(f'annotated songs with more than one segment near them: {len(kinds["two_segments"])}')
    print(
        f'the whole song inside the 4 s window the service reports: '
        f'{in_window["reported"] / max(found, 1):.3f}; inside a window placed from the ending '
        f'alone: {in_window["ending"] / max(found, 1):.3f}'
    )

    generator = np.random.default_rng(arguments.seed)
    titles = {
        'random': 'Songs drawn at random',
        'wrong_label': 'Songs whose segment names another class than the annotation',
        'two_segments': 'Songs with more than one segment near them',
        'no_segment': 'Annotated songs without a segment',
        'window_misses': 'Songs the reported window does not hold whole',
    }
    for kind, items in kinds.items():
        picked = generator.choice(len(items), min(8, len(items)), replace=False) if items else []
        chosen = [items[index] for index in sorted(picked)]
        draw_sheet(
            chosen, answers, f'{titles[kind]} ({len(items)} in all): {name}', f'{out}_{kind}.png'
        )


if __name__ == '__main__':
    main()
