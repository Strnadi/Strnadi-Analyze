"""Does a converted TFLite model give the same answers as the PyTorch model it came from?

    python -m tests.check_tflite <model.pt | run_dir> <file.tflite> [more.tflite ...] [--clips 400]
    python -m tests.check_tflite <classifier model.pt> <bundle.tflite> [--detector <detector model.pt>]
                                 [--tree-readout tree_readout.pt] [--recording recording.npy] [--clips 200]

The second form is for the phone build of `serving/export_tflite.py`, a file with several entry
points (it is recognised by the `.json` written beside it). Every entry point is run on real clips
and every output compared with PyTorch: `classify` (class probabilities, embedding, attention,
element tags, tree); `spectrogram` against the model's own STFT; `classify_spectrogram` and
`detect` on that spectrogram, the gate's decisions against the PyTorch detector's; and
`spectrogram_next` over consecutive windows of a recording against `spectrogram` of the same
windows. Then the time of each on one thread, and what a window costs with the gate closed and
open, with and without the reuse of frames.

Needs the workspace (real clips), torch and ai-edge-litert. The clips are the out-of-fold clips of
the checkpoint's fold when it has stored predictions beside it, otherwise a sample of the labelled
table. Raw (not normalised) audio goes into both models: the exported graph normalises itself.

Reported per file: size, largest probability difference, share of clips with the same predicted
class, accuracy, and milliseconds per 4 s clip on one thread. A float16 or float32 file should
agree on every clip; anything else means the conversion is broken (see serving/export_tflite.py).

The reference is the model as it was trained, with its FFT. The export forms of the STFT are not
equally close to it: on 400 clips the two-stage DFT (`serving/export_onnx.py --split-stft`) gave
the class probabilities of a float64 FFT to 6e-8, the convolution form moved them by up to 0.008
(`layers/stft_power.py`). Comparing a file with the convolution path, as this check did before,
called the more exact file the wrong one.
"""

import os
import sys
import time

import numpy as np
import torch
from ai_edge_litert.interpreter import Interpreter

from config import C2I
from serving.export_onnx import Deploy
from training.checkpoint import load_model, run_checkpoints
from training.data import load_seg, read_table

CLIP_SAMPLES = 128000


def test_clips(checkpoint_path, n_clips):
    """Labelled clips to compare on, as (waveforms, labels)."""
    table = read_table('data/orig_index.csv')
    oof_path = os.path.join(os.path.dirname(checkpoint_path), 'oof.npz')
    if os.path.exists(oof_path):
        rows = table.loc[np.asarray(np.load(oof_path, allow_pickle=True)['idx'], int)]
    else:
        rows = table[~table.aug]
    rows = rows.sample(min(n_clips, len(rows)), random_state=0)
    waves = [load_seg(row.npy, row.t0, row.t0 + 4, CLIP_SAMPLES) for row in rows.itertuples()]
    return np.stack(waves).astype(np.float32), rows.label.map(C2I).values


def awkward_windows():
    """Windows no recording contains exactly and an app will send: {name: (1, samples)}."""
    generator = np.random.default_rng(0)
    half = np.concatenate(
        [np.zeros(CLIP_SAMPLES // 2), generator.normal(0, 0.1, CLIP_SAMPLES // 2)]
    )
    return {
        'digital silence': np.zeros((1, CLIP_SAMPLES), np.float32),
        'a single click': np.eye(1, CLIP_SAMPLES, CLIP_SAMPLES // 2, dtype=np.float32),
        'noise at 1e-7': generator.normal(0, 1e-7, (1, CLIP_SAMPLES)).astype(np.float32),
        'half silence, half noise': half.astype(np.float32)[None],
    }


def check_bundle(classifier_path, path, waves, labels=None, detector_path=None,
                 readout_path=None, recording=None, quiet=False):  # fmt: skip
    """The phone build (`serving/export_tflite.py`): every entry point against PyTorch on the
    clips `waves` (N, samples) and, for the reuse of frames, on the consecutive windows of
    `recording` (samples,). Returns True when everything agrees."""
    import json

    say = (lambda *a: None) if quiet else print
    manifest = json.load(open(os.path.splitext(path)[0] + '.json'))
    classifier = load_model(classifier_path)
    # a build with honest probabilities says so in its manifest: the reference gets the same
    classifier.temperature = manifest.get('temperature', 1.0)
    if readout_path:
        classifier.tree_readout = load_model(readout_path)
    reference_model = Deploy([classifier]).eval()
    names = reference_model.output_names
    assert names == manifest['outputs'], (names, manifest['outputs'])
    torch.set_num_threads(2)
    run, sizes = {}, []
    for file_name, entry_points in manifest['files'].items():  # one file, or two with --float16
        file_path = os.path.join(os.path.dirname(path), file_name)
        interpreter = Interpreter(model_path=file_path, num_threads=1)
        size = os.path.getsize(file_path) / 1e3
        sizes.append(f'{file_name} {size:.0f} kB ({", ".join(entry_points)})')
        for name in entry_points:
            run[name] = interpreter.get_signature_runner(name)
    say('; '.join(sizes))

    # --- the answers, in one call and in two steps
    with torch.no_grad():
        reference = [value.numpy() for value in reference_model(torch.from_numpy(waves))]
        scaled = torch.from_numpy(waves)
        scaled = scaled / scaled.abs().amax(dim=1, keepdim=True).clamp_min(1e-6) * 0.5
        power_reference = classifier.frontend.stft(scaled).transpose(1, 2).numpy()
    worst = dict.fromkeys(names, 0.0)
    two_steps = dict.fromkeys(names, 0.0)
    same_class, same_place, power_error, powers = 0, 0, 0.0, []
    for index, wave in enumerate(waves):
        front = run['spectrogram'](waveform=wave[None])
        powers.append(front['power'])
        stepwise = run['classify_spectrogram'](power=front['power'])
        got = run['classify'](waveform=wave[None]) if 'classify' in run else stepwise
        for position, name in enumerate(names):
            difference = np.abs(got[name][0] - reference[position][index]).max()
            worst[name] = max(worst[name], float(difference))
            two_steps[name] = max(two_steps[name], float(np.abs(stepwise[name] - got[name]).max()))
        same_class += int(got['probs'][0].argmax() == reference[0][index].argmax())
        if 'atlas' in names:
            place = reference[names.index('atlas')][index].argmax()
            same_place += int(got['atlas'][0].argmax() == place)
        relative = np.abs(front['power'][0] - power_reference[index]).max()
        power_error = max(power_error, float(relative / power_reference[index].max()))
    if labels is not None:
        accuracy = float((reference[0].argmax(1) == labels).mean())
        say(f'{len(waves)} clips (PyTorch accuracy on them {accuracy:.4f})')
    path_name = 'classify' if 'classify' in run else 'spectrogram + classify_spectrogram'
    differences = ', '.join(f'{name} {value:.1e}' for name, value in worst.items())
    say(f'{path_name} against PyTorch, largest difference: {differences}; same class on {same_class} of {len(waves)}')  # fmt: skip
    say(
        f"spectrogram against the model's STFT: largest error {power_error:.1e} of the largest value"
    )
    fine = same_class == len(waves) and power_error < 1e-4
    if 'classify' in run:
        differences = ', '.join(f'{name} {value:.1e}' for name, value in two_steps.items())
        say(f'spectrogram + classify_spectrogram against classify: {differences}')
        fine = fine and max(two_steps.values()) < 1e-4
    if 'atlas' in names:
        say(f'tree: the nearest place of PyTorch on {same_place} of {len(waves)} clips')
        fine = fine and same_place == len(waves)

    # --- inputs a recording never has and an app will send: nothing may come out as NaN
    for name, wave in awkward_windows().items():
        got = run['classify_spectrogram'](power=run['spectrogram'](waveform=wave)['power'])
        with torch.no_grad():
            wanted = reference_model(torch.from_numpy(wave))[0].numpy()
        finite = all(np.isfinite(value).all() for value in got.values())
        agrees = finite and got['probs'].argmax() == wanted.argmax()
        if 'detect' in run:
            p_song = run['detect'](power=run['spectrogram'](waveform=wave)['power'])['p_song']
            finite = finite and bool(np.isfinite(p_song).all())
        if not (finite and agrees):
            say(
                f'{name}: '
                + ('NOT A NUMBER in the outputs' if not finite else 'another class than PyTorch')
            )
        fine = fine and finite and agrees
    say('silence, a click, near-silence and a half-silent window: finite outputs, the class of PyTorch'
        if fine else 'an awkward window went wrong (above)')  # fmt: skip

    # --- the gate
    if 'detect' in run and detector_path:
        detector = Deploy([load_model(detector_path)]).eval()
        none_index = manifest['labels'].index('None')
        with torch.no_grad():
            p_reference = 1 - detector(torch.from_numpy(waves))[0][:, none_index].numpy()
        p_song = np.array([run['detect'](power=power)['p_song'][0] for power in powers])
        threshold = manifest['threshold']
        flipped = int(((p_song >= threshold) != (p_reference >= threshold)).sum())
        closed_on_song = int(((p_song < threshold) & (reference[0].argmax(1) != none_index)).sum())
        say(f'detect against the PyTorch detector: p_song differs by at most '
            f'{np.abs(p_song - p_reference).max():.1e}; another decision at {threshold} on {flipped} '
            f'clips; gate open on {int((p_song >= threshold).sum())} of {len(waves)}, closed on '
            f'{closed_on_song} the classifier calls a song')  # fmt: skip
        fine = fine and flipped == 0

    # --- the reuse of frames
    if 'spectrogram_next' in run and recording is not None:
        advance = manifest['advance_samples']
        n_windows = min(150, (len(recording) - CLIP_SAMPLES) // advance + 1)
        state, largest = None, 0.0
        for index in range(n_windows):
            window = recording[index * advance : index * advance + CLIP_SAMPLES][None]
            whole = run['spectrogram'](waveform=window)
            if state is None:
                following = whole
            else:
                following = run['spectrogram_next'](waveform=window, state=state)
            state = following['state']
            error = np.abs(following['power'] - whole['power']).max()
            largest = max(largest, float(error / max(whole['power'].max(), 1e-12)))
        say(f'spectrogram_next over {n_windows} consecutive windows {advance} samples apart: largest '
            f'difference to spectrogram {largest:.1e} of the largest value '
            f'({manifest["frames_computed_per_window"]} of {manifest["frames"]} frames computed per window)')  # fmt: skip
        fine = fine and largest < 1e-5

    # --- time, one thread, CPU time of this thread
    state = run['spectrogram'](waveform=waves[:1])['state']
    feeds = {
        'classify': {'waveform': waves[:1]},
        'spectrogram': {'waveform': waves[:1]},
        'classify_spectrogram': {'power': powers[0]},
        'detect': {'power': powers[0]},
        'spectrogram_next': {'waveform': waves[:1], 'state': state},
    }
    times = {name: [] for name in run}
    for _ in range(60):
        for name in run:
            started = time.thread_time()
            run[name](**feeds[name])
            times[name].append(1000 * (time.thread_time() - started))
    cost = {name: float(np.percentile(values, 10)) for name, values in times.items()}
    costs = ', '.join(f'{name} {value:.1f}' for name, value in sorted(cost.items()))
    say(f'CPU ms per call, one thread (10th percentile of 60): {costs}')
    if 'detect' in cost:
        for front in [name for name in ('spectrogram', 'spectrogram_next') if name in cost]:
            closed = cost[front] + cost['detect']
            say(f'   a window through {front} and detect: {closed:.1f} ms with the gate closed, '
                f'{closed + cost["classify_spectrogram"]:.1f} ms with it open')  # fmt: skip
    say(
        'every entry point agrees with PyTorch'
        if fine
        else 'the TFLite build DISAGREES with PyTorch'
    )
    return fine


def bundle_from_command_line(arguments):
    def option(name):
        return arguments[arguments.index(name) + 1] if name in arguments else None

    waves, labels = test_clips(arguments[0], int(option('--clips') or 200))
    recording = None
    if option('--recording'):
        recording = np.load(option('--recording')).astype(np.float32).reshape(-1)
        if np.abs(recording).max() > 2:  # stored as 16-bit integers
            recording = recording / 32768.0
    fine = check_bundle(
        arguments[0], arguments[1], waves, labels, option('--detector'), option('--tree-readout'), recording
    )  # fmt: skip
    if not fine:
        raise SystemExit('the TFLite build disagrees with PyTorch')


def tflite_probabilities(path, waves):
    """Class probabilities (N, 7) and milliseconds per clip of one TFLite file."""
    interpreter = Interpreter(model_path=path, num_threads=1)
    input_detail = interpreter.get_input_details()[0]
    interpreter.resize_tensor_input(input_detail['index'], [1, CLIP_SAMPLES])
    interpreter.allocate_tensors()
    # The graph has two outputs, probabilities (.., 7) and the embedding.
    output_detail = [o for o in interpreter.get_output_details() if o['shape'][-1] == len(C2I)][0]

    probabilities = []
    started = time.time()
    for wave in waves:
        interpreter.set_tensor(input_detail['index'], wave[None])
        interpreter.invoke()
        probabilities.append(interpreter.get_tensor(output_detail['index'])[0].copy())
    milliseconds = 1000 * (time.time() - started) / len(waves)
    return np.array(probabilities), milliseconds


def main():
    arguments = sys.argv[1:]
    if len(arguments) > 1 and os.path.exists(os.path.splitext(arguments[1])[0] + '.json'):
        return bundle_from_command_line(arguments)  # the phone build, with its manifest
    n_clips = 400
    if '--clips' in arguments:
        position = arguments.index('--clips')
        n_clips = int(arguments[position + 1])
        del arguments[position : position + 2]
    checkpoints = run_checkpoints(arguments[0])
    tflite_paths = arguments[1:]
    torch.set_num_threads(1)

    waves, labels = test_clips(checkpoints[0], n_clips)
    reference_model = Deploy([load_model(path) for path in checkpoints]).eval()
    with torch.no_grad():
        started = time.time()
        reference_model(torch.from_numpy(waves[:20]))
        torch_milliseconds = 1000 * (time.time() - started) / 20
        reference = reference_model(torch.from_numpy(waves))[0].numpy()
    reference_accuracy = float((reference.argmax(1) == labels).mean())
    print(
        f'{len(waves)} clips; PyTorch: accuracy {reference_accuracy:.4f}, {torch_milliseconds:.0f} ms / clip'
    )

    all_fine = True
    for path in tflite_paths:
        probabilities, milliseconds = tflite_probabilities(path, waves)
        largest_difference = float(np.abs(probabilities - reference).max())
        same_class = float((probabilities.argmax(1) == reference.argmax(1)).mean())
        accuracy = float((probabilities.argmax(1) == labels).mean())
        print(
            f'{os.path.basename(path):40s} {os.path.getsize(path) / 1e6:5.2f} MB  '
            f'max |dp| {largest_difference:.4f}  same class {same_class:.4f}  '
            f'accuracy {accuracy:.4f}  {milliseconds:.0f} ms / clip'
        )
        is_float = 'float' in os.path.basename(path)
        if is_float and same_class < 1.0:
            all_fine = False
        silent, _ = tflite_probabilities(path, np.zeros((1, CLIP_SAMPLES), np.float32))
        if not np.isfinite(silent).all():
            print(f'{"":40s} NOT A NUMBER for digital silence: this file must not be shipped')
            all_fine = all_fine and not is_float
    if not all_fine:
        raise SystemExit('a float TFLite file disagrees with PyTorch: the conversion is broken')
    print('float models agree with PyTorch on every clip')


if __name__ == '__main__':
    main()
