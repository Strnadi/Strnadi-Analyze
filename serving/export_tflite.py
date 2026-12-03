"""The phone build: one TFLite file with everything the ONNX builds have.

    python -m serving.export_tflite <classifier model.pt> model.tflite [--tree-readout tree_readout.pt]
                                    [--detector <detector model.pt>] [--advance-seconds 0.4]
                                    [--threshold 0.5]
    python -m tests.check_tflite <classifier model.pt> model.tflite [--detector <detector model.pt>]
                                 [--tree-readout tree_readout.pt] [--recording recording.npy]

Needs onnx2tf and TensorFlow; with checkpoints (`.pt`) also PyTorch, because the networks are
first written as ONNX graphs that start at the STFT power (`serving/export_onnx.py
--network-only`, run here in a subprocess). Where the two cannot share an environment, do that
step by hand and give the `.onnx` files in place of the checkpoints: this module itself
imports neither torch nor the rest of the repository. `tests/check_tflite_export.py` runs the
whole path on small untrained models, without data.

`model.tflite` has several entry points (TFLite "signatures"; all of batch 1, float32):

    classify              waveform (1, 128000) @ 32 kHz -> probs, emb, att, elements, atlas
                          the whole thing in one call
    spectrogram           waveform -> power (1, frames, bins), state
    spectrogram_next      waveform, state -> power, state       (with --advance-seconds)
                          the spectrogram of a window that starts that much after the one before,
                          from the frames already computed: `state` is what the call before gave
    detect                power -> p_song                        (with --detector)
    classify_spectrogram  power -> probs, emb, att, elements, atlas

so the app does what the gated and the streaming ONNX graphs do inside one graph
(`serving/export_compact.py`): `spectrogram` (or `spectrogram_next`), `detect`, and
`classify_spectrogram` only when p_song reaches the threshold. Outputs that a model does not
have are left out (`elements` without element tags, `atlas` without a tree). `model.json`,
written beside the file, names what the app cannot know otherwise: labels, tags, the places of
the tree, the seconds per frame, the threshold, the advance, and the shapes.

How it is built, and why this way:

- **The spectrogram is written here, with TFLite's own FFT** (`tf.signal.rfft`, the RFFT2D
  operator), not converted from the PyTorch graph. It is the model's STFT to 1e-7 of the
  largest value (the convolution form of the ordinary ONNX export is off by 3e-5 and moves a
  class probability by up to 0.008), it stores no tables (34 kB against 281 kB for the two-stage
  DFT and 2.4 MB for the convolutions) and takes the time of the two-stage DFT.
- **The networks are converted from the ONNX graphs** by onnx2tf (filterbank, logarithm, median,
  network, heads), with the TensorFlow converter. The default backend of recent onnx2tf
  versions writes the flatbuffer directly and produced graphs that fail to allocate.
- **Everything is float32, and there is no half-precision build.** A float16 file gives NaN
  for digital silence, a single click, or a window that is silent in part: the normalisation
  takes log(band + 1e-8), and 1e-8 is zero in half precision. (The float16 file of the older
  conversion below does the same; it agreed with PyTorch on every recorded clip only because a
  recording is never exactly silent.) Where it does not fail it is still not the model: the
  STFT's window in half precision moves the logarithm of a weak bin by 9. The networks' weights
  alone would bear half precision (a class probability moves by 0.002), but a TFLite file is
  converted as a whole.
- The input is static, one window. With a dynamic batch dimension a traced reshape in the
  graph cannot be allocated by the TFLite runtime; the backend keeps using the ONNX file.

`python -m serving.export_tflite model.onnx [out_dir]` with a WAVEFORM graph still does what it
did (float32, float16 and dynamic-range files of that one graph, through onnx2tf alone); it is
kept for comparisons, and its float16 file is not to be shipped. This module imports neither
torch nor the rest of the repository, so it runs in a TensorFlow-only environment.
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile

CLIP_SAMPLES = 128000  # 4 s at 32 kHz
SAMPLE_RATE = 32000


# ------------------------------------------------------------------------- a waveform graph
def convert(onnx_path, out_dir):
    """Run onnx2tf on a waveform graph; return the paths of the .tflite files it wrote.

    onnx2tf overwrites its input file with a simplified graph that has the static input shape.
    The backend needs the original, dynamic-batch file, so the converter gets a copy.
    """
    converter = shutil.which('onnx2tf') or os.path.join(os.path.dirname(sys.executable), 'onnx2tf')
    os.makedirs(out_dir, exist_ok=True)
    onnx_copy = os.path.join(out_dir, os.path.basename(onnx_path))
    shutil.copy(onnx_path, onnx_copy)
    try:
        return _run_converter(converter, onnx_copy, out_dir)
    finally:
        os.remove(onnx_copy)


def _run_converter(converter, onnx_path, out_dir):
    command = [
        converter,
        '-i',
        onnx_path,
        '-o',
        out_dir,
        '-odrqt',  # also write the dynamic-range quantised variant
        '-ois',
        f'waveform:1,{CLIP_SAMPLES}',
        '-tb',
        'tf_converter',
    ]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if result.returncode != 0:
        print(result.stdout[-3000:])
        raise SystemExit(f'onnx2tf failed with exit code {result.returncode}')
    return sorted(glob.glob(os.path.join(out_dir, '*.tflite')))


# ------------------------------------------------------------------------------- the bundle
def metadata_of(onnx_path):
    import onnx

    return {entry.key: entry.value for entry in onnx.load(onnx_path).metadata_props}


def network_from_onnx(onnx_path, n_frames, n_bins):
    """A network-only ONNX graph (input `power`) as a TensorFlow function of batch 1, by onnx2tf:
    power (1, frames, bins) -> the outputs of the graph, in its order and with its shapes.

    The Keras model onnx2tf returns holds resources a SavedModel cannot track from outside, so
    its weights are frozen into the function as constants here. onnx2tf moves the channels of
    what it converts to the last axis and may leave an output that way ((frames, tags) for
    (tags, frames)); every output is therefore compared with ONNX Runtime on a random input and
    turned back where that is what makes the two agree. A conversion that agrees in neither
    order stops here."""
    import itertools

    import numpy as np
    import onnxruntime
    import tensorflow as tf
    from onnx2tf import onnx2tf
    from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

    with tempfile.TemporaryDirectory() as folder:
        copy = os.path.join(folder, os.path.basename(onnx_path))
        shutil.copy(onnx_path, copy)  # onnx2tf overwrites its input
        model = onnx2tf.convert(
            input_onnx_file_path=copy,
            output_folder_path=os.path.join(folder, 'out'),
            tflite_backend='tf_converter',
            overwrite_input_shape=[f'power:1,{n_frames},{n_bins}'],
            keep_shape_absolutely_input_names=['power'],
            copy_onnx_input_output_names_to_tflite=True,
            output_signaturedefs=True,  # also makes the ONNX node names valid TensorFlow names
            non_verbose=True,
        )
        spec = tf.TensorSpec([1, n_frames, n_bins], tf.float32)
        concrete = tf.function(lambda power: model(power)).get_concrete_function(spec)
        frozen = convert_variables_to_constants_v2(concrete)

    power = np.random.default_rng(0).exponential(1e-3, (1, n_frames, n_bins)).astype(np.float32)
    session = onnxruntime.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    expected = session.run(None, {'power': power})
    converted = frozen(tf.constant(power))
    converted = converted if isinstance(converted, (list, tuple)) else [converted]
    assert len(converted) == len(expected), (len(converted), len(expected))
    orders = []
    for index, (got, wanted) in enumerate(zip(converted, expected)):
        got = got.numpy()
        fitting = [
            order
            for order in itertools.permutations(range(got.ndim))
            if order[0] == 0
            and np.transpose(got, order).shape == wanted.shape
            and np.abs(np.transpose(got, order) - wanted).max() < 1e-3
        ]
        assert fitting, (
            f'output {index} of {onnx_path} does not come out of the conversion as in ONNX'
        )
        orders.append(fitting[0])

    def network(power):
        values = frozen(power)
        values = values if isinstance(values, (list, tuple)) else [values]
        return [
            value if order == tuple(range(len(order))) else tf.transpose(value, order)
            for value, order in zip(values, orders)
        ]

    return network


class Spectrogram:
    """The model's STFT power with tf.signal: the numbers of `layers/stft_power.py`.

    A window is scaled to a peak of 0.5 before the STFT. Scaling the samples by c scales the
    power by c^2, so the frames are computed on the samples as they come and the factor is
    applied at the end: `state`, the frames that lie wholly inside the window, then needs no
    correction when the peak of the next window is another (`serving/export_compact.py`,
    `streaming_front`)."""

    def __init__(self, n_fft, hop, bin_lo, bin_hi, frame_samples, n_samples, advance=0):
        self.n_fft, self.hop, self.bins = n_fft, hop, (bin_lo, bin_hi)
        self.frame, self.n_samples, self.advance = frame_samples, n_samples, advance
        self.left = (frame_samples - hop) // 2
        self.right = (frame_samples - hop) - self.left
        self.n_frames = n_samples // hop
        self.n_left = -(-self.left // hop)  # frames that reach into the padding
        self.n_right = -(-self.right // hop)
        self.interior = self.n_frames - self.n_left - self.n_right
        assert frame_samples % n_fft == 0 and advance % hop == 0

    def frames_power(self, padded):
        """(1, N') -> (1, frames, bins): the windowed frames' power in the bins kept."""
        import tensorflow as tf

        frames = tf.signal.frame(padded, self.frame, self.hop)  # (1, T, frame)
        frames = frames * tf.signal.hann_window(self.frame, periodic=True)
        if self.frame > self.n_fft:  # a frame longer than the DFT: fold it onto n_fft samples
            folded = tf.reshape(frames, [1, -1, self.frame // self.n_fft, self.n_fft])
            frames = tf.reduce_sum(folded, axis=2)
        spectrum = tf.signal.rfft(frames, [self.n_fft])
        lo, hi = self.bins  # complex tensors cannot be sliced in TFLite: slice the two parts
        real, imag = tf.math.real(spectrum)[:, :, lo:hi], tf.math.imag(spectrum)[:, :, lo:hi]
        return real * real + imag * imag

    @staticmethod
    def scale(waveform):
        import tensorflow as tf

        peak = tf.maximum(tf.reduce_max(tf.abs(waveform), axis=1, keepdims=True), 1e-6)
        return tf.reshape(tf.square(0.5 / peak), [1, 1, 1])

    def whole(self, waveform):
        """Every frame: (power as the network wants it, state for the next window)."""
        import tensorflow as tf

        raw = self.frames_power(tf.pad(waveform, [[0, 0], [self.left, self.right]]))
        state = raw[:, self.n_left : self.n_frames - self.n_right]
        return raw * self.scale(waveform), state

    def following(self, waveform, state):
        """The window `advance` samples after the one `state` came from: the frames at the two
        ends (they reach into the padding) and the frames of the new audio are computed, the
        rest is taken from `state`."""
        import tensorflow as tf

        shift = self.advance // self.hop
        first_new = self.n_frames - self.n_right - shift
        left_samples = (self.n_left - 1) * self.hop + self.frame - self.left
        left = self.frames_power(tf.pad(waveform[:, :left_samples], [[0, 0], [self.left, 0]]))
        right_start = first_new * self.hop - self.left
        right = self.frames_power(tf.pad(waveform[:, right_start:], [[0, 0], [0, self.right]]))
        raw = tf.concat([left, state[:, shift:], right], axis=1)
        raw = tf.ensure_shape(raw, [1, self.n_frames, self.bins[1] - self.bins[0]])
        return raw * self.scale(waveform), raw[:, self.n_left : self.n_frames - self.n_right]


def build(classifier_onnx, detector_onnx=None, advance_seconds=0.0, threshold=0.5):
    """(tf.Module with the entry points, {signature name: tf.function}, manifest dict)."""
    import tensorflow as tf

    meta = metadata_of(classifier_onnx)
    assert meta.get('input') == 'power', 'export the classifier with --network-only'
    n_fft, hop = int(meta['n_fft']), int(meta['hop'])
    bin_lo, bin_hi = int(meta['bin_lo']), int(meta['bin_hi'])
    n_samples = int(meta['window_samples'])
    frame_samples = int(meta.get('frame_samples', n_fft))
    advance = int(round(advance_seconds * SAMPLE_RATE))
    front = Spectrogram(n_fft, hop, bin_lo, bin_hi, frame_samples, n_samples, advance)
    n_frames, n_bins = front.n_frames, bin_hi - bin_lo
    outputs = meta['outputs'].split(',')
    labels = meta['labels'].split(',')

    module = tf.Module()
    module.classifier = network_from_onnx(classifier_onnx, n_frames, n_bins)
    none_index = None
    if detector_onnx:
        detector_meta = metadata_of(detector_onnx)
        same = all(
            detector_meta.get(key) == meta.get(key)
            for key in ('n_fft', 'hop', 'bin_lo', 'bin_hi', 'window_samples', 'frame_samples')
        )
        assert same, "the detector does not read the classifier's STFT frames"
        module.detector = network_from_onnx(detector_onnx, n_frames, n_bins)
        none_index = detector_meta['labels'].split(',').index('None')

    wave_spec = tf.TensorSpec([1, n_samples], tf.float32, name='waveform')
    power_spec = tf.TensorSpec([1, n_frames, n_bins], tf.float32, name='power')
    state_spec = tf.TensorSpec([1, front.interior, n_bins], tf.float32, name='state')

    def answers(power):
        values = module.classifier(power)
        values = values if isinstance(values, (list, tuple)) else [values]
        return dict(zip(outputs, values))

    @tf.function(input_signature=[wave_spec])
    def classify(waveform):
        return answers(front.whole(waveform)[0])

    @tf.function(input_signature=[wave_spec])
    def spectrogram(waveform):
        power, state = front.whole(waveform)
        return {'power': power, 'state': state}

    @tf.function(input_signature=[wave_spec, state_spec])
    def spectrogram_next(waveform, state):
        power, new_state = front.following(waveform, state)
        return {'power': power, 'state': new_state}

    @tf.function(input_signature=[power_spec])
    def classify_spectrogram(power):
        return answers(power)

    @tf.function(input_signature=[power_spec])
    def detect(power):
        values = module.detector(power)
        probabilities = values[0] if isinstance(values, (list, tuple)) else values
        return {'p_song': 1.0 - probabilities[:, none_index]}

    signatures = {
        'classify': classify,
        'spectrogram': spectrogram,
        'classify_spectrogram': classify_spectrogram,
    }
    if advance:
        signatures['spectrogram_next'] = spectrogram_next
    if detector_onnx:
        signatures['detect'] = detect
    module.entry_points = signatures  # keeps the functions alive for the SavedModel
    manifest = {
        'sample_rate': SAMPLE_RATE,
        'window_samples': n_samples,
        'labels': labels,
        'outputs': outputs,
        'frames': n_frames,
        'bins': n_bins,
        'state_frames': front.interior,
        'hop_samples': hop,
        'frame_samples': frame_samples,
        'signatures': sorted(signatures),
    }
    if 'tags' in meta:
        manifest.update(tags=meta['tags'].split(','), frame_seconds=float(meta['frame_seconds']))
    if 'atlas_places' in meta:
        manifest['atlas_places'] = meta['atlas_places'].split(',')
    if 'temperature' in meta:  # the class probabilities are softmax(logits / temperature)
        manifest['temperature'] = float(meta['temperature'])
    if advance:
        computed = front.n_left + front.n_right + advance // hop
        manifest.update(advance_samples=advance, frames_computed_per_window=computed)
    if detector_onnx:
        manifest['threshold'] = threshold
    return module, signatures, manifest


def to_tflite(module, signatures, names):
    """The entry points `names` of the module as one TFLite file (bytes), float32."""
    import tensorflow as tf

    with tempfile.TemporaryDirectory() as folder:
        concrete = {name: signatures[name].get_concrete_function() for name in names}
        tf.saved_model.save(module, folder, signatures=concrete)
        converter = tf.lite.TFLiteConverter.from_saved_model(folder, signature_keys=list(names))
        return converter.convert()


def network_only_graph(path, folder, tree_readout=None, temperature=1.0):
    """`path` if it is an ONNX graph; for a checkpoint, the network-only graph of it, written to
    `folder` by `serving/export_onnx.py` in a subprocess (which needs PyTorch)."""
    if path.endswith('.onnx'):
        assert not tree_readout, 'give the read-out to serving/export_onnx.py: --tree-readout=...'
        assert temperature == 1.0, 'give it to serving/export_onnx.py: --temperature=...'
        return path
    out = os.path.join(folder, f'{len(os.listdir(folder))}.onnx')
    command = [sys.executable, '-m', 'serving.export_onnx', path, out, '--network-only']
    if tree_readout:
        command.append(f'--tree-readout={tree_readout}')
    if temperature != 1.0:
        command.append(f'--temperature={temperature}')
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if result.returncode != 0:
        print(result.stdout[-3000:])
        raise SystemExit(f'serving.export_onnx failed on {path}')
    return out


def write(module, signatures, manifest, out):
    """Write the file and, beside it, the manifest; returns the entry points written."""
    names = list(signatures)
    with open(out, 'wb') as file:
        file.write(to_tflite(module, signatures, names))
    manifest = dict(manifest, files={os.path.basename(out): names})
    with open(os.path.splitext(out)[0] + '.json', 'w') as file:
        json.dump(manifest, file, indent=1)
    return names


def main():
    first = sys.argv[1] if len(sys.argv) > 1 else ''
    if first.endswith('.onnx') and metadata_of(first).get('input') != 'power':
        onnx_path = sys.argv[1]  # a waveform graph: the old conversion
        out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(onnx_path)[0] + '_tflite'
        for path in convert(onnx_path, out_dir):
            print(f'{os.path.getsize(path) / 1e6:6.2f} MB  {path}')
        print('now check the result: python -m tests.check_tflite <model.pt | run_dir> <file.tflite> ...')  # fmt: skip
        print('do NOT ship the float16 file: it gives NaN for digital silence (see the notes above)')  # fmt: skip
        return

    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('classifier', help='a checkpoint (.pt), or its network-only ONNX graph')
    parser.add_argument('out', help='the .tflite file to write (a .json is written beside it)')
    parser.add_argument('--detector', help='a checkpoint (.pt), or its network-only ONNX graph')
    parser.add_argument('--tree-readout', help='tools/fit_tree_readout.py (with a checkpoint)')
    parser.add_argument('--advance-seconds', type=float, default=0.0)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument(
        '--temperature',
        type=float,
        default=1.0,
        help='class probabilities = softmax(logits / T), tools/fit_temperature.py (with a checkpoint)',
    )
    arguments = parser.parse_args()

    with tempfile.TemporaryDirectory() as folder:
        classifier = network_only_graph(
            arguments.classifier, folder, arguments.tree_readout, arguments.temperature
        )
        detector = arguments.detector and network_only_graph(arguments.detector, folder)
        module, signatures, manifest = build(
            classifier, detector, arguments.advance_seconds, arguments.threshold
        )
    names = write(module, signatures, manifest, arguments.out)
    print(f'{os.path.getsize(arguments.out) / 1e3:7.0f} kB  {arguments.out}: {", ".join(names)}')
    print('now check the result: python -m tests.check_tflite <classifier model.pt> ' + arguments.out)  # fmt: skip


if __name__ == '__main__':
    main()
