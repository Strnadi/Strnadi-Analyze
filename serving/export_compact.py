"""The smallest self-contained graph of a trained classifier (and, optionally, a detector in front
of it): waveform in, answers out, one file.

    python -m serving.export_compact <classifier model.pt | run dir | several, comma-separated> <out.onnx>
        [--detector <model.pt | run dir>] [--threshold 0.5] [--tree-readout tree_readout.pt]
        [--round-bits 4] [--detector-round-bits 8] [--stft split|conv|native] [--fixed-map] [--check-windows windows.npy]
        [--advance-seconds 0.4 [--check-recording recording.npy]]

Four things make the ordinary waveform graph of `serving/export_onnx.py` larger and slower than it
has to be, and none of them is the network:

1. **The STFT.** In the ordinary graph the spectrogram is two strided convolutions with 606
   kernels of 1,024 samples: 2.5 MB of stored cosines and 248 million multiply-adds per window,
   more than the whole 0.19 M network. Here it is a Fourier transform in two stages
   (1,024 = 32 x 32: a transform of length 32, a table, a second one of which only the columns
   that reach a kept bin are computed), about 40 million multiply-adds, with every table
   computed in the graph from `Range`s (the phase is reduced modulo N in integers, so it is
   exact). A runtime folds constant sub-graphs when it loads the file: nothing is stored and
   nothing is recomputed. `--stft conv` keeps the convolution (kernels computed in the graph),
   `--stft native` uses the ONNX `STFT` operator, which ONNX Runtime executes more slowly than
   the convolution (measured: 11.5 ms against about 5 ms for one window).
2. **The filterbank.** 128 bands times 303 bins is 39 thousand numbers, of which 2 % are not
   zero: more than the weights of the smallest networks here. Every large, mostly-zero constant
   is stored as its non-zero entries and scattered into place at load time.
3. **Two spectrograms for a detector and a classifier.** With a detector trained on the
   classifier's frames (`BandTCN(hop=320, frame_pool=2)`) the spectrogram is computed once, the
   detector reads it, and the classifier sits in the `then` branch of an `If`: it is not
   evaluated for a window in which the detector hears no song (`serving/export_gated.py`
   explains the gate and its limit: one condition per call, so one window per call).
4. **Weights as 32-bit floats.** Weights that lie on a grid of few levels per output channel
   (trained that way, `layers/compressed_weight.py`, or rounded here with `--round-bits`: four
   bits cost nothing on the held-out clips, `evaluation/compression.py`) are stored as small
   integers with one scale per channel, as many to a 32-bit word as fit: twenty three-valued
   weights (1.6 bits each), eight 4-bit weights, six 5-bit weights (5.3 bits each). A pruned network is stored as one bit per weight (zero or not) and the
   values of the weights that are not zero. The graph unpacks them when it is loaded (integer division and remainder,
   then the scale), so the arithmetic at run time is the same floating-point arithmetic as
   before and no accuracy is lost by this step. The file is also written gzip-compressed
   (`<out>.gz`).

Outputs of the graph: `probs`, `emb`, `att`, `elements` (and `map` with `--fixed-map`) as in the
ordinary graphs; with a detector also `p_song` and `classified`.

Checked at the end: the graph against the PyTorch models on random audio and on the windows of
`--check-windows` (N, 128000); file sizes; single-thread time per window with the gate closed and
open.
"""

import argparse
import gzip
import io
import os
import time

import numpy as np
import onnx
import torch
from onnx import TensorProto, compose, helper, numpy_helper

from config import CLASSES, SR, WIN_S
from layers.compressed_weight import bake_weights
from losses.element_ctc import FRAME_TAGS
from serving.export_gated import gate_parts
from serving.export_onnx import Deploy
from training.checkpoint import load_model, run_checkpoints

WINDOW_SAMPLES = int(WIN_S * SR)


# ---------------------------------------------------------------------------- the network part
class OneSpectrogram(Deploy):
    """`Deploy` for several models with the same front-end (an ensemble of seeds): the
    filterbank, the logarithm and the median are computed once and every model reads them."""

    def spectrogram(self, model, power):
        shared = getattr(self, '_shared', None)
        if shared is None or shared[0] is not power:
            self._shared = shared = (power, Deploy.spectrogram(self.models[0], power))
        return shared[1]


class WithAtlas(OneSpectrogram):
    """`Deploy` for one model with a tree: one more output, `atlas` (B, places), the cosine of the
    embedding to every place of the tree (its leaves, then the centre of every branch that is a
    class; metadata `atlas_places`). The tree is either trained into the model's embedding
    (`model/strnadnet_atlas.py`) or a read-out fitted on it afterwards and attached as
    `model.tree_readout` (`model/tree_readout.py`, `--tree-readout`)."""

    @property
    def output_names(self):
        return [*super().output_names, 'atlas']

    def forward(self, power):
        outputs = Deploy.forward(self, power)
        embedding = outputs[1]
        model = self.models[0]
        if hasattr(model, 'tree_readout'):
            mapped = model.tree_readout.map(embedding)
            places = model.tree_readout.atlas_directions()
        else:
            mapped, places = embedding, model.atlas_directions()
        # unit: the leaves, then the branch centres
        unit = mapped / mapped.norm(dim=1, keepdim=True).clamp_min(1e-6)
        return (*outputs, unit @ places.T)


def _same_frontend(models):
    first = models[0].frontend
    return all(
        type(m.frontend.norm) is type(first.norm)
        and m.frontend.bank.fb.shape == first.bank.fb.shape
        and torch.equal(m.frontend.bank.fb, first.bank.fb)
        and not list(m.frontend.norm.parameters())
        for m in models
    )


def network_graph(models, fixed_map=False, one_window=False):
    """The models from the STFT power on, as an ONNX model with input `power` (B, frames, bins).
    Several models are averaged (`serving/export_onnx.py`), on one spectrogram where they share
    their front-end. `one_window`: the graph takes exactly one window (B = 1) instead of any
    number; every shape is then a constant, which removes the operators that compute shapes."""
    kind = OneSpectrogram if len(models) > 1 and _same_frontend(models) else Deploy
    if len(models) == 1 and (hasattr(models[0], 'atlas') or hasattr(models[0], 'tree_readout')):
        kind = WithAtlas
    deploy = kind(models, fixed_map=fixed_map).eval()
    deploy.network_only = True
    frames = WINDOW_SAMPLES // deploy.hop
    example = torch.rand(1 if one_window else 2, frames, deploy.bins[1] - deploy.bins[0]) + 1e-3
    buffer = io.BytesIO()
    any_batch = {name: {0: 'batch'} for name in ['power'] + deploy.output_names}
    torch.onnx.export(
        deploy, (example,), buffer, input_names=['power'], output_names=deploy.output_names,
        dynamic_axes=None if one_window else any_batch, opset_version=17, dynamo=False,
    )  # fmt: skip
    model = onnx.load_from_string(buffer.getvalue())
    metadata = {
        'labels': ','.join(CLASSES),
        'outputs': ','.join(deploy.output_names),
        'models': str(len(models)),
    }
    if deploy.has_elements:
        metadata.update(tags=','.join(FRAME_TAGS), frame_seconds=repr(WIN_S / 100))
    if kind is WithAtlas:
        tree = getattr(models[0], 'tree_readout', models[0])
        metadata.update(atlas_places=','.join(tree.place_names))
    for key, value in metadata.items():
        entry = model.metadata_props.add()
        entry.key, entry.value = key, value
    return model, deploy


def _channel_grid(flat):
    """(integer levels, step per row) if every row of `flat` is a set of integer multiples of one
    step with at most 255 levels in all, else None."""
    levels = np.zeros(flat.shape, np.int64)
    steps = np.ones(len(flat))
    for row, values in enumerate(flat):
        magnitude = np.abs(values[values != 0])
        if not len(magnitude):
            continue
        # rounding to b bits puts the largest weight on level 2^(b-1) - 1; other grids (a
        # learned step) are found from the smallest weight, which need not be exactly one step
        candidates = [magnitude.max() / top for top in (1, 3, 7, 15, 31, 63, 127)]
        candidates += [magnitude.min() / divisor for divisor in range(1, 9)]
        for step in candidates:
            multiples = values / step
            if (
                np.abs(multiples - np.round(multiples)).max() < 2e-3
                and np.abs(multiples).max() < 127.5
            ):
                break
        else:
            return None
        levels[row], steps[row] = np.round(multiples), step
    return (levels, steps) if levels.max() - levels.min() <= 254 else None


def integer_weights(model, minimum=64):
    """Store every convolution / linear weight that lies on a per-channel grid as packed small
    integers times one scale per output channel. All tensors with the same set of levels share
    one packed array and one unpacking chain. Returns (tensors changed, weights in them, bytes
    they take now)."""
    used_as_weight = {
        node.input[1] for node in model.graph.node if node.op_type in ('Conv', 'Gemm', 'MatMul') and len(node.input) > 1
    }  # fmt: skip
    groups = {}  # (number of levels, lowest level) -> [(name, shape, levels, steps)]
    for tensor in list(model.graph.initializer):
        if tensor.name not in used_as_weight or tensor.data_type != TensorProto.FLOAT:
            continue
        array = numpy_helper.to_array(tensor)
        if array.size < minimum or array.ndim < 2:
            continue
        grid = _channel_grid(array.reshape(array.shape[0], -1).astype(np.float64))
        if grid is None:
            continue
        levels, steps = grid
        reach = int(np.abs(levels).max())  # symmetric, so that tensors of one kind share a group
        groups.setdefault((2 * reach + 1, -reach), []).append(
            (tensor.name, array.shape, levels, steps)
        )
        model.graph.initializer.remove(tensor)
    changed, weights, stored = 0, 0, 0
    new_nodes = []
    constant = lambda name, value, kind: numpy_helper.from_array(np.array(value, kind), name)

    def pack(digits, base):
        """Digits in [0, base) as 32-bit words, as many to a word as fit (20 three-valued, 8 of
        15 levels, 6 of 31); also how many a word holds."""
        per_word = max(1, int(32 * np.log(2) / np.log(max(base, 2)) + 1e-9))
        digits = np.concatenate([digits, np.zeros(-len(digits) % per_word, np.int64)])
        words = (digits.reshape(-1, per_word) * base ** np.arange(per_word, dtype=np.int64)).sum(1)
        return words.astype(np.uint32), per_word

    def unpack(prefix, packed, base, per_word):
        """Initialisers and nodes that turn the words back into `<prefix>/digits` (int64, flat,
        padded to whole words)."""
        model.graph.initializer.extend([
            numpy_helper.from_array(packed, f'{prefix}/words'),
            constant(f'{prefix}/place', (base ** np.arange(per_word, dtype=np.int64))[None, :], np.int64),
            constant(f'{prefix}/base', base, np.int64),
        ])  # fmt: skip
        return [
            helper.make_node('Cast', [f'{prefix}/words'], [f'{prefix}/int'], to=TensorProto.INT64),
            helper.make_node('Unsqueeze', [f'{prefix}/int', 'packed/axis1'], [f'{prefix}/column']),
            helper.make_node('Div', [f'{prefix}/column', f'{prefix}/place'], [f'{prefix}/shifted']),
            helper.make_node('Mod', [f'{prefix}/shifted', f'{prefix}/base'], [f'{prefix}/digits2']),
            helper.make_node('Reshape', [f'{prefix}/digits2', 'packed/flat'], [f'{prefix}/digits']),
        ]

    if groups:
        model.graph.initializer.extend([
            constant('packed/flat', [-1], np.int64),
            constant('packed/axis1', [1], np.int64),
            constant('packed/axis0', [0], np.int64),
            constant('packed/zero', [0], np.int64),
            constant('packed/one', 1, np.int64),
            constant('packed/int_zero', 0, np.int64),
        ])  # fmt: skip
    for (n_levels, lowest), tensors in groups.items():
        levels_flat = np.concatenate([levels.reshape(-1) for _, _, levels, _ in tensors])
        sizes = [int(np.prod(shape)) for _, shape, _, _ in tensors]
        total, reach = len(levels_flat), -lowest
        group = f'packed{n_levels}'
        dense, per_word = pack(levels_flat - lowest, n_levels)
        # the other way to store them: one bit per weight (zero or not) and the non-zero values
        # only, whose alphabet no longer holds the zero
        present = levels_flat != 0
        codes = np.where(levels_flat < 0, levels_flat + reach, levels_flat + reach - 1)[present]
        bitmap, bitmap_per_word = pack(present.astype(np.int64), 2)
        values, values_per_word = pack(codes, 2 * reach)
        if len(bitmap) + len(values) < len(dense):
            model.graph.initializer.extend([
                constant(f'{group}/reach', reach, np.int64),
                constant(f'{group}/total', [total], np.int64),
                constant(f'{group}/sizes', sizes, np.int64),
            ])  # fmt: skip
            new_nodes += unpack(f'{group}/bitmap', bitmap, 2, bitmap_per_word)
            new_nodes += unpack(f'{group}/values', values, 2 * reach, values_per_word)
            new_nodes += [
                helper.make_node(
                    'Slice',
                    [f'{group}/bitmap/digits', 'packed/zero', f'{group}/total'],
                    [f'{group}/present'],
                ),
                # code -> level: code - reach, and one more where that is not negative
                helper.make_node(
                    'Sub', [f'{group}/values/digits', f'{group}/reach'], [f'{group}/shifted']
                ),
                helper.make_node(
                    'GreaterOrEqual', [f'{group}/shifted', 'packed/int_zero'], [f'{group}/positive']
                ),
                helper.make_node(
                    'Cast', [f'{group}/positive'], [f'{group}/positive_int'], to=TensorProto.INT64
                ),
                helper.make_node(
                    'Add', [f'{group}/shifted', f'{group}/positive_int'], [f'{group}/level']
                ),
                # the n-th weight that is not zero takes the n-th value
                helper.make_node(
                    'Cast', [f'{group}/present'], [f'{group}/present64'], to=TensorProto.INT64
                ),
                helper.make_node(
                    'CumSum', [f'{group}/present64', 'packed/axis0'], [f'{group}/count']
                ),
                helper.make_node('Sub', [f'{group}/count', 'packed/one'], [f'{group}/before']),
                helper.make_node(
                    'Mul', [f'{group}/before', f'{group}/present64'], [f'{group}/which']
                ),
                helper.make_node(
                    'Gather', [f'{group}/level', f'{group}/which'], [f'{group}/placed']
                ),
                helper.make_node('Mul', [f'{group}/placed', f'{group}/present'], [f'{group}/all']),
                helper.make_node(
                    'Cast', [f'{group}/all'], [f'{group}/signed'], to=TensorProto.FLOAT
                ),
                helper.make_node(
                    'Split',
                    [f'{group}/signed', f'{group}/sizes'],
                    [f'{name}/grid_flat' for name, _, _, _ in tensors],
                    axis=0,
                ),
            ]
            stored += 4 * (len(bitmap) + len(values))
        else:
            padding = -total % per_word
            pieces = [f'{name}/grid_flat' for name, _, _, _ in tensors] + (
                [f'{group}/padding'] if padding else []
            )
            model.graph.initializer.extend([
                constant(f'{group}/lowest', lowest, np.float32),
                constant(f'{group}/sizes', sizes + ([padding] if padding else []), np.int64),
            ])  # fmt: skip
            new_nodes += unpack(group, dense, n_levels, per_word) + [
                helper.make_node(
                    'Cast', [f'{group}/digits'], [f'{group}/float'], to=TensorProto.FLOAT
                ),
                helper.make_node('Add', [f'{group}/float', f'{group}/lowest'], [f'{group}/signed']),
                helper.make_node('Split', [f'{group}/signed', f'{group}/sizes'], pieces, axis=0),
            ]
            stored += 4 * len(dense)
        for name, shape, _, steps in tensors:
            scale = steps.astype(np.float32).reshape([shape[0]] + [1] * (len(shape) - 1))
            model.graph.initializer.extend(
                [
                    constant(f'{name}/scale', scale, np.float32),
                    constant(f'{name}/shape', shape, np.int64),
                ]
            )
            new_nodes += [
                helper.make_node(
                    'Reshape', [f'{name}/grid_flat', f'{name}/shape'], [f'{name}/grid']
                ),
                helper.make_node('Mul', [f'{name}/grid', f'{name}/scale'], [name]),
            ]
            stored += scale.size * 4
        changed += len(tensors)
        weights += sum(sizes)
    for position, node in enumerate(new_nodes):
        model.graph.node.insert(position, node)
    return changed, weights, stored


def sparse_constants(model, minimum=1024, density=0.25):
    """Store every large float constant that is mostly zeros (the filterbank) as its non-zero
    entries, scattered into place when the graph is loaded. Returns the bytes saved."""
    saved = 0
    new_nodes, drop = [], []
    candidates = [(t.name, numpy_helper.to_array(t), t) for t in model.graph.initializer]
    for node in model.graph.node:
        if node.op_type == 'Constant' and node.attribute[0].name == 'value':
            candidates.append((node.output[0], numpy_helper.to_array(node.attribute[0].t), node))
    for name, array, holder in candidates:
        if (
            array.dtype != np.float32
            or array.size < minimum
            or np.count_nonzero(array) > density * array.size
        ):
            continue
        where = np.argwhere(array != 0)
        kind = np.int16 if max(array.shape) < 2**15 else np.int32
        model.graph.initializer.extend([
            numpy_helper.from_array(where.astype(kind), f'{name}/where'),
            numpy_helper.from_array(array[array != 0], f'{name}/values'),
            numpy_helper.from_array(np.array(array.shape, np.int64), f'{name}/shape'),
        ])  # fmt: skip
        new_nodes += [
            helper.make_node('ConstantOfShape', [f'{name}/shape'], [f'{name}/zeros']),
            helper.make_node('Cast', [f'{name}/where'], [f'{name}/index'], to=TensorProto.INT64),
            helper.make_node(
                'ScatterND', [f'{name}/zeros', f'{name}/index', f'{name}/values'], [name]
            ),
        ]
        drop.append(holder)
        saved += array.nbytes - where.astype(kind).nbytes - np.count_nonzero(array) * 4
    for holder in drop:
        (
            model.graph.node if isinstance(holder, onnx.NodeProto) else model.graph.initializer
        ).remove(holder)
    for position, node in enumerate(new_nodes):
        model.graph.node.insert(position, node)
    return saved


@torch.no_grad()
def round_weights(model, bits):
    """Round every convolution / linear weight of a PyTorch model to `bits` bits per channel."""
    from evaluation.compression import round_weights as round_in_place

    return round_in_place(model, bits)


def faster_nodes(model):
    """Two rewrites that change no number and only help the run time of a small network, where
    they are a third of it:

    - the median over time (`torch.median` exports as a sorted `TopK` of half the frames, then
      the last of them): the k smallest need not be sorted to find the largest of them, and an
      unsorted `TopK` is a selection instead of a partial sort;
    - average pooling over even sizes is exported with `ceil_mode=1`, which sends the runtime
      down its general path; with even sizes rounding up changes nothing.

    Returns the number of nodes rewritten."""
    consumers = {}
    for node in model.graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    constants = {tensor.name: numpy_helper.to_array(tensor) for tensor in model.graph.initializer}
    for node in model.graph.node:
        if node.op_type == 'Constant' and node.attribute[0].name == 'value':
            constants[node.output[0]] = numpy_helper.to_array(node.attribute[0].t)
    rewritten = 0
    for node in list(model.graph.node):
        attributes = {attribute.name: attribute for attribute in node.attribute}
        if (
            node.op_type == 'AveragePool'
            and 'ceil_mode' in attributes
            and attributes['ceil_mode'].i == 1
        ):
            if all(pad == 0 for pad in attributes['pads'].ints) and list(
                attributes['kernel_shape'].ints
            ) == list(attributes['strides'].ints):
                attributes['ceil_mode'].i = 0  # checked against PyTorch on real windows by `main`
                rewritten += 1
        if node.op_type == 'TopK' and attributes['sorted'].i == 1 and attributes['axis'].i == -1:
            users = consumers.get(node.output[0], [])
            if len(users) != 1 or users[0].op_type != 'Slice' or consumers.get(node.output[1]):
                continue
            last = users[0]
            start, _, axis = (constants.get(name) for name in last.input[1:4])
            if start is None or axis is None or int(start[0]) != -1 or int(axis[0]) not in (-1, 2):
                continue  # not "the last of the k"
            attributes['sorted'].i = 0
            reduce = helper.make_node(
                'ReduceMin' if attributes['largest'].i else 'ReduceMax',
                [node.output[0]],
                list(last.output),
                axes=[-1],
                keepdims=1,
            )
            position = list(model.graph.node).index(last)
            model.graph.node.remove(last)
            model.graph.node.insert(position, reduce)
            rewritten += 1
    return rewritten


def shorten_names(model):
    """Rename every tensor inside the graph to a short number and drop the node names: in a
    small network the names are a large share of the file. Inputs and outputs keep theirs."""
    keep = {value.name for value in list(model.graph.input) + list(model.graph.output)}
    short = {}

    def name_of(name):
        if not name or name in keep:
            return name
        if name not in short:
            short[name] = np.base_repr(len(short), 36).lower()
        return short[name]

    def rename(graph, top):
        for tensor in graph.initializer:
            tensor.name = name_of(tensor.name)
        if not top:  # the outputs of a branch are tensors of the enclosing graph's `If` node
            for value in graph.output:
                value.name = name_of(value.name)
        del graph.value_info[:]
        for node in graph.node:
            node.name, node.doc_string = '', ''
            node.input[:] = [name_of(name) for name in node.input]
            node.output[:] = [name_of(name) for name in node.output]
            for attribute in node.attribute:
                if attribute.type == onnx.AttributeProto.GRAPH:
                    rename(attribute.g, False)

    rename(model.graph, True)
    model.graph.doc_string, model.doc_string = '', ''
    return len(short)


# ------------------------------------------------------------------------- the spectrogram part
def _split_dft(
    n_fft, hop, bin_lo, bin_hi, n_frames, prefix='split', signal='front/padded', output='power',
    window=None,
):  # fmt: skip
    """`signal` (B, N') -> `output` (B, frames, bins) by a DFT in two stages (N' = window +
    (frames - 1) * hop; every name it creates starts with `prefix`).

    With n_fft = a * b, sample n = b m + r of a frame and bin k = q + a j:

        X[q + a j] = sum_r W[r, q] e^(-2 pi i j r / b),
        W[r, q]    = sum_m window[b m + r] x[b m + r] e^(-2 pi i q (b m + r) / n_fft)

    Stage one: the signal cut into blocks of b samples is a signal of b channels (r); W is a
    grouped convolution over the blocks (one group per r, kernel a blocks, stride hop / b), with
    the window and the phase in its kernels. Stage two: one matrix product over r, of which only
    the j that reach a kept bin are computed. The real parts of all j come out as the first half of
    the rows, the imaginary parts as the second.

    `window` > n_fft (`layers/stft_power.py`): a frame is `window` samples under a Hann window of
    that length and the spectrum is still taken at the n_fft frequencies. Only stage one changes:
    m runs over window / b blocks instead of a (the phase repeats every a blocks)."""
    a = b = int(round(np.sqrt(n_fft)))
    window = window or n_fft
    assert a * b == n_fft and hop % b == 0 and window % n_fft == 0, (
        'the split DFT needs n_fft = b * b, a hop that is a multiple of b and a window that is a multiple of n_fft'
    )
    n_blocks = window // b
    j_lo, j_hi = bin_lo // a, (bin_hi - 1) // a + 1
    n_j = j_hi - j_lo
    constant = lambda name, value, kind: numpy_helper.from_array(np.array(value, kind), name)
    initializers = [
        constant(f'{prefix}/zero', 0, np.int64),
        constant(f'{prefix}/one', 1, np.int64),
        constant(f'{prefix}/a', a, np.int64),
        constant(f'{prefix}/b', b, np.int64),
        constant(f'{prefix}/n_blocks', n_blocks, np.int64),
        constant(f'{prefix}/n_fft', n_fft, np.int64),
        constant(f'{prefix}/j_lo', j_lo, np.int64),
        constant(f'{prefix}/j_hi', j_hi, np.int64),
        constant(f'{prefix}/axis1', [1], np.int64),
        constant(f'{prefix}/axis2', [2], np.int64),
        constant(f'{prefix}/axes12', [1, 2], np.int64),
        constant(f'{prefix}/axes013', [0, 1, 3], np.int64),
        constant(f'{prefix}/blocks_shape', [0, -1, b], np.int64),
        constant(f'{prefix}/kernel_shape', [2 * a * b, 1, n_blocks], np.int64),
        constant(f'{prefix}/rows_shape', [0, 2 * b, -1], np.int64),
        constant(f'{prefix}/half_shape', [n_j, 2 * b], np.int64),
        constant(f'{prefix}/parts_shape', [0, n_j, a, n_frames], np.int64),
        constant(f'{prefix}/bins_shape', [0, n_frames, -1], np.int64),
        constant(f'{prefix}/from', [bin_lo - a * j_lo], np.int64),
        constant(f'{prefix}/to', [bin_hi - a * j_lo], np.int64),
        constant(f'{prefix}/half', 0.5, np.float64),
        constant(f'{prefix}/turn_n', 2 * np.pi / n_fft, np.float64),
        constant(f'{prefix}/turn_window', 2 * np.pi / window, np.float64),
        constant(f'{prefix}/turn_b', 2 * np.pi / b, np.float64),
    ]
    cast = lambda x, out, kind: helper.make_node('Cast', [x], [out], to=kind)
    nodes = [
        helper.make_node(
            'Range', [f'{prefix}/zero', f'{prefix}/n_blocks', f'{prefix}/one'], [f'{prefix}/m']
        ),
        helper.make_node(
            'Range', [f'{prefix}/zero', f'{prefix}/a', f'{prefix}/one'], [f'{prefix}/q']
        ),
        helper.make_node(
            'Range', [f'{prefix}/zero', f'{prefix}/b', f'{prefix}/one'], [f'{prefix}/r']
        ),
        helper.make_node(
            'Range', [f'{prefix}/j_lo', f'{prefix}/j_hi', f'{prefix}/one'], [f'{prefix}/j']
        ),
        # the signal as b channels of blocks
        helper.make_node('Reshape', [signal, f'{prefix}/blocks_shape'], [f'{prefix}/blocks']),
        helper.make_node(
            'Transpose', [f'{prefix}/blocks'], [f'{prefix}/channels'], perm=[0, 2, 1]
        ),  # (B, r, N'/b)
        # stage-one kernels (r, real | imaginary, q, m) -> (b * 2 a, 1, a)
        helper.make_node('Mul', [f'{prefix}/m', f'{prefix}/b'], [f'{prefix}/bm']),
        helper.make_node('Unsqueeze', [f'{prefix}/r', f'{prefix}/axis1'], [f'{prefix}/r_column']),
        helper.make_node(
            'Add', [f'{prefix}/r_column', f'{prefix}/bm'], [f'{prefix}/sample']
        ),  # (r, m): b m + r
        helper.make_node(
            'Unsqueeze', [f'{prefix}/sample', f'{prefix}/axes12'], [f'{prefix}/sample4']
        ),  # (r, 1, 1, m)
        helper.make_node(
            'Unsqueeze', [f'{prefix}/q', f'{prefix}/axes013'], [f'{prefix}/q4']
        ),  # (1, 1, q, 1)
        helper.make_node(
            'Mul', [f'{prefix}/sample4', f'{prefix}/q4'], [f'{prefix}/first_product']
        ),  # (r, 1, q, m)
        helper.make_node(
            'Mod', [f'{prefix}/first_product', f'{prefix}/n_fft'], [f'{prefix}/first_mod']
        ),
        cast(f'{prefix}/first_mod', f'{prefix}/first_real', TensorProto.DOUBLE),
        helper.make_node(
            'Mul', [f'{prefix}/first_real', f'{prefix}/turn_n'], [f'{prefix}/first_phase']
        ),
        cast(f'{prefix}/sample4', f'{prefix}/sample_real', TensorProto.DOUBLE),
        helper.make_node(
            'Mul', [f'{prefix}/sample_real', f'{prefix}/turn_window'], [f'{prefix}/window_phase']
        ),
        helper.make_node('Cos', [f'{prefix}/window_phase'], [f'{prefix}/window_cos']),
        helper.make_node(
            'Mul', [f'{prefix}/window_cos', f'{prefix}/half'], [f'{prefix}/window_half']
        ),
        helper.make_node(
            'Sub', [f'{prefix}/half', f'{prefix}/window_half'], [f'{prefix}/window']
        ),  # periodic Hann
        helper.make_node('Cos', [f'{prefix}/first_phase'], [f'{prefix}/first_cos']),
        helper.make_node('Sin', [f'{prefix}/first_phase'], [f'{prefix}/first_sin']),
        helper.make_node('Neg', [f'{prefix}/first_sin'], [f'{prefix}/first_minus_sin']),
        helper.make_node(
            'Concat',
            [f'{prefix}/first_cos', f'{prefix}/first_minus_sin'],
            [f'{prefix}/first_both'],
            axis=1,
        ),
        helper.make_node(
            'Mul', [f'{prefix}/first_both', f'{prefix}/window'], [f'{prefix}/first64']
        ),
        cast(f'{prefix}/first64', f'{prefix}/first4', TensorProto.FLOAT),
        helper.make_node(
            'Reshape', [f'{prefix}/first4', f'{prefix}/kernel_shape'], [f'{prefix}/first']
        ),
        helper.make_node(
            'Conv',
            [f'{prefix}/channels', f'{prefix}/first'],
            [f'{prefix}/w'],
            group=b,
            strides=[hop // b],
        ),  # (B, r * 2 * q, F)
        # stage-two matrix ((real | imaginary) j, (r, real | imaginary))
        helper.make_node('Unsqueeze', [f'{prefix}/j', f'{prefix}/axis1'], [f'{prefix}/j_column']),
        helper.make_node(
            'Mul', [f'{prefix}/j_column', f'{prefix}/r'], [f'{prefix}/second_product']
        ),  # (j, r)
        helper.make_node(
            'Mod', [f'{prefix}/second_product', f'{prefix}/b'], [f'{prefix}/second_mod']
        ),
        cast(f'{prefix}/second_mod', f'{prefix}/second_real', TensorProto.DOUBLE),
        helper.make_node(
            'Mul', [f'{prefix}/second_real', f'{prefix}/turn_b'], [f'{prefix}/second_phase']
        ),
        helper.make_node('Cos', [f'{prefix}/second_phase'], [f'{prefix}/cos']),
        helper.make_node('Sin', [f'{prefix}/second_phase'], [f'{prefix}/sin']),
        helper.make_node('Neg', [f'{prefix}/sin'], [f'{prefix}/minus_sin']),
        helper.make_node('Unsqueeze', [f'{prefix}/cos', f'{prefix}/axis2'], [f'{prefix}/cos3']),
        helper.make_node('Unsqueeze', [f'{prefix}/sin', f'{prefix}/axis2'], [f'{prefix}/sin3']),
        helper.make_node(
            'Unsqueeze', [f'{prefix}/minus_sin', f'{prefix}/axis2'], [f'{prefix}/minus_sin3']
        ),
        helper.make_node(
            'Concat', [f'{prefix}/cos3', f'{prefix}/sin3'], [f'{prefix}/real_rows3'], axis=2
        ),  # (j, r, 2)
        helper.make_node(
            'Concat', [f'{prefix}/minus_sin3', f'{prefix}/cos3'], [f'{prefix}/imag_rows3'], axis=2
        ),
        helper.make_node(
            'Reshape', [f'{prefix}/real_rows3', f'{prefix}/half_shape'], [f'{prefix}/real_rows']
        ),
        helper.make_node(
            'Reshape', [f'{prefix}/imag_rows3', f'{prefix}/half_shape'], [f'{prefix}/imag_rows']
        ),
        helper.make_node(
            'Concat', [f'{prefix}/real_rows', f'{prefix}/imag_rows'], [f'{prefix}/second64'], axis=0
        ),
        cast(f'{prefix}/second64', f'{prefix}/second', TensorProto.FLOAT),  # (2 j, 2 b)
        helper.make_node(
            'Reshape', [f'{prefix}/w', f'{prefix}/rows_shape'], [f'{prefix}/w_rows']
        ),  # (B, (r, re|im), q * F)
        helper.make_node(
            'MatMul', [f'{prefix}/second', f'{prefix}/w_rows'], [f'{prefix}/x_rows']
        ),  # (B, (re|im, j), q * F)
        helper.make_node(
            'Split', [f'{prefix}/x_rows'], [f'{prefix}/x_re', f'{prefix}/x_im'], axis=1
        ),
        helper.make_node('Mul', [f'{prefix}/x_re', f'{prefix}/x_re'], [f'{prefix}/x_re2']),
        helper.make_node('Mul', [f'{prefix}/x_im', f'{prefix}/x_im'], [f'{prefix}/x_im2']),
        helper.make_node(
            'Add', [f'{prefix}/x_re2', f'{prefix}/x_im2'], [f'{prefix}/power_rows']
        ),  # (B, j, q * F)
        helper.make_node(
            'Reshape', [f'{prefix}/power_rows', f'{prefix}/parts_shape'], [f'{prefix}/power_jqf']
        ),
        helper.make_node(
            'Transpose', [f'{prefix}/power_jqf'], [f'{prefix}/power_fjq'], perm=[0, 3, 1, 2]
        ),
        helper.make_node(
            'Reshape', [f'{prefix}/power_fjq', f'{prefix}/bins_shape'], [f'{prefix}/power_all']
        ),  # bin a j + q
        helper.make_node(
            'Slice',
            [f'{prefix}/power_all', f'{prefix}/from', f'{prefix}/to', f'{prefix}/axis2'],
            [output],
        ),
    ]
    return nodes, initializers


def stft_front(n_fft, hop, bin_lo, bin_hi, kind='split', n_samples=WINDOW_SAMPLES, window=None):
    """Nodes for waveform (B, N) -> `power` (B, frames, bins): peak to 0.5, the padding of
    `layers/stft_power.py` (so that there are exactly N / hop frames), the windowed DFT of the
    bins kept. `kind`:

    'split'   the DFT of n_fft = a * b samples in two stages of small matrix products (a mixed-
              radix FFT with one split, written out; `_split_dft`). The same numbers as the
              convolution with about a sixth of its arithmetic. Every table is computed in the
              graph, so nothing is stored.
    'conv'    two convolutions whose kernels (bins, n_fft) are computed in the graph.
    'native'  the ONNX `STFT` operator (slow in ONNX Runtime).

    `window`: samples of audio in one frame when that is more than n_fft ('split' only).
    """
    window = window or n_fft
    assert window == n_fft or kind == 'split', (
        'only the split DFT writes a window longer than n_fft'
    )
    left = (window - hop) // 2
    right = (window - hop) - left
    constant = lambda name, value, kind: numpy_helper.from_array(np.array(value, kind), name)
    initializers = [
        constant('front/floor', 1e-6, np.float32),
        constant('front/half', 0.5, np.float32),
        constant('front/pads', [0, left, 0, right], np.int64),
    ]
    nodes = [
        helper.make_node('Abs', ['waveform'], ['front/abs']),
        helper.make_node('ReduceMax', ['front/abs'], ['front/peak'], axes=[1], keepdims=1),
        helper.make_node('Max', ['front/peak', 'front/floor'], ['front/peak_floor']),
        helper.make_node('Div', ['waveform', 'front/peak_floor'], ['front/unit']),
        helper.make_node('Mul', ['front/unit', 'front/half'], ['front/wave']),
        helper.make_node('Pad', ['front/wave', 'front/pads'], ['front/padded']),
    ]
    if kind == 'split':
        split_nodes, split_initializers = _split_dft(
            n_fft, hop, bin_lo, bin_hi, n_samples // hop, window=window
        )
        return nodes + split_nodes, initializers + split_initializers
    if kind == 'native':
        initializers += [
            constant('front/last_axis', [2], np.int64),
            constant('front/hop', hop, np.int64),
            constant('front/n_fft', n_fft, np.int64),
            constant('front/bin_lo', [bin_lo], np.int64),
            constant('front/bin_hi', [bin_hi], np.int64),
        ]
        nodes += [
            helper.make_node('Unsqueeze', ['front/padded', 'front/last_axis'], ['front/signal']),
            helper.make_node('HannWindow', ['front/n_fft'], ['front/window'], periodic=1),
            helper.make_node(
                'STFT',
                ['front/signal', 'front/hop', 'front/window', 'front/n_fft'],
                ['front/spectrum'],
                onesided=1,
            ),
            helper.make_node(
                'Slice',
                ['front/spectrum', 'front/bin_lo', 'front/bin_hi', 'front/last_axis'],
                ['front/kept'],
            ),
            helper.make_node('ReduceSumSquare', ['front/kept'], ['power'], axes=[3], keepdims=0),
        ]
        return nodes, initializers
    # kernels (bins, 1, n_fft): hann[n] * cos / sin (2 pi (k n mod N) / N)
    initializers += [
        constant('front/zero', 0, np.int64),
        constant('front/one', 1, np.int64),
        constant('front/n_fft', n_fft, np.int64),
        constant('front/bin_lo', bin_lo, np.int64),
        constant('front/bin_hi', bin_hi, np.int64),
        constant('front/axis0', [0], np.int64),
        constant('front/axis1', [1], np.int64),
        constant('front/axes12', [1, 2], np.int64),
        constant('front/turn', 2 * np.pi / n_fft, np.float64),
        constant('front/half64', 0.5, np.float64),
    ]
    nodes += [
        helper.make_node('Range', ['front/zero', 'front/n_fft', 'front/one'], ['front/n']),
        helper.make_node('Range', ['front/bin_lo', 'front/bin_hi', 'front/one'], ['front/k']),
        helper.make_node('Unsqueeze', ['front/n', 'front/axis0'], ['front/n_row']),
        helper.make_node(
            'Unsqueeze', ['front/k', 'front/axes12'], ['front/k_column']
        ),  # (bins, 1, 1)
        helper.make_node(
            'Mul', ['front/k_column', 'front/n_row'], ['front/kn']
        ),  # (bins, 1, n_fft)
        helper.make_node('Mod', ['front/kn', 'front/n_fft'], ['front/kn_mod']),
        helper.make_node('Cast', ['front/kn_mod'], ['front/kn_real'], to=TensorProto.DOUBLE),
        helper.make_node('Mul', ['front/kn_real', 'front/turn'], ['front/phase']),
        helper.make_node('Cast', ['front/n_row'], ['front/n_real'], to=TensorProto.DOUBLE),
        helper.make_node('Mul', ['front/n_real', 'front/turn'], ['front/window_phase']),
        helper.make_node('Cos', ['front/window_phase'], ['front/window_cos']),
        helper.make_node('Mul', ['front/window_cos', 'front/half64'], ['front/window_half']),
        helper.make_node(
            'Sub', ['front/half64', 'front/window_half'], ['front/window']
        ),  # periodic Hann
        helper.make_node(
            'Unsqueeze', ['front/padded', 'front/axis1'], ['front/signal']
        ),  # (B, 1, N')
    ]
    for part, function in (('real', 'Cos'), ('imag', 'Sin')):
        nodes += [
            helper.make_node(function, ['front/phase'], [f'front/{part}_basis']),
            helper.make_node(
                'Mul', [f'front/{part}_basis', 'front/window'], [f'front/{part}_kernel64']
            ),
            helper.make_node(
                'Cast', [f'front/{part}_kernel64'], [f'front/{part}_kernel'], to=TensorProto.FLOAT
            ),
            helper.make_node(
                'Conv', ['front/signal', f'front/{part}_kernel'], [f'front/{part}'], strides=[hop]
            ),
            helper.make_node('Mul', [f'front/{part}', f'front/{part}'], [f'front/{part}_squared']),
        ]
    nodes += [
        helper.make_node(
            'Add', ['front/real_squared', 'front/imag_squared'], ['front/power_bins_first']
        ),
        helper.make_node('Transpose', ['front/power_bins_first'], ['power'], perm=[0, 2, 1]),
    ]
    return nodes, initializers


def streaming_front(n_fft, hop, bin_lo, bin_hi, advance, n_samples=WINDOW_SAMPLES, window=None):
    """The spectrogram of a window that starts `advance` samples after the previous one, reusing
    the previous one's frames.

    Graph inputs besides `waveform` (1, N): `previous_power` (1, interior frames, bins), the
    output `power_state` of the call before, and `fresh` (bool): True for the first window of a
    stream (or after a gap), when there is nothing to reuse and every frame is computed.

    A frame that lies wholly inside the window does not depend on where the window starts, so
    it is the same frame, `advance / hop` places earlier, in the next window. Only the frames at
    the two ends differ from window to window: they reach into the zero padding. Per call that
    leaves the padded frames at the left end and the new audio plus the padded frames at the
    right end to compute: 44 of 400 frames at an advance of 0.4 s.

    The window is scaled to a peak of 0.5 before the STFT in the ordinary front. Scaling the
    samples by c scales the power by c^2, so the frames are kept unscaled and the window's own
    factor is applied at the end: the reused frames then need no correction when the peak moves.

    Returns (nodes, initializers, number of interior frames).
    """
    assert advance % hop == 0, 'the window has to advance by whole frames'
    window = window or n_fft  # samples of audio in one frame
    left = (window - hop) // 2
    right = (window - hop) - left
    n_frames, shift = n_samples // hop, advance // hop
    n_left, n_right = -(-left // hop), -(-right // hop)  # frames that reach into the padding
    interior = n_frames - n_left - n_right
    first_new = n_frames - n_right - shift  # the first frame the previous window did not have
    constant = lambda name, value, kind: numpy_helper.from_array(np.array(value, kind), name)

    # --- the first window of a stream: every frame
    full_nodes, full_initializers = _split_dft(
        n_fft, hop, bin_lo, bin_hi, n_frames, 'full', 'full/padded', 'full/raw', window
    )
    full_nodes.insert(0, helper.make_node('Pad', ['waveform', 'full/pads'], ['full/padded']))
    full_initializers.append(constant('full/pads', [0, left, 0, right], np.int64))

    # --- every later window: the padded frames at both ends and the frames of the new audio
    left_samples = (n_left - 1) * hop + window - left
    right_start = first_new * hop - left
    left_nodes, left_initializers = _split_dft(
        n_fft, hop, bin_lo, bin_hi, n_left, 'left', 'left/padded', 'left/raw', window
    )
    right_nodes, right_initializers = _split_dft(
        n_fft, hop, bin_lo, bin_hi, n_frames - first_new, 'right', 'right/padded', 'right/raw',
        window,
    )  # fmt: skip
    part_initializers = left_initializers + right_initializers + [
        constant('part/axis1', [1], np.int64),
        constant('part/zero', [0], np.int64),
        constant('part/left_end', [left_samples], np.int64),
        constant('part/right_start', [right_start], np.int64),
        constant('part/end', [n_samples], np.int64),
        constant('part/left_pads', [0, left, 0, 0], np.int64),
        constant('part/right_pads', [0, 0, 0, right], np.int64),
        constant('part/shift', [shift], np.int64),
        constant('part/interior', [interior], np.int64),
    ]  # fmt: skip
    part_nodes = [
        helper.make_node('Slice', ['waveform', 'part/zero', 'part/left_end', 'part/axis1'], ['part/left_wave']),
        helper.make_node('Pad', ['part/left_wave', 'part/left_pads'], ['left/padded']),
        helper.make_node('Slice', ['waveform', 'part/right_start', 'part/end', 'part/axis1'], ['part/right_wave']),
        helper.make_node('Pad', ['part/right_wave', 'part/right_pads'], ['right/padded']),
        *left_nodes,
        *right_nodes,
        helper.make_node('Slice', ['previous_power', 'part/shift', 'part/interior', 'part/axis1'], ['part/kept']),
        helper.make_node('Concat', ['left/raw', 'part/kept', 'right/raw'], ['part/raw'], axis=1),
    ]  # fmt: skip
    shape = [1, n_frames, bin_hi - bin_lo]
    then_branch = helper.make_graph(
        full_nodes, 'every_frame', [], [helper.make_tensor_value_info('full/raw', TensorProto.FLOAT, shape)],
        full_initializers,
    )  # fmt: skip
    else_branch = helper.make_graph(
        part_nodes, 'new_frames', [], [helper.make_tensor_value_info('part/raw', TensorProto.FLOAT, shape)],
        part_initializers,
    )  # fmt: skip
    initializers = [
        constant('front/floor', 1e-6, np.float32),
        constant('front/half', 0.5, np.float32),
        constant('front/axis1', [1], np.int64),
        constant('front/axis2', [2], np.int64),
        constant('front/state_from', [n_left], np.int64),
        constant('front/state_to', [n_frames - n_right], np.int64),
    ]
    nodes = [
        helper.make_node('If', ['fresh'], ['front/raw_power'], then_branch=then_branch, else_branch=else_branch),
        helper.make_node('Slice', ['front/raw_power', 'front/state_from', 'front/state_to', 'front/axis1'], ['power_state']),
        helper.make_node('Abs', ['waveform'], ['front/abs']),
        helper.make_node('ReduceMax', ['front/abs'], ['front/peak'], axes=[1], keepdims=1),
        helper.make_node('Max', ['front/peak', 'front/floor'], ['front/peak_floor']),
        helper.make_node('Div', ['front/half', 'front/peak_floor'], ['front/gain']),
        helper.make_node('Mul', ['front/gain', 'front/gain'], ['front/gain2']),
        helper.make_node('Unsqueeze', ['front/gain2', 'front/axis2'], ['front/gain3']),
        helper.make_node('Mul', ['front/raw_power', 'front/gain3'], ['power']),
    ]  # fmt: skip
    return nodes, initializers, interior


def join(
    classifier,
    classifier_deploy,
    detector=None,
    threshold=0.5,
    stft='split',
    advance=0,
    one_window=False,
):
    """One waveform graph: spectrogram once, then the classifier, or the detector and the
    classifier behind an `If`. `advance` > 0 (samples): the streaming front, which reuses the
    frames of the window `advance` samples earlier (`streaming_front`)."""
    opset, ir_version = list(classifier.opset_import), classifier.ir_version
    names = [output.name for output in classifier.graph.output]
    metadata = {entry.key: entry.value for entry in classifier.metadata_props}
    bins = classifier_deploy.bins
    if advance:
        nodes, initializers, interior = streaming_front(
            classifier_deploy.n_fft, classifier_deploy.hop, *bins, advance,
            window=classifier_deploy.window,
        )  # fmt: skip
    else:
        nodes, initializers = stft_front(
            classifier_deploy.n_fft, classifier_deploy.hop, *bins, kind=stft,
            window=classifier_deploy.window,
        )  # fmt: skip
    if detector is None:
        prefixed = compose.add_prefix(classifier, 'cls/')
        nodes.append(helper.make_node('Identity', ['power'], ['cls/power']))
        nodes += list(prefixed.graph.node)
        nodes += [helper.make_node('Identity', [f'cls/{name}'], [name]) for name in names]
        initializers += list(prefixed.graph.initializer)
        outputs = [helper.make_tensor_value_info(name, TensorProto.FLOAT, None) for name in names]
        for output, original in zip(outputs, classifier.graph.output):
            output.type.CopyFrom(original.type)
    else:
        probe = (
            np.random.default_rng(0).random(
                (
                    1,
                    WINDOW_SAMPLES // classifier_deploy.hop,
                    classifier_deploy.bins[1] - classifier_deploy.bins[0],
                ),
                np.float32,
            )
            + 1e-3
        )
        session = _session(classifier.SerializeToString())
        shapes = {
            name: value.shape for name, value in zip(names, session.run(None, {'power': probe}))
        }
        gate_nodes, gate_initializers, outputs, gate_metadata = gate_parts(
            detector, classifier, threshold, shapes, feed='power'
        )
        nodes += gate_nodes
        initializers += gate_initializers
        metadata = gate_metadata
    inputs = [
        helper.make_tensor_value_info(
            'waveform',
            TensorProto.FLOAT,
            [1 if (advance or one_window or detector is not None) else 'batch', WINDOW_SAMPLES],
        )
    ]
    if advance:
        state_shape = [1, interior, bins[1] - bins[0]]
        inputs += [
            helper.make_tensor_value_info('previous_power', TensorProto.FLOAT, state_shape),
            helper.make_tensor_value_info('fresh', TensorProto.BOOL, []),
        ]
        outputs = list(outputs) + [
            helper.make_tensor_value_info('power_state', TensorProto.FLOAT, state_shape)
        ]
        metadata.update(advance_samples=str(advance), state_frames=str(interior))
    graph = helper.make_graph(nodes, 'compact', inputs, outputs, initializers)
    model = helper.make_model(graph, opset_imports=opset, ir_version=ir_version)
    metadata.update(input='waveform', stft='streaming' if advance else stft)
    for key, value in metadata.items():
        entry = model.metadata_props.add()
        entry.key, entry.value = key, value
    shorten_names(model)
    onnx.checker.check_model(model)
    return model


# ---------------------------------------------------------------------------------------- main
def _session(model_bytes, threads=1):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = threads
    return ort.InferenceSession(model_bytes, options, providers=['CPUExecutionProvider'])


def _time(session, feed, repeats=20):
    for _ in range(3):
        session.run(None, feed)
    started = time.perf_counter()
    for _ in range(repeats):
        session.run(None, feed)
    return (time.perf_counter() - started) / repeats * 1000


def check_stream(stream_bytes, ordinary_bytes, recording, advance, n_windows=150):
    """Run the streaming graph over consecutive windows of a recording, the state passed from
    call to call, and compare every window with the ordinary graph on the same samples."""
    stream, ordinary = _session(stream_bytes), _session(ordinary_bytes)
    names = [output.name for output in stream.get_outputs()]
    state_shape = [dimension for dimension in stream.get_inputs()[1].shape]
    state = np.zeros(state_shape, np.float32)
    recording = np.asarray(recording, np.float32).reshape(-1)
    n_windows = min(n_windows, (len(recording) - WINDOW_SAMPLES) // advance + 1)
    worst, differs, ran = 0.0, 0, 0
    stream_ms, ordinary_ms = {True: [], False: []}, {True: [], False: []}
    for index in range(n_windows):
        window = recording[index * advance : index * advance + WINDOW_SAMPLES][None]
        feed = {'waveform': window, 'previous_power': state, 'fresh': np.array(index == 0)}
        started = time.perf_counter()
        got = dict(zip(names, stream.run(None, feed)))
        took = time.perf_counter() - started
        started = time.perf_counter()
        want = dict(
            zip([o.name for o in ordinary.get_outputs()], ordinary.run(None, {'waveform': window}))
        )
        took_ordinary = time.perf_counter() - started
        state = got['power_state']
        classified = bool(got.get('classified', True))
        assert classified == bool(want.get('classified', True)), (
            f'window {index}: the gates disagree'
        )
        ran += classified
        if index:  # the first call computes everything
            stream_ms[classified].append(1000 * took)
            ordinary_ms[classified].append(1000 * took_ordinary)
        if classified:
            worst = max(worst, float(np.abs(got['probs'] - want['probs']).max()))
            differs += int(got['probs'][0].argmax() != want['probs'][0].argmax())
    text = lambda values: f'{np.median(values):.2f} ms' if values else 'no such window'
    print(f'streaming over {n_windows} windows {advance} samples apart: the classifier ran for {ran}; against the '
          f'ordinary graph the largest difference of a class probability is {worst:.1e}, another class named for '
          f'{differs} windows')  # fmt: skip
    print(f'one window, one thread: streaming {text(stream_ms[True])} with a song, {text(stream_ms[False])} without; '
          f'ordinary {text(ordinary_ms[True])} and {text(ordinary_ms[False])}')  # fmt: skip


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('classifier')
    parser.add_argument('out')
    parser.add_argument('--detector')
    parser.add_argument(
        '--tree-readout',
        help='a tree read-out fitted on the classifier (tools/fit_tree_readout.py): adds the output `atlas`',
    )
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument(
        '--round-bits', type=int, default=0, help='round the weights to this many bits first'
    )
    parser.add_argument(
        '--detector-round-bits', type=int, default=8,
        help='the same for the detector (used when --round-bits is given): a network of a few thousand weights is sensitive to coarse rounding, and its size does not matter',
    )  # fmt: skip
    parser.add_argument('--stft', choices=['split', 'conv', 'native'], default='split')
    parser.add_argument('--fixed-map', action='store_true')
    parser.add_argument(
        '--one-window', action='store_true',
        help='the graph takes exactly one window: smaller and a little faster (always so with a detector or streaming)',
    )  # fmt: skip
    parser.add_argument('--check-windows')
    parser.add_argument(
        '--advance-seconds', type=float, default=0.0,
        help='write the STREAMING graph for windows this far apart (0.4): it takes and returns the spectrogram state',
    )  # fmt: skip
    parser.add_argument(
        '--check-recording', help='a recording (.npy, 32 kHz) to run the streaming graph over'
    )
    arguments = parser.parse_args()
    torch.set_num_threads(int(os.environ.get('THREADS', 2)))

    several = lambda spec: [path for item in spec.split(',') for path in run_checkpoints(item)]
    classifiers = [bake_weights(load_model(path)) for path in several(arguments.classifier)]
    if arguments.tree_readout:
        assert len(classifiers) == 1, 'a tree read-out belongs to one model'
        classifiers[0].tree_readout = load_model(arguments.tree_readout)  # rounded with the rest
    detectors = (
        [bake_weights(load_model(path)) for path in several(arguments.detector)]
        if arguments.detector
        else []
    )
    reference = Deploy(
        [m for m in classifiers], fixed_map=arguments.fixed_map
    ).eval()  # float weights, FFT path
    reference_detector = Deploy(detectors).eval() if detectors else None
    if arguments.round_bits:
        import copy

        classifiers = [round_weights(copy.deepcopy(m), arguments.round_bits) for m in classifiers]
        detectors = [
            round_weights(copy.deepcopy(m), arguments.detector_round_bits) for m in detectors
        ]

    one_window = arguments.one_window or bool(detectors) or bool(arguments.advance_seconds)
    classifier, classifier_deploy = network_graph(classifiers, arguments.fixed_map, one_window)
    report = lambda name, result, saved: print(
        f'{name}: {result[0]} weight tensors ({result[1]:,} weights) stored as packed integers in {result[2] / 1e3:.1f} kB; '
        f'sparse constants save {saved / 1e3:.0f} kB'
    )
    faster_nodes(classifier)
    report('classifier', integer_weights(classifier), sparse_constants(classifier))
    detector = None
    if detectors:
        detector, detector_deploy = network_graph(detectors, one_window=one_window)
        same = (detector_deploy.n_fft, detector_deploy.hop, detector_deploy.bins, detector_deploy.window) == (
            classifier_deploy.n_fft, classifier_deploy.hop, classifier_deploy.bins, classifier_deploy.window,
        )  # fmt: skip
        assert same, (
            "the detector does not read the classifier's STFT frames: train it with frame_pool (model/band_tcn.py)"
        )
        faster_nodes(detector)
        report('detector', integer_weights(detector), sparse_constants(detector))
    again = lambda graph: (
        None if graph is None else onnx.load_from_string(graph.SerializeToString())
    )
    model = join(
        again(classifier),
        classifier_deploy,
        again(detector),
        arguments.threshold,
        arguments.stft,
        one_window=one_window,
    )
    data = written = model.SerializeToString()
    if arguments.advance_seconds:
        advance = int(round(arguments.advance_seconds * SR))
        stream = join(
            classifier,
            classifier_deploy,
            detector,
            arguments.threshold,
            advance=advance,
            one_window=True,
        )
        written = stream.SerializeToString()
        if arguments.check_recording:
            check_stream(written, data, np.load(arguments.check_recording), advance)
    with open(arguments.out, 'wb') as file:
        file.write(written)
    with gzip.open(arguments.out + '.gz', 'wb', compresslevel=9) as file:
        file.write(written)
    print(
        f'{arguments.out}: {len(written) / 1e3:.0f} kB; gzip {os.path.getsize(arguments.out + ".gz") / 1e3:.0f} kB'
    )

    # --- checks against the PyTorch models with their original float weights and FFT front-end
    session = _session(data)
    names = [output.name for output in session.get_outputs()]
    random = np.random.default_rng(0)
    windows = [(random.normal(size=WINDOW_SAMPLES) * 0.1).astype(np.float32)]
    if arguments.check_windows:
        windows = list(np.load(arguments.check_windows).astype(np.float32))
    none_index = CLASSES.index('None')
    worst, worst_p_song, fired, class_differs, closed_on_song = 0.0, 0.0, 0, 0, 0
    times = {True: [], False: []}
    for window in windows:
        got = dict(zip(names, session.run(None, {'waveform': window[None]})))
        with torch.no_grad():
            wave = torch.from_numpy(window[None])
            # the trained models, float weights, training-path STFT, peak normalisation as exported
            want = dict(zip(reference.output_names, [value.numpy() for value in reference(wave)]))
            if reference_detector is not None:
                p_song = 1 - float(reference_detector(wave)[0][0, none_index])
                worst_p_song = max(worst_p_song, abs(float(got['p_song'][0]) - p_song))
        ran = bool(got.get('classified', True))
        if ran:
            fired += 1
            worst = max(worst, float(np.abs(got['probs'] - want['probs']).max()))
            class_differs += int(got['probs'][0].argmax() != want['probs'][0].argmax())
        else:
            closed_on_song += int(want['probs'][0].argmax() != none_index)
        if len(times[ran]) < 5:
            times[ran].append(_time(session, {'waveform': window[None]}))
    print(f'{len(windows)} windows: the classifier ran for {fired}. Against the trained float models in PyTorch: '
          f'largest difference of a class probability {worst:.1e}, another class named for {class_differs} windows'
          + (f'; p_song differs by at most {worst_p_song:.1e}; gate closed on {closed_on_song} windows the classifier names a song' if detector else ''))  # fmt: skip
    text = lambda values: f'{np.median(values):.1f} ms' if values else 'no such window'
    print(
        f'one window, one thread: classifier ran {text(times[True])}'
        + (f'; gate closed {text(times[False])}' if detector else '')
    )


if __name__ == '__main__':
    main()
