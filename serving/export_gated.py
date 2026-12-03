"""One graph that holds a small song detector and the classifier, with an `If` between them: the
classifier is not evaluated for a window in which the detector hears no song.

    python -m serving.export_gated <detector.onnx> <classifier.onnx> <out.onnx> [--threshold 0.5]

Both inputs are ordinary waveform graphs of `serving/export_onnx.py` (waveform (B, 128000) ->
`probs`, `emb`, `att`, ...). The result takes the same waveform (and, optionally, `open`: True runs the classifier whatever
the detector says; left out, it is False) and returns

    p_song      (B,)   the detector's probability that the window holds a song
    classified  ()     bool: did the classifier run?
    probs, emb, att, elements, ...   the classifier's outputs, or their "nothing here" values
                       (class None with probability 1, zeros, background) when it did not run

What it is for: a phone or a recorder that listens all the time and feeds one window at a time.
One file, one call, and a window without a song costs only the detector: its own STFT at 20 ms
frames and a network of a few thousand parameters. The classifier's STFT (10 ms frames) and its
network sit inside the `then` branch.

What it is not: the batched scan of the service. `If` takes one condition for the whole call, so
with more than one window in a batch the classifier runs for all of them as soon as one fires
(the outputs stay correct, the saving goes). The service gates per window in Python and computes
the STFT once for all overlapping windows (`serving/pipeline.py`, `serving/spectrogram.py`),
which is the better arrangement there.

The two graphs carry the same STFT kernel (same window length and frequency bins); it is stored
once and used by both branches. The STFT itself is still computed twice for a window with a song,
at two frame rates: the detector was trained on frames that lie 5 ms away from every second
classifier frame, and feeding it those instead moved its answer by up to 0.13 (measured when the
service's shared spectrogram was built). A detector trained on the classifier's own frames would
allow one STFT; none has been trained.

The result is checked against the two graphs it was made from, on random audio and on the windows
given with `--check-windows <file.npy>` (N, 128000).
"""

import argparse
import hashlib
import time

import numpy as np
import onnx
from onnx import TensorProto, compose, helper, numpy_helper


def _metadata(model):
    return {entry.key: entry.value for entry in model.metadata_props}


def _digest(tensor):
    content = tensor.raw_data or numpy_helper.to_array(tensor).tobytes()
    return hashlib.sha1(content).hexdigest(), tuple(tensor.dims), tensor.data_type


def _large_constants(nodes, initializers):
    """{content digest: name} of the tensors above 4 kB that a graph holds, as initializers or as
    `Constant` nodes (the exporter writes the STFT kernels as the latter)."""
    found = {_digest(tensor): tensor.name for tensor in initializers if tensor.ByteSize() > 4096}
    for node in nodes:
        if (
            node.op_type == 'Constant'
            and node.ByteSize() > 4096
            and node.attribute[0].name == 'value'
        ):
            found[_digest(node.attribute[0].t)] = node.output[0]
    return found


def _share_constants(main_nodes, main_initializers, branch_graph):
    """Tensors of the branch that equal one of the main graph are dropped from the branch and its
    nodes read the main graph's copy (a subgraph sees the names of its parent). Returns how many."""
    in_main = _large_constants(main_nodes, main_initializers)
    renamed = {}
    kept_initializers = []
    for tensor in branch_graph.initializer:
        twin = in_main.get(_digest(tensor)) if tensor.ByteSize() > 4096 else None
        if twin:
            renamed[tensor.name] = twin
        else:
            kept_initializers.append(tensor)
    kept_nodes = []
    for node in branch_graph.node:
        is_large_constant = (
            node.op_type == 'Constant'
            and node.ByteSize() > 4096
            and node.attribute[0].name == 'value'
        )
        twin = in_main.get(_digest(node.attribute[0].t)) if is_large_constant else None
        if twin:
            renamed[node.output[0]] = twin
        else:
            kept_nodes.append(node)
    for node in kept_nodes:
        for index, name in enumerate(node.input):
            if name in renamed:
                node.input[index] = renamed[name]
    del branch_graph.initializer[:]
    branch_graph.initializer.extend(kept_initializers)
    del branch_graph.node[:]
    branch_graph.node.extend(kept_nodes)
    return len(renamed)


#: the optional input that opens the gate (a graph input with a default: an initializer of its name)
OPEN = 'open'


def open_input():
    """The value info of the input `open`, for the graph that takes `gate_parts`."""
    return helper.make_tensor_value_info(OPEN, TensorProto.BOOL, [])


def gate_parts(detector, classifier, threshold, classifier_shapes, feed='waveform'):
    """The nodes of the gate: detector, condition and the `If` around the classifier. Both graphs
    read the tensor named `feed` (their own input name, `waveform` or `power`).

    The classifier runs when the detector hears a song in the window or the input `open` is
    True. `open` has a default (False), so a caller that never heard of it gets the plain gate;
    the graph that uses these parts has to list `open_input()` among its inputs.

    Returns (nodes, initializers, output value infos, metadata).
    """
    labels = _metadata(classifier)['labels'].split(',')
    none_index = labels.index('None')
    assert _metadata(detector)['labels'].split(',')[none_index] == 'None'
    classifier_outputs = [output.name for output in classifier.graph.output]
    metadata_of_classifier = _metadata(classifier)

    detector = compose.add_prefix(detector, 'det/')
    classifier = compose.add_prefix(classifier, 'cls/')
    main, then = detector.graph, classifier.graph

    nodes = [helper.make_node('Identity', [feed], [f'det/{feed}'], name='gate/detector_input')]
    nodes += list(main.node)
    nodes += [
        helper.make_node(
            'Gather', ['det/probs', 'gate/none_index'], ['gate/p_none'], axis=1, name='gate/p_none'
        ),
        helper.make_node('Sub', ['gate/one', 'gate/p_none'], ['p_song'], name='gate/p_song'),
        helper.make_node(
            'ReduceMax', ['p_song'], ['gate/loudest'], keepdims=0, name='gate/any_window'
        ),
        helper.make_node(
            'GreaterOrEqual', ['gate/loudest', 'gate/threshold'], ['gate/hears'], name='gate/fires'
        ),
        # `open`: an input that is False unless the caller sets it; True runs the classifier
        # whatever the detector says (the windows beside a flagged one, `serving/pipeline.py`)
        helper.make_node('Or', ['gate/hears', OPEN], ['classified'], name='gate/open'),
        helper.make_node('Shape', [feed], ['gate/shape'], name='gate/shape'),
        helper.make_node(
            'Gather', ['gate/shape', 'gate/zero'], ['gate/batch'], axis=0, name='gate/batch'
        ),
    ]
    initializers = list(main.initializer) + [
        numpy_helper.from_array(np.array(none_index, np.int64), 'gate/none_index'),
        numpy_helper.from_array(np.array(1.0, np.float32), 'gate/one'),
        numpy_helper.from_array(np.array(threshold, np.float32), 'gate/threshold'),
        numpy_helper.from_array(np.array([0], np.int64), 'gate/zero'),
        numpy_helper.from_array(np.array(False), OPEN),  # the default of the input
    ]
    shared = _share_constants(main.node, main.initializer, then)
    then_nodes = [
        helper.make_node('Identity', [feed], [f'cls/{feed}'], name='gate/classifier_input')
    ]
    then_nodes += list(then.node)
    then_graph = helper.make_graph(
        then_nodes, 'classifier', [], list(then.output), list(then.initializer)
    )

    else_nodes, else_outputs, else_initializers = [], [], []
    for name in classifier_outputs:
        shape = classifier_shapes[name]
        one_window = np.zeros(shape, np.float32)
        if name == 'probs':
            one_window[:, none_index] = 1.0
        elif name == 'elements':
            one_window[:, 0] = 1.0  # tag 0 is background
        ones = [1] * (len(shape) - 1)
        else_initializers += [
            numpy_helper.from_array(one_window, f'else/{name}_one'),
            numpy_helper.from_array(np.array(ones, np.int64), f'else/{name}_ones'),
        ]
        else_nodes += [
            helper.make_node(
                'Concat', ['gate/batch', f'else/{name}_ones'], [f'else/{name}_repeats'], axis=0
            ),
            helper.make_node('Tile', [f'else/{name}_one', f'else/{name}_repeats'], [f'cls/{name}']),
        ]
        else_outputs.append(
            helper.make_tensor_value_info(f'cls/{name}', TensorProto.FLOAT, ['batch', *shape[1:]])
        )
    else_graph = helper.make_graph(else_nodes, 'nothing_here', [], else_outputs, else_initializers)
    nodes.append(
        helper.make_node(
            'If',
            ['classified'],
            classifier_outputs,
            then_branch=then_graph,
            else_branch=else_graph,
            name='gate/if',
        )
    )
    outputs = [
        helper.make_tensor_value_info('p_song', TensorProto.FLOAT, ['batch']),
        helper.make_tensor_value_info('classified', TensorProto.BOOL, []),
    ] + [
        helper.make_tensor_value_info(
            name, TensorProto.FLOAT, ['batch', *classifier_shapes[name][1:]]
        )
        for name in classifier_outputs
    ]
    metadata = dict(metadata_of_classifier)
    metadata.update(
        outputs='p_song,classified,' + ','.join(classifier_outputs),
        gate='detector, then classifier inside an If',
        gate_threshold=str(threshold),
        gate_open_input=OPEN,
        constants_shared=str(shared),
    )
    return nodes, initializers, outputs, metadata


def build(detector, classifier, threshold, classifier_shapes):
    """The gated model made of two waveform graphs.

    Args:
        detector, classifier: `onnx.ModelProto` of the two waveform graphs.
        threshold: the classifier runs when the detector's p(song) is at least this.
        classifier_shapes: {output name: shape for one window}, e.g. {'att': (1, 100)}, to build
            the outputs of the branch in which the classifier does not run.
    """
    opset, ir_version = list(classifier.opset_import), classifier.ir_version
    nodes, initializers, outputs, metadata = gate_parts(
        detector, classifier, threshold, classifier_shapes
    )
    graph = helper.make_graph(
        nodes, 'detector_then_classifier',
        [helper.make_tensor_value_info('waveform', TensorProto.FLOAT, ['batch', 128000]), open_input()],
        outputs, initializers,
    )  # fmt: skip
    model = helper.make_model(graph, opset_imports=opset, ir_version=ir_version)
    for key, value in metadata.items():
        entry = model.metadata_props.add()
        entry.key, entry.value = key, value
    return model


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


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('detector')
    parser.add_argument('classifier')
    parser.add_argument('out')
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--check-windows', help='.npy with windows (N, 128000) to compare on')
    arguments = parser.parse_args()

    detector, classifier = onnx.load(arguments.detector), onnx.load(arguments.classifier)
    detector_session = _session(detector.SerializeToString())
    classifier_session = _session(classifier.SerializeToString())
    names = [output.name for output in classifier_session.get_outputs()]
    random = np.random.default_rng(0)
    probe = (random.normal(size=(1, 128000)) * 0.1).astype(np.float32)
    shapes = {
        name: value.shape
        for name, value in zip(names, classifier_session.run(None, {'waveform': probe}))
    }

    model = build(detector, classifier, arguments.threshold, shapes)
    onnx.checker.check_model(model)
    onnx.save(model, arguments.out)
    gated = _session(model.SerializeToString())
    size = lambda proto: len(proto.SerializeToString()) / 1e6  # noqa: E731
    print(f'detector {size(detector):.2f} MB + classifier {size(classifier):.2f} MB -> gated graph {size(model):.2f} MB '
          f'(STFT kernels stored once: {_metadata(model)["constants_shared"]})')  # fmt: skip

    windows = [probe[0], np.zeros(128000, np.float32)]
    if arguments.check_windows:
        windows = list(np.load(arguments.check_windows).astype(np.float32))
    none_index = _metadata(classifier)['labels'].split(',').index('None')
    fired, worst_fired, worst_p_song, class_changed = 0, 0.0, 0.0, 0
    times = {True: [], False: []}
    for window in windows:
        feed = {'waveform': window[None]}
        outputs = dict(zip(['p_song', 'classified'] + names, gated.run(None, feed)))
        p_song = 1 - detector_session.run(['probs'], feed)[0][0, none_index]
        alone = dict(zip(names, classifier_session.run(None, feed)))
        worst_p_song = max(worst_p_song, abs(float(outputs['p_song'][0]) - float(p_song)))
        assert bool(outputs['classified']) == bool(p_song >= arguments.threshold)
        if outputs['classified']:
            fired += 1
            worst_fired = max(
                worst_fired, max(float(np.abs(outputs[name] - alone[name]).max()) for name in names)
            )
        else:
            assert outputs['probs'][0].argmax() == none_index
            class_changed += int(alone['probs'][0].argmax() != none_index)
        if len(times[bool(outputs['classified'])]) < 5:
            times[bool(outputs['classified'])].append(_time(gated, feed))
    alone_ms = _time(classifier_session, {'waveform': windows[0][None]})
    print(f'{len(windows)} windows: the classifier ran for {fired}; where it ran, largest difference from the '
          f'classifier graph alone {worst_fired:.1e}; p_song differs from the detector graph by at most {worst_p_song:.1e}')  # fmt: skip
    print(
        f'windows the gate closed although the classifier alone would have named a song: {class_changed}'
    )
    text = lambda values: f'{np.median(values):.1f} ms' if values else 'no such window'  # noqa: E731
    print(f'one window, one thread: gate closed {text(times[False])}; gate open {text(times[True])}; '
          f'classifier graph alone {alone_ms:.1f} ms')  # fmt: skip


if __name__ == '__main__':
    main()
