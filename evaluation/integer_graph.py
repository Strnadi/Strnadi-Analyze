"""The 8-bit integer graph of a network trained with quantised weights AND activations.

    python -m evaluation.integer_graph <run> [--folds 0 1 2 3 4] [--calibration-clips 256]
                                       [--write export/<name>.onnx] [--no-save]

`model/strnadnet_compressed.py` with `weight_bits` (learned steps) and `activation_bits` trains a
network that has seen the rounding of its weights and of the output of every activation function.
That is a simulation in floating point. A runtime that computes in integers needs every tensor on
a grid: also the outputs of the convolutions before their activation, the sums of the residual
branches, the input. ONNX Runtime's converter puts those grids in (it measures their ranges on
calibration clips) and rewrites the graph with `QuantizeLinear` / `DequantizeLinear` pairs, which
the runtime then executes with integer kernels.

Left to itself the converter also chooses the grids of the weights and of the activations, and
they are not the ones the network was trained with. Here it is told the learned ones
(`TensorQuantOverrides`): the step of every output channel of every weight, and the step and zero
point of every activation output. Three graphs are compared, each scored on the held-out clips
of its fold:

    the simulation        the trained model in PyTorch, as trained
    converter's grids     the float graph of the same model converted with calibration only
    learned grids         the same conversion with the trained grids pinned

and for reference the same conversion of the run given by `--float-run` (a model trained without
any rounding). Written to `results/integer_graph_<run>.{md,json}`; `--write` saves the graph of
the first fold given.
"""

import argparse
import copy
import io
import json
import os
import tempfile

import numpy as np
import onnx
import torch
from onnx import numpy_helper

from config import CLASSES, WS
from evaluation.compression import (
    Network,
    clip_waveforms,
    predict,
    run_graph,
    spectrograms_of,
    time_graph,
)
from evaluation.report import load_run_predictions
from layers.compressed_weight import bake_weights
from layers.quantized_activation import QuantizedActivation
from serving.export_compact import _channel_grid
from serving.export_onnx import export_mode
from training.checkpoint import load_model


def float_graph_and_grids(model, example):
    """The float ONNX graph of `model` (spectrogram -> logits) and the grids it was trained with.

    Returns (model proto, {tensor name: (scale, zero point)} for activation outputs,
    {initializer name: steps per output channel} for weights that lie on a grid).
    """
    model = bake_weights(copy.deepcopy(model))
    for module in model.modules():
        if isinstance(module, QuantizedActivation):
            module.as_affine = True
    buffer = io.BytesIO()
    network = export_mode(Network(model).eval(), True)
    torch.onnx.export(
        network, (example,), buffer, input_names=['spectrogram'], output_names=['logits'],
        dynamic_axes={'spectrogram': {0: 'batch'}, 'logits': {0: 'batch'}}, opset_version=17,
        dynamo=False,
    )  # fmt: skip
    graph = onnx.load_from_string(buffer.getvalue())
    constants = {tensor.name: numpy_helper.to_array(tensor) for tensor in graph.graph.initializer}
    for node in graph.graph.node:
        if node.op_type == 'Constant' and node.attribute[0].name == 'value':
            constants[node.output[0]] = numpy_helper.to_array(node.attribute[0].t)

    # --- the activation grids: every Quantize/Dequantize pair becomes a Clip to the range of
    # its grid (the network was trained with that clipping; without it the converter would
    # calibrate everything downstream on values the network never passed on), and the grid is
    # remembered for the tensor on either side of the Clip
    by_output = {output: node for node in graph.graph.node for output in node.output}
    activation_grids = {}
    for node in list(graph.graph.node):
        if node.op_type != 'DequantizeLinear':
            continue
        quantize = by_output.get(node.input[0])
        if quantize is None or quantize.op_type != 'QuantizeLinear':
            continue
        scale, zero_point = float(constants[quantize.input[1]]), int(constants[quantize.input[2]])
        source, target = quantize.input[0], node.output[0]
        low = numpy_helper.from_array(np.array(-zero_point * scale, np.float32), f'{target}/low')
        high = numpy_helper.from_array(
            np.array((255 - zero_point) * scale, np.float32), f'{target}/high'
        )
        graph.graph.initializer.extend([low, high])
        clip = onnx.helper.make_node('Clip', [source, low.name, high.name], [target])
        position = list(graph.graph.node).index(quantize)
        graph.graph.node.remove(quantize)
        graph.graph.node.remove(node)
        graph.graph.node.insert(position, clip)
        activation_grids[source] = activation_grids[target] = (scale, zero_point)

    # --- the weight grids: the step of every output channel (BatchNorm is already folded in)
    weight_grids = {}
    for node in graph.graph.node:
        if node.op_type in ('Conv', 'Gemm') and node.input[1] in constants:
            weight = constants[node.input[1]]
            grid = _channel_grid(weight.reshape(weight.shape[0], -1).astype(np.float64))
            if grid is not None and np.abs(grid[0]).max() <= 127:
                weight_grids[node.input[1]] = grid[1].astype(np.float32)
    return graph, activation_grids, weight_grids


def convert(graph, calibration, activation_grids=None, weight_grids=None, method='minmax'):
    """ONNX Runtime's calibrated 8-bit conversion (QDQ format) of a float graph, optionally with
    grids pinned. `method`: how the ranges of the tensors that are not pinned are found:
    'minmax' (smallest and largest value seen) or 'percentile' (the 99.99 % range: a few extreme
    values do not set the grid). Returns the bytes of the converted graph."""
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self, array, batch=32):
            self.batches = iter(
                [{'spectrogram': array[i : i + batch]} for i in range(0, len(array), batch)]
            )

        def get_next(self):
            return next(self.batches, None)

    overrides = {}
    for name, (scale, zero_point) in (activation_grids or {}).items():
        overrides[name] = [
            dict(
                quant_type=QuantType.QUInt8,
                scale=np.array(scale, np.float32),
                zero_point=np.array(zero_point, np.uint8),
            )
        ]
    for name, steps in (weight_grids or {}).items():
        overrides[name] = [
            dict(
                axis=0,
                quant_type=QuantType.QInt8,
                scale=np.array(step, np.float32),
                zero_point=np.array(0, np.int8),
            )
            for step in steps
        ]
    with tempfile.TemporaryDirectory() as work:
        source, prepared, target = (
            f'{work}/float.onnx',
            f'{work}/prepared.onnx',
            f'{work}/int8.onnx',
        )
        onnx.save(graph, source)
        # no graph optimisation here: it would rename the tensors the grids are keyed by
        quant_pre_process(source, prepared, skip_symbolic_shape=True, skip_optimization=True)
        quantize_static(
            prepared, target, Reader(calibration.numpy()),
            quant_format=QuantFormat.QDQ, per_channel=True,
            activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
            calibrate_method=CalibrationMethod.Percentile if method == 'percentile' else CalibrationMethod.MinMax,
            extra_options=({'TensorQuantOverrides': overrides} if overrides else {})
            | ({'CalibPercentile': 99.99} if method == 'percentile' else {}),
        )  # fmt: skip
        with open(target, 'rb') as file:
            return file.read()


def integer_operators(graph_bytes):
    """How ONNX Runtime executes the graph: (integer operators, floating-point operators that
    do arithmetic) after its own graph optimisation."""
    import onnxruntime as ort

    with tempfile.TemporaryDirectory() as work:
        options = ort.SessionOptions()
        options.optimized_model_filepath = f'{work}/optimised.onnx'
        options.log_severity_level = 3
        ort.InferenceSession(graph_bytes, options, providers=['CPUExecutionProvider'])
        optimised = onnx.load(f'{work}/optimised.onnx')
    kinds = {}
    for node in optimised.graph.node:
        kinds[node.op_type] = kinds.get(node.op_type, 0) + 1
    integer = {
        name: count
        for name, count in kinds.items()
        if name.startswith('QLinear') or 'Integer' in name
    }
    moving = ('QuantizeLinear', 'DequantizeLinear', 'Reshape', 'Transpose', 'Concat', 'Slice', 'Shape', 'Gather',
              'Unsqueeze', 'Squeeze', 'Cast', 'Constant', 'Expand', 'Flatten', 'Identity')  # fmt: skip
    floating = {
        name: count for name, count in kinds.items() if name not in integer and name not in moving
    }
    return integer, floating, kinds.get('QuantizeLinear', 0) + kinds.get('DequantizeLinear', 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('run')
    parser.add_argument('--float-run', default='merged_190k_tags')
    parser.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    parser.add_argument('--calibration-clips', type=int, default=256)
    parser.add_argument('--write')
    parser.add_argument(
        '--float-only', action='store_true',
        help='only convert --float-run (a model trained without rounding); <run> then only names the clips',
    )  # fmt: skip
    parser.add_argument('--no-save', action='store_true')
    arguments = parser.parse_args()
    torch.set_num_threads(int(os.environ.get('STRNADI_THREADS', '4')))

    predictions = load_run_predictions(arguments.run).reset_index(drop=True)
    labels = predictions.label.map(CLASSES.index).values
    print(f'{arguments.run}: {len(predictions)} clips; reading their audio ...', flush=True)
    first = load_model(f'{WS}/runs/{arguments.run}/fold{arguments.folds[0]}/model.pt')
    spectrograms = spectrograms_of(first, clip_waveforms(predictions))

    correct, sizes, times, total, operators = {}, {}, {}, 0, {}
    random = np.random.default_rng(0)
    for fold in arguments.folds:
        held_out = np.where((predictions.cv_fold == fold).values)[0]
        training = np.where((predictions.cv_fold != fold).values)[0]
        calibration = spectrograms[
            random.choice(training, arguments.calibration_clips, replace=False)
        ]
        truth, total = labels[held_out], total + len(held_out)

        def score(name, predicted):
            correct[name] = correct.get(name, 0) + int((predicted == truth).sum())

        def score_graph(name, graph_bytes):
            logits, session = run_graph(graph_bytes, spectrograms[held_out], threads=1)
            score(name, logits.argmax(1))
            sizes[name] = len(graph_bytes)
            times.setdefault(name, []).append(time_graph(session, spectrograms[held_out]))
            if name not in operators:
                operators[name] = integer_operators(graph_bytes)

        activation_grids, weight_grids = {}, {}
        if not arguments.float_only:
            trained = load_model(f'{WS}/runs/{arguments.run}/fold{fold}/model.pt').eval()
            score('the simulation (PyTorch, as trained)', predict(trained, spectrograms[held_out]))
            graph, activation_grids, weight_grids = float_graph_and_grids(trained, spectrograms[:2])
            score_graph(
                'float graph of the trained model (weights on their grid, activations clipped as trained)',
                graph.SerializeToString(),
            )
            score_graph("8-bit, converter's own grids, min-max", convert(graph, calibration))
            score_graph(
                "8-bit, converter's own grids, percentile",
                convert(graph, calibration, method='percentile'),
            )
            score_graph(
                '8-bit, learned grids pinned, the rest min-max',
                convert(graph, calibration, activation_grids, weight_grids),
            )
            learned = convert(
                graph, calibration, activation_grids, weight_grids, method='percentile'
            )
            score_graph('8-bit, learned grids pinned, the rest percentile', learned)
            if arguments.write and fold == arguments.folds[0]:
                with open(arguments.write, 'wb') as file:
                    file.write(learned)

        plain = load_model(f'{WS}/runs/{arguments.float_run}/fold{fold}/model.pt').eval()
        score(
            f'{arguments.float_run} (trained without rounding), PyTorch',
            predict(plain, spectrograms[held_out]),
        )
        plain_graph, _, _ = float_graph_and_grids(plain, spectrograms[:2])
        converted = convert(plain_graph, calibration)
        score_graph(f"{arguments.float_run}, 8-bit, converter's own grids, min-max", converted)
        score_graph(
            f"{arguments.float_run}, 8-bit, converter's own grids, percentile",
            convert(plain_graph, calibration, method='percentile'),
        )
        if arguments.write and arguments.float_only and fold == arguments.folds[0]:
            with open(arguments.write, 'wb') as file:
                file.write(converted)
        print(f'fold {fold} done: {len(activation_grids)} activation grids and {len(weight_grids)} weight grids pinned',
              flush=True)  # fmt: skip

    lines = [
        f'# The integer graph of `{arguments.float_run if arguments.float_only else arguments.run}`',
        '',
        f'{total} held-out clips; {arguments.calibration_clips} training clips per fold for calibration; times for one '
        'window on one thread, network only (after the spectrogram).',
        '',
        '| Graph | Accuracy | File | One window | Integer operators | Floating-point operators left |',
        '|---|---|---|---|---|---|',
    ]
    results = {}
    for name, hits in correct.items():
        accuracy = 100 * hits / total
        integer, floating, _ = operators.get(name, ({}, {}, 0))
        described = ', '.join(f'{count} {kind}' for kind, count in sorted(integer.items())) or '-'
        left = ', '.join(
            f'{count} {kind}'
            for kind, count in sorted(floating.items(), key=lambda item: -item[1])[:6]
        )
        size = f'{sizes[name] / 1e3:.0f} kB' if name in sizes else ''
        duration = f'{np.median(times[name]):.1f} ms' if name in times else ''
        lines.append(
            f'| {name} | {accuracy:.2f} % | {size} | {duration} | {described if name in sizes else ""} | {left if name in sizes else ""} |'
        )
        results[name] = dict(
            accuracy=hits / total,
            bytes=sizes.get(name),
            ms=float(np.median(times[name])) if name in times else None,
        )
    text = '\n'.join(lines)
    print(text)
    if not arguments.no_save:
        path = f'{WS}/results/integer_graph_{arguments.float_run if arguments.float_only else arguments.run}'
        with open(path + '.md', 'w') as file:
            file.write(text + '\n')
        with open(path + '.json', 'w') as file:
            json.dump(results, file, indent=1)
        print(f'written: {path}.md')


if __name__ == '__main__':
    main()
