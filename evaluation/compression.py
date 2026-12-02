"""What a trained model loses when it is made smaller WITHOUT any further training: fewer bits per
weight, 16-bit and 8-bit graphs, and weights set to zero.

    python -m evaluation.compression <run> [--folds 0 1 2 3 4] [--no-save] [--work-dir DIR]

Every fold model of the run is changed and scored on the clips of its own held-out fold, so every
number is comparable with the run's cross-validated accuracy (the first row reproduces it: if it
does not, nothing below it can be trusted and the tool stops).

- **Weights only, in PyTorch.** Every convolution and linear weight rounded to 8 / 6 / 4 / 3 / 2
  bits (symmetric, one scale per output channel) and to three values {-a, 0, +a} per channel
  (ternary weight networks: threshold 0.7 x mean |w|). Activations stay in floating point. This is
  the "before training" number of quantisation-aware and ternary training
  (`model/strnadnet_compressed.py`).
- **Graphs, in ONNX Runtime.** The network (spectrogram -> outputs) as exported, converted to
  float16, to 8-bit integers with ranges found at run time ("dynamic") and to 8-bit integers with
  ranges calibrated on clips of another fold ("static", per channel, QDQ format). The spectrogram
  front-end stays in floating point: a power spectrogram spans ten orders of magnitude before its
  logarithm and cannot be held in 8 bits. File size and single-thread time per window are
  reported for each graph (times on a shared machine are rough).
- **Sparsity.** The smallest weights of all convolution and linear layers together set to zero
  ("global magnitude pruning", one shot), at 30-95 %. The lottery-ticket experiment
  (`tools/lottery_ticket.py`) prunes in rounds and retrains; this is its round-zero baseline.

Writes `results/compression_<run>.json` and `.md`.
"""

import argparse
import copy
import io
import json
import os
import shutil
import tempfile
import time

import numpy as np
import torch
import torch.nn as nn

from config import CLASSES, WS
from evaluation.report import load_run_predictions
from training.checkpoint import export_mode, load_model
from training.data import load_seg
from training.inference import peak_normalize

SPARSITIES = (0.3, 0.5, 0.7, 0.8, 0.9, 0.95)
WEIGHT_BITS = (8, 6, 4, 3, 2)


# ---------------------------------------------------------------------------------- the clips
def clip_waveforms(predictions):
    """The evaluation window of every clip (the centre 4 s, peak-normalised): (N, 128000)."""
    waves = np.zeros((len(predictions), 128000), np.float32)
    for row, clip in enumerate(predictions.itertuples()):
        slack = (clip.t1 - clip.t0) - 4.0
        start = clip.t0 + max(slack, 0) / 2
        waves[row] = peak_normalize(load_seg(clip.npy, start, start + 4.0, 128000)[None])[0]
    return waves


@torch.no_grad()
def spectrograms_of(model, waves, batch=64):
    parts = [
        model.frontend(torch.from_numpy(waves[i : i + batch])) for i in range(0, len(waves), batch)
    ]
    return torch.cat(parts)


@torch.no_grad()
def predict(model, spectrograms, batch=64):
    model.eval()
    parts = [
        model(spectrograms[i : i + batch])['logits'] for i in range(0, len(spectrograms), batch)
    ]
    return torch.cat(parts).argmax(1).numpy()


# ------------------------------------------------------------------- changes to the weights
def weight_modules(model):
    """Every convolution and linear layer after the front-end (the front-end has no learned
    weights; its STFT and filterbank are left alone)."""
    return [
        module
        for name, module in model.named_modules()
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Linear)) and not name.startswith('frontend')
    ]


def _per_channel(weight):
    return weight.reshape(weight.shape[0], -1)


@torch.no_grad()
def round_weights(model, bits):
    """Symmetric uniform rounding with one scale per output channel."""
    levels = 2 ** (bits - 1) - 1
    for module in weight_modules(model):
        flat = _per_channel(module.weight)
        scale = flat.abs().amax(1, keepdim=True).clamp_min(1e-12) / levels
        module.weight.copy_(
            (torch.round(flat / scale).clamp(-levels, levels) * scale).view_as(module.weight)
        )
    return model


@torch.no_grad()
def ternarise_weights(model):
    """Ternary weight networks (Li, Zhang, Liu 2016): per output channel, weights below 0.7 x the
    mean magnitude become 0, the others +-a with a = the mean magnitude of those kept."""
    for module in weight_modules(model):
        flat = _per_channel(module.weight)
        threshold = 0.7 * flat.abs().mean(1, keepdim=True)
        kept = (flat.abs() > threshold).float()
        scale = (flat.abs() * kept).sum(1, keepdim=True) / kept.sum(1, keepdim=True).clamp_min(1)
        module.weight.copy_((torch.sign(flat) * kept * scale).view_as(module.weight))
    return model


@torch.no_grad()
def prune_smallest(model, sparsity):
    """Set the `sparsity` share of smallest-magnitude weights, over all layers together, to 0."""
    modules = weight_modules(model)
    magnitudes = torch.cat([module.weight.abs().flatten() for module in modules])
    threshold = torch.quantile(magnitudes, sparsity) if sparsity > 0 else -1.0
    for module in modules:
        module.weight.mul_((module.weight.abs() > threshold).float())
    return model


def weight_count(model):
    return sum(module.weight.numel() for module in weight_modules(model))


# ------------------------------------------------------------------------------- ONNX graphs
class Network(nn.Module):
    """Spectrogram -> log-probabilities (the front-end is not part of the quantised graph)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, spectrogram):
        return self.model(spectrogram)['logits']


def export_network(model, example):
    buffer = io.BytesIO()
    network = export_mode(Network(copy.deepcopy(model)).eval(), True)
    torch.onnx.export(
        network, (example,), buffer, input_names=['spectrogram'], output_names=['logits'],
        dynamic_axes={'spectrogram': {0: 'batch'}, 'logits': {0: 'batch'}}, opset_version=17,
        dynamo=False,
    )  # fmt: skip
    return buffer.getvalue()


def run_graph(graph, spectrograms, batch=64, threads=0):
    import onnxruntime as ort

    options = ort.SessionOptions()
    if threads:
        options.intra_op_num_threads = options.inter_op_num_threads = threads
    session = ort.InferenceSession(graph, options, providers=['CPUExecutionProvider'])
    array = spectrograms.numpy()
    parts = [
        session.run(None, {'spectrogram': array[i : i + batch]})[0]
        for i in range(0, len(array), batch)
    ]
    return np.concatenate(parts), session


def time_graph(session, spectrograms, repeats=30):
    one = spectrograms[:1].numpy()
    for _ in range(3):
        session.run(None, {'spectrogram': one})
    started = time.perf_counter()
    for _ in range(repeats):
        session.run(None, {'spectrogram': one})
    return (time.perf_counter() - started) / repeats * 1000


def graph_variants(fp32_bytes, calibration, work_dir):
    """{name: graph bytes} for float32, float16, dynamic and static 8-bit."""
    import onnx
    from onnxconverter_common import float16
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_dynamic,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    source, prepared = f'{work_dir}/fp32.onnx', f'{work_dir}/prepared.onnx'
    with open(source, 'wb') as file:
        file.write(fp32_bytes)
    variants = {'float32': fp32_bytes}

    half = float16.convert_float_to_float16(onnx.load(source), keep_io_types=True)
    # the converter leaves `Cast(to=float32)` nodes inside the graph (the frequency-coordinate
    # channel has some) although their outputs are now float16: retarget all but the output casts
    graph_outputs = {output.name for output in half.graph.output}
    for node in half.graph.node:
        if node.op_type == 'Cast' and node.output[0] not in graph_outputs:
            for attribute in node.attribute:
                if attribute.name == 'to' and attribute.i == onnx.TensorProto.FLOAT:
                    attribute.i = onnx.TensorProto.FLOAT16
    variants['float16'] = half.SerializeToString()

    quant_pre_process(source, prepared, skip_symbolic_shape=True)
    quantize_dynamic(prepared, f'{work_dir}/dynamic.onnx', weight_type=QuantType.QInt8)
    with open(f'{work_dir}/dynamic.onnx', 'rb') as file:
        variants['int8, dynamic ranges'] = file.read()

    class Reader(CalibrationDataReader):
        def __init__(self, array, batch=32):
            self.batches = iter(
                [{'spectrogram': array[i : i + batch]} for i in range(0, len(array), batch)]
            )

        def get_next(self):
            return next(self.batches, None)

    quantize_static(
        prepared, f'{work_dir}/static.onnx', Reader(calibration.numpy()),
        quant_format=QuantFormat.QDQ, per_channel=True,
        activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
    )  # fmt: skip
    with open(f'{work_dir}/static.onnx', 'rb') as file:
        variants['int8, calibrated (static)'] = file.read()
    return variants


# ---------------------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('run')
    parser.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    parser.add_argument('--calibration-clips', type=int, default=256)
    parser.add_argument(
        '--work-dir', help='where the quantiser writes its files (removed afterwards)'
    )
    parser.add_argument('--no-save', action='store_true')
    arguments = parser.parse_args()
    torch.set_num_threads(int(os.environ.get('STRNADI_THREADS', 4)))

    predictions = load_run_predictions(arguments.run).reset_index(drop=True)
    labels = predictions.label.map(CLASSES.index).values
    stored = predictions.predicted.map(CLASSES.index).values
    run_dir = f'{WS}/runs/{arguments.run}'
    print(f'{arguments.run}: {len(predictions)} clips; reading their audio ...', flush=True)
    waves = clip_waveforms(predictions)
    first_model = load_model(f'{run_dir}/fold{arguments.folds[0]}/model.pt')
    spectrograms = spectrograms_of(first_model, waves)  # the front-end is the same in every fold
    del waves

    correct, total = {}, 0
    sizes, times = {}, {}
    work_dir = arguments.work_dir or tempfile.mkdtemp(prefix='strnadi_compression_')
    os.makedirs(work_dir, exist_ok=True)
    try:
        for fold in arguments.folds:
            model = load_model(f'{run_dir}/fold{fold}/model.pt').eval()
            mine = np.where((predictions.cv_fold == fold).values)[0]
            others = np.where((predictions.cv_fold == (fold + 1) % 5).values)[
                0
            ]  # training clips of this fold
            held_out, truth = spectrograms[mine], labels[mine]
            total += len(mine)

            def score(name, predicted):
                correct[name] = correct.get(name, 0) + int((predicted == truth).sum())

            reference = predict(model, held_out)
            agreement = float((reference == stored[mine]).mean())
            assert agreement > 0.995, (
                f'fold {fold}: the reloaded model disagrees with the stored predictions ({agreement:.4f})'
            )
            score('trained model (float32, PyTorch)', reference)

            for bits in WEIGHT_BITS:
                score(
                    f'weights rounded to {bits} bits',
                    predict(round_weights(copy.deepcopy(model), bits), held_out),
                )
            score(
                'weights ternary {-a, 0, +a}',
                predict(ternarise_weights(copy.deepcopy(model)), held_out),
            )
            for sparsity in SPARSITIES:
                pruned = prune_smallest(copy.deepcopy(model), sparsity)
                score(f'{sparsity:.0%} of the weights set to zero', predict(pruned, held_out))

            random = np.random.default_rng(fold)
            calibration = spectrograms[
                random.choice(others, min(arguments.calibration_clips, len(others)), replace=False)
            ]
            for name, graph in graph_variants(
                export_network(model, held_out[:2]), calibration, work_dir
            ).items():
                logits, session = run_graph(graph, held_out)
                score(f'graph: {name}', logits.argmax(1))
                sizes.setdefault(name, []).append(len(graph) / 1e6)
                single = run_graph(graph, held_out[:1], threads=1)[1]
                times.setdefault(name, []).append(time_graph(single, held_out))
            print(f'fold {fold} done ({len(mine)} clips)', flush=True)
    finally:
        if not arguments.work_dir:
            shutil.rmtree(work_dir, ignore_errors=True)

    weights = weight_count(first_model)
    lines = [
        f'# Compression without retraining: `{arguments.run}`',
        '',
        f'{total} held-out clips, every clip scored by the fold model that never saw its recording. '
        f'The network has {weights:,} convolution and linear weights.',
        '',
        '| Variant | Accuracy (%) | Errors | Change (points) |',
        '|---|---|---|---|',
    ]
    base = correct['trained model (float32, PyTorch)']
    for name, hits in correct.items():
        lines.append(
            f'| {name} | {100 * hits / total:.2f} | {total - hits} | {100 * (hits - base) / total:+.2f} |'
        )
    lines += ['', '| Graph (network only) | File (MB) | ms per window, 1 thread |', '|---|---|---|']
    for name in sizes:
        lines.append(f'| {name} | {np.mean(sizes[name]):.2f} | {np.median(times[name]):.1f} |')
    report = '\n'.join(lines)
    print(report)
    if not arguments.no_save:
        with open(f'{WS}/results/compression_{arguments.run}.md', 'w') as file:
            file.write(report + '\n')
        with open(f'{WS}/results/compression_{arguments.run}.json', 'w') as file:
            json.dump(
                dict(
                    run=arguments.run, clips=total, correct=correct, file_mb=sizes, window_ms=times
                ),
                file,
                indent=1,
            )
        print(f'written: {WS}/results/compression_{arguments.run}.md and .json')


if __name__ == '__main__':
    main()
