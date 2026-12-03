"""Export a trained model (one checkpoint, or the fold ensemble of a run averaged into one graph) to ONNX and
check the exported graph against PyTorch. Replaces the legacy `convert.py` (Keras -> TFLite).

Deploy graph: waveform (B, 128000) @ 32 kHz -> probs (B, 7), emb (B, D), att (B, frames)
(`att` is the temporal attention; the service finds songs from it, serving/scan.py)
Two more outputs are appended when they apply; graphs without them are unchanged:
- `elements` (B, n_tags, frames): per-frame element tag probabilities, when every model was trained
  with `element_frames=True` (tags in the order of `losses.element_ctc.FRAME_TAGS`, 40 ms frames);
- `map` (B, 2): the place of the window on the fixed map (`losses/fixed_prototypes.py`), with
  `--fixed-map`. Only meaningful for models trained with `prototype_loss_weight > 0`.
- `atlas` (B, places): the cosine of the embedding to every place of the tree (metadata
  `atlas_places`), for a model with a tree trained in (`model/strnadnet_atlas.py`) or with
  `--tree-readout=<tree_readout.pt>`, a read-out fitted on it (`tools/fit_tree_readout.py`).
With `--temperature=T` the class probabilities are softmax(logits / T) instead of
softmax(logits): the networks are trained with label smoothing and dropout and are less sure than
they are right (93 % mean confidence at 97 % accuracy); one number fitted on held-out clips
(`tools/fit_temperature.py`, about 0.7 for every size and seed) makes the probability honest
without changing which class is the most likely. Metadata `temperature`. Without the option the
graph is unchanged.
The graph's metadata names what the service cannot know otherwise: `labels`, `outputs`, `models`
(how many were averaged; the embedding of more than one is not a usable embedding), and for
`elements` the `tags` in their order and `frame_seconds`.
- peak normalisation is inside the graph (the service sends raw decoded audio);
- every STFT runs as conv1d, so only standard ops are used.
Parity is checked twice: the export graph against the training-path model (FFT STFT), and ONNX Runtime against
the export graph. (The research exporter only checked the second; the audit asked for both.)

For phones: ONNX Runtime Mobile runs this file directly; a TFLite build can be produced from it with `onnx2tf`,
after which the same parity check must be repeated on the .tflite (not done here).

With `--split-stft` the STFT in the graph is the two-stage DFT of `layers/stft_power.py` instead
of one convolution per bin: the same numbers (to 6e-8) with about a third of the arithmetic,
and a file without the stored kernels (0.6 instead of 2.8 MB for a 34 k network). In a small
model's graph the STFT is the largest part: two thirds of the time of a TFLite build of the
34 k network. `--split-stft=frames` is the layout for such a build: untrained copies in
TFLite (XNNPACK, one thread) took 0.76 times the CPU time of the convolution form at 10 ms
frames (0.89 with plain `--split-stft`), 0.35 at 20 ms and 0.25 with one 40 ms step, where the
convolution form is 0.60 and 0.71. ONNX Runtime prefers plain `--split-stft` (0.9 times; the
frames layout gains nothing there). The default stays the convolution, which the deployed
service's graph was checked with.

With `--round-bits=N` the weights are first rounded to N bits as `serving/export_compact.py
--round-bits N` rounds them: the ordinary graph of exactly the network a compact graph holds, to
compare the two (`tests/check_serving_one_file.py`).

With `--network-only` the graph starts after the STFT: its input is `power` (B, frames, bins),
the STFT power of the peak-normalised window in the bins the model's filterbank uses, which the
service computes once for all the overlapping windows of a scan (`serving/spectrogram.py`). The
filterbank, the normalisation and the network stay in the graph. The frames are the model's own
(its `hop`, `n_fft` and the bin range `bin_lo`, `bin_hi` are in the metadata: 10 ms frames for the
classifiers, 20 ms for the detectors), so the graph gives exactly what the waveform graph gives; the check at the end compares it, fed by the service's STFT, with the trained model on the
waveform. (Feeding a detector every second frame of the classifier's STFT instead would shift its
frames by 5 ms; that moved its answer by up to 0.13 and was dropped.)

Usage: python -m serving.export_onnx <model.pt | run_dir> <out.onnx> [--fixed-map] [--network-only]
       [--split-stft[=frames]] [--tree-readout=<file>] [--round-bits=N] [--temperature=T]
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
from config import CLASSES, SR, WIN_S
from losses.element_ctc import FRAME_TAGS
from losses.fixed_prototypes import MAP_ANCHORS, fixed_prototypes
from serving.spectrogram import windows_power
from training.checkpoint import load_model, run_checkpoints, export_mode


class Deploy(nn.Module):
    """The fold models averaged into one graph.

    Args:
        models: the trained models.
        fixed_map: True adds the output `map`, the place of the window on the fixed map (the same
            read-out as `losses.fixed_prototypes.map_coordinates`, per model, then averaged).
        network_only: True makes the input the STFT power of the normalised window, (B, frames,
            bins) at the models' hop and in their filterbank's bins, instead of the waveform.
    """

    def __init__(self, models, fixed_map=False, network_only=False):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.network_only = network_only
        first = models[0].frontend.stft  # a single-resolution front-end
        self.n_fft, self.hop, self.bins = first.n_fft, first.hop, (first.bin_lo, first.bin_hi)
        self.window = first.window  # samples of audio in one frame (`layers/stft_power.py`)
        for model in models:  # one STFT has to serve them all
            stft = model.frontend.stft
            same = (stft.n_fft, stft.hop, stft.bin_lo, stft.bin_hi, stft.window) == (
                self.n_fft,
                self.hop,
                *self.bins,
                self.window,
            )
            assert same or not network_only, 'the models do not share one STFT'
        self.has_elements = all(getattr(m, 'element_head', None) is not None for m in models)
        # a tree: a read-out fitted on the model and attached as `model.tree_readout`
        # (`model/tree_readout.py`), or one trained into its embedding (`model/strnadnet_atlas.py`)
        self.tree = None
        if len(models) == 1:
            own = models[0] if hasattr(models[0], 'atlas') else None
            self.tree = getattr(models[0], 'tree_readout', own)
        # the temperature of the class probabilities: an attribute put on the models
        # (`--temperature`), 1 when there is none
        temperatures = {float(getattr(m, 'temperature', 1.0)) for m in models}
        assert len(temperatures) == 1, 'the models have different temperatures'
        self.temperature = temperatures.pop()
        self.fixed_map = fixed_map
        if fixed_map:
            emb_dim = {m.emb[0].out_features for m in models}
            assert len(emb_dim) == 1, 'the fixed map needs models with one embedding size'
            self.register_buffer('prototypes', fixed_prototypes(emb_dim.pop()))  # (classes, D)
            anchors = torch.tensor([MAP_ANCHORS[name] for name in CLASSES], dtype=torch.float32)
            self.register_buffer('anchors', anchors)  # (classes, 2)

    @property
    def output_names(self):
        names = ['probs', 'emb', 'att']
        if self.has_elements:
            names.append('elements')
        if self.fixed_map:
            names.append('map')
        if self.tree is not None:
            names.append('atlas')
        return names

    @staticmethod
    def spectrogram(model, power):
        """The model's own front-end from the STFT power on: its filterbank and its
        normalisation. `power` is (B, frames, bins), the order the service computes it in; the
        filterbank is applied in that order (`fb @ power` with the axes swapped), so that the
        large array is never transposed, only the bands."""
        frontend = model.frontend
        bands = torch.matmul(power, frontend.bank.fb.T).transpose(1, 2)  # (B, bands, frames)
        return frontend.norm(bands)

    def forward(self, wave):
        if not self.network_only:
            wave = wave / wave.abs().amax(dim=1, keepdim=True).clamp_min(1e-6) * 0.5
        probs, emb, att, elements, place = 0, 0, 0, 0, 0
        for m in self.models:
            out = m(self.spectrogram(m, wave) if self.network_only else wave)
            logits = out['logits']
            if self.temperature != 1.0:  # honest probabilities (`tools/fit_temperature.py`)
                logits = logits / self.temperature
            probs = probs + torch.softmax(logits, 1)
            emb = emb + out['emb']
            att = att + out['att']  # temporal attention: where in the window the model looks
            if self.has_elements:
                elements = elements + torch.softmax(out['element_logits'], 1)
            if self.fixed_map:
                unit = out['emb'] / out['emb'].norm(dim=1, keepdim=True).clamp_min(1e-6)
                place = place + (unit @ self.prototypes.T).clamp_min(0) @ self.anchors
        n = len(self.models)
        outputs = [probs / n, emb / n, att / n]
        if self.has_elements:
            outputs.append(elements / n)
        if self.fixed_map:
            outputs.append(place / n)
        if self.tree is not None:  # cosine of the embedding to every place of the tree
            mapped = self.tree.map(outputs[1]) if hasattr(self.tree, 'map') else outputs[1]
            unit = mapped / mapped.norm(dim=1, keepdim=True).clamp_min(1e-6)
            outputs.append(unit @ self.tree.atlas_directions().T)
        return tuple(outputs)


def main():
    arguments = [argument for argument in sys.argv[1:] if not argument.startswith('--')]
    spec, out_path = arguments[0], arguments[1]
    network_only = '--network-only' in sys.argv
    stft_form = (
        'split_frames'
        if '--split-stft=frames' in sys.argv
        else 'split'
        if '--split-stft' in sys.argv
        else 'conv'
    )
    torch.set_num_threads(int(os.environ.get('THREADS', 2)))
    models = [load_model(p) for p in run_checkpoints(spec)]
    for option in sys.argv:
        if option.startswith('--tree-readout='):
            assert len(models) == 1, 'a tree read-out belongs to one model'
            models[0].tree_readout = load_model(option.split('=', 1)[1])
    for option in sys.argv:
        if option.startswith('--temperature='):
            for model in models:
                model.temperature = float(option.split('=', 1)[1])
    for option in sys.argv:
        if option.startswith('--round-bits='):  # the weights `serving/export_compact.py` stores
            from evaluation.compression import round_weights
            from layers.compressed_weight import bake_weights

            bits = int(option.split('=', 1)[1])
            models = [round_weights(bake_weights(model), bits) for model in models]
    dep = Deploy(models, fixed_map='--fixed-map' in sys.argv).eval()
    window_samples = int(WIN_S * SR)

    def graph_input(wave):
        """What the exported graph is fed for these windows."""
        if not network_only:
            return wave
        starts = [index * window_samples for index in range(len(wave))]
        power = windows_power(
            wave.numpy().reshape(-1), starts, window_samples, dep.n_fft, dep.hop, dep.bins
        )
        return torch.from_numpy(power)

    x = torch.randn(2, window_samples) * 0.1
    with torch.no_grad():
        ref_fft = dep(x)  # the trained model on the waveform, training-path STFT
        if network_only:
            dep.network_only = True
        else:
            export_mode(dep, True, dft=stft_form)
        ref = dep(graph_input(x))
    d_path = float((ref_fft[0] - ref[0]).abs().max())
    print(
        'trained model on the waveform vs '
        + ("the network on the service's STFT" if network_only else f'export ({stft_form}) path')
        + ', max |dp|:',
        d_path,
    )
    input_name = 'power' if network_only else 'waveform'
    torch.onnx.export(
        dep,
        (graph_input(x),),
        out_path,
        input_names=[input_name],
        output_names=dep.output_names,
        dynamic_axes={name: {0: 'batch'} for name in [input_name] + dep.output_names},
        opset_version=17,
        dynamo=False,
    )
    import onnx
    import onnxruntime as ort

    metadata = {
        'labels': ','.join(CLASSES),
        'outputs': ','.join(dep.output_names),
        'models': str(len(models)),
        'input': input_name,
    }
    if network_only:
        metadata.update(
            n_fft=str(dep.n_fft),
            hop=str(dep.hop),
            bin_lo=str(dep.bins[0]),
            bin_hi=str(dep.bins[1]),
            window_samples=str(window_samples),
            frame_samples=str(dep.window),  # samples of audio in one frame (n_fft unless longer)
        )
    if dep.tree is not None:
        metadata.update(atlas_places=','.join(dep.tree.place_names))
    if dep.temperature != 1.0:
        metadata.update(temperature=repr(dep.temperature))
    if dep.has_elements:
        frames = ref[dep.output_names.index('elements')].shape[-1]
        metadata.update(tags=','.join(FRAME_TAGS), frame_seconds=repr(WIN_S / frames))
    graph = onnx.load(out_path)
    for key, value in metadata.items():
        entry = graph.metadata_props.add()
        entry.key, entry.value = key, value
    onnx.save(graph, out_path)

    sess = ort.InferenceSession(out_path, providers=['CPUExecutionProvider'])
    # a batch size other than the traced one: catches baked-in shapes
    x5 = torch.randn(5, window_samples) * 0.1
    with torch.no_grad():
        ref = dep(graph_input(x5))
    got = sess.run(None, {input_name: graph_input(x5).numpy()})
    # every output is compared, not only the class probabilities
    d = max(float(np.abs(g - r.numpy()).max()) for g, r in zip(got, ref))
    print(
        f'input {input_name}; outputs {dep.output_names}; '
        f'ONNX Runtime vs PyTorch, max |dp|: {d:.2e}; size {os.path.getsize(out_path) / 1e6:.1f} MB; '
        f'params {sum(p.numel() for p in dep.parameters()) / 1e6:.2f} M'
    )
    assert d < 1e-3 and d_path < 1e-3, 'exported graph does not match the trained model'


if __name__ == '__main__':
    main()
