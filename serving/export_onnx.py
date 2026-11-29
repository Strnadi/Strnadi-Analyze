"""Export a trained model (one checkpoint, or the fold ensemble of a run averaged into one graph) to ONNX and
check the exported graph against PyTorch. Replaces the legacy `convert.py` (Keras -> TFLite).

Deploy graph: waveform (B, 128000) @ 32 kHz -> probs (B, 7), emb (B, D), att (B, frames)
(`att` is the temporal attention; the service finds songs from it, serving/scan.py)
Two more outputs are appended when they apply; graphs without them are unchanged:
- `elements` (B, n_tags, frames): per-frame element tag probabilities, when every model was trained
  with `element_frames=True` (tags in the order of `losses.element_ctc.FRAME_TAGS`, 40 ms frames);
- `map` (B, 2): the place of the window on the fixed map (`losses/fixed_prototypes.py`), with
  `--fixed-map`. Only meaningful for models trained with `prototype_loss_weight > 0`.
The graph's metadata names what the service cannot know otherwise: `labels`, `outputs`, `models`
(how many were averaged; the embedding of more than one is not a usable embedding), and for
`elements` the `tags` in their order and `frame_seconds`.
- peak normalisation is inside the graph (the service sends raw decoded audio);
- every STFT runs as conv1d, so only standard ops are used.
Parity is checked twice: the export graph against the training-path model (FFT STFT), and ONNX Runtime against
the export graph. (The research exporter only checked the second; the audit asked for both.)

For phones: ONNX Runtime Mobile runs this file directly; a TFLite build can be produced from it with `onnx2tf`,
after which the same parity check must be repeated on the .tflite (not done here).

Usage: python -m serving.export_onnx <model.pt | run_dir> <out.onnx> [--fixed-map]
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
from config import CLASSES, WIN_S
from losses.element_ctc import FRAME_TAGS
from losses.fixed_prototypes import MAP_ANCHORS, fixed_prototypes
from training.checkpoint import load_model, run_checkpoints, export_mode


class Deploy(nn.Module):
    """The fold models averaged into one graph.

    Args:
        models: the trained models.
        fixed_map: True adds the output `map`, the place of the window on the fixed map (the same
            read-out as `losses.fixed_prototypes.map_coordinates`, per model, then averaged).
    """

    def __init__(self, models, fixed_map=False):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.has_elements = all(getattr(m, 'element_head', None) is not None for m in models)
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
        return names

    def forward(self, wave):
        wave = wave / wave.abs().amax(dim=1, keepdim=True).clamp_min(1e-6) * 0.5
        probs, emb, att, elements, place = 0, 0, 0, 0, 0
        for m in self.models:
            out = m(wave)
            probs = probs + torch.softmax(out['logits'], 1)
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
        return tuple(outputs)


def main():
    arguments = [argument for argument in sys.argv[1:] if not argument.startswith('--')]
    spec, out_path = arguments[0], arguments[1]
    torch.set_num_threads(int(os.environ.get('THREADS', 2)))
    models = [load_model(p) for p in run_checkpoints(spec)]
    dep = Deploy(models, fixed_map='--fixed-map' in sys.argv).eval()
    x = torch.randn(2, 128000) * 0.1
    with torch.no_grad():
        ref_fft = dep(x)
        export_mode(dep, True)
        ref = dep(x)
    d_path = float((ref_fft[0] - ref[0]).abs().max())
    print('FFT path vs export (conv) path, max |dp|:', d_path)
    torch.onnx.export(
        dep,
        (x,),
        out_path,
        input_names=['waveform'],
        output_names=dep.output_names,
        dynamic_axes={name: {0: 'batch'} for name in ['waveform'] + dep.output_names},
        opset_version=17,
        dynamo=False,
    )
    import onnx
    import onnxruntime as ort

    metadata = {
        'labels': ','.join(CLASSES),
        'outputs': ','.join(dep.output_names),
        'models': str(len(models)),
    }
    if dep.has_elements:
        frames = ref[dep.output_names.index('elements')].shape[-1]
        metadata.update(tags=','.join(FRAME_TAGS), frame_seconds=repr(WIN_S / frames))
    graph = onnx.load(out_path)
    for key, value in metadata.items():
        entry = graph.metadata_props.add()
        entry.key, entry.value = key, value
    onnx.save(graph, out_path)

    sess = ort.InferenceSession(out_path, providers=['CPUExecutionProvider'])
    x5 = (
        torch.randn(5, 128000) * 0.1
    )  # a batch size other than the traced one: catches baked-in shapes
    with torch.no_grad():
        ref = dep(x5)
    got = sess.run(None, {'waveform': x5.numpy()})
    # every output is compared, not only the class probabilities
    d = max(float(np.abs(g - r.numpy()).max()) for g, r in zip(got, ref))
    print(
        f'outputs {dep.output_names}; '
        f'ONNX Runtime vs PyTorch, max |dp|: {d:.2e}; size {os.path.getsize(out_path) / 1e6:.1f} MB; '
        f'params {sum(p.numel() for p in dep.parameters()) / 1e6:.2f} M'
    )
    assert d < 1e-3 and d_path < 1e-3, 'exported graph does not match the trained model'


if __name__ == '__main__':
    main()
