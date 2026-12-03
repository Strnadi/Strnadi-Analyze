"""Checks of `serving/export_tflite.py` that need no trained model and no data.

    python -m tests.check_tflite_export

Needs PyTorch, onnx2tf, TensorFlow and ai-edge-litert in one environment (they do share one:
torch 2.15, tensorflow 2.22, onnx2tf 2.6 at the time of writing). Small untrained networks go
through the whole path, checkpoint -> network-only ONNX -> TFLite, and every entry point of the
result is compared with the PyTorch models (`tests/check_tflite.py::check_bundle`):

1. a classifier with element tags, a tree read-out and a temperature on its class probabilities
   behind a detector on its frames, with the reuse of frames between windows: `classify`,
   `spectrogram`, `spectrogram_next`, `detect`, `classify_spectrogram` in one file;
2. a classifier with one time step of 40 ms, whose frame (2,048 samples) is longer than its DFT:
   the folded frame of `layers/stft_power.py`, written again with tf.signal.

Each also has to give finite answers, and PyTorch's class, for digital silence, a single click,
near-silence and a half-silent window.

The audio is noise with tones switched on and off, so that the windows differ and consecutive
windows of the "recording" share most of their frames.
"""

import json
import os
import tempfile

import numpy as np
import torch

from model.band_tcn import BandTCN
from model.strnadnet import StrnadNet
from model.tree_readout import TreeReadout
from serving import export_tflite
from tests.check_tflite import check_bundle
from training.checkpoint import save_model

SAMPLES = 128000
SMALL = {'widths': (4, 8, 8, 16), 'd': 16, 'emb_dim': 16, 'n_temporal': 1, 'separable': True,
         'fold_profiles': 2, 'head': 'factorized', 'element_frames': True}  # fmt: skip


def sounds(n_seconds, seed=0):
    """Noise with a few tones that start and stop: (samples,) at 32 kHz."""
    generator = np.random.default_rng(seed)
    n = int(n_seconds * 32000)
    time = np.arange(n) / 32000
    audio = generator.normal(0, 0.02, n)
    for _ in range(int(3 * n_seconds)):
        start, length = generator.uniform(0, n_seconds), generator.uniform(0.05, 0.6)
        on = (time >= start) & (time < start + length)
        audio += (
            on
            * generator.uniform(0.02, 0.3)
            * np.sin(2 * np.pi * generator.uniform(2e3, 9e3) * time)
        )
    return audio.astype(np.float32)


def settled(model):
    """The model in eval mode with batch-norm statistics of ordinary size."""
    torch.manual_seed(0)
    model.train()
    with torch.no_grad():
        for seed in range(3):
            model(torch.from_numpy(np.stack([sounds(4, 10 * seed + i) for i in range(4)])))
    return model.eval()


def saved(model, folder, name):
    path = os.path.join(folder, name)
    save_model(path, model.state_dict(), model, 0)
    return path


def export(folder, name, classifier, readout=None, detector=None, advance=0.4, temperature=1.0):
    """Checkpoints -> the TFLite build in `folder`; returns the path of the .tflite file."""
    with tempfile.TemporaryDirectory() as graphs:
        classifier_graph = export_tflite.network_only_graph(
            classifier, graphs, readout, temperature
        )
        detector_graph = detector and export_tflite.network_only_graph(detector, graphs)
        module, signatures, manifest = export_tflite.build(
            classifier_graph, detector_graph, advance
        )
    out = os.path.join(folder, name)
    export_tflite.write(module, signatures, manifest, out)
    return out


def main():
    waves = np.stack([sounds(4, seed) for seed in range(6)])
    recording = sounds(12, 99)
    with tempfile.TemporaryDirectory() as folder:
        torch.manual_seed(0)
        classifier = saved(settled(StrnadNet(**SMALL)), folder, 'classifier.pt')
        readout = saved(TreeReadout(16).eval(), folder, 'readout.pt')
        detector = saved(settled(BandTCN(hop=320, frame_pool=2, width=8)), folder, 'detector.pt')

        print('== 1. classifier with tags and a tree behind a detector, frames reused')
        path = export(folder, 'bundle.tflite', classifier, readout, detector, temperature=0.7)
        with open(os.path.splitext(path)[0] + '.json') as file:
            assert json.load(file)['temperature'] == 0.7
        assert check_bundle(classifier, path, waves, None, detector, readout, recording)

        print('== 2. one time step of 40 ms: a frame longer than the DFT')
        one_step = StrnadNet(
            frontend={'hop': 1280, 'window': 2048}, stem_stride=(2, 1), time_strides=(1, 1, 1, 1), **SMALL
        )  # fmt: skip
        classifier = saved(settled(one_step), folder, 'one_step.pt')
        path = export(folder, 'one_step.tflite', classifier)
        assert check_bundle(classifier, path, waves, recording=recording)
    print('all checks passed')


if __name__ == '__main__':
    main()
