"""Checks of `serving/export_compact.py` that need no trained model and no data.

    python -m tests.check_compact_export

1. The three spectrogram fronts ('split', 'conv', 'native') give the STFT power of
   `layers/stft_power.py` on random audio.
2. A network with weights on a grid (4 bits; three values; 90 % zeros) exported compactly gives
   the outputs of the PyTorch model, and its weights are stored as packed integers.
3. A detector on the classifier's frames in front of it: the gate opens and closes, and the
   outputs agree with the two models run separately; the optional input `open` runs the
   classifier whatever the detector says.
4. The streaming graph, fed consecutive windows 0.4 s apart with its spectrogram state passed
   on, gives the outputs of the ordinary graph on the same samples.
"""

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper

from evaluation.compression import prune_smallest, round_weights, ternarise_weights
from layers.stft_power import StftPower
from model.band_tcn import BandTCN
from model.strnadnet import StrnadNet
from serving.export_compact import (
    WINDOW_SAMPLES,
    faster_nodes,
    integer_weights,
    join,
    network_graph,
    sparse_constants,
    stft_front,
)
from serving.export_onnx import Deploy


def session(model):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.log_severity_level = 3
    return ort.InferenceSession(
        model.SerializeToString(), options, providers=['CPUExecutionProvider']
    )


def check_fronts():
    wave = (torch.randn(2, WINDOW_SAMPLES) * 0.1).clamp(-1, 1)
    stft = StftPower(n_fft=1024, hop=320, bin_lo=49, bin_hi=352)
    with torch.no_grad():
        want = stft(wave / wave.abs().amax(1, keepdim=True) * 0.5)  # (B, bins, frames)
    for kind in ('split', 'conv', 'native'):
        nodes, initializers = stft_front(1024, 320, 49, 352, kind=kind)
        graph = helper.make_graph(
            nodes, 'front', [helper.make_tensor_value_info('waveform', TensorProto.FLOAT, ['batch', WINDOW_SAMPLES])],
            [helper.make_tensor_value_info('power', TensorProto.FLOAT, None)], initializers,
        )  # fmt: skip
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)], ir_version=8)
        got = session(model).run(None, {'waveform': wave.numpy()})[0]  # (B, frames, bins)
        difference = float(np.abs(got - want.numpy().transpose(0, 2, 1)).max() / want.max())
        assert got.shape == (2, 400, 303) and difference < 1e-4, (kind, got.shape, difference)
        print(f'front {kind:7s} relative difference to StftPower {difference:.1e}')


def small_classifier():
    torch.manual_seed(0)
    model = StrnadNet(
        widths=(2, 4, 8, 16), d=16, emb_dim=16, n_temporal=2, head='factorized', element_frames=True
    )
    model.train()
    with torch.no_grad():  # BatchNorm statistics other than the initial ones
        model(torch.randn(4, WINDOW_SAMPLES) * 0.1)
    return model.eval()


def check_weights():
    wave = (torch.randn(1, WINDOW_SAMPLES) * 0.1).clamp(-1, 1)
    cases = {
        '4 bits': lambda m: round_weights(m, 4),
        'three values': ternarise_weights,
        '90 % zeros, 4 bits': lambda m: round_weights(prune_smallest(m, 0.9), 4),
    }
    for name, change in cases.items():
        model = small_classifier()
        with torch.no_grad():
            change(model)
        graph, deploy = network_graph([model])
        faster_nodes(graph)
        changed, weights, stored = integer_weights(graph)
        sparse_constants(graph)
        joined = join(graph, deploy)
        got = dict(zip(deploy.output_names, session(joined).run(None, {'waveform': wave.numpy()})))
        with torch.no_grad():
            want = dict(zip(deploy.output_names, Deploy([model]).eval()(wave)))
        worst = max(float(np.abs(got[key] - want[key].numpy()).max()) for key in got)
        assert changed >= 15 and worst < 1e-3, (name, changed, worst)
        print(f'{name:20s} {changed} tensors, {8 * stored / weights:.2f} bits per weight stored, '
              f'file {len(joined.SerializeToString()) / 1e3:.0f} kB, largest output difference {worst:.1e}')  # fmt: skip


def check_gate():
    torch.manual_seed(1)
    classifier, detector = small_classifier(), BandTCN(hop=320, frame_pool=2, width=8).eval()
    classifier_graph, deploy = network_graph([classifier])
    detector_graph, _ = network_graph([detector])
    wave = (torch.randn(1, WINDOW_SAMPLES) * 0.1).clamp(-1, 1)
    with torch.no_grad():
        p_song = 1 - float(Deploy([detector]).eval()(wave)[0][0, 4])
        want = Deploy([classifier]).eval()(wave)[0].numpy()
    for threshold, opens in ((p_song - 0.01, True), (p_song + 0.01, False)):
        joined = join(copy_of(classifier_graph), deploy, copy_of(detector_graph), threshold)
        names = [output.name for output in joined.graph.output]
        got = dict(zip(names, session(joined).run(None, {'waveform': wave.numpy()})))
        assert bool(got['classified']) == opens and abs(float(got['p_song'][0]) - p_song) < 1e-4
        if opens:
            assert float(np.abs(got['probs'] - want).max()) < 1e-4
        print(
            f'gate at {threshold:.3f} (p_song {p_song:.3f}): classifier ran: {bool(got["classified"])}'
        )
        # the optional input `open` runs the classifier whatever the detector says; False is
        # what leaving it out means
        feed = {'waveform': wave.numpy()}
        forced = dict(zip(names, session(joined).run(None, {**feed, 'open': np.array(True)})))
        assert bool(forced['classified']) and float(np.abs(forced['probs'] - want).max()) < 1e-4
        assert abs(float(forced['p_song'][0]) - p_song) < 1e-4  # the detector's answer is kept
        unforced = dict(zip(names, session(joined).run(None, {**feed, 'open': np.array(False)})))
        assert bool(unforced['classified']) == opens
        assert float(np.abs(unforced['probs'] - got['probs']).max()) == 0
    print("gate opened by the input `open`: the classifier runs and p_song is still the detector's")


def check_temperature():
    """`--temperature`: the class probabilities are softmax(logits / T) of the same network."""
    wave = (torch.randn(3, WINDOW_SAMPLES) * 0.1).clamp(-1, 1)
    model = small_classifier()
    plain, deploy = network_graph([model])
    model.temperature = 1.0
    assert network_graph([model])[0].SerializeToString() == plain.SerializeToString()
    model.temperature = 0.7
    graph, deploy = network_graph([model])
    metadata = {entry.key: entry.value for entry in graph.metadata_props}
    assert float(metadata['temperature']) == 0.7
    assert 'temperature' not in {entry.key for entry in plain.metadata_props}
    faster_nodes(graph)
    integer_weights(graph)
    names = deploy.output_names
    with torch.no_grad():
        normalised = wave / wave.abs().amax(dim=1, keepdim=True).clamp_min(1e-6) * 0.5
        logits = model(normalised)['logits']
        want = torch.softmax(logits / 0.7, 1).numpy()
        as_trained = torch.softmax(logits, 1).numpy()
    for window in range(len(wave)):
        feed = {'waveform': wave[window : window + 1].numpy()}
        got = dict(zip(names, session(join(copy_of(graph), deploy)).run(None, feed)))['probs'][0]
        assert float(np.abs(got - want[window]).max()) < 1e-4
        assert got.argmax() == as_trained[window].argmax()  # the same answer, surer of it
        assert got.max() >= as_trained[window].max() - 1e-6
    print('temperature 0.7: probabilities are softmax(logits / 0.7), the same class; 1.0 leaves the graph as it was')  # fmt: skip


def copy_of(model):
    return onnx.load_from_string(model.SerializeToString())


def check_stream():
    torch.manual_seed(2)
    advance, n_windows = 12800, 6
    classifier_graph, deploy = network_graph([small_classifier()])
    ordinary = session(join(copy_of(classifier_graph), deploy))
    stream = session(join(copy_of(classifier_graph), deploy, advance=advance))
    names = [output.name for output in stream.get_outputs()]
    audio = (torch.randn(WINDOW_SAMPLES + advance * (n_windows - 1)) * 0.1).clamp(-1, 1).numpy()
    audio[30000:30400] *= (
        6  # a loud click: the peak of the window, and so its scaling, changes as it passes
    )
    state, worst = np.zeros([1, 396, 303], np.float32), 0.0
    for index in range(n_windows):
        window = audio[index * advance : index * advance + WINDOW_SAMPLES][None]
        got = dict(
            zip(
                names,
                stream.run(
                    None,
                    {'waveform': window, 'previous_power': state, 'fresh': np.array(index == 0)},
                ),
            )
        )
        want = ordinary.run(None, {'waveform': window})[0]
        state = got['power_state']
        worst = max(worst, float(np.abs(got['probs'] - want).max()))
    assert worst < 1e-4, worst
    print(
        f'streaming, {n_windows} windows {advance} samples apart: largest difference to the ordinary graph {worst:.1e}'
    )


if __name__ == '__main__':
    check_fronts()
    check_weights()
    check_gate()
    check_temperature()
    check_stream()
    print('all checks passed')
