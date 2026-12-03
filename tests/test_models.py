"""Smoke tests: every layer variant and every model builds and runs a forward/backward pass on random audio.

    python -m tests.test_models            (or: pytest tests/)

No data and no network needed: pretrained weights are switched off; models that need an external download
(Perch torch port, EfficientAT) are only tested in their offline (`precomputed`) form or skipped.
"""

import numpy as np
import torch

from model import build_model, count_params
from layers.registry import build_frontend

torch.manual_seed(0)
WAVE = torch.randn(2, 128000) * 0.1


def test_frontends():
    for kw in [
        dict(),
        dict(norm='percentile'),
        dict(norm='meanstd'),
        dict(norm='pcen'),
        dict(norm='magma'),
        dict(norm='delta'),
        dict(bank='linear', n_bins=192, fmin=2000, fmax=9500, n_fft=2048),
        dict(n_fft=[512, 1024, 4096], norm='percentile'),
    ]:
        fe = build_frontend(**kw)
        s = fe(WAVE)
        assert s.shape == (2, fe.out_channels, fe.n_bins, 400) and torch.isfinite(s).all(), kw


def test_stft_paths_agree():
    fe = build_frontend()
    a = fe(WAVE)
    fe.stft.use_fft = False
    b = fe(WAVE)
    assert (a - b).abs().max() < 1e-3, float((a - b).abs().max())
    for form in ('split', 'split_frames'):  # the two-stage DFT of the export, both layouts
        fe.stft.dft = form
        c = fe(WAVE)
        assert (a - c).abs().max() < 1e-4, (form, float((a - c).abs().max()))


def test_long_window_stft():
    """A frame longer than the DFT (`StftPower(window=...)`, for a hop longer than n_fft): both
    paths agree, and the bins are every second bin of the DFT of the whole frame."""
    from layers.stft_power import StftPower

    long_window = StftPower(1024, 1280, 48, 351, window=2048)
    power = long_window(WAVE)
    assert power.shape == (2, 303, 100)
    long_window.use_fft = False
    assert (long_window(WAVE) - power).abs().max() < 1e-3 * power.abs().max()
    for form in ('split', 'split_frames'):
        long_window.dft = form
        assert (long_window(WAVE) - power).abs().max() < 1e-5 * power.abs().max(), form
    whole_frame = StftPower(2048, 1280, 96, 702)(WAVE)[:, ::2]
    assert (whole_frame - power).abs().max() < 1e-5 * power.abs().max()

    # one time step from the spectrogram to the outputs: 100 frames everywhere
    from model.strnadnet import StrnadNet

    model = StrnadNet(
        frontend={'hop': 1280, 'window': 2048}, stem_stride=(2, 1), time_strides=(1, 1, 1, 1),
        separable=True, fold_profiles=2, **SMALL,
    )  # fmt: skip
    assert model.frontend(WAVE).shape == (2, 1, 128, 100)
    assert model.train()(WAVE)['frames'].shape == (2, 32, 100)


def test_mel_matches_librosa():
    try:
        import librosa
    except ImportError:
        return
    from layers.mel_filterbank import mel_weights

    ref = librosa.filters.mel(
        sr=32000, n_fft=1024, n_mels=128, fmin=1500, fmax=11000, htk=True, norm='slaney'
    )
    assert np.abs(ref - mel_weights(32000, 1024, 128, 1500, 11000)).max() < 1e-6


def test_spec_augment_and_mixstyle():
    from layers.spec_augment import SpecAugment
    from layers.freq_mixstyle import FreqMixStyle

    s = build_frontend()(WAVE)
    for layer in (SpecAugment(), SpecAugment(fill='min'), FreqMixStyle(p=1.0)):
        layer.train()
        out = layer(s)
        assert out.shape == s.shape and torch.isfinite(out).all()
        layer.eval()
        assert torch.equal(layer(s), s)


WAVE_MODELS = {
    'strnadnet': {},
    'strnadnet_factorized': ('strnadnet', dict(head='factorized')),
    'strnadnet_cosine': ('strnadnet', dict(head='cosine', head_kw=dict(k=2))),
    'strnadnet_gru': ('strnadnet', dict(temporal='gru')),
    'strnadnet_attn': ('strnadnet', dict(temporal='attn')),
    'strnadnet_dw': ('strnadnet', dict(dw=True)),
    'strnadnet_pcen_linear': (
        'strnadnet',
        dict(
            frontend=dict(bank='linear', norm='pcen', n_bins=128, fmin=2000, fmax=9500, n_fft=2048)
        ),
    ),
    'strnadnet_tonal': {},
    'strnadnet_measure': {},
    'timm_temporal': dict(backbone='mobilenetv3_small_050', pretrained=False),
    'patch_transformer': {},
    'contour_tcn': {},
    'contour_ridge': (
        'contour_tcn',
        dict(
            features='ridge',
            frontend=dict(
                bank='linear', norm='percentile', n_bins=192, fmin=2000, fmax=9500, n_fft=2048
            ),
        ),
    ),
    'densenet121_attnpool': dict(pretrained=False),
    'densenet_small': dict(blocks=(2, 2, 2, 2)),
    'mobilenetv3_delta': dict(pretrained=False),
    'densenet_crnn_embed': dict(pretrained=False),
    'bc_resnet': {},
    'fdy_crnn': {},
    'ending_zoom': {},
    'element_tagger': {},
}


def test_classifiers():
    for key, spec in WAVE_MODELS.items():
        name, kw = spec if isinstance(spec, tuple) else (key, spec)
        m = build_model(name, n_classes=7, **kw)
        m.train()
        out = m(WAVE)
        assert out['logits'].shape == (2, 7), key
        out['logits'].logsumexp(1).sum().backward()
        if getattr(m, 'frontend', None) is not None and not getattr(m, 'wave_input', False):
            m.eval()
            spec_in = m.frontend(WAVE)
            assert torch.allclose(m(spec_in)['logits'], m(WAVE)['logits'], atol=1e-4), (
                key
            )  # waveform and spectrogram entry agree
        print(f'{key:24s} {count_params(m) / 1e6:6.2f} M params')


def test_factorized_head_is_normalised():
    m = build_model('strnadnet', head='factorized').eval()
    assert torch.allclose(m(WAVE)['logits'].exp().sum(1), torch.ones(2), atol=1e-5)


def test_other_models():
    for name in ('conv_autoencoder', 'mobile_autoencoder'):
        out = build_model(name)(WAVE)
        assert out['recon'].shape == out['target'].shape and out['emb'].shape == (2, 64), name
    det = build_model('song_detector')
    out = det(WAVE)
    assert out['frame_logits'].shape == (2, 200)
    assert isinstance(det.eval().detect(WAVE[0]), list)
    tag = build_model('element_tagger')(WAVE)
    assert tag['element_logits'].shape == (2, 10, 200)
    mil = build_model('recording_mil')
    out = mil(
        torch.randn(3, 9, 128), torch.tensor([[1] * 9, [1] * 4 + [0] * 5, [1] + [0] * 8]).bool()
    )
    assert out['logits'].shape == (3, 6) and torch.allclose(
        out['att'].sum(1), torch.ones(3), atol=1e-5
    )
    assert build_model('perch_mlp')(torch.randn(2, 1536))['logits'].shape == (2, 7)
    assert build_model('perch_temporal')(torch.randn(2, 16, 1536))['logits'].shape == (2, 7)
    from layers.prototype_head import PrototypeHead
    from layers.arcface_head import ArcFaceHead

    assert PrototypeHead(160, 7)(torch.randn(2, 160, 100))['logits'].shape == (2, 7)
    assert ArcFaceHead(128, 7)(torch.randn(2, 128), torch.tensor([1, 3]))['logits'].shape == (2, 7)


def test_decode_elements():
    from model.element_tagger import ELEMENTS, decode_elements

    phrase, b, low = ELEMENTS.index('phrase'), ELEMENTS.index('B'), ELEMENTS.index('L')
    tags = np.array([0] * 10 + [phrase] * 60 + [0] * 3 + [b] * 15 + [0] * 2 + [low] * 15 + [0] * 20)
    name, runs = decode_elements(tags)
    assert name == 'BhBl' and [run[0] for run in runs] == ['phrase', 'B', 'L']
    assert runs[1][1:] == (73, 88)  # a run carries the element's first and end frame
    assert decode_elements(np.array([0] * 10 + [phrase] * 60 + [0] * 30))[0] == 'Unfinished'
    assert decode_elements(np.zeros(100, int))[0] == 'None'
    # the two whistles under their direct names read the same
    high, lower = ELEMENTS.index('Bh'), ELEMENTS.index('Bl')
    direct = np.array([0] * 10 + [phrase] * 60 + [high] * 15 + [lower] * 15)
    assert (
        decode_elements(direct)[0] == 'BhBl' and decode_elements(direct[::-1].copy())[0] != 'BhBl'
    )


def _all_gradients_finite(model):
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    return len(gradients) > 0 and all(torch.isfinite(gradient).all() for gradient in gradients)


def test_ending_patch_transformer():
    from model.ending_patch_transformer import EndingPatchTransformer

    model = EndingPatchTransformer().train()
    out = model(WAVE)
    assert out['logits'].shape == (2, 7) and out['log_dialect'].shape == (2, 5)
    assert out['zoom_att'].shape == (2, 180) and out['zoom_start'].shape == (2,)
    assert out['frames'].shape == (2, 128, 100) and out['emb'].shape == (2, 128)
    (out['logits'][:, 0].sum() + out['frame_logits'].sum()).backward()
    assert _all_gradients_finite(model)
    # the transformer is in the path of the decision: every block gets a gradient
    assert all(block.mlp[0].weight.grad.abs().sum() > 0 for block in model.blocks)
    print(f'{"ending_patch_transformer":24s} {count_params(model) / 1e6:6.2f} M params')


def test_relational_head():
    from layers.factorized_head import FactorizedHead
    from layers.relational_dialect_head import RelationalDialectHead, compose_factorized
    from model.strnadnet_relational import RelationalStrnadNet

    # the composition is that of the factorised head
    head = FactorizedHead(32)
    embedding = torch.randn(5, 32)
    factors = head.lin(embedding)
    composed = compose_factorized(factors[:, 0], factors[:, 1], factors[:, 2:])
    reference = head(embedding)
    assert all(torch.equal(composed[name], reference[name]) for name in reference)

    # the second pool looks before the first: put the first on frame 60 and give the second
    # the same score everywhere, so that only the mask decides where it looks
    relation = RelationalDialectHead(8).eval()
    with torch.no_grad():
        relation.last_score.weight.zero_()
        relation.last_score.weight[0, 0] = 1.0
        relation.previous_score.weight.zero_()
        context = torch.zeros(1, 8, 100)
        context[0, 0, 60] = 50.0
        out = relation(torch.randn(1, 8, 100), context)
    assert out['att_last'][0, 60] > 0.99
    assert out['att_previous'][0, 60:].sum() < 0.01 and out['att_previous'][0, :57].sum() > 0.95

    model = RelationalStrnadNet().train()
    out = model(WAVE)
    assert out['logits'].shape == (2, 7) and out['log_dialect'].shape == (2, 5)
    assert out['log_song'].shape == (2,) and out['log_complete'].shape == (2,)
    assert out['att_last'].shape == (2, 100) and out['att_previous'].shape == (2, 100)
    assert torch.allclose(out['logits'].exp().sum(1), torch.ones(2), atol=1e-5)
    assert torch.allclose(out['att_previous'].sum(1), torch.ones(2), atol=1e-5)
    (out['logits'][:, 0].sum() + out['frame_logits'].sum()).backward()
    assert _all_gradients_finite(model)
    # the first pool is trained through the position of the second one's mask as well
    assert model.relation.last_score.weight.grad.abs().sum() > 0
    model.eval()
    with torch.no_grad():
        spectrogram = model.frontend(WAVE)
        assert torch.allclose(model(spectrogram)['logits'], model(WAVE)['logits'], atol=1e-4)
    print(f'{"strnadnet_relational":24s} {count_params(model) / 1e6:6.2f} M params')


def _settle_batchnorm(model):
    """Give a fresh model's BatchNorm layers the statistics of one batch of noise.

    Untrained running statistics (mean 0, variance 1) let the activations of an evaluation-mode
    network shrink to ~1e-4, and "unchanged to 1e-5" would then be true of anything.
    """
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.momentum = 1.0
    model.train()
    with torch.no_grad():
        model(torch.randn(4, 128000) * 0.1)
    return model.eval()


def test_causal_model_ignores_the_future():
    """Change the waveform from sample t0 on: no output frame that ends before
    t0 - look-ahead may change. The look-ahead of `CausalStrnadNet` is 0 samples."""
    from model.strnadnet_causal import CausalStrnadNet

    model = CausalStrnadNet()
    out = model.train()(WAVE)
    assert out['running_logits'].shape == (2, 7, 100) and out['logits'].shape == (2, 7)
    assert torch.equal(out['logits'], out['running_logits'][:, :, -1])
    (out['logits'][:, 0].sum() + out['frame_logits'].sum()).backward()
    assert _all_gradients_finite(model)

    _settle_batchnorm(model)
    frame, lookahead = model.samples_per_frame, model.lookahead_samples
    assert frame == 1280 and lookahead == 0
    per_frame_outputs = ('running_logits', 'frames', 'frame_logits')

    def largest_change_per_frame(network, start):
        """(T,) largest absolute change of each output frame when the audio changes from `start`."""
        changed_wave = WAVE.clone()
        changed_wave[:, start:] = torch.randn(2, WAVE.shape[1] - start) * 0.1
        reference, changed = network(WAVE), network(changed_wave)
        change = torch.zeros(reference['frames'].shape[-1])
        for name in per_frame_outputs:
            difference = (changed[name] - reference[name]).abs()
            while difference.dim() > 1:
                difference = difference.amax(0)
            change = torch.maximum(change, difference)
        return change

    with torch.no_grad():
        assert model(WAVE)['frames'].abs().mean() > 0.05  # activations of ordinary size
        measured_lookahead = 0
        for start in (1280, 5000, 40000, 64123, 100000, 126720):
            change = largest_change_per_frame(model, start)
            unaffected = (start - lookahead) // frame  # frames that end at or before start
            assert change[:unaffected].max() < 1e-5, (start, float(change[:unaffected].max()))
            assert change[unaffected:].max() > 1e-2, start  # and the later ones do change
            first_changed = int((change > 1e-5).nonzero()[0])
            measured_lookahead = max(measured_lookahead, start + 1 - (first_changed + 1) * frame)
        assert measured_lookahead <= 0, measured_lookahead

        # the test can fail: with the median of the whole window put back, early frames change
        leaky = _settle_batchnorm(CausalStrnadNet(frontend=dict(norm='median')))
        assert largest_change_per_frame(leaky, 64000)[:40].max() > 1e-3

        # the last frame of the running pooling is the ordinary attentive pooling of the window
        from layers.attentive_stats_pool import AttentiveStatsPool
        from layers.running_attentive_stats_pool import RunningAttentiveStatsPool

        running, whole = RunningAttentiveStatsPool(16), AttentiveStatsPool(16)
        whole.load_state_dict(running.state_dict())
        series = torch.randn(2, 16, 50)
        assert torch.allclose(running(series)[0][:, :, -1], whole(series)[0], atol=1e-4)
        assert torch.allclose(running(series)[1], whole(series)[1], atol=1e-6)
    print(
        f'{"strnadnet_causal":24s} {count_params(model) / 1e6:6.2f} M params, look-ahead 0 samples'
    )


SMALL = {'widths': (8, 16, 32, 64), 'd': 32, 'emb_dim': 32, 'n_temporal': 2, 'head': 'factorized',
         'element_frames': True}  # fmt: skip


def test_redesigned_network_has_fewer_weights_and_the_same_outputs():
    """`separable` and `fold_profiles` change how many weights the body has, not what it gives."""
    from model.strnadnet import StrnadNet

    plain, redesigned = StrnadNet(**SMALL), StrnadNet(separable=True, fold_profiles=2, **SMALL)
    assert count_params(redesigned) < 0.75 * count_params(plain)
    expected, got = plain.train()(WAVE), redesigned.train()(WAVE)
    assert {name: value.shape for name, value in got.items()} == {
        name: value.shape for name, value in expected.items()
    }
    (got['logits'].logsumexp(1).sum() + got['element_logits'].sum()).backward()
    assert _all_gradients_finite(redesigned)
    print(
        f'{"strnadnet, redesigned":24s} {count_params(redesigned) / 1e3:6.1f} k params '
        f'(plain: {count_params(plain) / 1e3:.1f} k)'
    )


def test_tree_embedding():
    """The tree of `model/strnadnet_atlas.py`: every class has a place, the unfinished song is
    the Yellowhammer branch itself, and the loss is smallest when every clip is at its place."""
    import torch.nn.functional as F

    from config import CLASSES
    from model.strnadnet_atlas import (
        YELLOWHAMMER_BRANCH_CLASSES,
        YELLOWHAMMER_BRANCHES,
        StrnadNetAtlas,
    )
    from model.strnadnet_compressed import CompressedStrnadNet

    kw = dict(separable=True, fold_profiles=2, **SMALL)
    model = StrnadNetAtlas(tree=YELLOWHAMMER_BRANCHES, branch_classes=YELLOWHAMMER_BRANCH_CLASSES, **kw)  # fmt: skip
    places = model.atlas_directions()
    assert places.shape == (7, 32)  # six leaves and the centre of the Yellowhammer branch
    assert torch.allclose(places.norm(dim=1), torch.ones(7), atol=1e-6)
    assert sorted(model.leaf_of_class.tolist()) == list(range(7))  # one place per class

    def place_of(name):
        return places[model.leaf_of_class[CLASSES.index(name)]]

    dialects = torch.stack([place_of(name) for name in ('BC', 'BE', 'BhBl', 'BlBh', 'XB')])
    unfinished, no_song = place_of('Unfinished'), place_of('None')
    assert torch.allclose(unfinished, F.normalize(dialects.mean(0), dim=0), atol=1e-6)
    assert (dialects @ unfinished).min() > (dialects @ no_song).max()  # inside its species
    assert unfinished @ no_song < (dialects @ unfinished).min()

    # the loss: lowest with every clip at the place of its class; it reaches the leaves, also
    # through the centre they define, and the embedding
    classes = torch.arange(7)
    at_home = places[model.leaf_of_class].detach()
    assert model.atlas_loss(at_home, classes) < model.atlas_loss(at_home.roll(1, 0), classes)
    out = model.train()(WAVE)
    assert out['atlas_places'].shape == (6, 32)
    only_unfinished = torch.full((2,), CLASSES.index('Unfinished'))
    model.atlas_loss(out['emb'], only_unfinished).backward()
    assert model.atlas.places.grad.abs().sum() > 0 and _all_gradients_finite(model)

    # kept away from the attention: the same embedding, and no gradient into the frame weights
    kept = StrnadNetAtlas(tree=YELLOWHAMMER_BRANCHES, branch_classes=YELLOWHAMMER_BRANCH_CLASSES,
                          atlas_through_attention=False, **kw).train()  # fmt: skip
    out = kept(WAVE)
    assert torch.allclose(kept.atlas_embedding(out), out['emb'], atol=1e-6)
    kept.atlas_loss(kept.atlas_embedding(out), only_unfinished).backward()
    assert kept.pool.att.weight.grad is None and kept.emb[0].weight.grad.abs().sum() > 0
    assert kept.stem[0].weight.grad.abs().sum() > 0

    # the other reading (every class a leaf) and the prunable twin of the model
    flat = StrnadNetAtlas(**kw)
    assert flat.atlas_directions().shape == (7, 32) and not flat.branch_classes
    twin = CompressedStrnadNet(atlas=True, **kw)
    assert twin.place_names == model.place_names
    assert torch.equal(twin.leaf_of_class, model.leaf_of_class)
    assert twin.train()(WAVE)['atlas_places'].shape == (6, 32)
    print(f'{"strnadnet_atlas":24s} {count_params(model) / 1e3:6.1f} k params, places: {", ".join(model.place_names)}')  # fmt: skip


def test_tree_readout():
    """The tree fitted on a finished network's embedding (`model/tree_readout.py`): it learns to
    put separable clusters on their places, the unfinished song at the centre of the dialects."""
    from config import CLASSES
    from model.tree_readout import TreeReadout
    from tools.fit_tree_readout import fit, read

    generator = torch.Generator().manual_seed(0)
    centres = torch.randn(len(CLASSES), 32, generator=generator)
    class_index = torch.arange(len(CLASSES)).repeat(40)
    embeddings = centres[class_index] + 0.3 * torch.randn(len(class_index), 32, generator=generator)
    readout = fit(embeddings, class_index, steps=200)
    assert isinstance(readout, TreeReadout) and readout(embeddings).shape == (len(class_index), 7)
    result = read(readout, embeddings, class_index)
    assert result['class_right'].mean() > 0.95 and result['species_right'].mean() > 0.95
    places = readout.atlas_directions()
    by_name = dict(zip([name.split('/')[-1] for name in readout.place_names], places))
    dialects = torch.stack([by_name[name] for name in ('BC', 'BE', 'BhBl', 'BlBh', 'XB')])
    assert (dialects @ by_name['Unfinished']).min() > 0.4  # the centre of its branch
    assert (dialects @ by_name['None']).max() < 0.2  # another species


if __name__ == '__main__':
    torch.set_num_threads(1)
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f()
            print('ok', k)
