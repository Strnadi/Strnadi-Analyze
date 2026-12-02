"""First-use check of the pretrained encoders in `model/pretrained_audio_temporal.py`, with the
REAL checkpoints (needs network on first use: every encoder is a download of 0.35-1.2 GB).

    python -m tests.check_pretrained_audio              # all eight encoders
    python -m tests.check_pretrained_audio ast eat      # some of them
    python -m tests.check_pretrained_audio layers       # only the preprocessing layers

For every encoder it prints
(a) the shapes of `logits`, `emb`, `att`, `frames` for two random 4 s clips (and for
    `rate='resample'` where the encoder is a 16 kHz one);
(b) one backward pass: how many encoder parameters receive a finite, non-zero gradient;
(c) the parameter count and the single-thread forward time for one clip;
(d) what the weight loading reported (names missing from / unused in the checkpoint);
(e) the largest difference between the preprocessing inside our module and the encoder's own
    reference preprocessing on the same audio (and, where the wrapper re-implements a step of
    the encoder's forward pass, between the two forward passes);
(f) that the time axis of the frame series is the time axis of the audio (a delayed clip gives
    the same series later; a short noise burst added at time t changes the series around time
    t), that a clip gives the same output alone and in a batch, and that a saved state dict
    loads into a model rebuilt without pretrained weights.

It needs torchaudio (reference preprocessing) and the packages listed in `ENCODERS`.
Not part of the ordinary tests.
"""

import sys
import time
import traceback

import torch
import torch.nn.functional as F

from model.pretrained_audio_temporal import ENCODERS, PretrainedAudioTemporal
from training.checkpoint import build_from_class_path

CLIP_SAMPLES = 4 * 32000


def example_clips(n_clips=2, seed=0):
    """Random clips that look a little like a recording: noise plus a few tone bursts."""
    generator = torch.Generator().manual_seed(seed)
    time_axis = torch.arange(CLIP_SAMPLES) / 32000
    clips = 0.02 * torch.randn(n_clips, CLIP_SAMPLES, generator=generator)
    for clip in clips:
        for _ in range(6):
            frequency = 2000 + 7000 * torch.rand(1, generator=generator)
            start = 3.6 * torch.rand(1, generator=generator)
            burst = (time_axis > start) & (time_axis < start + 0.3)
            clip += 0.2 * torch.sin(2 * torch.pi * frequency * time_axis) * burst
    return clips


def max_abs_difference(ours, reference):
    return float((ours - reference).abs().max())


# ------------------------------------------------------------------ (e) reference preprocessing
def kaldi_reference(wave, **arguments):
    """`torchaudio.compliance.kaldi.fbank`, one clip at a time: (B, N) -> (B, T, n_mels)."""
    from torchaudio.compliance.kaldi import fbank

    return torch.stack([fbank(clip.unsqueeze(0), **arguments) for clip in wave])


def check_layers():
    """Our preprocessing layers against torchaudio, without any checkpoint."""
    import torchaudio

    from layers.db_mel_spectrogram import DbMelSpectrogram
    from layers.halve_sample_rate import HalveSampleRate
    from layers.kaldi_fbank import KaldiFbank

    wave = example_clips()
    print('--- preprocessing layers against torchaudio', torchaudio.__version__)
    for rate, window in ((16000, 'hanning'), (32000, 'hanning'), (16000, 'povey')):
        ours = KaldiFbank(sample_rate=rate, window=window)(wave)
        reference = kaldi_reference(
            wave, sample_frequency=rate, window_type=window, num_mel_bins=128, dither=0.0
        )
        # float32 rounding noise is visible in near-silent bins (80 dB below the frame's energy),
        # so the reference is also computed in float64 and its own float32 error is shown
        reference64 = kaldi_reference(
            wave.double(), sample_frequency=rate, window_type=window, num_mel_bins=128, dither=0.0
        )
        print(
            f'KaldiFbank {rate} Hz {window}: {tuple(ours.shape)}, '
            f'max abs difference to torchaudio {max_abs_difference(ours, reference):.2e} '
            f'(mean {float((ours - reference).abs().mean()):.2e}); '
            f'to torchaudio in float64 {max_abs_difference(ours, reference64):.2e}; '
            f"torchaudio's own float32 vs float64 {max_abs_difference(reference, reference64):.2e} "
            f'(values span {float(reference.min()):.1f} .. {float(reference.max()):.1f})'
        )
    for name, arguments in (
        ('ConvNeXt-BirdSet', dict(sample_rate=32000, n_fft=1024, hop=320, n_mels=128, top_db=80)),
        ('AudioProtoPNet', dict(sample_rate=32000, n_fft=2048, hop=256, n_mels=256, top_db=80)),
    ):
        ours = DbMelSpectrogram(**arguments)(wave)
        spectrogram = torchaudio.transforms.Spectrogram(
            n_fft=arguments['n_fft'], hop_length=arguments['hop'], power=2.0
        )
        mel_scale = torchaudio.transforms.MelScale(
            n_mels=arguments['n_mels'], sample_rate=32000, n_stft=arguments['n_fft'] // 2 + 1
        )
        to_db = torchaudio.transforms.AmplitudeToDB(stype='power', top_db=80)
        # one clip at a time: the torchaudio floor is relative to the maximum of the whole tensor
        reference = torch.cat([to_db(mel_scale(spectrogram(clip[None]))) for clip in wave])
        # torchaudio builds its mel filters in float32, ours are built in float64: with
        # torchaudio's filter matrix in our layer the rest of the chain can be compared exactly
        layer64 = DbMelSpectrogram(**arguments).double()
        filter_difference = max_abs_difference(layer64.mel, mel_scale.fb.double())
        layer64.mel = mel_scale.fb.double()
        chain64 = torch.nn.Sequential(spectrogram, mel_scale, to_db).double()
        reference64 = torch.cat([chain64(clip[None]) for clip in wave.double()])
        print(
            f'DbMelSpectrogram {name}: {tuple(ours.shape)}, '
            f'max abs difference to torchaudio {max_abs_difference(ours, reference):.2e} dB '
            f'(filter weights differ by up to {filter_difference:.1e}); with the same filter '
            f'matrix, in float64: {max_abs_difference(layer64(wave.double()), reference64):.2e} dB'
        )
    ours = HalveSampleRate()(wave)
    reference = torchaudio.functional.resample(wave, 32000, 16000)
    print(
        f'HalveSampleRate: {tuple(ours.shape)}, '
        f'max abs difference {max_abs_difference(ours, reference):.2e}'
    )
    silence = torch.zeros(1, CLIP_SAMPLES, requires_grad=True)
    for layer in (KaldiFbank(), DbMelSpectrogram()):
        layer(silence).sum().backward()
        finite = bool(torch.isfinite(silence.grad).all())
        print(f'{type(layer).__name__}: gradient through digital silence finite: {finite}')
        silence.grad = None


def reference_ast(model, wave):
    from transformers import ASTFeatureExtractor, ASTModel

    spec = ENCODERS['ast']
    extractor = ASTFeatureExtractor.from_pretrained(spec['source'], revision=spec['revision'])
    reference = extractor(list(wave.numpy()), sampling_rate=16000, return_tensors='pt')
    reference = reference['input_values']  # (B, 1024, 128), zero-padded
    ours = model.encoder_input(wave)  # (B, 798, 128)
    n_frames = ours.shape[1]
    print(
        f'(e) encoder input {tuple(ours.shape)} vs ASTFeatureExtractor, first {n_frames} frames: '
        f'max abs difference {max_abs_difference(ours, reference[:, :n_frames]):.2e}'
    )
    # with a full 10.24 s input nothing is cropped: the wrapped model must equal the original
    long_wave = example_clips(1, seed=3).repeat(1, 2)[:, : 400 + 1023 * 160]
    original = ASTModel.from_pretrained(spec['source'], revision=spec['revision']).eval()
    with torch.no_grad():
        features = extractor(list(long_wave.numpy()), sampling_rate=16000, return_tensors='pt')
        features = features['input_values']  # (1, 1024, 128)
        expected = original(features).last_hidden_state[:, 2:]
        ours_map = spec['encode'](model.enc, features)  # (1, 768, 12, 101)
    ours_tokens = ours_map.flatten(2).transpose(1, 2)  # index f * 101 + t, as in the original
    print(
        f'(e) our forward vs the unmodified ASTModel on the same 10.24 s spectrogram '
        f'({tuple(ours_map.shape)}): max abs difference '
        f'{max_abs_difference(ours_tokens, expected):.2e} '
        f'(values up to {float(expected.abs().max()):.1f})'
    )


def reference_bird_mae(model, wave):
    from transformers import AutoFeatureExtractor

    spec = ENCODERS['bird_mae']
    hub = dict(revision=spec['revision'], trust_remote_code=True)
    ours = model.encoder_input(wave)  # (B, 1, 400, 128): 398 frames + 2 of padding
    n_frames = model.pre.n_frames(wave.shape[-1])
    reference = kaldi_reference(
        wave,
        htk_compat=True,
        sample_frequency=32000,
        use_energy=False,
        window_type='hanning',
        num_mel_bins=128,
        dither=0.0,
        frame_shift=10,
    )
    reference = (reference - (-7.2)) / (4.43 * 2)  # mean and std of preprocessor_config.json
    print(
        f'(e) encoder input {tuple(ours.shape)} vs torchaudio kaldi fbank with the settings of '
        f'preprocessor_config.json, first {n_frames} frames: '
        f'max abs difference {max_abs_difference(ours[:, 0, :n_frames], reference):.2e}'
    )
    try:
        extractor = AutoFeatureExtractor.from_pretrained(spec['source'], **hub)
        from_extractor = extractor(wave)  # (B, 1, 512, 128): waveform zero-padded to 5 s
        difference = max_abs_difference(ours[:, 0, :n_frames], from_extractor[:, 0, :n_frames])
        print(
            f'(e) encoder input vs BirdMAEFeatureExtractor, first {n_frames} frames: max abs '
            f'difference {difference:.2e}'
        )
    except Exception as error:  # the extractor is remote code written for an older transformers
        print(f'(e) BirdMAEFeatureExtractor could not be run: {type(error).__name__}: {error}')
        return
    # the model's own forward on a 5 s clip against our re-implementation of its steps, on the
    # same spectrogram: compare what the last transformer block returns
    from model.pretrained_audio_temporal import _build_from_remote_code, _load_weights_from_hub

    original = _build_from_remote_code(spec).eval()  # an untouched second copy
    _load_weights_from_hub(original, spec, pretrained=True)
    captured = {}

    def keep(name):
        def hook(module, inputs, output):
            captured[name] = output[0]

        return hook

    long_wave = example_clips(1, seed=3).repeat(1, 2)[:, : 5 * 32000]
    handles = [
        original.blocks[-1].register_forward_hook(keep('original')),
        model.enc.blocks[-1].register_forward_hook(keep('ours')),
    ]
    with torch.no_grad():
        features = extractor(long_wave)  # (1, 1, 512, 128)
        original(features)
        spec['encode'](model.enc, features)
    for handle in handles:
        handle.remove()
    print(
        f'(e) our forward vs the unmodified BirdMAEModel on the same 5.12 s spectrogram, output '
        f'of the last block {tuple(captured["ours"].shape)}: max abs difference '
        f'{max_abs_difference(captured["ours"], captured["original"]):.2e} '
        f'(values up to {float(captured["original"].abs().max()):.1f})'
    )


def reference_convnext_birdset(model, wave):
    import torchaudio

    # the recipe of the model card: Spectrogram -> MelScale -> PowerToDB(top_db=80) -> normalise,
    # on the clip zero-padded to the 5 s the model was trained on
    spectrogram = torchaudio.transforms.Spectrogram(n_fft=1024, hop_length=320, power=2.0)
    mel_scale = torchaudio.transforms.MelScale(n_mels=128, n_stft=513, sample_rate=32000)
    pictures = []
    for clip in F.pad(wave, (0, 5 * 32000 - wave.shape[-1])):
        decibels = 10.0 * torch.log10(mel_scale(spectrogram(clip[None])).clamp_min(1e-10))
        decibels = torch.maximum(decibels, decibels.max() - 80.0)
        pictures.append((decibels - (-4.268)) / 4.569)
    reference = torch.stack(pictures)  # (B, 1, 128, 501)
    ours = model.encoder_input(wave)  # (B, 1, 128, 416)
    n_frames = ours.shape[-1]
    print(
        f'(e) encoder input {tuple(ours.shape)} vs the model card recipe (torchaudio) on the '
        f'clip zero-padded to 5 s, clip by clip, first {n_frames} frames: '
        f'max abs difference {max_abs_difference(ours, reference[..., :n_frames]):.2e}'
    )


def reference_audioprotopnet(model, wave):
    from transformers import AutoFeatureExtractor

    spec = ENCODERS['audioprotopnet']
    ours = model.encoder_input(wave)  # (B, 1, 256, 512)
    n_frames = ours.shape[-1]
    try:
        extractor = AutoFeatureExtractor.from_pretrained(
            spec['source'], revision=spec['revision'], trust_remote_code=True
        )
        padded = F.pad(wave, (0, 5 * 32000 - wave.shape[-1]))
        reference = torch.cat([extractor(clip.numpy()) for clip in padded])  # (B, 1, 256, 626)
        print(
            f'(e) encoder input {tuple(ours.shape)} vs AudioProtoNetFeatureExtractor on the clip '
            f'zero-padded to 5 s, clip by clip, first {n_frames} frames: '
            f'max abs difference {max_abs_difference(ours, reference[..., :n_frames]):.2e}'
        )
    except Exception as error:
        print(
            f'(e) AudioProtoNetFeatureExtractor could not be run: {type(error).__name__}: {error}'
        )
    # The repository's own model code builds its backbone from the configuration of
    # facebook/convnext-base-224-22k with one input channel; ours is written out by hand.
    from transformers import ConvNextConfig

    ours_config = model.enc.config.to_dict()
    theirs = ConvNextConfig.from_pretrained('facebook/convnext-base-224-22k', num_channels=1)
    theirs = theirs.to_dict()
    not_architecture = {'id2label', 'label2id', 'architectures', '_name_or_path'}
    not_architecture |= {'transformers_version', 'torch_dtype', 'dtype'}
    differing = sorted(
        key
        for key in set(ours_config) | set(theirs)
        if key not in not_architecture and ours_config.get(key) != theirs.get(key)
    )
    print(
        f'(e) backbone configuration vs the one the repository code builds '
        f'(facebook/convnext-base-224-22k, one input channel): fields that differ: {differing}'
    )


def reference_dasheng(model, wave):
    from transformers import AutoFeatureExtractor

    spec = ENCODERS['dasheng']
    ours = model.encoder_input(wave)  # (B, 64, 801)
    try:
        extractor = AutoFeatureExtractor.from_pretrained(
            spec['source'], revision=spec['revision'], trust_remote_code=True
        )
        reference = torch.cat(
            [extractor(clip, sampling_rate=16000)['input_values'] for clip in wave]
        )
        print(
            f'(e) encoder input {tuple(ours.shape)} vs DashengFeatureExtractor, clip by clip: '
            f'max abs difference {max_abs_difference(ours, reference):.2e} dB'
        )
    except Exception as error:
        print(f'(e) DashengFeatureExtractor could not be run: {type(error).__name__}: {error}')


def reference_eat(model, wave):
    # the recipe of the model card
    centred = wave - wave.mean(dim=-1, keepdim=True)
    reference = kaldi_reference(
        centred,
        htk_compat=True,
        sample_frequency=16000,
        use_energy=False,
        window_type='hanning',
        num_mel_bins=128,
        dither=0.0,
        frame_shift=10,
    )
    n_frames = reference.shape[1]
    reference = torch.nn.ZeroPad2d((0, 0, 0, 800 - n_frames))(reference)
    reference = (reference - (-4.268)) / (4.569 * 2)
    ours = model.encoder_input(wave)  # (B, 1, 800, 128)
    print(
        f'(e) encoder input {tuple(ours.shape)} vs the model card recipe (torchaudio kaldi '
        f'fbank, zero-padded to 800 frames): '
        f'max abs difference {max_abs_difference(ours[:, 0], reference):.2e}'
    )


def reference_beats(model, wave):
    from layers.kaldi_fbank import KaldiFbank

    # the original BEATs code: kaldi fbank of the waveform scaled to 16-bit integers
    reference = kaldi_reference(
        wave * 2**15, num_mel_bins=128, sample_frequency=16000, frame_length=25, frame_shift=10
    )
    reference = (reference - 15.41663) / (2 * 6.55582)
    n_frames = reference.shape[1]
    padded_wave = model.encoder_input(wave)  # (B, 128240): 240 samples of silence appended
    inside_encoder = model.enc.preprocess(padded_wave)  # (B, 800, 128)
    print(
        f'(e) encoder input {tuple(padded_wave.shape)} -> fbank inside the avex BEATs '
        f'{tuple(inside_encoder.shape)} vs torchaudio kaldi fbank (original BEATs recipe), '
        f'first {n_frames} frames: max abs difference '
        f'{max_abs_difference(inside_encoder[:, :n_frames], reference):.2e}'
    )
    ours = KaldiFbank(sample_rate=16000, window='povey', scale=2**15)(wave)
    ours = (ours - 15.41663) / (2 * 6.55582)
    print(
        f'(e) our KaldiFbank (povey, x 2^15) vs the same reference: '
        f'max abs difference {max_abs_difference(ours, reference):.2e}'
    )


def reference_birdaves(model, wave):
    same = bool(torch.equal(model.encoder_input(wave), wave))
    print(f'(e) no preprocessing to compare: BirdAVES (HuBERT) reads the raw waveform ({same})')


REFERENCES = {
    'ast': reference_ast,
    'bird_mae': reference_bird_mae,
    'convnext_birdset': reference_convnext_birdset,
    'audioprotopnet': reference_audioprotopnet,
    'dasheng': reference_dasheng,
    'eat': reference_eat,
    'beats': reference_beats,
    'birdaves': reference_birdaves,
}


# ------------------------------------------------------------------------------ one encoder
def print_shapes(label, outputs):
    shapes = ', '.join(
        f'{name} {tuple(outputs[name].shape)}' for name in ('logits', 'emb', 'att', 'frames')
    )
    print(f'{label}: {shapes}')


#: Samples of the encoder's input per frame of its series (default settings).
FRAME_HOP = {
    'ast': 10 * 160,  # patches step by 10 frames of 10 ms at 16 kHz
    'bird_mae': 16 * 320,
    'convnext_birdset': 32 * 320,
    'audioprotopnet': 32 * 256,
    'dasheng': 4 * 160,
    'eat': 16 * 160,
    'beats': 16 * 160,
    'birdaves': 320,
}


def check_time_axis(model, wave):
    """(f) the last axis of the frame series must be time, in the order of the audio.

    Two measurements, each sufficient on its own:
    - delaying the clip by k frames gives the same series k frames later (compared away from the
      borders). Expected of convolutional encoders; a transformer with absolute position
      embeddings also writes the position into every frame, so for it this can fail;
    - short noise bursts added at increasing times change the series most at increasing frames,
      at the matching times. How exactly also says how sharply a frame localises an event.
    """
    model.eval()
    clip = wave[:1]
    hop = FRAME_HOP[model.encoder_name]  # samples of the 32 kHz clip (half speed: same count)
    seconds_per_frame = hop / 32000
    with torch.no_grad():
        series = model.frame_series(clip)  # (1, C, T')
        n_frames = series.shape[-1]

        # --- delay by about 0.4 s, a whole number of frames
        k = max(1, round(0.4 / seconds_per_frame))
        delayed = torch.cat([torch.zeros(1, k * hop), clip[:, : -k * hop]], dim=1)
        delayed_series = model.frame_series(delayed)
        margin = max(1, n_frames // 10)
        original_part = series[..., margin : n_frames - k - margin]
        shifted_part = delayed_series[..., margin + k : n_frames - margin]
        same_place_part = delayed_series[..., margin : n_frames - k - margin]
        to_shifted = float((shifted_part - original_part).norm() / original_part.norm())
        to_same_place = float((same_place_part - original_part).norm() / original_part.norm())
        follows_delay = to_shifted < 0.5 * to_same_place
        print(
            f'(f) time axis ({n_frames} frames of {seconds_per_frame * 1000:.0f} ms): clip delayed '
            f'by {k} frames ({k * seconds_per_frame:.2f} s): relative difference of its series '
            f'to the original moved {k} frames later {to_shifted:.3f}, to the original in place '
            f'{to_same_place:.3f} (follows the delay: {follows_delay})'
        )

        # --- noise bursts
        generator = torch.Generator().manual_seed(1)
        burst_times = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
        peak_times = []
        for burst_seconds in burst_times:
            disturbed = clip.clone()
            start = int(burst_seconds * 32000) - 800
            disturbed[0, start : start + 1600] += 0.05 * torch.randn(1600, generator=generator)
            change = (model.frame_series(disturbed) - series)[0].norm(dim=0)  # (T',)
            peak_times.append((int(change.argmax()) + 0.5) * seconds_per_frame)
    correlation = float(torch.corrcoef(torch.tensor([burst_times, peak_times]))[0, 1])
    worst = max(abs(burst - peak) for burst, peak in zip(burst_times, peak_times))
    peaks = ', '.join(f'{peak:.2f}' for peak in peak_times)
    sharpness = 'sharp' if worst <= max(seconds_per_frame, 0.1) else 'COARSE'
    print(
        f'(f) localisation: 50 ms noise bursts at {burst_times} s change the series most in the '
        f'frames centred at [{peaks}] s; correlation {correlation:.3f}, largest deviation '
        f'{worst:.2f} s ({sharpness})'
    )
    in_order = follows_delay or correlation > 0.95
    print(f'(f) the last axis is time, in order: {"ok" if in_order else "MISMATCH"}')
    assert in_order


def check_encoder(name):
    spec = ENCODERS[name]
    print(f'\n=============== {name}: {spec["source"]}')
    print(f'licence: {spec["licence"]}; trained at {spec["sample_rate"]} Hz')
    wave = example_clips()
    labels = torch.tensor([1, 4])

    torch.manual_seed(0)
    start = time.perf_counter()
    model = PretrainedAudioTemporal(encoder=name)
    print(f'built in {time.perf_counter() - start:.0f} s')

    # (d) weight loading
    report = model.load_report
    print(
        f'(d) pretrained weights loaded: {report["pretrained"]}; '
        f'missing in the checkpoint: {len(report["missing"])} {report["missing"][:6]}; '
        f'in the checkpoint but unused: {len(report["unexpected"])} {report["unexpected"][:6]}; '
        f'shape mismatches: {len(report["mismatched"])}'
    )

    # (c) size
    encoder_parameters = sum(p.numel() for p in model.enc.parameters())
    head_parameters = sum(p.numel() for p in model.head.parameters())
    print(
        f'(c) parameters: encoder {encoder_parameters / 1e6:.2f} M + head '
        f'{head_parameters / 1e6:.2f} M = {(encoder_parameters + head_parameters) / 1e6:.2f} M'
    )

    # (a) forward
    model.eval()
    with torch.no_grad():
        outputs = model(wave)
        series = model.frame_series(wave)
    print_shapes('(a) forward, 2 clips of 128000 samples', outputs)
    print(f'    frame series into the head: {tuple(series.shape)}')
    assert outputs['logits'].shape == (2, 7)
    assert all(torch.isfinite(outputs[key]).all() for key in ('logits', 'emb', 'att', 'frames'))

    # (c) speed
    torch.set_num_threads(1)
    timings = []
    with torch.no_grad():
        for _ in range(2):
            start = time.perf_counter()
            model(wave[:1])
            timings.append(time.perf_counter() - start)
    torch.set_num_threads(2)
    print(f'(c) forward of one clip, 1 thread: {min(timings):.2f} s (machine shared, rough)')

    # (f) batch independence
    with torch.no_grad():
        alone = model(wave[:1])['logits']
    print(
        f'(f) clip 0 alone vs in the batch of 2: max abs logit difference '
        f'{max_abs_difference(alone, outputs["logits"][:1]):.2e}'
    )

    # (e) preprocessing against the reference
    # (for a 16 kHz encoder at half speed the 32 kHz samples simply are its "16 kHz" input)
    REFERENCES[name](model, wave)

    # (f) time axis
    check_time_axis(model, wave)

    # (b) backward
    model.train()
    outputs = model(wave)
    loss = F.cross_entropy(outputs['logits'], labels) + outputs['frame_logits'].mean()
    loss.backward()
    with_gradient, without_gradient, not_finite = 0, [], 0
    for parameter_name, parameter in model.enc.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.grad is None or float(parameter.grad.abs().sum()) == 0.0:
            without_gradient.append(parameter_name)
        elif not torch.isfinite(parameter.grad).all():
            not_finite += 1
        else:
            with_gradient += 1
    trainable = sum(1 for p in model.enc.parameters() if p.requires_grad)
    print(
        f'(b) backward: loss {float(loss):.3f}; encoder parameter tensors with a finite non-zero '
        f'gradient: {with_gradient} of {trainable}; not finite: {not_finite}; '
        f'none or zero: {len(without_gradient)} {without_gradient[:8]}'
    )
    assert with_gradient > 0 and not_finite == 0
    backbone = [n for n, _ in model.named_parameters() if n.startswith(model.backbone_prefixes)]
    print(
        f'    parameters under backbone_prefixes {model.backbone_prefixes}: {len(backbone)} of '
        f'{len(list(model.named_parameters()))} tensors'
    )
    model.zero_grad()

    # (f) a saved state dict loads into a model rebuilt without the pretrained weights
    model.eval()
    with torch.no_grad():
        expected = model(wave)['logits']
    rebuilt = build_from_class_path(model.class_path, model.init_args)
    result = rebuilt.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad():
        again = rebuilt.eval()(wave)['logits']
    print(
        f'(f) rebuilt from init_args {model.init_args} with pretrained=False + state dict: '
        f'{result}; max abs logit difference {max_abs_difference(again, expected):.2e}'
    )
    del rebuilt

    # (a) the other sample-rate option and the frozen encoder
    if spec['sample_rate'] == 16000:
        resampled = PretrainedAudioTemporal(encoder=name, rate='resample').eval()
        with torch.no_grad():
            print_shapes("(a) rate='resample'", resampled(wave))
        del resampled
    frozen = PretrainedAudioTemporal(encoder=name, freeze_encoder=True).train()
    frozen(wave)['logits'].sum().backward()
    n_trainable = sum(p.requires_grad for p in frozen.enc.parameters())
    print(
        f'    freeze_encoder=True: trainable encoder tensors {n_trainable}, '
        f'encoder in training mode: {frozen.enc.training}, '
        f'head receives gradient: {frozen.head.proj[0].weight.grad is not None}'
    )


def main():
    torch.set_num_threads(2)
    try:  # keep the output readable
        from transformers.utils import logging as transformers_logging

        transformers_logging.disable_progress_bar()
    except ImportError:
        pass
    names = sys.argv[1:] or ['layers'] + list(ENCODERS)
    failed = []
    for name in names:
        try:
            if name == 'layers':
                check_layers()
            else:
                check_encoder(name)
        except Exception:  # report it and go on with the next encoder
            traceback.print_exc(file=sys.stdout)
            failed.append(name)
    print(f'\nchecked: {names}; failed: {failed or "none"}')
    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
