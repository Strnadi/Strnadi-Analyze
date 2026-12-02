"""Pretrained audio encoders (AST, Bird-MAE, ConvNeXt-BirdSet, AudioProtoPNet, Dasheng, EAT,
BEATs, BirdAVES) as fine-tunable backbones, with the shared sequence head on their feature map.

One wrapper for all of them: waveform -> the encoder's own preprocessing (in torch, inside the
model) -> encoder -> feature map (B, C, F', T') -> the F' frequency positions folded into channels
-> `SequenceHead`. Nothing is averaged over time or frequency before the head, so absolute pitch
and the order of the elements survive. `ENCODERS` lists where each checkpoint comes from, its
licence and the extra packages it needs.

Sample rate. Our clips are 32 kHz and the song lives at 1.5-11 kHz. Encoders trained at 32 kHz get
the clip as it is. For encoders trained at 16 kHz the `rate` argument chooses between
- 'half_speed' (default): the 32 kHz samples are handed over as if they were 16 kHz. Nothing above
  8 kHz is lost; to the encoder the song sits at 0.75-5.5 kHz and a 4 s clip lasts 8 s;
- 'resample': true resampling to 16 kHz, which removes everything above 8 kHz.

Learning rate. The encoder lives in `self.enc`, so `backbone_lr_factor` of the training settings
applies to it (`training/optim.py` reads `backbone_prefixes`).

Checked with the real checkpoints by `python -m tests.check_pretrained_audio` (shapes, gradients,
loaded weights, preprocessing against each encoder's reference). Not exercised by the ordinary
tests: every encoder needs a download. Status: written 2026-11-29, not trained.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from layers.db_mel_spectrogram import DbMelSpectrogram
from layers.freq_to_channels import FreqToChannels
from layers.halve_sample_rate import HalveSampleRate
from layers.kaldi_fbank import KaldiFbank
from layers.sequence_head import SequenceHead
from model.base import Model


# ======================================================================================= helpers
def _load_from_hub(spec, pretrained):
    """Build a model that `transformers` itself implements, from the Hub at the pinned revision.

    Returns the model and a report of the weight loading: parameter names the checkpoint did not
    have (`missing`: these stay randomly initialised) and names it had that the model does not
    use (`unexpected`: typically the classifier of the original task).
    """
    from transformers import AutoConfig, AutoModel

    if not pretrained:
        config = AutoConfig.from_pretrained(spec['source'], revision=spec['revision'])
        return AutoModel.from_config(config), dict(
            missing=[], unexpected=[], mismatched=[], pretrained=False
        )
    model, info = AutoModel.from_pretrained(
        spec['source'], revision=spec['revision'], output_loading_info=True
    )
    report = dict(
        missing=sorted(info['missing_keys']),
        unexpected=sorted(info['unexpected_keys']),
        mismatched=sorted(str(entry) for entry in info.get('mismatched_keys', [])),
        pretrained=True,
    )
    return model, report


def _build_from_remote_code(spec):
    """Build (with random weights) a model whose Python code is stored in its Hub repository.

    The code of the pinned revision is run (`trust_remote_code`). The weights are loaded
    separately by `_load_weights_from_hub`: `from_pretrained` of transformers 5 fails on remote
    models that were written for transformers 4 (Bird-MAE, EAT).
    """
    from transformers import AutoConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    source, revision = spec['source'], spec['revision']
    config = AutoConfig.from_pretrained(source, revision=revision, trust_remote_code=True)
    # the model class named by the repository's config, from the same pinned revision
    model_class = get_class_from_dynamic_module(
        config.auto_map['AutoModel'], source, revision=revision
    )
    return model_class(config)


def _load_weights_from_hub(module, spec, pretrained, prefix=''):
    """Load the safetensors file of the pinned revision into `module`; returns the report.

    Only tensors whose name starts with `prefix` are used (with the prefix removed); the others
    are listed as `unexpected`. A tensor of the wrong shape raises an error.
    """
    if not pretrained:
        return dict(missing=[], unexpected=[], mismatched=[], pretrained=False)
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    path = hf_hub_download(spec['source'], spec['weights_file'], revision=spec['revision'])
    state = load_file(path)
    selected = {
        name[len(prefix) :]: value for name, value in state.items() if name.startswith(prefix)
    }
    result = module.load_state_dict(selected, strict=False)
    outside_prefix = [name for name in state if not name.startswith(prefix)]
    return dict(
        missing=sorted(result.missing_keys),
        unexpected=sorted(list(result.unexpected_keys) + outside_prefix),
        mismatched=[],
        pretrained=True,
    )


def _pad_time(features, multiple, value):
    """Pad a (B, T, n_mels) feature matrix at the end to a whole number of patches in time.

    `value` is a number, or a (B, 1, 1) tensor with one padding value per clip.
    """
    missing = -features.shape[1] % multiple
    if missing == 0:
        return features
    batch, _, n_mels = features.shape
    padding = torch.zeros(batch, missing, n_mels, dtype=features.dtype, device=features.device)
    return torch.cat([features, padding + value], dim=1)


def _pad_wave_to_whole_patches(wave, hop, multiple):
    """Append silence to a (B, N) waveform so that a centred STFT with this hop (1 + N // hop
    frames) gives a multiple of `multiple` frames; a strided encoder then drops nothing."""
    n_samples = wave.shape[-1]
    n_frames = 1 + n_samples // hop
    wanted_frames = -(-n_frames // multiple) * multiple
    return F.pad(wave, (0, max(0, (wanted_frames - 1) * hop - n_samples)))


def _tokens_to_map(tokens, n_freq, time_major):
    """Patch tokens (B, F' * T', C) -> feature map (B, C, F', T').

    `time_major` says how the encoder flattened its patch grid: True when the token index is
    t * F' + f (all frequencies of the first time step come first), False when it is f * T' + t.
    """
    batch, n_tokens, channels = tokens.shape
    n_time = n_tokens // n_freq
    if time_major:
        grid = tokens.reshape(batch, n_time, n_freq, channels).permute(0, 3, 2, 1)
    else:
        grid = tokens.reshape(batch, n_freq, n_time, channels).permute(0, 3, 1, 2)
    return grid


# =========================================================================================== AST
class _ASTEmbeddingsAnyLength(nn.Module):
    """AST's input embedding for clips shorter than the 10.24 s it was trained on.

    The original module adds a position embedding for a fixed 12 x 101 patch grid. Here the
    embedding of the first T' time columns is used, which is where the same audio would sit if it
    were zero-padded to 10.24 s the way AST's feature extractor does it, without spending
    attention on padding. All parameters are the pretrained ones.
    """

    def __init__(self, original, config):
        super().__init__()
        self.inner = original
        patch, f_stride, t_stride = config.patch_size, config.frequency_stride, config.time_stride
        self.n_freq = (config.num_mel_bins - patch) // f_stride + 1  # 12
        self.n_time = (config.max_length - patch) // t_stride + 1  # 101

    def forward(self, input_values):
        inner = self.inner
        patches = inner.patch_embeddings(input_values)  # (B, 12 * T', 768), index f * T' + t
        batch, n_patches, channels = patches.shape
        n_time = n_patches // self.n_freq
        if n_time > self.n_time:
            raise ValueError(f'AST takes at most {self.n_time} time patches, got {n_time}')
        positions = inner.position_embeddings  # (1, 2 + 12 * 101, 768)
        patch_positions = positions[:, 2:].reshape(1, self.n_freq, self.n_time, channels)
        patch_positions = patch_positions[:, :, :n_time].reshape(1, n_patches, channels)
        special = torch.cat([inner.cls_token, inner.distillation_token], dim=1) + positions[:, :2]
        tokens = torch.cat([special.expand(batch, -1, -1), patches + patch_positions], dim=1)
        return inner.dropout(tokens)


def _build_ast(spec, pretrained, options):
    encoder, report = _load_from_hub(spec, pretrained)
    encoder.embeddings = _ASTEmbeddingsAnyLength(encoder.embeddings, encoder.config)
    preprocessing = KaldiFbank(sample_rate=16000, n_mels=128, window='hanning')
    return encoder, preprocessing, dict(channels=768, n_freq=12), report


def _ast_prepare(preprocessing, wave):
    fbank = preprocessing(wave)  # (B, 798, 128)   8 s at "16 kHz", 10 ms frames
    return (fbank + 4.2677393) / (4.5689974 * 2)  # AST's AudioSet mean and 2 x std


def _ast_encode(encoder, fbank):
    tokens = encoder(input_values=fbank).last_hidden_state  # (B, 2 + 12 * 79, 768)
    return _tokens_to_map(tokens[:, 2:], n_freq=12, time_major=False)  # (B, 768, 12, 79)


# ====================================================================================== Bird-MAE
def _build_bird_mae(spec, pretrained, options):
    encoder = _build_from_remote_code(spec)
    report = _load_weights_from_hub(encoder, spec, pretrained)
    # `fc_norm` is the norm of the mean-pooled clip embedding; the checkpoint holds it untrained
    # (weight 1, bias 0) and it is not used on patch tokens.
    encoder.fc_norm = nn.Identity()
    preprocessing = KaldiFbank(sample_rate=32000, n_mels=128, window='hanning')
    return encoder, preprocessing, dict(channels=768, n_freq=8), report


def _bird_mae_prepare(preprocessing, wave):
    fbank = preprocessing(wave)  # (B, 398, 128)   10 ms frames
    # the reference pads short clips with the smallest value of the spectrogram
    fbank = _pad_time(fbank, 16, fbank.amin(dim=(1, 2), keepdim=True))  # (B, 400, 128)
    fbank = (fbank + 7.2) / (4.43 * 2)
    return fbank.unsqueeze(1)  # (B, 1, 400, 128)


def _bird_mae_encode(encoder, fbank):
    # The model's own forward insists on 512 frames (5 s) and returns one pooled vector, so its
    # steps are repeated here for any length, keeping the patch tokens.
    tokens = encoder.patch_embed(fbank)  # (B, 25 * 8, 768), index t * 8 + f
    n_tokens = tokens.shape[1]
    positions = encoder.pos_embed  # (1, 1 + 32 * 8, 768), fixed sine-cosine
    if n_tokens + 1 > positions.shape[1]:
        raise ValueError('Bird-MAE takes clips of at most 5.12 s')
    tokens = tokens + positions[:, 1 : 1 + n_tokens]
    cls_token = (encoder.cls_token + positions[:, :1]).expand(tokens.shape[0], -1, -1)
    tokens = encoder.pos_drop(torch.cat([cls_token, tokens], dim=1))
    for block in encoder.blocks:
        tokens, _ = block(tokens)
    tokens = encoder.norm(tokens)  # the final norm of the masked-autoencoder encoder
    return _tokens_to_map(tokens[:, 1:], n_freq=8, time_major=True)  # (B, 768, 8, 25)


# ============================================================== ConvNeXt (BirdSet, AudioProtoPNet)
def _keep_convnext_stages(convnext, options):
    """Drop the last stages of a `transformers` ConvNeXt if asked to, and its pooling norm."""
    hidden_sizes = convnext.config.hidden_sizes
    n_stages = options.get('encoder_stages') or len(hidden_sizes)
    if not 1 <= n_stages <= len(hidden_sizes):
        raise ValueError(f'encoder_stages must be 1..{len(hidden_sizes)}')
    del convnext.encoder.stages[n_stages:]
    convnext.layernorm = nn.Identity()  # only normalises the globally pooled vector
    total_stride = 4 * 2 ** (n_stages - 1)
    return hidden_sizes[n_stages - 1], total_stride


def _build_convnext_birdset(spec, pretrained, options):
    encoder, report = _load_from_hub(spec, pretrained)
    channels, total_stride = _keep_convnext_stages(encoder, options)
    preprocessing = DbMelSpectrogram(sample_rate=32000, n_fft=1024, hop=320, n_mels=128, top_db=80)
    return encoder, preprocessing, dict(channels=channels, n_freq=128 // total_stride), report


def _convnext_birdset_prepare(preprocessing, wave):
    # ConvNeXt strides by 32 without padding and would drop the last 17 frames (0.17 s) of the
    # clip, so 0.15 s of silence is appended first (BirdSet pads short clips the same way)
    wave = _pad_wave_to_whole_patches(wave, hop=320, multiple=32)  # (B, 132800)
    picture = preprocessing(wave)  # (B, 128, 416)   10 ms frames
    picture = (picture + 4.268) / 4.569
    return picture.unsqueeze(1)  # (B, 1, 128, 416)


def _convnext_encode(encoder, picture):
    return encoder(pixel_values=picture).last_hidden_state  # (B, 1024, 4, 13)


def _build_audioprotopnet(spec, pretrained, options):
    from transformers import ConvNextConfig, ConvNextModel

    # Only the backbone is used: a ConvNeXt-base with one input channel, which `transformers`
    # implements itself (the repository's own code builds exactly this). The prototype layer
    # (20 prototypes for each of 9,736 species = 199 M parameters, 194,720 output channels) is
    # the classifier of the original task and far too wide to serve as a feature map; its
    # weights are the `unexpected` names of the report.
    config = ConvNextConfig(
        num_channels=1, depths=[3, 3, 27, 3], hidden_sizes=[128, 256, 512, 1024]
    )
    encoder = ConvNextModel(config)
    report = _load_weights_from_hub(encoder, spec, pretrained, prefix='model.backbone.')
    channels, total_stride = _keep_convnext_stages(encoder, options)
    preprocessing = DbMelSpectrogram(sample_rate=32000, n_fft=2048, hop=256, n_mels=256, top_db=80)
    return encoder, preprocessing, dict(channels=channels, n_freq=256 // total_stride), report


def _audioprotopnet_prepare(preprocessing, wave):
    # as for ConvNeXt-BirdSet: silence appended so the stride of 32 drops nothing
    wave = _pad_wave_to_whole_patches(wave, hop=256, multiple=32)  # (B, 130816)
    picture = preprocessing(wave)  # (B, 256, 512)   8 ms frames
    picture = (picture + 13.369) / 13.162
    return picture.unsqueeze(1)  # (B, 1, 256, 512); `_convnext_encode` makes (B, 1024, 8, 16)


# ======================================================================================= Dasheng
def _build_dasheng(spec, pretrained, options):
    model = _build_from_remote_code(spec)
    report = _load_weights_from_hub(model, spec, pretrained)
    encoder = model.encoder  # the transformer; the rest of the model is an empty output layer
    preprocessing = DbMelSpectrogram(
        sample_rate=16000, n_fft=512, hop=160, n_mels=64, f_min=0, f_max=8000, top_db=120
    )
    return encoder, preprocessing, dict(channels=768, n_freq=1), report


def _dasheng_prepare(preprocessing, wave):
    return preprocessing(wave)  # (B, 64, 801)   8 s at "16 kHz", 10 ms frames, in dB


def _dasheng_encode(encoder, picture):
    # Dasheng's patches are 64 mel bins x 4 frames: one token per 40 ms that sees the whole
    # frequency axis, so there is no frequency axis left to fold.
    tokens = encoder(picture.unsqueeze(1))  # (B, 200, 768)
    return tokens.transpose(1, 2).unsqueeze(2)  # (B, 768, 1, 200)


# =========================================================================================== EAT
def _build_eat(spec, pretrained, options):
    model = _build_from_remote_code(spec)
    report = _load_weights_from_hub(model, spec, pretrained)
    encoder = model.model
    preprocessing = KaldiFbank(sample_rate=16000, n_mels=128, window='hanning')
    return encoder, preprocessing, dict(channels=768, n_freq=8), report


def _eat_prepare(preprocessing, wave):
    wave = wave - wave.mean(dim=-1, keepdim=True)  # as in the model card
    fbank = preprocessing(wave)  # (B, 798, 128)   8 s at "16 kHz", 10 ms frames
    fbank = _pad_time(fbank, 16, 0.0)  # (B, 800, 128)   the card pads with zeros
    fbank = (fbank + 4.268) / (4.569 * 2)
    return fbank.unsqueeze(1)  # (B, 1, 800, 128)


def _eat_encode(encoder, fbank):
    tokens = encoder.extract_features(fbank)  # (B, 1 + 50 * 8, 768), index t * 8 + f
    return _tokens_to_map(tokens[:, 1:], n_freq=8, time_major=True)  # (B, 768, 8, 50)


# ========================================================================================= BEATs
#: Architecture of the BEATs encoder inside esp-aves2-sl-beats-all (from the `avex` package,
#: `api/configs/official_models/esp_aves2_sl_beats_all.yml`), without the AudioSet predictor.
_BEATS_CONFIG = dict(
    input_patch_size=16,
    embed_dim=512,
    conv_bias=False,
    encoder_layers=12,
    encoder_embed_dim=768,
    encoder_ffn_embed_dim=3072,
    encoder_attention_heads=12,
    activation_fn='gelu',
    layer_wise_gradient_decay_ratio=0.6,
    layer_norm_first=False,
    deep_norm=True,
    dropout=0.0,
    attention_dropout=0.0,
    activation_dropout=0.0,
    encoder_layerdrop=0.05,
    dropout_input=0.0,
    conv_pos=128,
    conv_pos_groups=16,
    relative_position_embedding=True,
    num_buckets=320,
    max_distance=800,
    gru_rel_pos=True,
    sample_frequency=16000.0,
    num_mel_bins=128,
    frame_length=25.0,
    frame_shift=10.0,
    fbank_mean=15.41663,
    fbank_std=6.55582,
    finetuned_model=False,
)


def _build_beats(spec, pretrained, options):
    from avex.models.beats.beats import BEATs, BEATsConfig  # Microsoft's BEATs code (MIT)

    encoder = BEATs(BEATsConfig(**_BEATS_CONFIG))
    # the file holds the encoder under `backbone.` and the 12,806-class head of the supervised
    # post-training under `classifier.`; the two `fbank.` buffers it does not hold are constants
    report = _load_weights_from_hub(encoder, spec, pretrained, prefix='backbone.')
    # BEATs computes its spectrogram itself (a batched Kaldi fbank, in torch)
    return encoder, None, dict(channels=768, n_freq=8), report


def _beats_prepare(preprocessing, wave):
    # Pad with silence so the spectrogram is a whole number of 16-frame patches; without it the
    # patch convolution would drop the end of the clip.
    window, hop, patch = 400, 160, 16
    n_frames = 1 + (wave.shape[-1] - window) // hop  # 798
    wanted_frames = -(-n_frames // patch) * patch  # 800
    return F.pad(wave, (0, window + (wanted_frames - 1) * hop - wave.shape[-1]))  # (B, 128240)


def _beats_encode(encoder, wave):
    # the encoder scales the waveform by 2^15, makes the fbank and normalises it itself
    tokens, _ = encoder.extract_features(wave, feature_only=True)  # (B, 50 * 8, 768), t * 8 + f
    return _tokens_to_map(tokens, n_freq=8, time_major=True)  # (B, 768, 8, 50)


# ====================================================================================== BirdAVES
#: Architecture of BirdAVES-biox-base (HuBERT base), from the configuration file published next
#: to the weights (`birdaves-biox-base.torchaudio.model_config.json`).
_BIRDAVES_CONFIG = dict(
    extractor_mode='group_norm',
    extractor_conv_layer_config=[
        (512, 10, 5),
        (512, 3, 2),
        (512, 3, 2),
        (512, 3, 2),
        (512, 3, 2),
        (512, 2, 2),
        (512, 2, 2),
    ],
    extractor_conv_bias=False,
    encoder_embed_dim=768,
    encoder_projection_dropout=0.1,
    encoder_pos_conv_kernel=128,
    encoder_pos_conv_groups=16,
    encoder_num_layers=12,
    encoder_num_heads=12,
    encoder_attention_dropout=0.1,
    encoder_ff_interm_features=3072,
    encoder_ff_interm_dropout=0.0,
    encoder_dropout=0.1,
    encoder_layer_norm_first=False,
    encoder_layer_drop=0.05,
)


def _build_birdaves(spec, pretrained, options):
    from torchaudio.models import wav2vec2_model

    encoder = wav2vec2_model(**_BIRDAVES_CONFIG, aux_num_out=None)
    report = dict(missing=[], unexpected=[], mismatched=[], pretrained=pretrained)
    if pretrained:
        # not on the Hugging Face Hub: the file goes to torch's own cache (~/.cache/torch/hub)
        state = torch.hub.load_state_dict_from_url(
            spec['source'], map_location='cpu', weights_only=True
        )
        result = encoder.load_state_dict(state, strict=False)
        report['missing'] = sorted(result.missing_keys)
        report['unexpected'] = sorted(result.unexpected_keys)
    return encoder, None, dict(channels=768, n_freq=1), report


def _birdaves_prepare(preprocessing, wave):
    return wave  # HuBERT reads the raw waveform, as it is


def _birdaves_encode(encoder, wave):
    # a stack of strided 1-D convolutions makes one frame per 20 ms, so there is no frequency
    # axis to fold
    layer_outputs, _ = encoder.extract_features(wave)  # 12 x (B, 399, 768)
    return layer_outputs[-1].transpose(1, 2).unsqueeze(2)  # (B, 768, 1, 399)


# =============================================================================== encoder table
#: name -> where the checkpoint comes from and how to use it.
#:   source, revision: Hugging Face repository and the commit that was checked (or a URL);
#:   licence: of the checkpoint, as stated by its publisher (see the note where it is unclear);
#:   sample_rate: the rate the encoder was trained at, Hz;
#:   packages: pip packages needed on top of torch (huggingface_hub and safetensors come with
#:     transformers and with avex);
#:   remote_code: True when loading runs Python code stored in the Hugging Face repository
#:     (`trust_remote_code`; the code of the pinned revision was read before it was used);
#:   build: (spec, pretrained, options) -> encoder, preprocessing layer, feature-map size, report;
#:   prepare: (preprocessing layer, waveform) -> what the encoder is fed;
#:   encode: (encoder, its input) -> feature map (B, C, F', T').
ENCODERS = {
    'ast': dict(
        source='MIT/ast-finetuned-audioset-10-10-0.4593',
        revision='f826b80d28226b62986cc218e5cec390b1096902',
        licence='BSD-3-Clause',
        sample_rate=16000,
        packages=('transformers',),
        remote_code=False,
        build=_build_ast,
        prepare=_ast_prepare,
        encode=_ast_encode,
    ),
    'bird_mae': dict(
        source='DBD-research-group/Bird-MAE-Base',
        revision='6cc416d1a7ae2af29b6b866499b3b047a8f01304',
        weights_file='model.safetensors',
        licence='none stated (neither on the model card nor in the GitHub repository)',
        sample_rate=32000,
        packages=('transformers',),
        remote_code=True,
        build=_build_bird_mae,
        prepare=_bird_mae_prepare,
        encode=_bird_mae_encode,
    ),
    'convnext_birdset': dict(
        source='DBD-research-group/ConvNeXT-Base-BirdSet-XCL',
        revision='136d36f4e29cb7f1b79309cc6f94a468aaa62622',
        licence='none stated on the model card (the BirdSet code repository is BSD-3-Clause)',
        sample_rate=32000,
        packages=('transformers',),
        remote_code=False,
        build=_build_convnext_birdset,
        prepare=_convnext_birdset_prepare,
        encode=_convnext_encode,
    ),
    'audioprotopnet': dict(
        source='DBD-research-group/AudioProtoPNet-20-BirdSet-XCL',
        revision='128ce477eff5671738d782aafa12d528be0139de',
        weights_file='model.safetensors',
        licence='CC-BY-NC-4.0 (non-commercial)',
        sample_rate=32000,
        packages=('transformers',),
        remote_code=False,
        build=_build_audioprotopnet,
        prepare=_audioprotopnet_prepare,
        encode=_convnext_encode,
    ),
    'dasheng': dict(
        source='mispeech/dasheng-base',
        revision='e0b0a27818689e59010bdd7739475e33090dff11',
        weights_file='model.safetensors',
        licence='Apache-2.0',
        sample_rate=16000,
        packages=('transformers', 'einops'),
        remote_code=True,
        build=_build_dasheng,
        prepare=_dasheng_prepare,
        encode=_dasheng_encode,
    ),
    'eat': dict(
        source='worstchan/EAT-base_epoch30_pretrain',
        revision='6eb95936bf1061cacee1c0b89404a1aca9a3c62a',
        weights_file='model.safetensors',
        licence='MIT',
        sample_rate=16000,
        packages=('transformers', 'timm'),
        remote_code=True,
        build=_build_eat,
        prepare=_eat_prepare,
        encode=_eat_encode,
    ),
    'beats': dict(
        source='EarthSpeciesProject/esp-aves2-sl-beats-all',
        revision='054a6466cfc8caa5dfa079578f013689bbf751c2',
        weights_file='esp-aves2-sl-beats-all.safetensors',
        licence='CC-BY-NC-SA-4.0 (non-commercial, share-alike)',
        sample_rate=16000,
        packages=('avex',),
        remote_code=False,
        build=_build_beats,
        prepare=_beats_prepare,
        encode=_beats_encode,
    ),
    'birdaves': dict(
        source=(
            'https://storage.googleapis.com/esp-public-files/birdaves/'
            'birdaves-biox-base.torchaudio.pt'
        ),
        revision=None,
        licence='none stated for the weights (the AVES code repository is MIT)',
        sample_rate=16000,
        packages=('torchaudio',),
        remote_code=False,
        build=_build_birdaves,
        prepare=_birdaves_prepare,
        encode=_birdaves_encode,
    ),
}


#: Rows for `tools/experiment_matrix.py`: row name -> label, class, constructor arguments, a rough
#: guess of the minutes five folds take on one RTX 4060 Ti (nothing was timed on a GPU; the trainer
#: runs waveform models in float32) and what the row needs. Every encoder listed passed
#: `tests/check_pretrained_audio.py` with its real checkpoint.
_CLASS_PATH = 'model.pretrained_audio_temporal.PretrainedAudioTemporal'
MATRIX_ARCHITECTURES = {
    'pretrained_ast': dict(
        label='AST (AudioSet), half speed',
        class_path=_CLASS_PATH,
        arguments=dict(encoder='ast'),
        minutes=600,
        needs='transformers; 0.35 GB download',
    ),
    'pretrained_bird_mae': dict(
        label='Bird-MAE-Base (BirdSet, 32 kHz)',
        class_path=_CLASS_PATH,
        arguments=dict(encoder='bird_mae'),
        minutes=120,
        needs='transformers (runs repository code); 0.34 GB download; no licence stated',
    ),
    'pretrained_convnext_birdset': dict(
        label='ConvNeXt-Base (BirdSet XCL, 32 kHz)',
        class_path=_CLASS_PATH,
        arguments=dict(encoder='convnext_birdset'),
        minutes=130,
        needs='transformers; 0.39 GB download; no licence stated',
    ),
    'pretrained_audioprotopnet': dict(
        label='AudioProtoPNet-20 backbone (BirdSet XCL, 32 kHz)',
        class_path=_CLASS_PATH,
        arguments=dict(encoder='audioprotopnet'),
        minutes=340,
        needs='transformers; 1.15 GB download; CC-BY-NC',
    ),
    'pretrained_dasheng': dict(
        label='Dasheng-base (general audio), half speed',
        class_path=_CLASS_PATH,
        arguments=dict(encoder='dasheng'),
        minutes=120,
        needs='transformers + einops (runs repository code); 0.34 GB download',
    ),
    'pretrained_eat': dict(
        label='EAT-base (AudioSet, self-supervised), half speed',
        class_path=_CLASS_PATH,
        arguments=dict(encoder='eat'),
        minutes=240,
        needs='transformers + timm (runs repository code); 0.36 GB download',
    ),
    'pretrained_beats': dict(
        label='BEATs (esp-aves2-sl-beats-all), half speed',
        class_path=_CLASS_PATH,
        arguments=dict(encoder='beats'),
        minutes=260,
        needs='avex (Python >= 3.11); 0.40 GB download; CC-BY-NC-SA',
    ),
    'pretrained_birdaves': dict(
        label='BirdAVES-biox-base (HuBERT on bird sound), half speed',
        class_path=_CLASS_PATH,
        arguments=dict(encoder='birdaves'),
        minutes=300,
        needs='torchaudio; 0.36 GB download; no licence stated for the weights',
    ),
}


# ========================================================================================= model
class PretrainedAudioTemporal(Model):
    """Pretrained audio encoder -> frequency folded into channels -> shared sequence head.

    Args:
        n_classes: number of output classes.
        encoder: which pretrained encoder, a key of `ENCODERS`: 'ast' | 'bird_mae' |
            'convnext_birdset' | 'audioprotopnet' | 'dasheng' | 'eat' | 'beats' | 'birdaves'.
        rate: only for encoders trained at 16 kHz (ast, dasheng, eat, beats, birdaves):
            'half_speed' feeds the 32 kHz samples as if they were 16 kHz (keeps everything up to
            16 kHz; the encoder hears the clip an octave lower and twice as long), 'resample'
            resamples to 16 kHz (cuts everything above 8 kHz). Ignored by 32 kHz encoders.
        pretrained: True loads the pretrained weights (a download on first use); False builds the
            same architecture with random weights (used when a checkpoint of ours is loaded).
        freeze_encoder: True keeps the encoder fixed (no gradients, always in eval mode) and
            trains only the head.
        encoder_stages: only for the two ConvNeXt encoders: how many of the 4 stages to keep.
            None keeps all (stride 32: 4 s become 13-16 frames); 3 drops the last stage
            (stride 16, twice the frames and frequency positions, half the channels).
        mixed_precision: True runs the encoder under `torch.autocast` when the input is on a
            GPU (the trainer does not do that for models that take the waveform); the
            preprocessing and the head stay in float32. Off by default and NOT tested: the
            module was written and checked on a machine without a GPU.
        d: channels of the frame series inside the sequence head.
        temporal: kind of temporal module in the head: 'conv' | 'gru' | 'attn' | 'none'.
        n_temporal: number of layers of the temporal module.
        drop: dropout in the sequence head.
        head: kind of classifier head (`layers.registry.build_head`).
        head_kw: dict of extra keyword arguments for the classifier head.

    The input must be a waveform (B, N) at 32 kHz. `forward` returns the dict of
    `layers.sequence_head.SequenceHead`: `logits`, `emb`, `att`, `frames`, `frame_logits`.
    `load_report` says which parameter names the pretrained checkpoint did not cover.
    """

    wave_input = True  # the trainer passes the input as is (no spectrogram augmentation)
    backbone_prefixes = ('enc.',)  # parameter-name prefixes that get `backbone_lr_factor`

    def __init__(
        self,
        n_classes=7,
        encoder='ast',
        rate='half_speed',
        pretrained=True,
        freeze_encoder=False,
        encoder_stages=None,
        mixed_precision=False,
        d=192,
        temporal='conv',
        n_temporal=3,
        drop=0.2,
        head='factorized',
        head_kw=None,
    ):
        super().__init__()
        if encoder not in ENCODERS:
            raise ValueError(f'unknown encoder {encoder!r}; choose from {sorted(ENCODERS)}')
        if rate not in ('half_speed', 'resample'):
            raise ValueError("rate must be 'half_speed' or 'resample'")
        spec = ENCODERS[encoder]
        self.encoder_name = encoder
        self.freeze_encoder = freeze_encoder
        self.mixed_precision = mixed_precision
        self._prepare = spec['prepare']
        self._encode = spec['encode']

        # --- no front-end of ours: every encoder brings its own preprocessing (`self.pre`)
        self.frontend = None

        # --- sample rate: 16 kHz encoders get the clip at half speed or resampled
        if spec['sample_rate'] == 16000 and rate == 'resample':
            self.resample = HalveSampleRate()
        else:
            self.resample = None

        # --- pretrained encoder and its preprocessing
        options = dict(encoder_stages=encoder_stages)
        self.enc, self.pre, feature_size, self.load_report = spec['build'](
            spec, pretrained, options
        )
        if freeze_encoder:
            self.enc.eval()
            for parameter in self.enc.parameters():
                parameter.requires_grad_(False)

        # --- feature map -> frame series: fold the remaining frequency positions into channels
        self.fold = FreqToChannels()

        # --- frame series -> clip embedding -> classifier (shared with the other backbones)
        self.head = SequenceHead(
            feature_size['channels'] * feature_size['n_freq'],
            n_classes,
            d,
            temporal,
            n_temporal,
            drop=drop,
            head=head,
            head_kw=head_kw,
        )

    def train(self, mode=True):
        """Switch train / eval mode as usual, but a frozen encoder always stays in eval mode."""
        super().train(mode)
        if self.freeze_encoder:
            self.enc.eval()
        return self

    def encoder_input(self, wave):
        """Waveform (B, N) at 32 kHz -> what the encoder is fed (its spectrogram or waveform)."""
        if self.resample is not None:
            wave = self.resample(wave)  # (B, N / 2)   true 16 kHz
        return self._prepare(self.pre, wave)

    def frame_series(self, wave):
        """Waveform (B, N) at 32 kHz -> the encoder's frame series (B, C * F', T')."""
        encoder_input = self.encoder_input(wave)
        # gradients only when fine-tuning, and never inside a no_grad block of the caller
        needs_grad = torch.is_grad_enabled() and not self.freeze_encoder
        use_autocast = self.mixed_precision and wave.is_cuda
        with torch.set_grad_enabled(needs_grad), torch.autocast('cuda', enabled=use_autocast):
            feature_map = self._encode(self.enc, encoder_input)  # (B, C, F', T')
        return self.fold(feature_map.float())  # (B, C * F', T')

    def forward(self, wave):
        series = self.frame_series(wave)  # e.g. AST at half speed, 4 s: (B, 9216, 79)
        outputs = self.head(series)  # dict: logits (B, n_classes), emb (B, 128), frames, ...
        return outputs


# %% Quick look: these models cannot be built offline, so the cell only lists the encoders
if __name__ == '__main__':
    print('PretrainedAudioTemporal needs a download for every encoder; no demo is run here.')
    print('Check one with the real weights: python -m tests.check_pretrained_audio ast')
    for name, entry in ENCODERS.items():
        print(f'  {name:17s} {entry["sample_rate"]} Hz  {entry["source"]}')
        print(f'  {"":17s} licence: {entry["licence"]}; packages: {", ".join(entry["packages"])}')
