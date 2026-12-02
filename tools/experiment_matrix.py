"""The experiment matrix: every value of one axis against every value of another, each cell trained
with everything else held equal, and all cells evaluated in one table.

    python -m tools.experiment_matrix plan      [--matrix NAME | --rows AXIS --cols AXIS] [options]
    python -m tools.experiment_matrix check     ...   # build every cell's model, one forward pass
    python -m tools.experiment_matrix run       ...   # train the cells that are not finished
    python -m tools.experiment_matrix evaluate  ...   # score every finished cell, write the tables

Why. The single experiments of this repository mostly changed several things at once against the
run they were compared with (`docs/CONFOUNDED_COMPARISONS.md` lists them): the derivative channels
came without the median subtraction, the architectures were trained with two different noise
recipes, the tuned optimisation settings are seven changes in one bundle, "half resolution" halves
time and frequency together. A matrix cell differs from its neighbour in the row by exactly one
thing and from its neighbour in the column by exactly one thing.

Axes (`AXES`): `architecture`, `frontend` (the input representation), `head`, `recipe` (training
data and augmentation), `optimisation`. A matrix takes two of them as rows and columns and holds
the others at `BASELINE` (override with `--fixed axis=value`). Named matrices are in `MATRICES`;
`--rows` / `--cols` build any other one, `--row-values` / `--col-values` restrict it.

A cell that cannot exist is listed with its reason, never dropped silently: an architecture
without a `frontend` argument has one input representation, a head the architecture does not
offer, a model that needs a download or code that is not installed.

Cells are ordinary runs, `runs/mx__<architecture>__<frontend>__<head>__<recipe>__<optimisation>`
(`_s<seed>` for seeds above 0), with TensorBoard logs and checkpoints like every other run. A
finished run of an ordinary experiment that has exactly the cell's model and settings is used
instead of training the cell again (`--no-reuse` switches that off): the model structures and the
training settings are compared, nothing is matched by name. Runs trained on an earlier version of
the label table are marked.

`run` can be started several times at once (one process per GPU, or 2-3 on one GPU): a cell is
claimed with a file in `$STRNADI_WS/logs/matrix_claims/` before it is trained.

`evaluate` scores every cell against the current labels by clip name and writes, to
`$STRNADI_WS/results/matrix_<name>.md` and `.csv`: accuracy, macro-F1 and errors per cell (mean
over seeds); the difference of every cell from the baseline cell of its row and of its column with
a 95 % interval (paired bootstrap over recordings, per-clip correctness averaged over seeds); and
the mean effect of every column value over the rows. One seed per cell gives intervals that cover
the test clips but not the training seed (about +-0.3 points of accuracy here): use `--seeds 3`
for comparisons that have to be settled.
"""

import argparse
import contextlib
import dataclasses
import glob
import hashlib
import importlib
import inspect
import itertools
import json
import os
import time
import traceback

import numpy as np
import pandas as pd

from config import CLASSES, WS, workspace_path

AXES = ('architecture', 'frontend', 'head', 'recipe', 'optimisation')

#: The value every axis has when it is neither the rows nor the columns of a matrix.
BASELINE = {
    'architecture': 'strnadnet_900k',
    'frontend': 'median',
    'head': 'factorized',
    'recipe': 'combined',
    'optimisation': 'reference',
}

# ------------------------------------------------------------------------------- architectures
#: name -> (label, class path, constructor arguments, minutes for five folds on one RTX 4060 Ti
#: (from the queue log of 2026-11-24/25, with 2-3 runs sharing the card), what it needs from
#: outside or None). Whether a class takes `frontend`, `head`, `coord`, `drop`, `pretrained` or
#: `element_frames` is read from its constructor, not declared here.
ARCHITECTURES = {
    # --- StrnadNet and its sizes
    'strnadnet_900k': ('StrnadNet 0.90 M', 'model.strnadnet.StrnadNet', {}, 30, None),
    'strnadnet_190k': (
        'StrnadNet 0.19 M',
        'model.strnadnet.StrnadNet',
        dict(widths=(8, 16, 32, 64), d=64, emb_dim=64),
        20,
        None,
    ),
    'strnadnet_430k': (
        'StrnadNet 0.43 M',
        'model.strnadnet.StrnadNet',
        dict(widths=(12, 24, 48, 96), d=96),
        22,
        None,
    ),
    'strnadnet_2900k': (
        'StrnadNet 2.9 M',
        'model.strnadnet.StrnadNet',
        dict(widths=(32, 64, 128, 256), d=256),
        35,
        None,
    ),
    # --- StrnadNet with one component exchanged
    'strnadnet_gru': (
        'StrnadNet, GRU temporal module',
        'model.strnadnet.StrnadNet',
        dict(temporal='gru'),
        31,
        None,
    ),
    'strnadnet_self_attention': (
        'StrnadNet, self-attention temporal module',
        'model.strnadnet.StrnadNet',
        dict(temporal='attn'),
        33,
        None,
    ),
    'strnadnet_no_temporal': (
        'StrnadNet without a temporal module',
        'model.strnadnet.StrnadNet',
        dict(temporal='none'),
        25,
        None,
    ),
    'strnadnet_depthwise': (
        'StrnadNet, depthwise-separable blocks',
        'model.strnadnet.StrnadNet',
        dict(dw=True),
        41,
        None,
    ),
    'strnadnet_tonal_stem': (
        'StrnadNet, stem with long kernels for tones',
        'model.strnadnet.StrnadNet',
        dict(stem='tonal'),
        41,
        None,
    ),
    'ending_zoom_energy': (
        'coarse network + zoom on the ending found by energy',
        'model.ending_zoom.EndingZoomNet',
        {},
        64,
        None,
    ),
    'ending_zoom_attention': (
        'coarse network + zoom on the attention peak',
        'model.ending_zoom.EndingZoomNet',
        dict(locate='attention', before_s=0.7, after_s=0.5),
        64,
        None,
    ),
    # --- other architectures trained from scratch
    'fdy_crnn': ('FDY-CRNN', 'model.fdy_crnn.FDYCRNN', {}, 52, None),
    'bc_resnet': ('BC-ResNet', 'model.bc_resnet.BCResNet', dict(tau=2.0), 42, None),
    'contour_tcn': (
        '1-D network on the pitch contour',
        'model.contour_tcn.ContourTCN',
        {},
        22,
        None,
    ),
    'patch_transformer': (
        'patch transformer from scratch',
        'model.patch_transformer.PatchTransformer',
        {},
        38,
        None,
    ),
    'densenet_small': (
        'small DenseNet from scratch',
        'model.densenet_small.DenseNetSmall',
        dict(blocks=(2, 4, 8, 6)),
        50,
        None,
    ),
    # --- image backbones (ImageNet weights) with the shared temporal head
    'timm_convnext_atto': (
        'ConvNeXt-Atto (ImageNet)',
        'model.timm_temporal.TimmTemporal',
        dict(backbone='convnext_atto'),
        43,
        'timm weights',
    ),
    'timm_regnety_004': (
        'RegNetY-004 (ImageNet)',
        'model.timm_temporal.TimmTemporal',
        dict(backbone='regnety_004'),
        49,
        'timm weights',
    ),
    'timm_mobilenetv3_large': (
        'MobileNetV3-Large (ImageNet)',
        'model.timm_temporal.TimmTemporal',
        dict(backbone='mobilenetv3_large_100'),
        40,
        'timm weights',
    ),
    'timm_efficientnet_b0': (
        'EfficientNet-B0 (ImageNet)',
        'model.timm_temporal.TimmTemporal',
        dict(backbone='efficientnet_b0'),
        70,
        'timm weights',
    ),
    'timm_densenet121': (
        'DenseNet121 (ImageNet) with the temporal head',
        'model.timm_temporal.TimmTemporal',
        dict(backbone='densenet121'),
        89,
        'timm weights',
    ),
    'timm_resnet18': (
        'ResNet18 (ImageNet)',
        'model.timm_temporal.TimmTemporal',
        dict(backbone='resnet18'),
        45,
        'timm weights',
    ),
    # --- designs written on 2026-11-29, none trained yet
    'ending_patch_transformer': (
        'coarse network + fine-patch transformer on the ending',
        'model.ending_patch_transformer.EndingPatchTransformer',
        {},
        120,
        None,
    ),
    'strnadnet_relational': (
        'StrnadNet, dialect from the last two elements compared',
        'model.strnadnet_relational.RelationalStrnadNet',
        {},
        35,
        None,
    ),
    'strnadnet_causal': (
        'StrnadNet, causal in time (streaming)',
        'model.strnadnet_causal.CausalStrnadNet',
        {},
        45,
        None,
    ),
    'strnadnet_element_set': (
        'StrnadNet + set decoder for the elements (DETR style)',
        'model.strnadnet_element_set.ElementSetStrnadNet',
        {},
        40,
        None,
    ),
    # --- compressed weights (model/strnadnet_compressed.py)
    'strnadnet_190k_ternary': (
        'StrnadNet 0.19 M, ternary weights (BitNet b1.58)',
        'model.strnadnet_compressed.CompressedStrnadNet',
        dict(widths=(8, 16, 32, 64), d=64, emb_dim=64, ternary='bitnet'),
        25,
        None,
    ),
    'strnadnet_190k_2bit': (
        'StrnadNet 0.19 M, 2-bit weights',
        'model.strnadnet_compressed.CompressedStrnadNet',
        dict(widths=(8, 16, 32, 64), d=64, emb_dim=64, weight_bits=2),
        25,
        None,
    ),
    # --- the original designs
    'legacy_densenet121_attnpool': (
        'original design: DenseNet121 + patch attention pooling',
        'model.densenet121_attnpool.DenseNet121AttnPool',
        {},
        100,
        'torchvision weights',
    ),
    'legacy_mobilenetv3': (
        'older proposal: MobileNetV3',
        'model.mobilenetv3_delta.MobileNetV3Delta',
        {},
        34,
        'torchvision weights',
    ),
}

#: Architectures added by other modules register themselves here (name -> the same 5-tuple), so
#: that this file does not have to know every model: see `register_architecture`.
EXTRA_ARCHITECTURE_MODULES = ('model.pretrained_audio_temporal',)


def register_architecture(name, label, class_path, arguments=None, minutes=60, needs=None):
    """Add a row to the matrix (called from `MATRIX_ARCHITECTURES` of the model modules)."""
    ARCHITECTURES[name] = (label, class_path, dict(arguments or {}), minutes, needs)


def load_extra_architectures():
    """Import the optional model modules; each may define `MATRIX_ARCHITECTURES`, a dict
    name -> dict(label, class_path, arguments, minutes, needs). Missing modules are skipped."""
    for module_name in EXTRA_ARCHITECTURE_MODULES:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        for name, entry in getattr(module, 'MATRIX_ARCHITECTURES', {}).items():
            register_architecture(name, **entry)


#: Arguments an architecture inherits from its parent but must not be given: its own design fixes
#: them (the relational model IS a head).
NO_CHOICE = {
    'strnadnet_relational': {'head', 'head_kw'},
    'strnadnet_causal': {'frontend'},  # its causal front-end has options of its own
}
#: Architectures that read only the first channel of the spectrogram (the pitch contour is taken
#: from it): a front-end with more channels would be the same cell as its one-channel version.
FIRST_CHANNEL_ONLY = ('contour_tcn',)

# ----------------------------------------------------------------------------------- front-ends
#: The default front-end written out, so that architectures with another default of their own
#: (the legacy designs) get exactly this one in the `median` column.
DEFAULT_FRONTEND = dict(
    bank='mel', norm='median', n_bins=128, fmin=1500.0, fmax=11000.0, n_fft=1024, hop=320
)

#: name -> (label, changes to DEFAULT_FRONTEND or None for "the architecture's own default",
#: extra model arguments). Every entry changes ONE thing against `median`, except the two marked
#: "as run", which reproduce earlier experiments that changed two.
FRONTENDS = {
    'median': ('log-mel, median subtracted (default)', {}, {}),
    'own': ("the architecture's own default front-end", None, {}),
    'no_coord': ('default without the frequency-coordinate channel', {}, dict(coord=False)),
    # --- normalisation
    'percentile': ('15th percentile subtracted instead of the median', dict(norm='percentile'), {}),
    'meanstd': ('mean / standard deviation per clip', dict(norm='meanstd'), {}),
    'pcen': ('PCEN', dict(norm='pcen'), {}),
    'db': ('dB scaled per clip, NO median subtraction', dict(norm='db'), {}),
    # --- derivative channels
    'median_delta': ('default + delta, delta-delta channels', dict(norm='median_delta'), {}),
    'db_delta': ('dB without median + delta, delta-delta (legacy)', dict(norm='delta'), {}),
    # --- frequency axis and window length
    'linear256': (
        'linear axis, 256 bins 2-9.7 kHz, 64 ms window',
        dict(bank='linear', n_bins=256, fmin=2000.0, fmax=9680.0, n_fft=2048),
        {},
    ),
    'linear256_percentile': (
        'the same with the percentile floor (as run earlier)',
        dict(bank='linear', norm='percentile', n_bins=256, fmin=2000.0, fmax=9680.0, n_fft=2048),
        {},
    ),
    'multires': ('16 / 32 / 128 ms windows as channels', dict(n_fft=[512, 1024, 4096]), {}),
    'multires_percentile': (
        'the same with the percentile floor (as run earlier)',
        dict(norm='percentile', n_fft=[512, 1024, 4096]),
        {},
    ),
    # --- resolution: the two halvings apart and together
    'half_time': ('20 ms steps instead of 10 ms', dict(hop=640), {}),
    'half_frequency': ('64 bands instead of 128', dict(n_bins=64), {}),
    'half_both': ('64 bands and 20 ms steps', dict(n_bins=64, hop=640), {}),
}

# ---------------------------------------------------------------------------------------- heads
#: name -> (label, `head` argument, `head_kw`, training settings the head needs)
HEADS = {
    'factorized': ('factorised: song x complete x dialect', 'factorized', None, {}),
    'own': ("the architecture's own default head", None, None, {}),
    'linear': ('flat 7-class', 'linear', None, {}),
    'cosine_margin': ('cosine with margin 0.2', 'cosine', None, dict(margin=0.2)),
    'arcface': ('ArcFace, margin 0.2', 'arcface', None, dict(margin=0.2)),
    'mlp': ('two-layer MLP, 7 classes', 'mlp', None, {}),
}

# -------------------------------------------------------------------------------------- recipes
_COMMON = dict(
    labelled_table='data/clips_audited.csv',
    noise_bank='data/noise_bank_clean.npy',
    eval_window='center',
    samples_per_epoch=6144,
    noise_probability=0.5,
    splice_probability=0.3,
)
_WEAK = {'data/weak_v5.csv': 0.35, 'data/cf_v4.csv': 0.08, 'data/vizann_v1.csv': 0.07}
_WEAK_AND_SPANS = {
    'data/element_spans_from_tones.csv': 0.15,
    'data/weak_v5.csv': 0.25,
    'data/cf_v4.csv': 0.08,
    'data/vizann_v1.csv': 0.07,
}
_ENDING_NOISE = dict(snr_reference='ending', snr_db_range=(6.0, 26.0))
_COMBINED = dict(**_ENDING_NOISE, treble_cut_probability=0.25)

#: name -> (label, training settings, model arguments the recipe needs)
RECIPES = {
    'clips_only': ('labelled clips only, band noise', dict(snr_reference='band'), {}),
    'reference': (
        'reference: + weak songs, band noise',
        dict(extra_tables=_WEAK, snr_reference='band'),
        {},
    ),
    'ending_noise': (
        'reference with noise set by the song ending',
        dict(extra_tables=_WEAK, **_ENDING_NOISE),
        {},
    ),
    'treble_cut': (
        'reference with treble-cut counterfactuals',
        dict(extra_tables=_WEAK, snr_reference='band', treble_cut_probability=0.25),
        {},
    ),
    'combined': ('combined: ending noise + treble cut', dict(extra_tables=_WEAK, **_COMBINED), {}),
    'combined_clips_only': ('combined without the weak songs', dict(**_COMBINED), {}),
    'combined_field': (
        'combined + far field, other species, device EQ',
        dict(
            extra_tables=_WEAK,
            **_COMBINED,
            species_bank='data/species_bank.npy',
            far_field_probability=0.2,
            species_probability=0.3,
            random_eq_probability=0.3,
        ),
        {},
    ),
    'combined_fixed_directions': (
        'combined + fixed class directions',
        dict(extra_tables=_WEAK, **_COMBINED, prototype_loss_weight=0.5),
        {},
    ),
    'combined_span_rows_no_tags': (
        'combined with the span table in the draws but no tag loss',
        dict(extra_tables=_WEAK_AND_SPANS, **_COMBINED),
        {},
    ),
    'combined_tags': (
        'combined + per-frame element tags',
        dict(extra_tables=_WEAK_AND_SPANS, **_COMBINED, element_loss_weight=1.0),
        dict(element_frames=True),
    ),
    'combined_element_set': (
        'combined + element set prediction (needs the set decoder)',
        dict(extra_tables=_WEAK_AND_SPANS, **_COMBINED, element_set_loss_weight=1.0),
        dict(n_queries=8),
    ),
    'combined_tags_fixed_directions': (
        'combined + element tags + fixed class directions',
        dict(
            extra_tables=_WEAK_AND_SPANS,
            **_COMBINED,
            element_loss_weight=1.0,
            prototype_loss_weight=0.5,
        ),
        dict(element_frames=True),
    ),
}

# --------------------------------------------------------------------------------- optimisation
_REFERENCE_OPTIMISATION = dict(
    epochs=25,
    early_stopping_patience=0,
    batch_size=48,
    learning_rate=0.002,
    weight_decay=0.05,
    ema_decay=0.998,
    speed_jitter=0.02,
)
#: The seven changes of the hyper-parameter search winner, one entry each: training settings and
#: model arguments (`drop` is the dropout of the model, reference 0.2).
TUNED_COMPONENTS = {
    'learning_rate': (dict(learning_rate=0.005), {}),
    'weight_decay': (dict(weight_decay=0.1), {}),
    'epochs': (dict(epochs=40, early_stopping_patience=8), {}),
    'batch': (dict(batch_size=96), {}),
    'weight_averaging': (dict(ema_decay=0.995), {}),
    'speed': (dict(speed_jitter=0.04), {}),
    'dropout': ({}, dict(drop=0.3)),
}


def _optimisations():
    """reference, tuned, and the bundle taken apart: `tuned_without_<x>` (the winner with one of
    its seven changes reverted) and `reference_with_<x>` (the reference with one of them)."""
    table = {'reference': ('reference settings', dict(_REFERENCE_OPTIMISATION), {})}
    tuned_settings, tuned_model = dict(_REFERENCE_OPTIMISATION), {}
    for settings, model in TUNED_COMPONENTS.values():
        tuned_settings.update(settings)
        tuned_model.update(model)
    table['tuned'] = ('tuned settings (search winner)', tuned_settings, tuned_model)
    for name, (settings, model) in TUNED_COMPONENTS.items():
        without_settings = {
            key: (_REFERENCE_OPTIMISATION[key] if key in settings else value)
            for key, value in tuned_settings.items()
        }
        without_model = {key: value for key, value in tuned_model.items() if key not in model}
        table[f'tuned_without_{name}'] = (
            f'tuned, {name} as in the reference',
            without_settings,
            without_model,
        )
        table[f'reference_with_{name}'] = (
            f'reference, {name} as tuned',
            {**_REFERENCE_OPTIMISATION, **settings},
            dict(model),
        )
    return table


OPTIMISATIONS = _optimisations()

AXIS_VALUES = {
    'architecture': ARCHITECTURES,
    'frontend': FRONTENDS,
    'head': HEADS,
    'recipe': RECIPES,
    'optimisation': OPTIMISATIONS,
}

# ------------------------------------------------------------------------------- named matrices
_STRNADNET_SIZES = ['strnadnet_900k', 'strnadnet_190k']
#: name -> dict(rows=axis, cols=axis, optional row_values / col_values, optional fixed, about)
MATRICES = {
    'architecture_x_frontend': dict(
        rows='architecture',
        cols='frontend',
        about='Every architecture on every input representation: the full m x n table.',
    ),
    'architecture_x_recipe': dict(
        rows='architecture',
        cols='recipe',
        col_values=['reference', 'ending_noise', 'combined'],
        about='The architectures were compared across two noise recipes; here each gets both.',
    ),
    'architecture_x_head': dict(
        rows='architecture',
        cols='head',
        about='Every architecture that takes a head argument with every head.',
    ),
    'architecture_x_optimisation': dict(
        rows='architecture',
        cols='optimisation',
        col_values=['reference', 'tuned'],
        about='The tuned settings were found on StrnadNet: do they help the other architectures?',
    ),
    'delta_channels': dict(
        rows='architecture',
        cols='frontend',
        row_values=_STRNADNET_SIZES,
        col_values=['median', 'db', 'median_delta', 'db_delta'],
        about='Derivative channels with and without the median subtraction (the 2 x 2).',
    ),
    'resolution': dict(
        rows='architecture',
        cols='frontend',
        row_values=_STRNADNET_SIZES,
        col_values=['median', 'half_time', 'half_frequency', 'half_both'],
        fixed=dict(optimisation='tuned'),
        about='Which halving costs the accuracy: time, frequency, or only both together?',
    ),
    'tuned_bundle': dict(
        rows='architecture',
        cols='optimisation',
        row_values=_STRNADNET_SIZES,
        about='The seven changes of the tuned settings, each removed from the winner and each '
        'added to the reference alone.',
    ),
    'head_x_recipe': dict(
        rows='head',
        cols='recipe',
        col_values=['clips_only', 'reference', 'combined'],
        about='The cosine head was run on the combined recipe and the flat head on the '
        'reference; and how much of the factorised head is the weak songs it can use?',
    ),
    'frontend_x_recipe': dict(
        rows='frontend',
        cols='recipe',
        col_values=['reference', 'combined'],
        about='The front-ends were tried on the reference recipe only.',
    ),
    'recipe_x_optimisation': dict(
        rows='recipe',
        cols='optimisation',
        col_values=['reference', 'tuned'],
        about='Do the training-signal changes and the tuned settings add up for every recipe?',
    ),
    'size_x_recipe': dict(
        rows='architecture',
        cols='recipe',
        row_values=['strnadnet_190k', 'strnadnet_430k', 'strnadnet_900k', 'strnadnet_2900k'],
        fixed=dict(optimisation='tuned'),
        about='Sizes on every recipe with the tuned settings, including tags and fixed directions.',
    ),
}


# ------------------------------------------------------------------------------------ one cell
@dataclasses.dataclass(frozen=True)
class Cell:
    architecture: str
    frontend: str
    head: str
    recipe: str
    optimisation: str

    @property
    def name(self):
        return 'mx__' + '__'.join(getattr(self, axis) for axis in AXES)

    def run_name(self, seed=0):
        return self.name if seed == 0 else f'{self.name}_s{seed}'


def _model_class(class_path):
    module_name, class_name = class_path.rsplit('.', 1)
    return getattr(importlib.import_module(module_name), class_name)


def _accepts(model_class, architecture=None):
    """Names of the constructor arguments an architecture can be given. A constructor that passes
    `**kw` on to its parent takes the parent's arguments too."""
    names = set()
    for klass in model_class.__mro__:
        if '__init__' not in vars(klass):
            continue
        parameters = inspect.signature(klass.__init__).parameters
        names.update(name for name in parameters if name != 'self')
        if not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
            break
    names -= {name for name in names if name in ('kw', 'kwargs')}
    return names - NO_CHOICE.get(architecture, set())


def cell_definition(cell, pretrained=True):
    """What a cell means.

    Returns:
        (reason, None, None) when the cell cannot exist, otherwise
        (None, make_model, settings_kwargs): a function that builds the model and the keyword
        arguments of its `TrainSettings`.
    """
    _, class_path, arguments, _, _ = ARCHITECTURES[cell.architecture]
    try:
        model_class = _model_class(class_path)
    except Exception as error:  # the module itself needs something that is not installed
        return f'cannot import {class_path}: {type(error).__name__}: {error}', None, None
    accepted = _accepts(model_class, cell.architecture)
    arguments = dict(arguments)
    settings = dict(_COMMON)

    # --- front-end
    _, frontend_changes, frontend_model_arguments = FRONTENDS[cell.frontend]
    if frontend_changes is not None or frontend_model_arguments:
        if 'frontend' not in accepted:
            return (
                "the architecture has its own input and takes no `frontend` (see column 'own')",
                None,
                None,
            )
        if 'frontend' in arguments and cell.frontend != 'own':
            return 'the architecture is defined with a front-end of its own', None, None
        for name in frontend_model_arguments:
            if name not in accepted:
                return f'the architecture has no `{name}` argument', None, None
        arguments['frontend'] = {**DEFAULT_FRONTEND, **(frontend_changes or {})}
        many_channels = arguments['frontend']['norm'] in ('delta', 'median_delta', 'magma') or (
            isinstance(arguments['frontend']['n_fft'], (list, tuple))
        )
        if cell.architecture in FIRST_CHANNEL_ONLY and many_channels:
            return 'the architecture reads only the first channel of the spectrogram', None, None
        arguments.update(frontend_model_arguments)

    # --- head
    _, head_kind, head_kw, head_settings = HEADS[cell.head]
    if head_kind is None:
        pass  # 'own': the architecture's default head, nothing is passed
    elif 'head' in accepted:
        arguments['head'] = head_kind
        if head_kw:
            arguments['head_kw'] = head_kw
    else:
        return 'the architecture has one head of its own (see column `own`)', None, None
    settings.update(head_settings)

    # --- recipe and optimisation
    _, recipe_settings, recipe_model_arguments = RECIPES[cell.recipe]
    _, optimisation_settings, optimisation_model_arguments = OPTIMISATIONS[cell.optimisation]
    for name in recipe_model_arguments:
        if name not in accepted:
            return f'the recipe needs a model with `{name}`', None, None
    arguments.update(recipe_model_arguments)
    for name, value in optimisation_model_arguments.items():
        if name in accepted:
            arguments[name] = value
        # an architecture without the argument (no dropout of its own) simply keeps its design
    settings.update(recipe_settings)
    settings.update(optimisation_settings)

    # --- pretrained backbones get a tenth of the learning rate
    if 'pretrained' in accepted:
        arguments['pretrained'] = pretrained
        settings['backbone_lr_factor'] = 0.1
    settings.update(getattr(model_class, 'matrix_settings', {}))  # e.g. cached-embedding inputs

    def make_model():
        return model_class(**arguments)

    return None, make_model, settings


# ------------------------------------------------- recognising a finished run as a matrix cell
#: Settings that do not change what is trained.
_NOT_COMPARED = {
    'seed', 'folds', 'device', 'mixed_precision', 'threads', 'data_workers', 'compile_model',
    'log_test_fold_curve',
}  # fmt: skip


def _plain(value):
    """Tuples as lists, numbers as floats where JSON would not tell them apart."""
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def settings_signature(settings_dict):
    """Hash of the training settings that matter (missing fields count as their defaults)."""
    from training.settings import TrainSettings

    full = dataclasses.asdict(TrainSettings())
    full.update(settings_dict)
    compared = {key: _plain(value) for key, value in full.items() if key not in _NOT_COMPARED}
    return hashlib.sha1(json.dumps(compared, sort_keys=True).encode()).hexdigest()[:16]


def structure_signature(model):
    """Hash of everything that defines a model's architecture: every module's class, its plain
    attributes (strides, hop, percentile, dropout, ...) and the shapes of its parameters and
    buffers (a filterbank's content too, as a checksum, because it holds fmin / fmax)."""
    parts = []
    for name, module in model.named_modules():
        attributes = {
            key: value
            for key, value in vars(module).items()
            if not key.startswith('_')
            and key != 'training'
            and isinstance(value, (bool, int, float, str, tuple, list, type(None)))
        }
        parts.append((name, type(module).__qualname__, _plain(attributes)))
    for name, parameter in model.named_parameters():
        parts.append((name, list(parameter.shape)))
    for name, buffer in model.named_buffers():
        checksum = float(buffer.double().abs().sum()) if 'num_batches' not in name else 0.0
        is_statistic = name.endswith(('running_mean', 'running_var', 'num_batches_tracked'))
        parts.append((name, list(buffer.shape), 0.0 if is_statistic else round(checksum, 3)))
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _finished(run_dir, folds=5):
    return len(glob.glob(f'{run_dir}/fold*/oof.npz')) >= folds


def index_existing_runs():
    """Every finished run of the workspace: its seed, settings signature and how to rebuild its
    model. Matrix cells themselves are left out (they are found by name)."""
    import torch

    runs = []
    for settings_path in sorted(glob.glob(f'{WS}/runs/*/settings.json')):
        run_dir = os.path.dirname(settings_path)
        run = os.path.basename(run_dir)
        if run.startswith('mx__') or not _finished(run_dir):
            continue
        with open(settings_path) as file:
            stored = json.load(file)
        checkpoints = sorted(glob.glob(f'{run_dir}/fold*/model.pt'))
        if not checkpoints:
            continue
        checkpoint = torch.load(checkpoints[0], map_location='cpu', weights_only=False)
        if 'model_class' not in checkpoint:
            continue  # research-session format
        runs.append(
            dict(
                run=run,
                seed=int(stored.get('seed', 0)),
                settings=settings_signature(stored),
                model_class=checkpoint['model_class'],
                model_args=checkpoint['model_args'],
            )
        )
    return runs


def find_reusable_runs(cells, seeds):
    """{(cell, seed): run name} for finished ordinary runs that are exactly a cell."""
    existing = index_existing_runs()
    by_settings = {}
    for entry in existing:
        by_settings.setdefault((entry['settings'], entry['seed']), []).append(entry)

    structure_of_run = {}

    def run_structure(entry):
        if entry['run'] not in structure_of_run:
            try:
                model_class = _model_class(entry['model_class'])
                arguments = dict(entry['model_args'])
                if 'pretrained' in _accepts(model_class):
                    arguments['pretrained'] = False  # the structure does not depend on the weights
                structure_of_run[entry['run']] = structure_signature(model_class(**arguments))
            except Exception:
                structure_of_run[entry['run']] = None
        return structure_of_run[entry['run']]

    reusable = {}
    for cell in cells:
        reason, make_model, settings = cell_definition(cell, pretrained=False)
        if reason:
            continue
        signature = settings_signature(settings)
        candidates = [e for seed in seeds for e in by_settings.get((signature, seed), [])]
        if not candidates:
            continue
        try:
            cell_structure = structure_signature(make_model())
        except Exception:
            continue
        for entry in candidates:
            if run_structure(entry) == cell_structure:
                # several runs can be the same cell (e.g. before and after a label revision):
                # the one trained on the current label table wins, see `on_current_table`
                key = (cell, entry['seed'])
                if key not in reusable or on_current_table(entry['run']) > on_current_table(
                    reusable[key]
                ):
                    reusable[key] = entry['run']
    return reusable


_TABLE_NAMES = {}


def on_current_table(run):
    """True when the run was trained and scored on exactly the clips of the current table."""
    if 'current' not in _TABLE_NAMES:
        table = pd.read_csv(
            workspace_path('data/clips_audited.csv'), keep_default_na=False, na_values=['']
        )
        _TABLE_NAMES['current'] = set(table.name)
    names = set()
    for path in glob.glob(f'{WS}/runs/{run}/fold*/oof.npz'):
        names.update(np.load(path, allow_pickle=True)['name'].tolist())
    return names == _TABLE_NAMES['current']


# --------------------------------------------------------------------------------- the matrix
def _own_where_no_choice(cell, matrix_axes):
    """On an axis that is held fixed, an architecture that offers no choice there gets what it
    has: its own input (`frontend='own'`) when it takes no `frontend` argument, its own head
    (`head='own'`) when it takes no `head` argument. On an axis of the matrix nothing is
    replaced: the cells it cannot fill are reported as such."""
    try:
        accepted = _accepts(_model_class(ARCHITECTURES[cell.architecture][1]), cell.architecture)
    except Exception:
        return cell
    changes = {}
    if 'frontend' not in matrix_axes and 'frontend' not in accepted:
        changes['frontend'] = 'own'
    if 'head' not in matrix_axes and 'head' not in accepted:
        changes['head'] = 'own'
    return dataclasses.replace(cell, **changes) if changes else cell


def build_matrix(arguments):
    """The cells of the requested matrix.

    Returns:
        dict(name, rows, cols, row_values, col_values, fixed, about, cells), where `cells` maps
        (row value, column value) -> Cell.
    """
    if arguments.matrix:
        spec = dict(MATRICES[arguments.matrix])
        name = arguments.matrix
    else:
        spec = dict(rows=arguments.rows, cols=arguments.cols, about='')
        name = f'{arguments.rows}_x_{arguments.cols}'
    rows, cols = spec['rows'], spec['cols']
    assert rows in AXES and cols in AXES and rows != cols, 'rows and columns are two different axes'
    row_values = arguments.row_values or spec.get('row_values') or list(AXIS_VALUES[rows])
    col_values = arguments.col_values or spec.get('col_values') or list(AXIS_VALUES[cols])
    for axis, values in ((rows, row_values), (cols, col_values)):
        unknown = [value for value in values if value not in AXIS_VALUES[axis]]
        assert not unknown, f'unknown {axis}: {unknown}'
    fixed = {**BASELINE, **spec.get('fixed', {})}
    for assignment in arguments.fixed or []:
        axis, value = assignment.split('=', 1)
        assert axis in AXES and value in AXIS_VALUES[axis], f'unknown {assignment}'
        fixed[axis] = value
    # the baseline of each matrix axis is shown first
    for axis, values in ((rows, row_values), (cols, col_values)):
        if fixed[axis] in values:
            values.remove(fixed[axis])
            values.insert(0, fixed[axis])
    cells = {
        (row, col): _own_where_no_choice(Cell(**{**fixed, rows: row, cols: col}), {rows, cols})
        for row, col in itertools.product(row_values, col_values)
    }
    return dict(
        name=name, rows=rows, cols=cols, row_values=row_values, col_values=col_values,
        fixed={axis: value for axis, value in fixed.items() if axis not in (rows, cols)},
        about=spec.get('about', ''), cells=cells,
    )  # fmt: skip


def cell_states(matrix, seeds, reuse=True):
    """For every cell: `reason` it cannot exist, or per seed the run that holds it (its own or a
    reused one) or None when it still has to be trained."""
    possible = {}
    for key, cell in matrix['cells'].items():
        possible[key] = cell_definition(cell, pretrained=False)[0]
    reusable = {}
    if reuse:
        candidates = [cell for key, cell in matrix['cells'].items() if not possible[key]]
        reusable = find_reusable_runs(candidates, seeds)
    states = {}
    for key, cell in matrix['cells'].items():
        if possible[key]:
            states[key] = dict(reason=possible[key], runs={})
            continue
        runs = {}
        for seed in seeds:
            if _finished(f'{WS}/runs/{cell.run_name(seed)}'):
                runs[seed] = cell.run_name(seed)
            else:
                runs[seed] = reusable.get((cell, seed))
        states[key] = dict(reason=None, runs=runs)
    return states


def minutes_of(cell):
    minutes = ARCHITECTURES[cell.architecture][3]
    if OPTIMISATIONS[cell.optimisation][1].get('epochs', 25) > 25:
        minutes *= 1.3  # up to 40 epochs, stopped early: 26-30 in practice
    if FRONTENDS[cell.frontend][1] and FRONTENDS[cell.frontend][1].get('n_fft') not in (None, 1024):
        minutes *= 1.3
    return minutes


# ---------------------------------------------------------------------------------- commands
def command_plan(matrix, arguments):
    seeds = list(range(arguments.seeds))
    states = cell_states(matrix, seeds, reuse=not arguments.no_reuse)
    print(f'matrix {matrix["name"]}: {matrix["rows"]} ({len(matrix["row_values"])}) x '
          f'{matrix["cols"]} ({len(matrix["col_values"])}), fixed {matrix["fixed"]}, '
          f'{len(seeds)} seed(s)')  # fmt: skip
    if matrix['about']:
        print(matrix['about'])
    counts = dict(impossible=0, finished=0, reused=0, to_train=0)
    to_train_minutes = 0.0
    lines = []
    for key, cell in matrix['cells'].items():
        state = states[key]
        if state['reason']:
            counts['impossible'] += 1
            lines.append(f'  n/a      {key[0]:34s} x {key[1]:24s} {state["reason"]}')
            continue
        for seed in seeds:
            run = state['runs'][seed]
            if run is None:
                counts['to_train'] += 1
                to_train_minutes += minutes_of(cell)
                needs = ARCHITECTURES[cell.architecture][4]
                note = f'  (needs {needs})' if needs else ''
                lines.append(f'  train    {key[0]:34s} x {key[1]:24s} seed {seed}{note}')
            elif run == cell.run_name(seed):
                counts['finished'] += 1
                lines.append(f'  done     {key[0]:34s} x {key[1]:24s} seed {seed}')
            else:
                counts['reused'] += 1
                old = '' if on_current_table(run) else '  [earlier label version]'
                lines.append(f'  reuse    {key[0]:34s} x {key[1]:24s} seed {seed}  <- {run}{old}')
    if not arguments.summary:
        print('\n'.join(lines))
    print(f'cells that cannot exist: {counts["impossible"]}; runs finished: {counts["finished"]}; '
          f'reused from ordinary experiments: {counts["reused"]}; still to train: '
          f'{counts["to_train"]} (about {to_train_minutes / 60:.0f} GPU-hours on one RTX 4060 Ti, '
          f'a rough figure)')  # fmt: skip
    return counts


def command_check(matrix, arguments):
    """Build every cell's model (pretrained weights are not loaded) and push one batch through."""
    import torch

    from model.base import count_parameters

    torch.set_num_threads(int(os.environ.get('STRNADI_THREADS', 2)))
    wave = torch.randn(2, 4 * 32000) * 0.1
    failed = 0
    built = {}
    for key, cell in matrix['cells'].items():
        reason, make_model, settings = cell_definition(cell, pretrained=False)
        if reason:
            print(f'  n/a    {key[0]:34s} x {key[1]:24s} {reason}')
            continue
        try:
            from training.settings import TrainSettings

            train_settings = TrainSettings(**settings)
            model = make_model().eval()
            if train_settings.inputs != 'wave':
                print(f'  skip   {key[0]:34s} x {key[1]:24s} input is {train_settings.inputs}')
                continue
            with torch.no_grad():
                outputs = model(wave)
            assert outputs['logits'].shape == (2, len(CLASSES)), outputs['logits'].shape
            assert torch.isfinite(outputs['logits']).all(), 'non-finite output'
            if train_settings.element_loss_weight > 0:
                assert 'element_logits' in outputs, 'the recipe needs per-frame element tags'
            signature = (structure_signature(model), settings_signature(settings))
            twin = built.get(signature)
            built.setdefault(signature, key)
            same = f'  == {twin[0]} x {twin[1]}' if twin else ''
            print(
                f'  ok     {key[0]:34s} x {key[1]:24s} {count_parameters(model):>10,d} parameters{same}'
            )
        except Exception as error:
            failed += 1
            print(
                f'  ERROR  {key[0]:34s} x {key[1]:24s} {type(error).__name__}: {str(error)[:150]}'
            )
    print(f'{failed} cell(s) failed to build')
    return failed


def _claim(run):
    """True when this process got the cell (an exclusive file is the lock)."""
    directory = f'{WS}/logs/matrix_claims'
    os.makedirs(directory, exist_ok=True)
    try:
        handle = os.open(f'{directory}/{run}', os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(handle, f'{os.uname().nodename} pid {os.getpid()} {time.strftime("%F %T")}\n'.encode())
    os.close(handle)
    return True


def command_run(matrix, arguments):
    from training.fit import cross_validate
    from training.settings import TrainSettings

    seeds = list(range(arguments.seeds))
    states = cell_states(matrix, seeds, reuse=not arguments.no_reuse)
    todo = [
        (cell, seed)
        for key, cell in matrix['cells'].items()
        if not states[key]['reason']
        for seed in seeds
        if states[key]['runs'][seed] is None
    ]
    todo.sort(key=lambda item: (item[1], minutes_of(item[0])))  # first seeds first, cheap first
    if arguments.shard:
        index, count = (int(part) for part in arguments.shard.split('/'))
        todo = [item for position, item in enumerate(todo) if position % count == index]
    print(f'{len(todo)} run(s) to train', flush=True)
    trained = 0
    for cell, seed in todo:
        if arguments.limit and trained >= arguments.limit:
            break
        run = cell.run_name(seed)
        if _finished(f'{WS}/runs/{run}') or not _claim(run):
            continue
        _, make_model, settings = cell_definition(cell, pretrained=True)
        os.environ['STRNADI_SEED'] = str(seed)  # the trainer derives the run suffix and the seed
        log_path = f'{WS}/logs/{run}.txt'
        print(f'{time.strftime("%F %T")} start {run}', flush=True)
        try:
            with open(log_path, 'w') as log, contextlib.redirect_stdout(log):
                cross_validate(cell.name, make_model, TrainSettings(**settings))
            trained += 1
            print(f'{time.strftime("%F %T")} done  {run}', flush=True)
        except Exception:
            with open(log_path, 'a') as log:
                traceback.print_exc(file=log)
            # the claim stays, so the cell is not retried in a loop: delete it to try again
            print(f'{time.strftime("%F %T")} FAILED {run} (see {log_path})', flush=True)
        finally:
            os.environ.pop('STRNADI_SEED', None)


def _paired_difference(correct_a, correct_b, groups, draws=4000):
    """Accuracy difference a - b in points with a 95 % interval: recordings are resampled."""
    both = correct_a.notna() & correct_b.notna()
    difference = (correct_a - correct_b)[both].values
    if not len(difference):
        return np.nan, (np.nan, np.nan)
    codes = pd.factorize(groups[both.values])[0]
    per_group = np.bincount(codes, weights=difference)
    random = np.random.default_rng(0)
    picks = random.integers(0, len(per_group), (draws, len(per_group)))
    totals = per_group[picks].sum(1) / len(difference) * 100
    low, high = np.percentile(totals, [2.5, 97.5])
    return float(difference.mean() * 100), (float(low), float(high))


def command_evaluate(matrix, arguments):
    from sklearn.metrics import f1_score

    from tools.confusion_matrices import final_predictions
    from training.data import read_table

    seeds = list(range(arguments.seeds))
    states = cell_states(matrix, seeds, reuse=not arguments.no_reuse)
    table = read_table('data/clips_audited.csv').drop_duplicates('name').set_index('name')
    final_labels, groups = table.label, table.grp.values

    results = {}  # (row, col) -> dict
    for key, cell in matrix['cells'].items():
        state = states[key]
        if state['reason']:
            continue
        per_seed, runs_used, earlier = [], [], False
        for seed in seeds:
            run = state['runs'][seed]
            predictions = final_predictions(run, final_labels) if run else None
            if predictions is None:
                continue
            correct = (
                (predictions.predicted == predictions.label).reindex(table.index).astype(float)
            )
            per_seed.append(
                dict(
                    correct=correct,
                    accuracy=100 * float(np.nanmean(correct)),
                    macro_f1=float(
                        f1_score(
                            predictions.label,
                            predictions.predicted,
                            labels=CLASSES,
                            average='macro',
                        )
                    ),
                    errors=int((predictions.predicted != predictions.label).sum()),
                )
            )
            runs_used.append(run)
            earlier |= run != cell.run_name(seed) and not on_current_table(run)
        if not per_seed:
            continue
        accuracies = [one['accuracy'] for one in per_seed]
        results[key] = dict(
            cell=cell.name,
            runs=runs_used,
            seeds=len(per_seed),
            accuracy=float(np.mean(accuracies)),
            accuracy_sd=float(np.std(accuracies, ddof=1)) if len(accuracies) > 1 else np.nan,
            macro_f1=float(np.mean([one['macro_f1'] for one in per_seed])),
            errors_min=min(one['errors'] for one in per_seed),
            errors_max=max(one['errors'] for one in per_seed),
            earlier_labels=earlier,
            correct=pd.concat([one['correct'] for one in per_seed], axis=1).mean(1),
        )

    row_baseline, col_baseline = matrix['row_values'][0], matrix['col_values'][0]
    for (row, col), result in results.items():
        for label, other in (('row', (row, col_baseline)), ('col', (row_baseline, col))):
            if other in results and other != (row, col):
                difference, interval = _paired_difference(
                    result['correct'], results[other]['correct'], groups
                )
                result[f'vs_{label}_baseline'] = difference
                result[f'vs_{label}_baseline_low'], result[f'vs_{label}_baseline_high'] = interval

    def cell_text(key, what):
        state = states[key]
        if state['reason']:
            return 'n/a'
        if key not in results:
            return '.'
        result = results[key]
        mark = '*' if result['earlier_labels'] else ''
        if what == 'accuracy':
            spread = f' ±{result["accuracy_sd"]:.2f}' if result['seeds'] > 1 else ''
            return f'{result["accuracy"]:.2f}{spread}{mark}'
        if what == 'macro_f1':
            return f'{result["macro_f1"]:.3f}{mark}'
        if what == 'errors':
            low, high = result['errors_min'], result['errors_max']
            return f'{low}{mark}' if low == high else f'{low}-{high}{mark}'
        difference = result.get(what)
        if difference is None:
            is_baseline = (
                key[1] == col_baseline if what == 'vs_row_baseline' else key[0] == row_baseline
            )
            return 'base' if is_baseline else ''
        low, high = result[f'{what}_low'], result[f'{what}_high']
        settled = '' if low <= 0 <= high else ' !'
        return f'{difference:+.2f} [{low:+.2f}, {high:+.2f}]{settled}'

    def markdown(what):
        lines = ['| ' + ' | '.join([matrix['rows']] + matrix['col_values']) + ' |']
        lines.append('|' + '---|' * (len(matrix['col_values']) + 1))
        for row in matrix['row_values']:
            cells = [cell_text((row, col), what) for col in matrix['col_values']]
            lines.append('| ' + ' | '.join([row] + cells) + ' |')
        return '\n'.join(lines)

    report = [
        f'# Matrix `{matrix["name"]}`: {matrix["rows"]} x {matrix["cols"]}',
        '',
        matrix['about'],
        '',
        f'Held fixed: {matrix["fixed"]}. Seeds per cell: up to {len(seeds)}. Scored on the '
        f'{len(table):,} clips of the current label table, every clip by the fold model that never '
        f'saw its recording. `n/a`: the cell cannot exist; `.`: not trained yet; `*`: reused run '
        f'trained on an earlier version of the label table; `!`: the 95 % interval excludes 0.',
        '',
        '## Accuracy (%)',
        markdown('accuracy'),
        '',
        '## Macro-F1',
        markdown('macro_f1'),
        '',
        '## Errors',
        markdown('errors'),
        '',
        f'## Difference from the first column (`{col_baseline}`) in the same row, points of accuracy',
        markdown('vs_row_baseline'),
        '',
        f'## Difference from the first row (`{row_baseline}`) in the same column, points of accuracy',
        markdown('vs_col_baseline'),
        '',
        f'## Mean effect of every {matrix["cols"]} over the rows that have it',
        f'| {matrix["cols"]} | rows | mean difference from `{col_baseline}` | better (!) | worse (!) |',
        '|---|---|---|---|---|',
    ]
    for col in matrix['col_values'][1:]:
        differences = [results[(row, col)] for row in matrix['row_values'] if (row, col) in results]
        differences = [result for result in differences if 'vs_row_baseline' in result]
        if not differences:
            continue
        mean = np.mean([result['vs_row_baseline'] for result in differences])
        better = sum(result['vs_row_baseline_low'] > 0 for result in differences)
        worse = sum(result['vs_row_baseline_high'] < 0 for result in differences)
        report.append(f'| {col} | {len(differences)} | {mean:+.2f} | {better} | {worse} |')
    reasons = sorted({(key, state['reason']) for key, state in states.items() if state['reason']})
    if reasons:
        report += ['', '## Cells that cannot exist']
        report += [f'- {row} x {col}: {reason}' for (row, col), reason in reasons]
    text = '\n'.join(report)
    print(text)

    if not arguments.no_save:
        os.makedirs(f'{WS}/results', exist_ok=True)
        with open(f'{WS}/results/matrix_{matrix["name"]}.md', 'w') as file:
            file.write(text + '\n')
        rows = []
        for (row, col), result in results.items():
            entry = {matrix['rows']: row, matrix['cols']: col}
            entry.update({key: value for key, value in result.items() if key != 'correct'})
            entry['runs'] = ' '.join(entry['runs'])
            rows.append(entry)
        pd.DataFrame(rows).to_csv(f'{WS}/results/matrix_{matrix["name"]}.csv', index=False)
        print(f'\nwritten: {WS}/results/matrix_{matrix["name"]}.md and .csv')
    return results


def main():
    load_extra_architectures()
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('command', choices=['plan', 'check', 'run', 'evaluate', 'list'])
    parser.add_argument('--matrix', choices=sorted(MATRICES), help='a named matrix')
    parser.add_argument('--rows', choices=AXES)
    parser.add_argument('--cols', choices=AXES)
    parser.add_argument('--row-values', nargs='+')
    parser.add_argument('--col-values', nargs='+')
    parser.add_argument('--fixed', nargs='+', help='axis=value for the axes held fixed')
    parser.add_argument('--seeds', type=int, default=1, help='seeds per cell: 0 .. n-1')
    parser.add_argument(
        '--no-reuse', action='store_true', help='ignore runs of ordinary experiments'
    )
    parser.add_argument('--summary', action='store_true', help='plan: totals only')
    parser.add_argument('--limit', type=int, default=0, help='run: train at most this many cells')
    parser.add_argument('--shard', help='run: "i/n" trains every n-th cell, starting at i')
    parser.add_argument('--no-save', action='store_true', help='evaluate: print only')
    arguments = parser.parse_args()

    if arguments.command == 'list':
        for axis in AXES:
            print(f'\n{axis} ({len(AXIS_VALUES[axis])}), baseline {BASELINE[axis]}:')
            for name, entry in AXIS_VALUES[axis].items():
                print(f'  {name:34s} {entry[0]}')
        print('\nmatrices:')
        for name, spec in MATRICES.items():
            print(f'  {name:28s} {spec["rows"]} x {spec["cols"]}: {spec["about"]}')
        return
    if not arguments.matrix and not (arguments.rows and arguments.cols):
        arguments.matrix = 'architecture_x_frontend'
    matrix = build_matrix(arguments)
    {
        'plan': command_plan,
        'check': command_check,
        'run': command_run,
        'evaluate': command_evaluate,
    }[arguments.command](matrix, arguments)


if __name__ == '__main__':
    main()
