"""What do the pretrained audio encoders know about Yellowhammer dialects before any fine-tuning?

    python -m tools.probe_pretrained features <encoder> [<encoder> ...]   (once per encoder, CPU)
    python -m tools.probe_pretrained probe    <encoder> [<encoder> ...]   (seconds to minutes)
    python -m tools.probe_pretrained table                                 (all that were probed)

`<encoder>` is a key of `model.pretrained_audio_temporal.ENCODERS`, optionally with `:resample`
for the 16 kHz encoders (default: the clip at half speed), or `logmel`: our own front-end, no
encoder at all, the control that says what the probes can do with a plain spectrogram.

Fine-tuning one encoder over five folds costs GPU hours; this costs none and ranks them first.
Every encoder is frozen and run ONCE over the 3,597 audited clips (the evaluation window of each
clip, no augmentation). Kept per clip:

    pooled   mean and maximum over time of the encoder's frame series (all channels and
             frequency positions): what a linear probe is usually given
    series   the frame series itself, through a fixed random projection to 1,024 numbers per
             frame (the same matrix for every clip; it depends on nothing in the data), so that
             a temporal head can be trained on it without storing 9,216 numbers per frame

Two probes, both with the recording-grouped folds of every other experiment, trained on the
hand-labelled clips of four folds and scored on the fifth:

    linear    multinomial logistic regression on the standardised pooled features
    temporal  a small head on the series (1x1 bottleneck, two dilated convolutions, attentive
              statistics pooling, linear classifier), three seeds. A series of more than 128
              frames (encoders with 20 ms frames) is averaged down to about 100 first: the
              frame rate of our own network and of most encoders, and a quarter of the time

Neither sees the weak labels, the counterfactual clips or any augmentation that the full recipe
trains on, so the numbers are below what fine-tuning or our own recipe reach (96.96 %); they are
to be compared with each other and with the `logmel` row. Results:
`results/probe_pretrained.json`.
"""

import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import CLASSES, WS

SERIES_DIM = 1024
FEATURES = f'{WS}/emb/probe'
RESULTS = f'{WS}/results/probe_pretrained.json'


def clips():
    """The audited clips with label, fold and recording group, in a fixed order."""
    from evaluation.report import load_run_predictions

    return load_run_predictions('merged_190k_tags').reset_index(drop=True)


def projection(n_in, generator_seed=20261202):
    """A fixed random matrix (n_in, SERIES_DIM), the same on every call; identity if small."""
    if n_in <= SERIES_DIM:
        return None
    generator = torch.Generator().manual_seed(generator_seed)
    return torch.randn(n_in, SERIES_DIM, generator=generator) / SERIES_DIM**0.5


# ---------------------------------------------------------------------------------- features
@torch.no_grad()
def extract(name, batch=8):
    from evaluation.compression import clip_waveforms

    table = clips()
    waves = torch.as_tensor(np.asarray(clip_waveforms(table), dtype=np.float32))
    if name == 'logmel':
        from model.strnadnet import StrnadNet

        frontend = StrnadNet().frontend.eval()

        def series_of(wave):
            spectrogram = frontend(wave)[:, 0]  # (B, bands, frames)
            return F.avg_pool1d(spectrogram, 4)  # 40 ms frames, as most encoders have

    else:
        from model.pretrained_audio_temporal import PretrainedAudioTemporal

        encoder, _, rate = name.partition(':')
        model = PretrainedAudioTemporal(
            encoder=encoder, rate=rate or 'half_speed', freeze_encoder=True
        ).eval()
        series_of = model.frame_series

    pooled, series, matrix = [], [], None
    started = time.time()
    for start in range(0, len(waves), batch):
        frames = series_of(waves[start : start + batch]).float()  # (B, D, T)
        if matrix is None:
            matrix = projection(frames.shape[1])
            print(f'{name}: frame series {tuple(frames.shape[1:])}', flush=True)
        pooled.append(torch.cat([frames.mean(2), frames.amax(2)], 1).numpy())
        projected = frames if matrix is None else torch.einsum('bdt,dk->bkt', frames, matrix)
        series.append(projected.numpy().astype(np.float16))
        if start % (batch * 25) == 0:
            done = start + batch
            print(
                f'{name}: {done} / {len(waves)} clips, {(time.time() - started) / done:.2f} s per clip',
                flush=True,
            )
    os.makedirs(os.path.dirname(FEATURES), exist_ok=True)
    key = name.replace(':', '_')
    np.save(f'{FEATURES}_{key}_pooled.npy', np.concatenate(pooled))
    np.save(f'{FEATURES}_{key}_series.npy', np.concatenate(series))
    print(f'{name}: written, {(time.time() - started) / 60:.1f} min', flush=True)


# ------------------------------------------------------------------------------------ probes
class TemporalProbe(nn.Module):
    """Frame series (B, D, T) -> class logits: bottleneck, two dilated convolutions, attentive
    statistics pooling."""

    def __init__(self, n_in, n_classes, width=128, drop=0.3):
        super().__init__()
        self.enter = nn.Sequential(
            nn.BatchNorm1d(n_in), nn.Dropout(drop), nn.Conv1d(n_in, width, 1), nn.SiLU()
        )
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(width, width, 3, padding=d, dilation=d), nn.BatchNorm1d(width), nn.SiLU()
            )
            for d in (1, 2)
        )
        self.attention = nn.Conv1d(width, 1, 1)
        self.classifier = nn.Sequential(nn.Dropout(drop), nn.Linear(2 * width, n_classes))

    def forward(self, series):
        x = self.enter(series)
        for block in self.blocks:
            x = x + block(x)
        weights = torch.softmax(self.attention(x), 2)
        mean = (x * weights).sum(2)
        deviation = ((x - mean.unsqueeze(2)) ** 2 * weights).sum(2).clamp_min(1e-6).sqrt()
        return self.classifier(torch.cat([mean, deviation], 1))


def temporal_probe(series, labels, train, test, seed, epochs=30):
    torch.manual_seed(seed)
    model = TemporalProbe(series.shape[1], len(CLASSES))
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.05)
    steps = epochs * (len(train) // 64 + 1)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2e-3, total_steps=steps)
    x_train, y_train = torch.as_tensor(series[train]).float(), torch.as_tensor(labels[train])
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(train))
        for start in range(0, len(order), 64):
            rows = order[start : start + 64]
            loss = F.cross_entropy(model(x_train[rows]), y_train[rows], label_smoothing=0.05)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
    model.eval()
    with torch.no_grad():
        x_test = torch.as_tensor(series[test]).float()
        return (
            torch.cat([model(x_test[i : i + 256]) for i in range(0, len(test), 256)])
            .argmax(1)
            .numpy()
        )


def linear_probe(pooled, labels, train, test):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=300))
    model.fit(pooled[train], labels[train])
    return model.predict(pooled[test])


def probe(name):
    from sklearn.metrics import f1_score

    table = clips()
    labels = table.label.map(CLASSES.index).values
    folds = table.cv_fold.values
    key = name.replace(':', '_')
    pooled = np.load(f'{FEATURES}_{key}_pooled.npy')
    series = np.load(f'{FEATURES}_{key}_series.npy', mmap_mode='r')
    if series.shape[2] > 128:  # 20 ms frames: average to about 100 frames per clip
        factor = round(series.shape[2] / 100)
        series = np.concatenate(
            [
                F.avg_pool1d(torch.as_tensor(np.asarray(series[i : i + 256])).float(), factor)
                .numpy()
                .astype(np.float16)
                for i in range(0, len(series), 256)
            ]
        )
    else:
        series = np.asarray(series)
    predictions = {
        'linear': np.zeros_like(labels),
        **{f'temporal seed {s}': np.zeros_like(labels) for s in range(3)},
    }
    for fold in sorted(set(folds)):
        train, test = np.where(folds != fold)[0], np.where(folds == fold)[0]
        predictions['linear'][test] = linear_probe(pooled, labels, train, test)
        for seed in range(3):
            predictions[f'temporal seed {seed}'][test] = temporal_probe(
                series, labels, train, test, seed
            )
        print(f'{name}: fold {fold} done', flush=True)
    temporal = [float((predictions[f'temporal seed {s}'] == labels).mean()) for s in range(3)]
    result = dict(
        frame_series=list(series.shape[1:]),
        pooled_size=int(pooled.shape[1]),
        linear_accuracy=float((predictions['linear'] == labels).mean()),
        linear_macro_f1=float(f1_score(labels, predictions['linear'], average='macro')),
        temporal_accuracy=float(np.mean(temporal)),
        temporal_accuracy_spread=float(np.std(temporal)),
        temporal_macro_f1=float(
            np.mean(
                [
                    f1_score(labels, predictions[f'temporal seed {s}'], average='macro')
                    for s in range(3)
                ]
            )
        ),
        temporal_recall={
            name_: float(
                np.mean(
                    [(predictions[f'temporal seed {s}'][labels == i] == i).mean() for s in range(3)]
                )
            )
            for i, name_ in enumerate(CLASSES)
        },
    )
    everything = json.load(open(RESULTS)) if os.path.exists(RESULTS) else {}
    everything[name] = result
    with open(RESULTS, 'w') as file:
        json.dump(everything, file, indent=1)
    print(f'{name}: linear {100 * result["linear_accuracy"]:.2f} %, temporal {100 * result["temporal_accuracy"]:.2f} '
          f'+- {100 * result["temporal_accuracy_spread"]:.2f} %', flush=True)  # fmt: skip


def table():
    everything = json.load(open(RESULTS))
    print(
        '| Encoder (frozen) | Frame series | Linear probe | Temporal probe | macro-F1 | BhBl / BlBh recall |'
    )
    print('|---|---|---|---|---|---|')
    for name, r in sorted(everything.items(), key=lambda item: -item[1]['temporal_accuracy']):
        recall = r['temporal_recall']
        print(f'| {name} | {r["frame_series"][0]} x {r["frame_series"][1]} | {100 * r["linear_accuracy"]:.2f} % | '
              f'{100 * r["temporal_accuracy"]:.2f} +- {100 * r["temporal_accuracy_spread"]:.2f} % | '
              f'{100 * r["temporal_macro_f1"]:.1f} | {100 * recall["BhBl"]:.0f} / {100 * recall["BlBh"]:.0f} % |')  # fmt: skip


if __name__ == '__main__':
    torch.set_num_threads(int(os.environ.get('STRNADI_THREADS', '8')))
    command, names = sys.argv[1], sys.argv[2:]
    if command == 'table':
        table()
    for encoder_name in names:
        {'features': extract, 'probe': probe}[command](encoder_name)
