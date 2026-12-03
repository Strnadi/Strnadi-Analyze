"""Fit the tree read-out of a trained run: the tree without retraining the network.

    python -m tools.fit_tree_readout <run> [--class-power 0.5] [--steps 600] [--no-save]

`model/tree_readout.py` is a linear map of the embedding and the places of the tree (species,
their classes inside them, the unfinished song as the Yellowhammer branch itself). This fits it
on the embedding of a network that was trained without any tree, and leaves the network alone.

Two things are done:

1. **How good is it?** For every fold: the fold model embeds all clips, the read-out is fitted
   on the hand-labelled clips of the other folds and read on the held-out ones. Reported: how
   often the nearest place has the right species and the right class (next to the class head on
   the same clips), how close a clip is to its own place, to the nearest other place of its
   species and to another species, and the distances between the places themselves. Written to
   `results/tree_readout_<run>.json`.
2. **The one to ship.** If the run has an all-data model (`runs/<run>/final/model.pt`,
   `tools/train_final.py`), the read-out is fitted on all hand-labelled clips with that model
   and written beside it as `tree_readout.pt`; `serving/export_compact.py --tree-readout` puts
   it into the graph as the output `atlas`.

Fitting takes seconds: the embeddings are computed once, then a thousand weights are trained on
them. `--class-power` draws a class with probability proportional to size^(1 - power) (0: as
the clips come; 0.5: a rare class is drawn more often, which reads BlBh better and the
unfinished song slightly worse; overall the same).
"""

import argparse
import json
import os

import numpy as np
import torch

from config import CLASSES, WS
from evaluation.compression import clip_waveforms, spectrograms_of
from evaluation.report import load_run_predictions
from layers.compressed_weight import bake_weights
from model.tree_readout import TreeReadout
from training.checkpoint import load_model, save_model


@torch.no_grad()
def embed(model, spectrograms, batch=128):
    parts = [model(spectrograms[i : i + batch])['emb'] for i in range(0, len(spectrograms), batch)]
    return torch.cat(parts)


def fit(embeddings, class_index, steps=600, class_power=0.5, seed=0):
    """A `TreeReadout` fitted on (N, dim) embeddings of clips of the classes `class_index` (N,)."""
    torch.manual_seed(seed)
    readout = TreeReadout(embeddings.shape[1]).train()
    optimizer = torch.optim.AdamW(readout.parameters(), lr=3e-3, weight_decay=0.01)
    counts = torch.bincount(class_index, minlength=len(CLASSES)).float().clamp_min(1)
    chance = (1 / counts[class_index]) ** class_power
    for _ in range(steps):
        rows = torch.multinomial(chance, 512, replacement=True)
        loss = readout.loss(embeddings[rows], class_index[rows])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return readout.eval()


@torch.no_grad()
def read(readout, embeddings, class_index):
    """Per clip: is the nearest place of the right species, the right class; the cosine to its
    own place, to the nearest other place of its species, to the nearest of another species."""
    cosines = readout(embeddings)
    species = [name.split('/')[0] for name in readout.place_names]
    species_of_place = torch.tensor([species.index(name) for name in species])
    own = readout.leaf_of_class[class_index]
    nearest = cosines.argmax(1)
    rows = torch.arange(len(own))
    same_species = species_of_place[None, :] == species_of_place[own][:, None]
    others = cosines.clone()
    others[rows, own] = -2
    return dict(
        species_right=(species_of_place[nearest] == species_of_place[own]).numpy(),
        class_right=(nearest == own).numpy(),
        nearest=nearest.numpy(),
        to_own=cosines[rows, own].numpy(),
        to_other_of_species=torch.where(same_species, others, torch.full_like(others, -2))
        .amax(1)
        .numpy(),
        to_other_species=torch.where(~same_species, cosines, torch.full_like(cosines, -2))
        .amax(1)
        .numpy(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('run')
    parser.add_argument('--class-power', type=float, default=0.5)
    parser.add_argument('--steps', type=int, default=600)
    parser.add_argument('--no-save', action='store_true')
    arguments = parser.parse_args()
    torch.set_num_threads(int(os.environ.get('STRNADI_THREADS', '4')))

    run = arguments.run
    table = load_run_predictions(run).reset_index(drop=True)
    labels = torch.as_tensor(table.label.map(CLASSES.index).values)
    folds = table.cv_fold.values
    head = torch.as_tensor(table[[f'p_{name}' for name in CLASSES]].values.argmax(1))
    first = bake_weights(load_model(f'{WS}/runs/{run}/fold0/model.pt'))
    print(f'{run}: {len(table)} clips; reading their audio ...', flush=True)
    spectrograms = spectrograms_of(first, clip_waveforms(table))

    # --- 1. read on held-out clips
    parts, between = {}, []
    for fold in sorted(set(folds)):
        model = bake_weights(load_model(f'{WS}/runs/{run}/fold{fold}/model.pt')).eval()
        embeddings = embed(model, spectrograms)
        train, test = np.where(folds != fold)[0], np.where(folds == fold)[0]
        readout = fit(embeddings[train], labels[train], arguments.steps, arguments.class_power)
        result = read(readout, embeddings[test], labels[test])
        result['agrees_with_head'] = (
            result.pop('nearest') == readout.leaf_of_class[head[test]].numpy()
        )
        result['label'] = labels[test].numpy()
        for key, value in result.items():
            parts.setdefault(key, []).append(value)
        with torch.no_grad():
            places = readout.atlas_directions()
            between.append((places @ places.T).numpy())
        print(f'fold {fold} done', flush=True)
    pooled = {key: np.concatenate(value) for key, value in parts.items()}
    between = np.mean(between, 0)
    names = readout.place_names
    species = np.array([name.split('/')[0] for name in names])
    is_leaf = np.arange(len(names)) < len(readout.atlas.paths)
    pairs = np.triu(np.ones((len(names), len(names)), bool), 1)
    inside = (species[:, None] == species[None, :]) & pairs & is_leaf[:, None] & is_leaf[None, :]
    has_siblings = pooled['to_other_of_species'] > -2
    summary = dict(
        places=names,
        weights=sum(p.numel() for p in readout.parameters()),
        species_right=float(pooled['species_right'].mean()),
        class_right_by_nearest_place=float(pooled['class_right'].mean()),
        class_right_by_head=float((head == labels).float().mean()),
        nearest_place_agrees_with_head=float(pooled['agrees_with_head'].mean()),
        median_cosine_to_own_place=float(np.median(pooled['to_own'])),
        median_cosine_to_nearest_other_place_of_the_species=float(
            np.median(pooled['to_other_of_species'][has_siblings])
        ),
        median_cosine_to_nearest_place_of_another_species=float(
            np.median(pooled['to_other_species'])
        ),
        cosine_between_leaves_of_one_species=[
            float(between[inside].min()),
            float(between[inside].max()),
        ],
        largest_cosine_between_species=float(between[species[:, None] != species[None, :]].max()),
        cosine_of_a_branch_class_to_the_leaves_of_its_branch={
            names[i]: [
                float(between[i][(species == species[i]) & is_leaf].min()),
                float(between[i][(species == species[i]) & is_leaf].max()),
            ]
            for i in np.where(~is_leaf)[0]
        },
        class_right_by_nearest_place_per_class={
            name: float(pooled['class_right'][pooled['label'] == index].mean())
            for index, name in enumerate(CLASSES)
        },
    )
    print(json.dumps(summary, indent=1))

    # --- 2. the read-out of the all-data model
    final = f'{WS}/runs/{run}/final/model.pt'
    if os.path.exists(final):
        model = bake_weights(load_model(final)).eval()
        readout = fit(embed(model, spectrograms), labels, arguments.steps, arguments.class_power)
        result = read(readout, embed(model, spectrograms), labels)
        print(
            f'all-data model, on the clips it was fitted on: species right '
            f'{100 * result["species_right"].mean():.2f} %, class right by the nearest place '
            f'{100 * result["class_right"].mean():.2f} %'
        )
        if not arguments.no_save:
            path = f'{WS}/runs/{run}/final/tree_readout.pt'
            save_model(path, readout.state_dict(), readout, 0, read_from=final)
            print(f'written: {path}')
    else:
        print(f'no all-data model ({final}): nothing to ship, only the held-out numbers above')
    if not arguments.no_save:
        with open(f'{WS}/results/tree_readout_{run}.json', 'w') as file:
            json.dump(summary, file, indent=1)


if __name__ == '__main__':
    main()
