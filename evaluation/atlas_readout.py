"""Is the tree in the embedding? The read-out of a model trained with `atlas_weight`.

    python -m evaluation.atlas_readout <run> [<run of another seed> ...] [--no-save]

For the held-out clips of every fold, embedded by the fold model that never saw their recording
(`model/strnadnet_atlas.py`, `losses.species_atlas.NestedAtlas`):

    the leaves      the cosines between the learned leaf directions: inside their bands?
                    (leaves of one species 0.2 to 0.5, of different species at most 0)
    species         how often the nearest leaf belongs to the right species (song / no song)
    class           how often the nearest leaf IS the clip's class, next to the class head's
                    accuracy on the same clips: the tree read on its own, without the head
    clusters        the cosine of a clip to its own leaf, to the nearest other leaf of its
                    species and to the nearest leaf of another species (medians): a clip should
                    be nearest its leaf, next nearest its species, far from the rest
    between seeds   with several runs: the cosine between the same leaf of two trainings (the
                    start is the same in every training; how far does it move?)

Written to `results/atlas_readout_<run>.json`.
"""

import argparse
import json
import os

import numpy as np
import torch

from config import CLASSES, WS
from evaluation.compression import clip_waveforms, spectrograms_of
from evaluation.label_suspects import held_out_embeddings
from evaluation.report import load_run_predictions
from layers.compressed_weight import bake_weights
from training.checkpoint import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('runs', nargs='+')
    parser.add_argument('--no-save', action='store_true')
    arguments = parser.parse_args()
    torch.set_num_threads(int(os.environ.get('STRNADI_THREADS', '4')))

    run = arguments.runs[0]
    predictions = load_run_predictions(run).reset_index(drop=True)
    labels = predictions.label.map(CLASSES.index).values
    folds = np.asarray(predictions.cv_fold)
    first = bake_weights(load_model(f'{WS}/runs/{run}/fold0/model.pt'))
    spectrograms = spectrograms_of(first, clip_waveforms(predictions))
    embeddings = held_out_embeddings(run, predictions, spectrograms)
    unit = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True).clip(1e-9)

    paths = [tuple(name.split('/')) for name in first.place_names]  # leaves, then branch classes
    leaf_of_class = first.leaf_of_class.numpy()
    species_of_leaf = np.array([[p[0] for p in paths].index(path[0]) for path in paths])
    same_species = species_of_leaf[:, None] == species_of_leaf[None, :]
    upper = np.triu(np.ones((len(paths), len(paths)), bool), 1)
    is_leaf = np.arange(len(paths)) < len(first.atlas.paths)
    leaf_pairs = is_leaf[:, None] & is_leaf[None, :]

    cosines = np.zeros((len(labels), len(paths)), np.float32)
    leaf_cosines, places = [], {}
    for fold in sorted(set(folds)):
        model = load_model(f'{WS}/runs/{run}/fold{fold}/model.pt')
        leaves = model.atlas_directions().detach().numpy()
        places[fold] = leaves
        leaf_cosines.append(leaves @ leaves.T)
        rows = folds == fold
        cosines[rows] = unit[rows] @ leaves.T
    leaf_cosines = np.mean(leaf_cosines, 0)

    own_leaf = leaf_of_class[labels]
    nearest = cosines.argmax(1)
    head = predictions[[f'p_{name}' for name in CLASSES]].values.argmax(1)
    rows = np.arange(len(labels))
    own = cosines[rows, own_leaf]
    others = cosines.copy()
    others[rows, own_leaf] = -2
    in_species = np.where(same_species[own_leaf], others, -2).max(1)
    out_species = np.where(~same_species[own_leaf], cosines, -2).max(1)
    has_siblings = same_species[own_leaf].sum(1) > 1

    result = dict(
        places=['/'.join(path) for path in paths],
        cosine_between_leaves_of_one_species=[
            float(leaf_cosines[same_species & upper & leaf_pairs].min()),
            float(leaf_cosines[same_species & upper & leaf_pairs].max()),
        ],
        largest_cosine_between_species=float(leaf_cosines[~same_species].max()),
        cosine_of_a_branch_class_to_the_leaves_of_its_branch={
            '/'.join(paths[i]): [
                float(leaf_cosines[i][same_species[i] & is_leaf].min()),
                float(leaf_cosines[i][same_species[i] & is_leaf].max()),
            ]
            for i in np.where(~is_leaf)[0]
        },
        species_right=float((species_of_leaf[nearest] == species_of_leaf[own_leaf]).mean()),
        class_right_by_nearest_leaf=float((nearest == own_leaf).mean()),
        class_right_by_head=float((head == labels).mean()),
        nearest_leaf_agrees_with_head=float((nearest == leaf_of_class[head]).mean()),
        median_cosine_to_own_leaf=float(np.median(own)),
        median_cosine_to_nearest_other_leaf_of_the_species=float(
            np.median(in_species[has_siblings])
        ),
        median_cosine_to_nearest_leaf_of_another_species=float(np.median(out_species)),
        class_right_by_nearest_leaf_per_class={
            name: float((nearest == own_leaf)[labels == index].mean())
            for index, name in enumerate(CLASSES)
        },
    )
    if len(arguments.runs) > 1:
        between = []
        for other in arguments.runs[1:]:
            for fold in places:
                model = load_model(f'{WS}/runs/{other}/fold{fold}/model.pt')
                leaves = model.atlas_directions().detach().numpy()
                between.append(float((leaves * places[fold]).sum(1).mean()))
        result['same_leaf_between_two_trainings_mean_cosine'] = float(np.mean(between))
    print(json.dumps(result, indent=1))
    if not arguments.no_save:
        with open(f'{WS}/results/atlas_readout_{run}.json', 'w') as file:
            json.dump(result, file, indent=1)


if __name__ == '__main__':
    main()
