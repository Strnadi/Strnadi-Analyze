"""An embedding whose class places are learned, but kept apart.

`losses/fixed_prototypes.py` gives every class a direction that is a constant of the code. That
makes two trainings comparable, at a price: the directions are orthogonal by decree, so the
embedding cannot say that two dialects sound alike (measured on the 0.19 M network: -0.19
points, within noise, `merged_190k_tags_fixed_directions`).

Here the class directions are parameters of the model (`model/strnadnet_places.py`). They start
at the fixed directions (so every training starts from the same layout) and then move wherever
the data pulls them. Three terms:

    pull        cosine-margin cross-entropy between a hand-labelled clip and the class places,
                as in the fixed version, but the places receive the gradient too
    apart       no two places may come closer than an angle: squared hinge on their cosine above
                `closest` (0.5 = at least 60 degrees). This is the guarantee asked for: two
                classes can never end up in one place, however alike they sound
    stay        optional: squared distance to the places of an earlier training (`previous`), so
                that a retraining refines the map instead of redrawing it. Classes that did not
                exist then are free to find their own place

`place_coordinates` is the 2-D read-out. It uses the model's own places, so it stays valid when
they move: a clip that is all "BC" sits on the BC anchor whichever direction BC has drifted to.
Two trainings can still be compared in the full embedding by `align`, the rotation that turns
one set of places onto the other.

`losses/species_atlas.py` (`LearnedSpeciesAtlas`) is the same idea one level up, for several
species in one embedding.
"""

import numpy as np
import torch
import torch.nn.functional as F

from config import CLASSES
from losses.fixed_prototypes import MAP_ANCHORS


def apart_loss(places, closest=0.5, groups=None, closest_between_groups=0.0, together=None):
    """Squared hinge on the cosine between every pair of places.

    Args:
        places: (K, D).
        closest: largest cosine allowed between two places (of the same group).
        groups: optional (K,) group index (species) of every place. Pairs from different groups
            may not exceed `closest_between_groups`; pairs from one group, when `together` is
            given, may not fall below it either (the classes of a species stay neighbours).
    """
    unit = F.normalize(places.float(), dim=1)
    cosines = unit @ unit.T
    upper = torch.triu(torch.ones_like(cosines, dtype=torch.bool), diagonal=1)
    if groups is None:
        return F.relu(cosines[upper] - closest).pow(2).mean() if upper.any() else cosines.sum() * 0
    same = groups[:, None] == groups[None, :]
    limit = torch.where(same, closest, closest_between_groups)
    penalty = F.relu(cosines - limit).pow(2)
    if together is not None:
        penalty = penalty + torch.where(same, F.relu(together - cosines).pow(2), 0.0)
    return penalty[upper].mean() if upper.any() else cosines.sum() * 0


def learned_place_loss(embedding, places, targets, is_hard, scale=16.0, margin=0.2, closest=0.5,
                       apart_weight=10.0, previous=None, stay_weight=1.0):  # fmt: skip
    """pull + apart (+ stay), see the module text.

    Args:
        embedding: (B, D) clip embeddings.
        places: (n_classes, D) the model's class places (a parameter).
        targets: (B, n_classes); only rows with a hard (one-hot) label pull.
        is_hard: (B,) bool.
        previous: optional (n_classes, D) places of an earlier training; rows of NaN are classes
            it did not have.
    """
    loss = apart_weight * apart_loss(places, closest)
    if is_hard.any():
        cosines = (
            F.normalize(embedding[is_hard].float(), dim=1) @ F.normalize(places.float(), dim=1).T
        )
        one_hot = targets[is_hard].float()
        loss = loss + F.cross_entropy(scale * (cosines - margin * one_hot), one_hot.argmax(1))
    else:
        loss = loss + embedding.sum() * 0.0
    if previous is not None:
        known = ~torch.isnan(previous).any(1)
        difference = F.normalize(places[known].float(), dim=1) - F.normalize(
            previous[known].to(places.device), dim=1
        )
        loss = loss + stay_weight * difference.pow(2).sum(1).mean()
    return loss


def place_coordinates(embedding, places):
    """Embeddings (N, D) and the model's places (n_classes, D), numpy -> (N, 2) on the map of
    `MAP_ANCHORS`: the class anchors weighted by the cosine to every class place."""
    embedding, places = np.asarray(embedding, np.float32), np.asarray(places, np.float32)
    unit = embedding / np.linalg.norm(embedding, axis=1, keepdims=True).clip(1e-6)
    places = places / np.linalg.norm(places, axis=1, keepdims=True).clip(1e-6)
    anchors = np.array([MAP_ANCHORS[name] for name in CLASSES], np.float32)
    return (unit @ places.T).clip(0) @ anchors


def align(places, reference):
    """The rotation (D, D) that turns `places` onto `reference` as well as a rotation can
    (orthogonal Procrustes): `embedding @ rotation` is then comparable with embeddings of the
    training `reference` came from. Also returns the mean cosine of the places after it."""
    places = np.asarray(places, np.float64) / np.linalg.norm(places, axis=1, keepdims=True)
    reference = np.asarray(reference, np.float64) / np.linalg.norm(reference, axis=1, keepdims=True)
    left, _, right = np.linalg.svd(places.T @ reference)
    rotation = left @ right
    return rotation.astype(np.float32), float(((places @ rotation) * reference).sum(1).mean())
