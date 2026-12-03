"""One embedding for several species: a place for every species, and inside every species a place
for each of its classes (dialects, call types, individuals).

Three versions:

- `NestedAtlas` (end of the file) is purely geometric: every leaf of a tree (species ->
  dialect -> individual, to any depth) owns one direction of the WHOLE embedding, a parameter.
  The only rule is how far apart two leaves have to be, and it depends on where their branches
  part: leaves of different species far apart, dialects of one species nearer, individuals of
  one dialect nearer still. Species are then clusters and dialects clusters inside them, with
  nothing prescribed about where any of them lies.
- `LearnedSpeciesAtlas` is its two-level case (species, class), with a 2-D read-out.
- `SpeciesAtlas` (described next) fixes every place by the name it belongs to and reads the
  embedding in two blocks. It exists for one property the learned ones cannot give: adding a
  species moves nothing, with no training at all. Its price is that nothing in it says which
  species or classes are alike.

`SpeciesAtlas` in detail:

The embedding is read in two blocks:

- the first `species_dim` numbers say WHICH SPECIES: every species has a fixed direction there;
- the remaining numbers say WHICH CLASS OF THAT SPECIES: every (species, class) has a fixed
  direction there. The block is shared: BhBl of the Yellowhammer and "trill" of another species
  may point the same way, because the class block is only ever read for the species the first
  block names.

Every direction is derived from the NAME it belongs to (a hash seeds the random generator), not
from a table. Adding a species or a class later therefore moves nothing that exists: old
embeddings, old maps and regions an expert drew stay valid. The price is that directions are
only nearly orthogonal (random unit vectors; in 32 or more dimensions their cosines are small),
which a cosine-margin loss tolerates.

The fixed read-out has four numbers per clip, `coordinates`: where the species sits on the
species plane and where the clip sits inside its species. `atlas` puts them on one plane: the
species' place plus the within-species place scaled down, a map of maps. Species are laid out on
a sunflower spiral in the order they were registered, so a new species takes the next free place
and the others keep theirs.
"""

import hashlib
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from losses.learned_places import apart_loss


def _direction(name, dim):
    """A unit vector that depends only on `name` and `dim`."""
    seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], 'little')
    vector = np.random.default_rng(seed).normal(size=dim)
    return (vector / np.linalg.norm(vector)).astype(np.float32)


def _place_in_species(index, count):
    """Classes of one species on a unit circle, in their registered order."""
    angle = 2 * math.pi * index / max(count, 1)
    return math.sin(angle), math.cos(angle)


class SpeciesAtlas:
    """Fixed directions and map places for species and their classes.

    Args:
        species: {species name: [class names]} in the order the projects were added. Append new
            species and new classes at the end: everything already there keeps its place.
        dim: size of the embedding.
        species_dim: how many of its numbers name the species (the rest name the class).
    """

    def __init__(self, species, dim=128, species_dim=32):
        assert 0 < species_dim < dim
        self.species = {name: list(classes) for name, classes in species.items()}
        self.names = list(self.species)
        self.dim, self.species_dim = dim, species_dim
        self.species_directions = torch.from_numpy(
            np.stack([_direction(f'species:{name}', species_dim) for name in self.names])
        )
        self.class_directions = {
            name: torch.from_numpy(
                np.stack(
                    [_direction(f'class:{name}:{label}', dim - species_dim) for label in classes]
                )
            )
            for name, classes in self.species.items()
        }
        # sunflower spiral: the n-th species sits at radius sqrt(n), turned by the golden angle
        golden = math.pi * (3 - math.sqrt(5))
        self.species_places = torch.tensor(
            [
                [math.sqrt(n) * math.cos(n * golden), math.sqrt(n) * math.sin(n * golden)]
                for n in range(len(self.names))
            ],
            dtype=torch.float32,
        )
        self.class_places = {
            name: torch.tensor(
                [_place_in_species(i, len(classes)) for i in range(len(classes))],
                dtype=torch.float32,
            )
            for name, classes in self.species.items()
        }

    def split(self, embedding):
        return embedding[:, : self.species_dim], embedding[:, self.species_dim :]

    def loss(self, embedding, species_index, class_index, scale=16.0, margin=0.2):
        """Cosine-margin cross-entropy on both levels.

        Args:
            embedding: (B, dim).
            species_index: (B,) index into `names`.
            class_index: (B,) index into that species' class list; -1 where only the species is
                known (the clip then trains the species block alone).
        """
        species_part, class_part = self.split(embedding.float())
        directions = self.species_directions.to(embedding.device)
        cosines = F.normalize(species_part, dim=1) @ directions.T
        one_hot = F.one_hot(species_index, len(self.names)).float()
        total = F.cross_entropy(scale * (cosines - margin * one_hot), species_index)
        for position, name in enumerate(self.names):
            rows = (species_index == position) & (class_index >= 0)
            if not rows.any():
                continue
            directions = self.class_directions[name].to(embedding.device)
            cosines = F.normalize(class_part[rows], dim=1) @ directions.T
            one_hot = F.one_hot(class_index[rows], len(directions)).float()
            share = rows.float().mean()
            total = total + share * F.cross_entropy(
                scale * (cosines - margin * one_hot), class_index[rows]
            )
        return total

    @torch.no_grad()
    def coordinates(self, embedding, species_index=None):
        """(N, 4): the place on the species plane (2) and the place inside the species (2).

        Without `species_index` every clip is read as the species its first block points at.
        Also returns that species index, (N,).
        """
        species_part, class_part = self.split(torch.as_tensor(embedding).float())
        species_cosines = F.normalize(species_part, dim=1) @ self.species_directions.T
        if species_index is None:
            species_index = species_cosines.argmax(1)
        on_species_plane = species_cosines.clamp_min(0) @ self.species_places
        on_species_plane = on_species_plane / species_cosines.clamp_min(0).sum(
            1, keepdim=True
        ).clamp_min(1e-6)
        inside = torch.zeros(len(class_part), 2)
        for position, name in enumerate(self.names):
            rows = species_index == position
            if rows.any():
                cosines = F.normalize(class_part[rows], dim=1) @ self.class_directions[name].T
                inside[rows] = cosines.clamp_min(0) @ self.class_places[name]
        return torch.cat([on_species_plane, inside], 1), species_index

    def atlas(self, embedding, species_index=None, zoom=0.35):
        """(N, 2): one plane for everything: the species' own place plus the place inside the
        species at `zoom` of the distance between neighbouring species."""
        coordinates, species_index = self.coordinates(embedding, species_index)
        return self.species_places[species_index] + zoom * coordinates[:, 2:], species_index


class LearnedSpeciesAtlas(nn.Module):
    """Places that are learned, with only their separation prescribed.

    Every (species, class) owns one direction of the whole embedding, a parameter. Nothing says
    where it lies; three rules say where it may not:

    - two classes of one species are at least `closest` apart (cosine at most 0.5: 60 degrees),
      so two dialects never share a place, however alike they sound;
    - they are at most `together` apart (cosine at least 0.2), so a species is one neighbourhood
      of the embedding and can be drawn as one region;
    - classes of different species are at least a right angle apart (`between_species`: cosine
      at most 0), so a species never lies inside another.

    Within these rules similar classes end up near each other, which the fixed version forbids.
    A species known only by name (clips without a class) pulls towards the mean of its classes.

    Start and growth: every direction starts as a random vector derived from its name, so a
    training is reproducible. `extended` returns an atlas with further species or classes whose
    existing directions are copied and, with `stay_weight`, held near where they were: a
    retraining with a new species then moves the old map little, and the new places are free.

    The 2-D read-out (`layout`, `atlas`) is computed from the learned directions: species by
    classical scaling of the angles between their centres, the classes of a species by the two
    main axes of their directions around the centre.

    Args:
        species: {species name: [class names]}.
        dim: size of the embedding.
    """

    def __init__(self, species, dim=128, closest=0.5, together=0.2, between_species=0.0,
                 apart_weight=10.0, stay_weight=1.0):  # fmt: skip
        super().__init__()
        self.species = {name: list(classes) for name, classes in species.items()}
        self.names = list(self.species)
        self.keys = [(name, label) for name, classes in self.species.items() for label in classes]
        self.closest, self.together, self.between_species = closest, together, between_species
        self.apart_weight, self.stay_weight = apart_weight, stay_weight
        start = np.stack([_direction(f'class:{name}:{label}', dim) for name, label in self.keys])
        self.places = nn.Parameter(torch.from_numpy(start))
        self.register_buffer(
            'group', torch.tensor([self.names.index(name) for name, _ in self.keys])
        )
        offsets = np.cumsum([0] + [len(classes) for classes in self.species.values()])
        self.register_buffer(
            'first', torch.tensor(offsets[:-1])
        )  # row of every species' first class
        self.register_buffer('previous', torch.full_like(self.places.data, float('nan')))

    def extended(self, species):
        """An atlas for `species` (a superset) that starts from this one and remembers it."""
        new = LearnedSpeciesAtlas(species, self.places.shape[1], self.closest, self.together,
                                  self.between_species, self.apart_weight, self.stay_weight)  # fmt: skip
        with torch.no_grad():
            for row, key in enumerate(new.keys):
                if key in self.keys:
                    new.places[row] = self.places[self.keys.index(key)]
                    new.previous[row] = F.normalize(self.places[self.keys.index(key)], dim=0)
        return new

    def loss(self, embedding, species_index, class_index, scale=16.0, margin=0.2):
        """Args as `SpeciesAtlas.loss`: `class_index` is -1 where only the species is known."""
        unit = F.normalize(embedding.float(), dim=1)
        places = F.normalize(self.places, dim=1)
        total = self.apart_weight * apart_loss(
            self.places, self.closest, self.group, self.between_species, self.together
        )
        known = class_index >= 0
        if known.any():  # the clip's own (species, class) among all places of all species
            target = self.first[species_index[known]] + class_index[known]
            cosines = unit[known] @ places.T
            one_hot = F.one_hot(target, len(places)).float()
            total = total + known.float().mean() * F.cross_entropy(
                scale * (cosines - margin * one_hot), target
            )
        if (~known).any():  # species only: the best-matching class of each species stands for it
            cosines = unit[~known] @ places.T
            per_species = torch.stack(
                [cosines[:, self.group == position].amax(1) for position in range(len(self.names))],
                1,
            )
            target = species_index[~known]
            one_hot = F.one_hot(target, len(self.names)).float()
            total = total + (~known).float().mean() * F.cross_entropy(
                scale * (per_species - margin * one_hot), target
            )
        moved = ~torch.isnan(self.previous).any(1)
        if moved.any():
            total = (
                total
                + self.stay_weight * (places[moved] - self.previous[moved]).pow(2).sum(1).mean()
            )
        return total

    @torch.no_grad()
    def closest_pairs(self, count=5):
        """The pairs of places with the largest cosine: [(cosine, key, key)], to check the rules."""
        unit = F.normalize(self.places, dim=1)
        cosines = (unit @ unit.T).triu(1) - torch.ones(len(unit), len(unit)).tril() * 2
        order = cosines.flatten().argsort(descending=True)[:count]
        return [
            (float(cosines.flatten()[i]), self.keys[i // len(unit)], self.keys[i % len(unit)])
            for i in order.tolist()
        ]

    @torch.no_grad()
    def layout(self):
        """(species places (S, 2), class places {species: (classes, 2)}) from the learned
        directions. Signs and rotation of a layout are arbitrary: fix them against an earlier
        layout with `losses.learned_places.align` on the 2-D points if the picture must not turn."""
        unit = F.normalize(self.places, dim=1).double()
        centres = F.normalize(
            torch.stack([unit[self.group == p].mean(0) for p in range(len(self.names))]), dim=1
        )
        angles = torch.acos((centres @ centres.T).clamp(-1, 1))
        centring = torch.eye(len(centres), dtype=torch.double) - 1 / len(centres)
        values, vectors = torch.linalg.eigh(-0.5 * centring @ angles.pow(2) @ centring)
        species_places = (
            vectors[:, -2:] * values[-2:].clamp_min(0).sqrt()
            if len(centres) > 2
            else torch.zeros(len(centres), 2, dtype=torch.double)
        )
        if len(centres) == 2:
            species_places[1, 0] = angles[0, 1]
        class_places = {}
        for position, name in enumerate(self.names):
            around = unit[self.group == position] - centres[position]
            if len(around) < 2:
                class_places[name] = torch.zeros(len(around), 2)
                continue
            _, _, axes = torch.linalg.svd(around - around.mean(0), full_matrices=False)
            flat = around @ axes[:2].T
            if flat.shape[1] < 2:
                flat = F.pad(flat, (0, 2 - flat.shape[1]))
            class_places[name] = (flat / flat.norm(dim=1).max().clamp_min(1e-9)).float()
        return species_places.float(), class_places

    @torch.no_grad()
    def atlas(self, embedding, zoom=0.35):
        """(N, 2) and the species read for every clip: its species' place plus, at `zoom` of the
        smallest distance between two species, the cosine-weighted place among that species'
        classes."""
        species_places, class_places = self.layout()
        unit = F.normalize(torch.as_tensor(embedding).float(), dim=1)
        cosines = unit @ F.normalize(self.places, dim=1).T
        species_index = self.group[cosines.argmax(1)]
        spacing = (
            torch.pdist(species_places).min() if len(species_places) > 1 else torch.tensor(1.0)
        )
        points = species_places[species_index].clone()
        for position, name in enumerate(self.names):
            rows = species_index == position
            if rows.any():
                weights = cosines[rows][:, self.group == position].clamp_min(0)
                inside = weights @ class_places[name] / weights.sum(1, keepdim=True).clamp_min(1e-6)
                points[rows] += zoom * spacing * inside
        return points, species_index


class NestedAtlas(nn.Module):
    """Clusters inside clusters, to any depth, in one embedding.

    Every leaf of a tree owns a learned direction. For two leaves, the level at which their
    paths part decides the band their cosine has to stay in:

        part at the root (other species)            cosine at most  `bands[0][1]`
        part one level down (same species)          cosine between  `bands[1]`
        part two levels down (same dialect)         cosine between  `bands[2]`
        ...

    With the default bands (-1, 0.0), (0.2, 0.5), (0.6, 0.85): species at least a right angle
    apart; dialects of a species between 60 and 78 degrees; individuals of a dialect between 32
    and 53 degrees. A node's place is the mean direction of its leaves, so a clip known only as
    "this species" or "this dialect" is pulled towards that node (the best-matching leaf under
    it stands for it), and reading a clip at any level is one matrix product.

    Capacity: directions that are pairwise at least a right angle apart are few (at most twice
    the size of the embedding); for hundreds of species raise `bands[0][1]` to 0.2 or 0.3, which
    allows exponentially many.

    Args:
        tree: nested dicts ending in lists of leaf names, all leaves at the same depth, e.g.
            {'yellowhammer': {'BC': ['male 1', 'male 2'], 'XB': [...]}, 'tree pipit': {...}}
            or two levels: {'yellowhammer': ['BC', 'BE'], 'ortolan': ['a', 'b']}.
        dim: size of the embedding.
        bands: (lowest, highest) cosine for pairs that part at each level, root first.
    """

    def __init__(self, tree, dim=128, bands=((-1.0, 0.0), (0.2, 0.5), (0.6, 0.85)),
                 apart_weight=10.0, stay_weight=1.0):  # fmt: skip
        super().__init__()

        def leaves(node, path):
            if isinstance(node, dict):
                return [
                    leaf for name, child in node.items() for leaf in leaves(child, path + (name,))
                ]
            return [path + (name,) for name in node]

        self.paths = leaves(tree, ())
        self.depth = len(self.paths[0])
        assert all(len(path) == self.depth for path in self.paths), 'leaves at one depth'
        assert len(bands) >= self.depth, 'a band for every level'
        self.apart_weight, self.stay_weight = apart_weight, stay_weight
        start = np.stack([_direction('/'.join(path), dim) for path in self.paths])
        self.places = nn.Parameter(torch.from_numpy(start))
        # the level at which every pair of leaves parts: 0 = different at the root
        n = len(self.paths)
        parts = torch.zeros(n, n, dtype=torch.long)
        for i, a in enumerate(self.paths):
            for j, b in enumerate(self.paths):
                parts[i, j] = next(
                    (level for level in range(self.depth) if a[level] != b[level]), self.depth
                )
        low = torch.tensor([band[0] for band in bands] + [1.0])
        high = torch.tensor([band[1] for band in bands] + [1.0])
        self.register_buffer('lowest', low[parts.clamp_max(len(bands))])
        self.register_buffer('highest', high[parts.clamp_max(len(bands))])
        self.register_buffer('pairs', torch.triu(parts < self.depth, diagonal=1))
        # for every level, which node (numbered in order of appearance) every leaf belongs to
        nodes = []
        for level in range(1, self.depth + 1):
            names = list(dict.fromkeys(path[:level] for path in self.paths))
            nodes.append(torch.tensor([names.index(path[:level]) for path in self.paths]))
        self.register_buffer('node_of_leaf', torch.stack(nodes))  # (depth, leaves)
        self.node_names = [
            list(dict.fromkeys(path[:level] for path in self.paths))
            for level in range(1, self.depth + 1)
        ]
        self.register_buffer('previous', torch.full_like(self.places.data, float('nan')))

    def separation(self):
        """Squared distance of every pair's cosine from its band, averaged."""
        unit = F.normalize(self.places, dim=1)
        cosines = unit @ unit.T
        outside = F.relu(cosines - self.highest) + F.relu(self.lowest - cosines)
        return outside[self.pairs].pow(2).mean() if self.pairs.any() else cosines.sum() * 0

    def loss(self, embedding, node, level=None, scale=16.0, margin=0.2):
        """Pull every clip towards its node, keep the leaves in their bands.

        Args:
            embedding: (B, dim).
            node: (B,) index of the clip's node at `level` (`node_names[level - 1]`).
            level: (B,) how deep each clip is labelled, 1 = top level only ... depth = a leaf
                (default: all leaves).
        """
        unit = F.normalize(embedding.float(), dim=1)
        cosines = unit @ F.normalize(self.places, dim=1).T  # (B, leaves)
        if level is None:
            level = torch.full_like(node, self.depth)
        total = self.apart_weight * self.separation()
        for depth in range(1, self.depth + 1):
            rows = level == depth
            if not rows.any():
                continue
            membership = self.node_of_leaf[depth - 1]  # (leaves,) node of every leaf at this level
            n_nodes = int(membership.max()) + 1
            # a node is as near as its nearest leaf
            per_node = torch.stack(
                [cosines[rows][:, membership == index].amax(1) for index in range(n_nodes)], 1
            )
            one_hot = F.one_hot(node[rows], n_nodes).float()
            share = rows.float().mean()
            total = total + share * F.cross_entropy(
                scale * (per_node - margin * one_hot), node[rows]
            )
        kept = ~torch.isnan(self.previous).any(1)
        if kept.any():
            moved = F.normalize(self.places[kept], dim=1) - self.previous[kept]
            total = total + self.stay_weight * moved.pow(2).sum(1).mean()
        return total

    def places_with(self, inner=()):
        """Unit directions (leaves + len(inner), dim): every leaf, then the CENTRE of every inner
        node in `inner` (paths shorter than a leaf's): the mean direction of the leaves under it.
        A class that is a whole branch, not a leaf of it (the Yellowhammer's unfinished song: a
        Yellowhammer by definition, of no dialect), has its place there."""
        places = F.normalize(self.places, dim=1)
        centres = []
        for path in inner:
            under = [i for i, leaf in enumerate(self.paths) if leaf[: len(path)] == tuple(path)]
            centres.append(F.normalize(places[under].mean(0), dim=0))
        return torch.cat([places, torch.stack(centres)]) if centres else places

    def place_loss(self, embedding, target, inner=(), scale=16.0, margin=0.2):
        """Cosine-margin cross-entropy over the leaves and the centres of `inner` together, with
        the leaves kept in their bands: a clip of a leaf class is pulled to its leaf and away
        from the centre of its branch, a clip of a branch class to the centre and away from
        every leaf.

        Args:
            embedding: (B, dim).
            target: (B,) index into `places_with(inner)`.
        """
        places = self.places_with(inner)
        cosines = F.normalize(embedding.float(), dim=1) @ places.T
        one_hot = F.one_hot(target, len(places)).float()
        total = F.cross_entropy(scale * (cosines - margin * one_hot), target)
        total = total + self.apart_weight * self.separation()
        kept = ~torch.isnan(self.previous).any(1)
        if kept.any():
            moved = F.normalize(self.places[kept], dim=1) - self.previous[kept]
            total = total + self.stay_weight * moved.pow(2).sum(1).mean()
        return total

    @torch.no_grad()
    def read(self, embedding, level=None):
        """The node every clip is nearest to at `level` (default: the leaves): (N,) indices into
        `node_names[level - 1]`, and (N,) the cosine to it."""
        level = level or self.depth
        unit = F.normalize(torch.as_tensor(embedding).float(), dim=1)
        cosines = unit @ F.normalize(self.places, dim=1).T
        best = cosines.argmax(1)
        return self.node_of_leaf[level - 1][best], cosines.amax(1)

    def extended(self, tree):
        """An atlas for a larger tree that starts from this one and holds the old leaves near
        where they are; the new ones are free to find their place."""
        new = NestedAtlas(
            tree, self.places.shape[1], apart_weight=self.apart_weight, stay_weight=self.stay_weight
        )
        new.lowest, new.highest = new.lowest.clone(), new.highest.clone()
        with torch.no_grad():
            for row, path in enumerate(new.paths):
                if path in self.paths:
                    new.places[row] = self.places[self.paths.index(path)]
                    new.previous[row] = F.normalize(self.places[self.paths.index(path)], dim=0)
        return new
