"""The embedding as a tree, drawn: flat cuts through it from the whole down to one class.

    python -m evaluation.atlas_views <run> [--fold 0 | --final] [--colour source|recording|correct|longitude]
                                     [--cut BhBl,BlBh[,XB]] [--zoom yellowhammer[/BhBl]] [--separate]

An embedding of 32 numbers cannot be looked at; a flat cut through it can, and which cut is the
question. A map made by UMAP (`evaluation/embedding_map.py`) answers "are there clusters?" but
bends the space to do so: distances and directions on it mean nothing, and it is refitted for
every picture. Here every picture is a FLAT cut: two fixed directions of the embedding, chosen
from the tree, onto which every clip is projected. Nothing is fitted to the clips except where
that is said (the last level), so a clip keeps its place when clips are added, and two pictures
of the same cut can be laid over each other.

The leaves are the model's own: the learned tree of `model/strnadnet_atlas.py`; or the tree read
out of a finished network (`model/tree_readout.py`: when `tree_readout.pt` lies beside the
model, the clips are drawn in the space of that tree); or the learned
class places of `model/strnadnet_places.py` or the fixed class directions of
`losses/fixed_prototypes.py` (`--places fixed`), which were trained flat and are only grouped
into species for the drawing; or, for a model trained with none of them, the class centres of
the clips shown. One sheet, `figs/atlas_<run>_<fold or final>.png`, from the
whole to the detail:

    the tree        cosines between the leaves, grouped by species: the layout the model learned
    level 0         every clip on the plane that separates the SPECIES (the plane of the species'
                    centres; with two species its second direction is the one along which the
                    leaves spread most)
    level 1         one panel per species: its clips on the plane of ITS leaves (the two main
                    directions of the leaf places around the species' centre), coloured by class
    level 2         one panel per leaf: the clips of that class on the two main directions of
                    what is LEFT of them once the tree is taken out (their leaf's direction and
                    the plane of level 1). This is the first level fitted to the clips. It is
                    where a further level of the tree would show before it is trained:
                    recordings, sources, places. `--colour` chooses what the points say

`--cut A,B[,C]` adds a cross-section through chosen leaves: the plane through the origin and the
directions of A and B (and C), with the clips of those classes. Two leaves that are confused lie
on one line in it, and the clips between them are the confusions.

`--zoom species[/leaf]` draws only that branch, larger. `--separate` writes every panel to its
own file. The embeddings have length one (only their direction is compared), so they lie on a sphere, and
a flat cut shows that sphere from one side: the dashed unit circle is its rim on the cut. A clip
whose direction lies in the plane of the cut is on the rim; the more of its direction points out
of the plane, the nearer the middle it falls. Clusters on a ring are therefore not "on a
circle": they are the classes whose directions the cut contains.

Every panel says how well it shows what it is meant to show: the share of its clips
whose 5 nearest neighbours ON THE PICTURE have their label.

`--fold k` (default 0) shows the held-out clips of fold k through the fold's model, which never
saw their recordings. `--final` shows all clips through the model trained on all of them: a
denser picture of clips the model has seen.
"""

import argparse
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from config import CLASSES, WS, effective_run_name
from evaluation.compression import clip_waveforms, spectrograms_of
from evaluation.embedding_map import CLASS_COLOURS, leave_one_out_knn_accuracy
from evaluation.report import load_run_predictions
from layers.compressed_weight import bake_weights
from model.strnadnet_atlas import YELLOWHAMMER_TREE
from training.checkpoint import load_model

SPECIES_COLOURS = ['#c98a00', '#222222', '#2a7f62', '#7a3fa0', '#b23a48', '#3a6ea5']


# ------------------------------------------------------------------------------ the geometry
def unit(vectors):
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True).clip(1e-9)


def main_directions(points, n=2, exclude=None):
    """The n orthonormal directions along which `points` (rows) spread most, after removing
    their mean and everything along the rows of `exclude`."""
    centred = points - points.mean(0)
    if exclude is not None and len(exclude):
        basis = np.linalg.qr(np.asarray(exclude).T)[0].T  # orthonormal rows
        centred = centred - centred @ basis.T @ basis
    _, _, axes = np.linalg.svd(centred, full_matrices=False)
    axes = axes[:n]
    if len(axes) < n:  # fewer points than directions: fill with anything orthogonal
        filler = np.linalg.qr(np.vstack([axes, np.eye(points.shape[1])[: n + len(axes)]]).T)[0].T
        axes = filler[:n]
    return axes


def oriented(axes, reference):
    """Flip every axis so that `reference` (a direction) has a positive coordinate on it: the
    sign of a principal direction is arbitrary, the picture should not be."""
    signs = np.sign(axes @ reference)
    signs[signs == 0] = 1
    return axes * signs[:, None]


class Tree:
    """Leaf directions with their paths: the model's own atlas, its learned or fixed class places
    (flat: the species grouping of `YELLOWHAMMER_TREE` is then only how they are drawn), or the
    class centres of the clips shown."""

    def __init__(self, model, embeddings, labels, places='auto'):
        yellowhammer = [
            (species, leaf) for species, leaves in YELLOWHAMMER_TREE.items() for leaf in leaves
        ]

        def by_class(rows):
            return np.stack([rows[CLASSES.index(path[-1])] for path in yellowhammer])

        if places == 'auto':
            places = (
                'atlas'
                if hasattr(model, 'atlas')
                else 'learned'
                if hasattr(model, 'places')
                else 'centres'
            )
        self.branch_places = set()  # places that are the centre of a branch, not a leaf
        if places == 'atlas':
            self.paths = [tuple(name.split('/')) for name in model.place_names]
            self.places = model.atlas_directions().detach().numpy()
            self.branch_places = set(range(len(model.atlas.paths), len(self.paths)))
            self.kind = 'learned tree'
            if model.branch_classes:
                self.kind += ' (' + ', '.join(model.branch_classes) + ': the centre of its branch)'
        elif places == 'learned':
            self.paths = yellowhammer
            self.places = unit(by_class(model.places.detach().numpy()))
            self.kind = (
                'learned class places (trained flat; grouped by species only for the drawing)'
            )
        elif places == 'fixed':
            from losses.fixed_prototypes import fixed_prototypes

            self.paths = yellowhammer
            self.places = unit(by_class(fixed_prototypes(embeddings.shape[1]).numpy()))
            self.kind = (
                'fixed class directions (trained flat; grouped by species only for the drawing)'
            )
        else:
            self.paths = yellowhammer
            centres = [embeddings[labels == CLASSES.index(path[-1])].mean(0) for path in self.paths]
            self.places = unit(np.stack(centres))
            self.kind = (
                'no trained places: the class centres of the clips shown stand in for the leaves'
            )
        self.species = list(dict.fromkeys(path[0] for path in self.paths))
        self.species_of_leaf = np.array([self.species.index(path[0]) for path in self.paths])
        self.leaf_of_class = np.array(
            [[path[-1] for path in self.paths].index(name) for name in CLASSES]
        )
        self.centres = unit(
            np.stack(
                [self.places[self.species_of_leaf == s].mean(0) for s in range(len(self.species))]
            )
        )

    def leaves_of(self, species):
        return np.where(self.species_of_leaf == self.species.index(species))[0]


def species_plane(tree):
    """Level 0: the plane of the species' centres; with two species, their difference and the
    direction along which the leaves spread most beside it."""
    if len(tree.species) >= 3:
        axes = main_directions(tree.centres, 2)
    else:
        first = (
            unit(tree.centres[0] - tree.centres[-1])
            if len(tree.species) == 2
            else main_directions(tree.places, 1)[0]
        )
        second = main_directions(tree.places, 1, exclude=[first])[0]
        axes = np.stack([first, second])
    return oriented(axes, tree.places[0]), tree.centres.mean(0)


def leaf_plane(tree, species, second=False):
    """Level 1: the two main directions of a species' leaf places around its centre. Five leaves
    span four directions, so one plane cannot keep them all apart: `second` gives the plane of
    the third and fourth direction, on which the leaves that fall together on the first part."""
    leaves = tree.leaves_of(species)
    centre = tree.centres[tree.species.index(species)]
    needed = 4 if second else 2
    if len(leaves) < needed + 1:
        return None, centre
    return oriented(
        main_directions(tree.places[leaves], needed)[needed - 2 :],
        tree.places[leaves[0]] - centre,
    ), centre


def cut_plane(tree, names):
    """The plane through the origin and two (three: through the three points) leaf directions."""
    leaves = [[path[-1] for path in tree.paths].index(name) for name in names]
    points = tree.places[leaves]
    if len(points) == 2:
        first = unit(points[1] - points[0])
        second = unit(points.mean(0) - (points.mean(0) @ first) * first)
        return np.stack([first, second]), np.zeros(points.shape[1])
    first = unit(points[1] - points[0])
    rest = points[2] - points[0]
    second = unit(rest - (rest @ first) * first)
    return np.stack([first, second]), points[0]


# ------------------------------------------------------------------------------- the drawing
def colours_of(table, how):
    """(colour per clip, legend entries) for the detail panels."""
    if how == 'source':
        names = list(table.src.value_counts().index)
        palette = plt.get_cmap('tab10')
        lookup = {name: palette(i % 10) for i, name in enumerate(names)}
        return [lookup[name] for name in table.src], [(name, lookup[name]) for name in names[:8]]
    if how == 'recording':
        names = list(table.grp.value_counts().index[:9])
        palette = plt.get_cmap('tab10')
        lookup = {name: palette(i) for i, name in enumerate(names)}
        colours = [lookup.get(name, (0.8, 0.8, 0.8, 0.6)) for name in table.grp]
        return colours, [(str(name)[:14], lookup[name]) for name in names] + [
            ('other recordings', (0.8, 0.8, 0.8, 1))
        ]
    if how == 'correct':
        right = table.predicted.values == table.label.values
        return ['#2a7f62' if ok else '#d62728' for ok in right], [
            ('class head right', '#2a7f62'),
            ('wrong', '#d62728'),
        ]
    values = table.lon.astype(float).values
    low, high = np.nanpercentile(values, [2, 98]) if np.isfinite(values).any() else (0, 1)
    scaled = np.clip((values - low) / max(high - low, 1e-9), 0, 1)
    colours = [
        plt.get_cmap('viridis')(v) if np.isfinite(v) else (0.8, 0.8, 0.8, 0.6) for v in scaled
    ]
    return colours, [
        (f'{low:.1f} E', plt.get_cmap('viridis')(0.0)),
        (f'{high:.1f} E', plt.get_cmap('viridis')(1.0)),
    ]


def shown_share(points, labels):
    if len(points) < 12 or len(set(labels)) < 2:
        return None
    return leave_one_out_knn_accuracy(points, np.asarray(labels))


def scatter(axis, points, colours, title, note=None, rim=None):
    """`rim`: where the origin of the embedding lies on the picture; the unit circle around it
    is drawn. The embeddings have length one, so a clip whose direction lies wholly in the plane
    of the cut is ON that circle, and the further its direction points out of the plane, the
    nearer the middle it falls: the ring of clusters is the sphere seen flat, not a ring."""
    if rim is not None:
        angle = np.linspace(0, 2 * np.pi, 200)
        axis.plot(
            rim[0] + np.cos(angle),
            rim[1] + np.sin(angle),
            color='#bbbbbb',
            lw=0.8,
            ls='--',
            zorder=0,
        )
        axis.plot([rim[0]], [rim[1]], marker='+', color='#999999', ms=8, zorder=0)
    axis.scatter(points[:, 0], points[:, 1], c=colours, s=7, alpha=0.65, linewidths=0)
    axis.set_title(title, fontsize=10)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_aspect('equal', adjustable='datalim')
    if note:
        axis.text(
            0.01, 0.01, note, transform=axis.transAxes, fontsize=7.5, color='#444444', va='bottom'
        )


def mark_leaves(axis, tree, leaves, plane, origin):
    """A star on every leaf; a diamond on a class that is the centre of its branch."""
    for leaf in leaves:
        x, y = (tree.places[leaf] - origin) @ plane.T
        colour = CLASS_COLOURS.get(tree.paths[leaf][-1], '#555555')
        is_branch = leaf in tree.branch_places
        axis.scatter(
            [x], [y], marker='D' if is_branch else '*', s=90 if is_branch else 260, c=[colour],
            edgecolors='black' if is_branch else 'white', linewidths=1.2, zorder=5,
        )  # fmt: skip
        axis.annotate(
            tree.paths[leaf][-1] + (' (the branch)' if is_branch else ''),
            (x, y),
            xytext=(6, 6),
            textcoords='offset points',
            fontsize=9,
            weight='bold',
        )


def draw_tree(axis, tree):
    """The cosines between the places, species by species; inside a species the classes that
    are the branch itself (its centre) come first, then its leaves."""
    order = sorted(
        range(len(tree.paths)),
        key=lambda place: (tree.species_of_leaf[place], place not in tree.branch_places, place),
    )
    cosines = (tree.places @ tree.places.T)[np.ix_(order, order)]
    image = axis.imshow(cosines, vmin=-0.6, vmax=1, cmap='RdYlBu_r')
    names = [
        tree.paths[place][-1] + (' (centre)' if place in tree.branch_places else '')
        for place in order
    ]
    axis.set_xticks(range(len(names)), names, rotation=60, fontsize=8)
    axis.set_yticks(range(len(names)), names, fontsize=8)
    for i in range(len(names)):
        for j in range(len(names)):
            axis.text(j, i, f'{cosines[i, j]:.2f}', ha='center', va='center', fontsize=6.5)
    start = 0
    for index, species in enumerate(tree.species):
        size = int((tree.species_of_leaf == index).sum())
        colour = SPECIES_COLOURS[index % 6]
        axis.add_patch(
            plt.Rectangle((start - 0.5, start - 0.5), size, size, fill=False, lw=2.2, ec=colour)
        )
        axis.text(
            len(names) - 0.4,
            start + size / 2 - 0.5,
            species,
            fontsize=9,
            color=colour,
            va='center',
            rotation=270,
        )
        start += size
    axis.set_title('the tree: cosines between the places', fontsize=10)
    return image


def legend(axis, entries, **kw):
    handles = [
        plt.Line2D([], [], marker='o', ls='', color=colour, label=name, markersize=6)
        for name, colour in entries
    ]
    axis.legend(handles=handles, fontsize=7.5, frameon=False, **kw)


# ---------------------------------------------------------------------------------- the sheet
@torch.no_grad()
def embed(model, table, readout=None):
    """Unit embeddings (N, D) of the clips; with a tree read-out, in the space of its tree."""
    spectrograms = spectrograms_of(model, clip_waveforms(table))
    parts = [model(spectrograms[i : i + 64])['emb'] for i in range(0, len(spectrograms), 64)]
    embeddings = torch.cat(parts)
    if readout is not None:
        return readout.place(embeddings).numpy()
    return unit(embeddings.numpy())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('run')
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--final', action='store_true')
    parser.add_argument(
        '--colour', default='source', choices=['source', 'recording', 'correct', 'longitude']
    )
    parser.add_argument(
        '--cut',
        action='append',
        default=[],
        help='leaves, comma-separated; may be given more than once',
    )
    parser.add_argument('--zoom', help='species or species/leaf: draw only that branch')
    parser.add_argument('--separate', action='store_true')
    parser.add_argument(
        '--places', default='auto', choices=['auto', 'atlas', 'readout', 'learned', 'fixed', 'centres'],
        help="where the leaves are: the model's atlas, its learned class places, the fixed class directions, or the class centres of the clips shown (auto: the first the model has)",
    )  # fmt: skip
    arguments = parser.parse_args()
    torch.set_num_threads(int(os.environ.get('STRNADI_THREADS', '4')))

    run = effective_run_name(arguments.run)
    table = load_run_predictions(arguments.run).reset_index(drop=True)
    if arguments.final:
        source, checkpoint = 'final', f'{WS}/runs/{run}/final/model.pt'
    else:
        source, checkpoint = (
            f'fold{arguments.fold}',
            f'{WS}/runs/{run}/fold{arguments.fold}/model.pt',
        )
        table = table[table.cv_fold == arguments.fold].reset_index(drop=True)
    model = bake_weights(load_model(checkpoint)).eval()
    labels = table.label.map(CLASSES.index).values
    # a tree read-out fitted on this model (`tools/fit_tree_readout.py`) lies beside it
    readout_path = os.path.join(os.path.dirname(checkpoint), 'tree_readout.pt')
    wanted = arguments.places == 'readout' or (
        arguments.places == 'auto' and not hasattr(model, 'atlas') and os.path.exists(readout_path)
    )
    if wanted:
        readout = load_model(readout_path).eval()
        embeddings = embed(model, table, readout)
        tree = Tree(readout, embeddings, labels, 'atlas')
        tree.kind = tree.kind.replace(
            'learned tree', 'tree read out of the finished network by a linear map'
        )
    else:
        embeddings = embed(model, table)
        tree = Tree(model, embeddings, labels, arguments.places)
    leaf = tree.leaf_of_class[labels]
    species = tree.species_of_leaf[leaf]
    class_colours = np.array([CLASS_COLOURS[name] for name in table.label])
    detail_colours, detail_legend = colours_of(table, arguments.colour)
    detail_colours = np.array(detail_colours, dtype=object)
    what = (
        'all clips, the model trained on them'
        if arguments.final
        else f'held-out clips of fold {arguments.fold}'
    )

    panels = []  # (file suffix, title, draw function)

    def level0(axis):
        plane, origin = species_plane(tree)
        points = (embeddings - origin) @ plane.T
        share = shown_share(points, species)
        scatter(axis, points, class_colours, 'level 0: every clip on the plane of the species',
                f'{len(points)} clips; species of the 5 nearest on the picture right: {100 * share:.1f} %' if share else None,
                rim=-origin @ plane.T)  # fmt: skip
        for index, name in enumerate(tree.species):
            x, y = (tree.centres[index] - origin) @ plane.T
            axis.annotate(name, (x, y), fontsize=11, weight='bold', color=SPECIES_COLOURS[index % 6],
                          ha='center', bbox={'fc': 'white', 'ec': SPECIES_COLOURS[index % 6], 'alpha': 0.8, 'boxstyle': 'round'})  # fmt: skip
        legend(axis, [(name, CLASS_COLOURS[name]) for name in CLASSES], loc='upper right')

    def level1(name, second=False):
        def draw(axis):
            rows = species == tree.species.index(name)
            plane, origin = leaf_plane(tree, name, second)
            if plane is None:  # a species of one or two leaves has no plane of its own
                plane = main_directions(embeddings[rows], 2, exclude=tree.places)
                kind = 'its clips on their two main directions beside the tree'
            elif second:
                kind = 'the third and fourth direction of its leaves'
            else:
                kind = 'its clips on the plane of its leaves'
            points = (embeddings[rows] - origin) @ plane.T
            share = shown_share(points, leaf[rows])
            scatter(axis, points, class_colours[rows], f'level 1: {name}\n{kind}',
                    f'{rows.sum()} clips' + (f'; class of the 5 nearest on the picture right: {100 * share:.1f} %' if share else ''),
                    rim=-origin @ plane.T)  # fmt: skip
            mark_leaves(axis, tree, tree.leaves_of(name), plane, origin)

        return draw

    def level2(index):
        def draw(axis):
            rows = leaf == index
            path = tree.paths[index]
            taken_out = [tree.places[index]]
            plane1, _ = leaf_plane(tree, path[0])
            if plane1 is not None:
                taken_out += list(plane1)
            if rows.sum() < 4:
                axis.set_axis_off()
                axis.set_title(f'level 2: {path[-1]} ({rows.sum()} clips: too few)', fontsize=9)
                return
            plane = main_directions(embeddings[rows], 2, exclude=taken_out)
            points = (embeddings[rows] - embeddings[rows].mean(0)) @ plane.T
            spread = float(np.sqrt((points**2).sum(1).mean()))
            scatter(
                axis,
                points,
                list(detail_colours[rows]),
                f'level 2: {path[-1]}',
                f'{rows.sum()} clips; spread {spread:.2f}',
            )

        return draw

    def cut(names):
        def draw(axis):
            plane, origin = cut_plane(tree, names)
            chosen = [[path[-1] for path in tree.paths].index(name) for name in names]
            rows = np.isin(leaf, chosen)
            points = (embeddings[rows] - origin) @ plane.T
            share = shown_share(points, leaf[rows])
            scatter(axis, points, class_colours[rows], 'cut through ' + ', '.join(names),
                    f'{rows.sum()} clips' + (f'; class of the 5 nearest on the picture right: {100 * share:.1f} %' if share else ''),
                    rim=-origin @ plane.T)  # fmt: skip
            mark_leaves(axis, tree, chosen, plane, origin)

        return draw

    zoom = arguments.zoom.split('/') if arguments.zoom else None
    if not zoom:
        panels.append(('tree', None, lambda axis: draw_tree(axis, tree)))
        panels.append(('level0', None, level0))
    for name in tree.species:
        if not zoom or (zoom[0] == name and len(zoom) == 1):
            panels.append((f'level1_{name}'.replace(' ', '_'), None, level1(name)))
            if leaf_plane(tree, name, second=True)[0] is not None:
                suffix = f'level1_{name}_second'.replace(' ', '_')
                panels.append((suffix, None, level1(name, second=True)))
    for index, path in enumerate(tree.paths):
        if not zoom or (zoom[0] == path[0] and (len(zoom) == 1 or zoom[1] == path[-1])):
            panels.append((f'level2_{path[-1]}', None, level2(index)))
    for names in arguments.cut:
        panels.append(('cut_' + '_'.join(names.split(',')), None, cut(names.split(','))))

    os.makedirs(f'{WS}/figs', exist_ok=True)
    stem = f'{WS}/figs/atlas_{run}_{source}' + (
        f'_{"_".join(zoom)}'.replace(' ', '_') if zoom else ''
    )
    if arguments.separate:
        for suffix, _, draw in panels:
            figure, axis = plt.subplots(figsize=(7.5, 7))
            draw(axis)
            if suffix.startswith('level2'):
                legend(axis, detail_legend, loc='upper right')
            figure.tight_layout()
            figure.savefig(f'{stem}_{suffix}.png', dpi=110)
            plt.close(figure)
            print(f'{stem}_{suffix}.png')
        return

    # one sheet: the tree and level 0 on top, level 1 below, then the leaves and the cuts
    top = [p for p in panels if p[0] in ('tree', 'level0')]
    middle = [p for p in panels if p[0].startswith('level1')]
    bottom = [p for p in panels if p[0].startswith(('level2', 'cut_'))]
    columns = 4
    bottom_rows = -(-len(bottom) // columns)
    heights = ([1.25] if top else []) + ([1.25] if middle else []) + [0.8] * bottom_rows
    figure = plt.figure(figsize=(18, 5.0 * sum(heights)))
    grid = figure.add_gridspec(len(heights), 12, height_ratios=heights)
    row = 0
    if top:
        for position, (_, _, draw) in enumerate(top):
            draw(figure.add_subplot(grid[row, position * 6 : position * 6 + 6]))
        row += 1
    if middle:
        width = 12 // len(middle)
        for position, (_, _, draw) in enumerate(middle):
            draw(figure.add_subplot(grid[row, position * width : (position + 1) * width]))
        row += 1
    for position, (suffix, _, draw) in enumerate(bottom):
        axis = figure.add_subplot(
            grid[row + position // columns, (position % columns) * 3 : (position % columns) * 3 + 3]
        )
        draw(axis)
        if suffix.startswith('level2') and position == 0:
            legend(axis, detail_legend, loc='upper right')
    figure.suptitle(f'{run}: the embedding ({embeddings.shape[1]} numbers) in flat cuts; {what}; level 2 coloured by '
                    f'{arguments.colour}\nleaves: {tree.kind}', fontsize=12)  # fmt: skip
    figure.tight_layout(rect=(0, 0, 1, 0.975))
    figure.savefig(f'{stem}.png', dpi=95)
    print(f'{stem}.png')


if __name__ == '__main__':
    main()
