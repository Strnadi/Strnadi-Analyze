"""StrnadNet whose embedding is a tree: species are clusters, their classes clusters inside them.

The model owns a `losses.species_atlas.NestedAtlas`: one learned direction of the embedding for
every leaf of a tree, with only the distances prescribed (leaves of different species at least a
right angle apart, leaves of one species between 60 and 78 degrees). It is trained, averaged and
saved with the model, so a checkpoint is enough to read the tree out of an embedding, and
`serving/export_compact.py` adds the read-out to the graph as `atlas` (the cosine of the
embedding to every place; `atlas_places` in the metadata names them).

For the Yellowhammer project (`YELLOWHAMMER_BRANCHES`, the default) the tree has two species:

    yellowhammer:  BC, BE, BhBl, BlBh, XB
    no song:       None

and "Unfinished" is not a leaf. An unfinished song is a Yellowhammer by definition, and of no
dialect: its place is the Yellowhammer branch itself, the centre of the cluster, with the
dialects around it. A clip labelled "Unfinished" is pulled to that centre and away from every
dialect; a clip of a dialect to its leaf and away from the centre. (`YELLOWHAMMER_TREE` is the
other reading, "Unfinished" as a sixth leaf next to the dialects; `merged_34k_tags_atlas` was
trained with it.)

A further species is a further key of the tree; a further level (individuals inside a dialect)
a further nesting. `NestedAtlas.extended` keeps what exists where it is.

`forward` returns everything StrnadNet returns and `atlas_places` (leaves, emb_dim). Train with
`atlas_weight` (training/settings.py).
"""

import torch
import torch.nn.functional as F

from config import CLASSES
from losses.species_atlas import NestedAtlas
from model.strnadnet import StrnadNet

YELLOWHAMMER_TREE = {
    'yellowhammer': ['BC', 'BE', 'BhBl', 'BlBh', 'XB', 'Unfinished'],
    'no song': ['None'],
}
#: The tree in which the unfinished song is the Yellowhammer branch itself, not a leaf of it.
YELLOWHAMMER_BRANCHES = {'yellowhammer': ['BC', 'BE', 'BhBl', 'BlBh', 'XB'], 'no song': ['None']}
YELLOWHAMMER_BRANCH_CLASSES = {'Unfinished': ['yellowhammer']}


class AtlasMixin:
    """Adds the atlas to a StrnadNet (also to `model/strnadnet_compressed.py`)."""

    def add_atlas(
        self,
        tree=None,
        bands=((-1.0, 0.0), (0.2, 0.5), (0.6, 0.85)),
        branch_classes=None,
        through_attention=True,
        dim=None,
    ):
        """Args:
        tree: {species: [leaf names]} (or nested deeper).
        branch_classes: {class name: path of an inner node}: classes that are a whole branch
            (their place is its centre). Every other class has to be the last name of a leaf.
        through_attention: False keeps the tree loss from changing where the temporal attention
            looks (`atlas_embedding`).
        dim: size of the space the places live in; None: the model's embedding.
        """
        self.atlas_through_attention = through_attention
        self.atlas = NestedAtlas(
            tree or YELLOWHAMMER_TREE, dim=dim or self.emb[0].out_features, bands=bands
        )
        self.branch_classes = {name: tuple(path) for name, path in (branch_classes or {}).items()}
        self.place_names = ['/'.join(path) for path in self.atlas.paths]
        self.place_names += ['/'.join((*path, name)) for name, path in self.branch_classes.items()]
        place_of_class = [
            next(i for i, name in enumerate(self.place_names) if name.split('/')[-1] == class_name)
            for class_name in CLASSES
        ]
        # (the name it had when every class was a leaf, so that those checkpoints still load)
        self.register_buffer('leaf_of_class', torch.tensor(place_of_class))

    def atlas_directions(self):
        """Unit directions (places, emb_dim) in the order of `place_names`: the leaves, then
        the centres of the branches that are classes."""
        return self.atlas.places_with(list(self.branch_classes.values()))

    def atlas_embedding(self, outputs):
        """The embedding the tree loss is applied to (B, emb_dim), from the outputs of `forward`.

        The service finds songs from the temporal attention: every window votes for the moment
        its attention peaks (`serving/scan.py`). The tree loss, applied to the embedding as it
        is, also trains the attention weights the embedding was pooled with, and they then point
        less sharply at the ending of the song: the votes of one song spread over 0.8 instead
        of 0.5 s and 2 % of the songs of whole recordings lost their detection
        (`merged_34k_tags_tree`). With `through_attention=False` the tree loss sees the same
        embedding pooled with the attention weights held fixed: it shapes the frame series and
        the embedding layer, and the attention is trained by the class as before."""
        if self.atlas_through_attention:
            return outputs['emb']
        frames, weights = outputs['frames'], outputs['att'].detach().unsqueeze(1)
        mean = (frames * weights).sum(-1)
        deviation = (((frames - mean.unsqueeze(-1)) ** 2) * weights).sum(-1).clamp_min(1e-6).sqrt()
        linear, norm = self.emb[0], self.emb[1]
        # the same numbers as `outputs['emb']` (batch statistics; the running ones are not
        # updated a second time)
        return F.batch_norm(
            linear(torch.cat([mean, deviation], 1)), None, None, norm.weight, norm.bias, True, 0.0, norm.eps
        )  # fmt: skip

    def atlas_loss(self, embedding, class_index):
        """The tree-embedding loss for clips of these classes (`NestedAtlas.place_loss`)."""
        return self.atlas.place_loss(
            embedding, self.leaf_of_class[class_index], list(self.branch_classes.values())
        )


class StrnadNetAtlas(AtlasMixin, StrnadNet):
    """Args: those of StrnadNet, and
    tree: {species: [leaf names]} (or nested deeper); None: `YELLOWHAMMER_TREE`.
    branch_classes: {class name: path of an inner node} for classes that are a whole branch
        (`YELLOWHAMMER_BRANCH_CLASSES` with `YELLOWHAMMER_BRANCHES`). Every other class of the
        classifier has to be the last name of exactly one leaf.
    bands: (lowest, highest) cosine allowed between two leaves that part at each level of the
        tree, root first (`NestedAtlas`).
    atlas_through_attention: False keeps the tree loss from changing where the temporal
        attention looks (`AtlasMixin.atlas_embedding`).
    """

    def __init__(self, n_classes=7, tree=None, bands=((-1.0, 0.0), (0.2, 0.5), (0.6, 0.85)),
                 branch_classes=None, atlas_through_attention=True, **kw):  # fmt: skip
        super().__init__(n_classes=n_classes, **kw)
        self.add_atlas(tree, bands, branch_classes, atlas_through_attention)

    def forward(self, x):
        outputs = super().forward(x)
        outputs['atlas_places'] = self.atlas.places
        return outputs
