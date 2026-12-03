"""The tree read out of the embedding of a finished network.

`model/strnadnet_atlas.py` trains the tree into the network: the embedding itself is laid out as
species, their classes inside them, the unfinished song as the Yellowhammer branch. That orders
the embedding well and costs the songs of whole recordings, because the temporal attention the
service finds songs with comes out differently when the embedding has another objective
(`docs/SMALLEST_MODEL.md`, section 14).

This is the tree without that cost: the network is left as it was trained, and a linear map of
its embedding (emb_dim x emb_dim weights and a bias) is fitted together with the places of the
tree, with the same loss and the same prescribed distances (`tools/fit_tree_readout.py`). On
`efficient_34k` the nearest place then names the right species for 99.4 % of the held-out clips
and the right class for 96.7 % (the tree trained into the network: 99.2 and 96.9 %), and
nothing else changes, because nothing else is touched. A further species or level is a refit of
this map, not of the network.

`forward(embedding)` returns the cosine of the mapped embedding to every place (B, places), in
the order of `place_names`: the output `atlas` of `serving/export_compact.py --tree-readout`.
"""

import torch.nn as nn
import torch.nn.functional as F

from model.base import Model
from model.strnadnet_atlas import YELLOWHAMMER_BRANCH_CLASSES, YELLOWHAMMER_BRANCHES, AtlasMixin


class TreeReadout(AtlasMixin, Model):
    """Args:
    dim: size of the embedding it reads.
    tree: {species: [leaf names]} (or nested deeper); None: the Yellowhammer tree in which the
        unfinished song is the Yellowhammer branch itself.
    branch_classes: {class name: path of an inner node} for classes that are a whole branch
        (ignored with `tree=None`).
    bands: (lowest, highest) cosine allowed between two leaves that part at each level of the
        tree, root first (`losses.species_atlas.NestedAtlas`).
    """

    def __init__(self, dim=32, tree=None, branch_classes=None,
                 bands=((-1.0, 0.0), (0.2, 0.5), (0.6, 0.85))):  # fmt: skip
        super().__init__()
        self.map = nn.Linear(dim, dim)
        if tree is None:
            tree, branch_classes = YELLOWHAMMER_BRANCHES, YELLOWHAMMER_BRANCH_CLASSES
        self.add_atlas(tree, bands, branch_classes, dim=dim)

    def place(self, embedding):
        """The embedding in the space of the tree, unit length (B, dim)."""
        return F.normalize(self.map(embedding), dim=1)

    def forward(self, embedding):
        """(B, dim) -> (B, places): the cosine to every place of the tree."""
        return self.place(embedding) @ self.atlas_directions().T

    def loss(self, embedding, class_index):
        """The tree loss of `model/strnadnet_atlas.py`, for embeddings of clips of these classes."""
        return self.atlas_loss(self.map(embedding), class_index)
