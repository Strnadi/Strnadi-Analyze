"""StrnadNet with learned class places in its embedding (`losses/learned_places.py`).

The places are a parameter of the model, so they are trained, averaged (EMA) and saved with it:
the read-out of the map needs nothing but the checkpoint. `forward` returns them as `places`
(n_classes, emb_dim), next to everything StrnadNet returns.
"""

import torch
import torch.nn as nn

from losses.fixed_prototypes import fixed_prototypes
from model.strnadnet import StrnadNet


class StrnadNetPlaces(StrnadNet):
    """Args: those of StrnadNet, and
    previous_places: optional (n_classes, emb_dim) places of an earlier training to stay near
        (rows of NaN: classes it did not have). Stored in the checkpoint, not trained.
    """

    def __init__(self, n_classes=7, previous_places=None, **kw):
        super().__init__(n_classes=n_classes, **kw)
        emb_dim = self.emb[0].out_features
        # every training starts from the same layout: the fixed orthonormal directions
        self.places = nn.Parameter(fixed_prototypes(emb_dim, n_classes).clone())
        previous = torch.full((n_classes, emb_dim), float('nan'))
        if previous_places is not None:
            previous = torch.as_tensor(previous_places, dtype=torch.float32)
        self.register_buffer('previous_places', previous)

    def forward(self, x):
        outputs = super().forward(x)
        outputs['places'] = self.places
        return outputs
