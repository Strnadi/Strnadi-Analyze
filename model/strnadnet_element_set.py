"""StrnadNet that also answers with a SET of song elements: each with a name, a start and an end.

The DETR formulation of object detection (Carion et al. 2020), on the time axis. StrnadNet's frame
series (one vector per 40 ms) is the memory of a small transformer decoder. A fixed number of
learned queries ("slots") each look at the whole series and at each other, and every slot then
says

- which element it describes: phrase, B, C, E, L, H, X (or Bh, Bl), or "no element";
- where the element is: centre and length, as fractions of the window.

Why, next to the per-frame tags (`StrnadNet(element_frames=True)`): a tag sequence has to be cut
into runs afterwards (which gaps to close, which level counts as the boundary:
`losses.element_ctc.decode_frame_tags`, `refine_boundaries`), and it cannot say that two elements
overlap. A slot is one element with its two boundaries as numbers, trained on exactly what is
scored: the distance of start and end from the true ones.

The ordinary clip outputs of StrnadNet are kept, so the model trains on every row; the set is
trained on the rows that carry element spans (`losses/element_set.py`,
`TrainSettings.element_set_loss_weight`). `runs_of` turns a prediction into the time-ordered
elements that `evaluation/element_frames.py` scores.

Status: written 2026-11-29, not trained (`experiments/element_set_prediction.py`).
"""

import math

import torch
import torch.nn as nn

from config import WIN_S
from losses.element_ctc import FRAME_TAGS
from losses.element_set import decode_element_set
from model.strnadnet import StrnadNet


class ElementSetDecoder(nn.Module):
    """Frame series (B, d, T) -> a set of `n_queries` elements.

    Args:
        d: channels of the frame series.
        n_tags: number of slot classes ("no element" included).
        n_queries: number of slots, i.e. the largest number of elements one window can hold.
        dim: width of the decoder (the frame series is projected to it).
        n_layers: number of decoder layers. Every layer's slots are read out with the same
            output layers; the loss trains all of them (DETR's auxiliary losses).
        n_heads: attention heads per layer.
        drop: dropout inside the decoder layers.
        predict_frequency: True adds the centre frequency of the element as a third number.

    `forward` returns a dict: `set_logits` (B, n_queries, n_tags), `set_boxes` (B, n_queries, 2)
    with (centre, length) between 0 and 1; with more than one layer also `set_aux_logits`
    (B, n_layers - 1, n_queries, n_tags) and `set_aux_boxes` (B, n_layers - 1, n_queries, 2), the
    same read out after the earlier layers; with `predict_frequency` also `set_frequency`
    (B, n_queries), a fraction of the Nyquist frequency (16 kHz).
    """

    def __init__(
        self,
        d,
        n_tags,
        n_queries=8,
        dim=64,
        n_layers=2,
        n_heads=4,
        drop=0.1,
        predict_frequency=False,
    ):
        super().__init__()
        self.dim = dim
        self.memory_projection = nn.Linear(d, dim)
        self.queries = nn.Embedding(n_queries, dim)
        self.layers = nn.ModuleList(
            nn.TransformerDecoderLayer(
                dim, n_heads, 4 * dim, drop, batch_first=True, norm_first=True
            )
            for _ in range(n_layers)
        )
        self.norm = nn.LayerNorm(dim)
        self.class_head = nn.Linear(dim, n_tags)
        self.box_head = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 2))
        self.frequency_head = nn.Linear(dim, 1) if predict_frequency else None

    def time_encoding(self, n_frames, like):
        """Sinusoidal position of every frame, (T, dim): attention itself does not know time."""
        position = torch.arange(n_frames, device=like.device, dtype=torch.float32)[:, None]
        rate = torch.exp(
            torch.arange(0, self.dim, 2, device=like.device, dtype=torch.float32)
            * (-math.log(10000.0) / self.dim)
        )
        encoding = torch.zeros(n_frames, self.dim, device=like.device)
        encoding[:, 0::2] = torch.sin(position * rate)
        encoding[:, 1::2] = torch.cos(position * rate)[:, : self.dim // 2]
        return encoding.to(like.dtype)

    def forward(self, frames):
        # Shape comments: default arguments, StrnadNet's frame series of 4 s of audio.
        memory = self.memory_projection(frames.transpose(1, 2))  # (B, 100, 64)
        memory = memory + self.time_encoding(memory.shape[1], memory)
        slots = self.queries.weight[None].expand(len(memory), -1, -1)  # (B, 8, 64)

        logits, boxes = [], []
        for layer in self.layers:
            slots = layer(slots, memory)  # slots attend to each other, then to the frames
            read_out = self.norm(slots)
            logits.append(self.class_head(read_out))  # (B, 8, n_tags)
            boxes.append(torch.sigmoid(self.box_head(read_out)))  # (B, 8, 2)

        outputs = {'set_logits': logits[-1], 'set_boxes': boxes[-1]}
        if len(self.layers) > 1:
            outputs['set_aux_logits'] = torch.stack(logits[:-1], dim=1)  # (B, 1, 8, n_tags)
            outputs['set_aux_boxes'] = torch.stack(boxes[:-1], dim=1)  # (B, 1, 8, 2)
        if self.frequency_head is not None:
            outputs['set_frequency'] = torch.sigmoid(self.frequency_head(read_out)).squeeze(-1)
        return outputs


class ElementSetStrnadNet(StrnadNet):
    """`StrnadNet` plus a set of song elements read from its frame series.

    Args:
        n_classes: number of clip-level output classes.
        n_queries: number of slots: the largest number of elements one window can hold. A song
            has at most three (phrase and two terminal elements); a 4 s window can show the end of
            one song and the start of the next.
        decoder_dim: width of the set decoder.
        decoder_layers: number of decoder layers.
        decoder_heads: attention heads per decoder layer.
        predict_frequency: True adds the centre frequency of every element to the set. No table
            carries element frequencies yet, so it is off.
        **kw: any other `StrnadNet` argument (`head='factorized'`, widths, ...).

    Besides the usual `StrnadNet` outputs, `forward` returns the outputs of `ElementSetDecoder`:
    `set_logits` (B, n_queries, n_tags) over `losses.element_ctc.FRAME_TAGS` (tag 0 = no
    element) and `set_boxes` (B, n_queries, 2).
    """

    def __init__(
        self,
        n_classes=7,
        n_queries=8,
        decoder_dim=64,
        decoder_layers=2,
        decoder_heads=4,
        predict_frequency=False,
        **kw,
    ):
        # --- the plain StrnadNet: front-end, CNN, temporal module, clip head
        super().__init__(n_classes=n_classes, **kw)

        # --- frame series -> set of elements
        self.set_decoder = ElementSetDecoder(
            d=self.frame_head.in_channels,
            n_tags=len(FRAME_TAGS),
            n_queries=n_queries,
            dim=decoder_dim,
            n_layers=decoder_layers,
            n_heads=decoder_heads,
            drop=kw.get('drop', 0.2) / 2,
            predict_frequency=predict_frequency,
        )

    def forward(self, x):
        outputs = super().forward(x)  # clip outputs, and `frames` (B, 160, 100)
        outputs.update(self.set_decoder(outputs['frames']))
        return outputs


@torch.no_grad()
def runs_of(model, batch, refine=True, window_seconds=WIN_S):
    """The elements of one window in the order they sound: [(name, start_s, end_s), ...].

    The counterpart of `evaluation.element_frames.runs_of` for this model, with the same
    arguments and the same result, so that evaluation scores a set prediction when it is given
    this function in place of its own. `refine` is accepted and unused: a slot's boundaries are
    numbers already.
    """
    outputs = model(batch)
    sets = decode_element_set(outputs['set_logits'][:1], outputs['set_boxes'][:1], window_seconds)
    return sets[0]


# %% Quick look: build the model and show what it returns for 4 s of audio
if __name__ == '__main__':
    from model.base import describe

    describe(ElementSetStrnadNet(head='factorized'))
