"""Set-prediction loss for the elements of a song: DETR (Carion et al. 2020) on the time axis.

The model (`model/strnadnet_element_set.py`) answers a window with a fixed number of slots
("queries"). Every slot names an element (phrase, B, C, ... or "no element") and gives its place in
the window as a box: centre and length, as fractions of the window. The ground truth is the list of
element spans of the row (`training.data.ClipDataset`, from the `elements` column). Nothing says
which slot should describe which element, so each training step first pairs them up:

1. **Matching.** For one window, the cost of giving slot q the element e is

       - probability slot q puts on the name of e
       + L1 distance between their (start, end)
       - overlap of the two spans (generalised intersection over union)

   and the assignment with the lowest total cost is found with the Hungarian algorithm
   (`scipy.optimize.linear_sum_assignment`). Every element gets exactly one slot.
2. **Loss.** Matched slots are trained on the element's name (cross-entropy) and on its span (L1
   and overlap); the remaining slots are trained on "no element", with a small weight, because
   they are the majority.

The loss does not depend on the order of the slots, and a row without spans contributes nothing.

Unlike the per-frame tags (`losses/frame_ce.py`) a slot is one element with a start and an end:
there are no runs to join and no boundary level to choose, and two elements may overlap.

"No element" is tag 0, so the slot classes are exactly `losses.element_ctc.FRAME_TAGS`.
"""

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from config import WIN_S
from losses.element_ctc import FRAME_TAGS

#: The slot class that stands for "this slot describes nothing" (`FRAME_TAGS[0]`).
NO_ELEMENT = 0


def boxes_to_spans(boxes):
    """(..., 2) boxes (centre, length) -> (..., 2) spans (start, end), same unit."""
    centre, length = boxes[..., 0], boxes[..., 1]
    return torch.stack([centre - length / 2, centre + length / 2], dim=-1)


def span_overlap(first, second):
    """Generalised intersection over union of every pair of spans: (N, 2), (M, 2) -> (N, M).

    The plain overlap (intersection / union) is 0 for every pair of spans that do not touch, however
    far apart they are. The generalised form (Rezatofighi et al. 2019) subtracts the share of the
    smallest enclosing span that neither covers, so it keeps falling as they move apart: 1 for
    identical spans, 0 for spans that just touch, towards -1 for distant ones.
    """
    first_start, first_end = first[:, None, 0], first[:, None, 1]
    second_start, second_end = second[None, :, 0], second[None, :, 1]
    intersection = (torch.min(first_end, second_end) - torch.max(first_start, second_start)).clamp(
        min=0
    )
    union = (first_end - first_start) + (second_end - second_start) - intersection
    enclosing = torch.max(first_end, second_end) - torch.min(first_start, second_start)
    return intersection / union.clamp(min=1e-6) - (enclosing - union) / enclosing.clamp(min=1e-6)


@torch.no_grad()
def match_elements(
    logits, spans, target_tags, target_spans, class_cost=1.0, l1_cost=5.0, overlap_cost=2.0
):
    """Pair the slots of one window with its elements at the lowest total cost.

    Args:
        logits: (N, n_tags) slot class logits.
        spans: (N, 2) slot spans (start, end).
        target_tags: (M,) tag index of every element.
        target_spans: (M, 2) span of every element.

    Returns:
        (slots, elements): two index tensors of length min(N, M); slot `slots[i]` is paired with
        element `elements[i]`.
    """
    probabilities = logits.softmax(-1)
    cost = (
        -class_cost * probabilities[:, target_tags]
        + l1_cost * torch.cdist(spans, target_spans, p=1)
        - overlap_cost * span_overlap(spans, target_spans)
    )
    slots, elements = linear_sum_assignment(cost.cpu().numpy())
    device = logits.device
    return torch.as_tensor(slots, device=device), torch.as_tensor(elements, device=device)


def element_set_loss(
    outputs,
    targets,
    known,
    no_element_weight=0.1,
    class_weight=1.0,
    l1_weight=5.0,
    overlap_weight=2.0,
):
    """The set loss of one batch, averaged over the decoder layers that give a prediction.

    Args:
        outputs: model output dict with `set_logits` (B, N, n_tags) and `set_boxes` (B, N, 2);
            `set_aux_logits` (B, L, N, n_tags) and `set_aux_boxes` (B, L, N, 2), the predictions
            of the earlier decoder layers, are trained the same way when present, and
            `set_frequency` (B, N) on the rows whose elements carry a frequency.
        targets: (B, M, 4) elements of every row as (tag, start, end, frequency), start and end
            as fractions of the window; unused entries have tag -1; frequency (a fraction of the
            Nyquist frequency) is NaN where unknown.
        known: (B,) True for the rows whose elements are known. The others contribute nothing.
        no_element_weight: weight of the "no element" class in the cross-entropy.
        class_weight, l1_weight, overlap_weight: weights of the three parts, in the matching cost
            and in the loss alike (the values of DETR).

    Returns:
        Scalar. Zero (still connected to the outputs for autograd) when no row is known.
    """
    layers = [(outputs['set_logits'], outputs['set_boxes'], outputs.get('set_frequency'))]
    if 'set_aux_logits' in outputs:
        for layer in range(outputs['set_aux_logits'].shape[1]):
            layers.append(
                (outputs['set_aux_logits'][:, layer], outputs['set_aux_boxes'][:, layer], None)
            )

    weights = dict(
        no_element_weight=no_element_weight,
        class_weight=class_weight,
        l1_weight=l1_weight,
        overlap_weight=overlap_weight,
    )
    known = known.bool()
    losses = [
        _one_layer_loss(logits, boxes, frequency, targets, known, **weights)
        for logits, boxes, frequency in layers
    ]
    return torch.stack(losses).mean()


def _one_layer_loss(
    logits,
    boxes,
    frequency,
    targets,
    known,
    no_element_weight,
    class_weight,
    l1_weight,
    overlap_weight,
):
    """Matching and loss for the prediction of one decoder layer (arguments as above)."""
    if not known.any():
        return logits.sum() * 0 + boxes.sum() * 0

    logits, targets = logits[known].float(), targets[known].float()
    spans = boxes_to_spans(boxes[known].float())

    # --- matching: which slot describes which element; all other slots describe nothing
    slot_tags = torch.full(logits.shape[:2], NO_ELEMENT, dtype=torch.long, device=logits.device)
    matched_rows, matched_slots, matched_targets = [], [], []
    for row in range(len(logits)):
        elements = targets[row][targets[row, :, 0] >= 0]
        if len(elements) == 0:
            continue
        element_tags = elements[:, 0].long()
        slots, chosen = match_elements(
            logits[row],
            spans[row],
            element_tags,
            elements[:, 1:3],
            class_weight,
            l1_weight,
            overlap_weight,
        )
        slot_tags[row, slots] = element_tags[chosen]
        matched_rows.append(torch.full_like(slots, row))
        matched_slots.append(slots)
        matched_targets.append(elements[chosen])

    # --- the name of every slot
    tag_weights = torch.ones(logits.shape[-1], device=logits.device)
    tag_weights[NO_ELEMENT] = no_element_weight
    loss = class_weight * F.cross_entropy(logits.flatten(0, 1), slot_tags.flatten(), tag_weights)
    if not matched_rows:
        return loss + boxes.sum() * 0

    # --- the span of every matched slot (averaged over the elements of the batch)
    matched_rows, matched_slots = torch.cat(matched_rows), torch.cat(matched_slots)
    matched_targets = torch.cat(matched_targets)
    matched_spans, target_spans = spans[matched_rows, matched_slots], matched_targets[:, 1:3]
    l1_distance = (matched_spans - target_spans).abs().sum(-1).mean()
    overlap = span_overlap(matched_spans, target_spans).diagonal()
    loss = loss + l1_weight * l1_distance + overlap_weight * (1 - overlap).mean()

    # --- the centre frequency, where the model predicts one and the table gives one
    has_frequency = torch.isfinite(matched_targets[:, 3])
    if frequency is not None and has_frequency.any():
        predicted = frequency[known].float()[matched_rows, matched_slots]
        difference = predicted[has_frequency] - matched_targets[has_frequency, 3]
        loss = loss + l1_weight * difference.abs().mean()
    return loss


@torch.no_grad()
def decode_element_set(
    set_logits, set_boxes, window_seconds=WIN_S, min_probability=0.5, same_element_overlap=0.5
):
    """Predicted sets -> the elements of every window in the order they sound.

    A slot is an element when it puts at least `min_probability` on one element name. Two slots
    with the same name whose spans overlap by more than `same_element_overlap` (intersection over
    union) describe the same element: the more probable one is kept.

    Args:
        set_logits: (B, N, n_tags) slot class logits.
        set_boxes: (B, N, 2) slot boxes (centre, length) as fractions of the window.

    Returns:
        One list per window: [(name, start_s, end_s), ...] sorted by start, in seconds from the
        start of the window. This is what `evaluation.element_frames.runs_of` returns for the
        per-frame tags (`decode_frame_tags` gives the same triples in frames: divide the seconds
        by the frame length), so the scoring written for the tags applies unchanged.
    """
    probabilities = set_logits.float().softmax(-1)
    probabilities[..., NO_ELEMENT] = 0
    confidence, tags = probabilities.max(-1)  # (B, N)
    spans = boxes_to_spans(set_boxes.float()).clamp(0, 1) * window_seconds  # (B, N, 2)

    decoded = []
    for row in range(len(tags)):
        kept = []
        for slot in confidence[row].argsort(descending=True).tolist():
            if confidence[row, slot] < min_probability:
                break
            name = FRAME_TAGS[tags[row, slot]]
            start, end = spans[row, slot].tolist()
            if end <= start:
                continue
            is_duplicate = any(
                name == other_name
                and _overlap_seconds(start, end, other_start, other_end) > same_element_overlap
                for other_name, other_start, other_end in kept
            )
            if not is_duplicate:
                kept.append((name, start, end))
        decoded.append(sorted(kept, key=lambda element: element[1]))
    return decoded


def _overlap_seconds(start, end, other_start, other_end):
    """Intersection over union of two spans given as numbers."""
    intersection = max(0.0, min(end, other_end) - max(start, other_start))
    union = (end - start) + (other_end - other_start) - intersection
    return intersection / max(union, 1e-9)
