"""Dialect from the RELATION between the last two elements of the song, inside the factorised
output p(song) * p(complete | song) * q(dialect | complete).

A dialect is the ordered pair of terminal elements (BhBl: B, then a LOWER whistle; BlBh: B, then
a HIGHER one), but a pooled clip embedding only says which sounds occurred. Here two attention
pools over the frame series pick the two elements, and the dialect is read from both and their
difference:

    last        attention over all frames: the last terminal element
    previous    a second attention that looks only EARLIER: its scores get a soft mask
                log sigmoid((c - gap - t) / softness), where c is the centre of mass of the first
                attention (in frames), so frames from `gap` frames before c onwards are switched
                off smoothly and the gradient still reaches the first pool through c
    dialect     MLP([last, previous, previous - last]) -> 5 dialect logits

Nothing tells the first pool to choose the LAST element except that the second one can only look
before it; whether training finds that solution is the question of `experiments/head_relational.py`.

`compose_factorized` is the composition of `FactorizedHead` (same class order, same outputs), so
the weak-label loss (`losses/factorized_weak.py`) and the bag loss work unchanged.
Origin: review idea "relational head for the last two elements", 2026-11-29. Untrained.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def compose_factorized(song_logit, complete_logit, dialect_logits):
    """Three factors -> the dict of `FactorizedHead`.

    Args:
        song_logit: (B,) logit of p(song).
        complete_logit: (B,) logit of p(complete | song).
        dialect_logits: (B, 5) logits of q(dialect | complete), in the order BC, BE, BhBl, BlBh, XB.

    Returns `logits` (B, 7) log-probabilities in the class order BC, BE, BhBl, BlBh, None,
    Unfinished, XB, and `log_song` (B,), `log_complete` (B,), `log_dialect` (B, 5).
    """
    log_song = F.logsigmoid(song_logit)  # log p(song)
    log_no_song = F.logsigmoid(-song_logit)  # log (1 - p(song))
    log_complete = F.logsigmoid(complete_logit)  # log p(complete | song)
    log_incomplete = F.logsigmoid(-complete_logit)  # log (1 - p(complete | song))
    log_dialect = F.log_softmax(dialect_logits, 1)  # (B, 5) log q(dialect | complete)

    dialect_log_probs = (log_song + log_complete).unsqueeze(1) + log_dialect  # (B, 5)
    none_log_prob = log_no_song.unsqueeze(1)  # (B, 1)
    unfinished_log_prob = (log_song + log_incomplete).unsqueeze(1)  # (B, 1)
    class_log_probs = torch.cat(
        [
            dialect_log_probs[:, :4],  # BC, BE, BhBl, BlBh
            none_log_prob,
            unfinished_log_prob,
            dialect_log_probs[:, 4:],  # XB
        ],
        1,
    )
    return {
        'logits': class_log_probs,
        'log_song': log_song,
        'log_complete': log_complete,
        'log_dialect': log_dialect,
    }


class RelationalDialectHead(nn.Module):
    """Frame series -> 5 dialect logits from the last element, the one before it and their
    difference.

    Args:
        d: channels of the frame series.
        hidden: width of the MLP that reads the three feature vectors.
        gap_frames: the second pool is switched off from this many frames before the centre of
            the first one (3 frames = 0.12 s at 40 ms frames: less than the distance between the
            centres of two terminal elements).
        softness_frames: width of the mask's edge in frames; smaller is closer to a hard cut.
        drop: dropout inside the MLP.
    """

    def __init__(self, d, hidden=128, gap_frames=3.0, softness_frames=1.5, drop=0.1):
        super().__init__()
        self.last_score = nn.Conv1d(d, 1, 1)  # attention score of the last element
        self.previous_score = nn.Conv1d(d, 1, 1)  # attention score of the element before it
        self.gap_frames = gap_frames
        self.softness_frames = softness_frames
        self.relation = nn.Sequential(
            nn.Linear(3 * d, hidden),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(hidden, 5),
        )

    def forward(self, content, context):
        """Frame series (B, D, T) twice -> dict.

        Args:
            content: (B, D, T) what is pooled: what each frame sounds like.
            context: (B, D, T) what the attention scores are computed from: frames that know
                their surroundings (the output of the temporal module).

        Returns `dialect_logits` (B, 5), `att_last` (B, T) and `att_previous` (B, T) (each sums
        to 1 over T).
        """
        n_frames = context.shape[-1]
        frame_index = torch.arange(n_frames, device=context.device, dtype=context.dtype)  # (T,)

        # --- first pool: the last terminal element, and where it is
        att_last = torch.softmax(self.last_score(context).squeeze(1), dim=-1)  # (B, T)
        centre = (att_last * frame_index).sum(-1, keepdim=True)  # (B, 1), in frames

        # --- second pool: the same kind of attention, allowed only before the first one
        frames_before_cut = centre - self.gap_frames - frame_index  # (B, T), > 0 = early enough
        earlier_mask = F.logsigmoid(frames_before_cut / self.softness_frames)  # (B, T), <= 0
        previous_scores = self.previous_score(context).squeeze(1) + earlier_mask  # (B, T)
        att_previous = torch.softmax(previous_scores, dim=-1)  # (B, T)

        # --- the two elements and their relation
        last = (content * att_last.unsqueeze(1)).sum(-1)  # (B, D)
        previous = (content * att_previous.unsqueeze(1)).sum(-1)  # (B, D)
        relation = torch.cat([last, previous, previous - last], 1)  # (B, 3D)
        return {
            'dialect_logits': self.relation(relation),  # (B, 5)
            'att_last': att_last,
            'att_previous': att_previous,
        }
