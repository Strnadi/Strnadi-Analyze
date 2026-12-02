"""StrnadNet with a relational head: the dialect is decided from the last two elements of the
song and the difference between them.

Everything up to the frame series is StrnadNet (same layers and names, so its checkpoints can
initialise the body). The factorised output is kept, with its three factors coming from two
places:

    p(song), p(complete | song)   from the clip embedding (attentive statistics pooling), as in
                                  `FactorizedHead`
    q(dialect | complete)         from `RelationalDialectHead`: one attention pool on the last
                                  terminal element, a second one that can only look earlier, and
                                  an MLP on [last, previous, previous - last]

The attention scores come from the frames AFTER the temporal module (a frame has to know its
surroundings to know it is the last element); what is pooled are the frames BEFORE it, which
describe the sound at that moment alone (the folded frequency bins: absolute pitch), so that
"previous - last" compares two elements instead of two summaries of the whole ending.

Why: dialect accuracy given a complete song is ~97 %; BhBl / BlBh, which differ only in the
ORDER of a higher and a lower whistle, are the pair a pooled embedding has to work hardest for.
The two attention maps also show which frames the decision was read from.

Status: proposed (2026-11-29). Untrained.
"""

import torch.nn as nn

from layers.relational_dialect_head import RelationalDialectHead, compose_factorized

from .strnadnet import StrnadNet


class RelationalStrnadNet(StrnadNet):
    """`StrnadNet` whose dialect factor is read from two attention pools on the frame series.

    Args:
        n_classes: must be 7 (the factorised output is defined for the 7 Strnadi classes).
        relation_hidden: width of the MLP on [last, previous, previous - last].
        gap_frames: the second pool is switched off from this many frames before the centre of
            the first one (see `RelationalDialectHead`).
        softness_frames: width of that mask's edge, in frames.
        **kw: any other `StrnadNet` argument except `head` and `head_kw` (the head is fixed).

    `forward` returns what `StrnadNet(head='factorized')` returns: `logits` (B, 7)
    log-probabilities, `log_song` (B,), `log_complete` (B,), `log_dialect` (B, 5), `emb`, `att`,
    `frames`, `frame_logits`; and the two attention maps `att_last` (B, T) and `att_previous`
    (B, T).
    """

    def __init__(self, n_classes=7, relation_hidden=128, gap_frames=3.0, softness_frames=1.5, **kw):
        assert n_classes == 7, 'the factorised output is defined for the 7 Strnadi classes'
        assert 'head' not in kw and 'head_kw' not in kw, 'the head of this model is fixed'
        super().__init__(n_classes=n_classes, **kw)
        frame_channels = self.frame_head.in_channels  # d
        embedding_size = self.emb[0].out_features  # emb_dim

        # --- p(song) and p(complete | song) from the clip embedding (replaces the parent's head)
        self.cls = nn.Linear(embedding_size, 2)

        # --- q(dialect | complete) from the last two elements
        self.relation = RelationalDialectHead(
            frame_channels,
            hidden=relation_hidden,
            gap_frames=gap_frames,
            softness_frames=softness_frames,
            drop=self.drop.p / 2,
        )

    def local_frames(self, x):
        """Waveform (B, N) or spectrogram (B, C, F, T) -> frame series BEFORE the temporal
        module, (B, d, T / 4): the first steps of `StrnadNet.frames`."""
        if x.dim() == 2:
            spectrogram = self.frontend(x)  # (B, 1, 128, 400)   10 ms frames
        else:
            spectrogram = x  # already a spectrogram from `self.frontend`
        cnn_input = self.coord(spectrogram)  # (B, 2, 128, 400)   + frequency coordinate
        stem_map = self.stem(cnn_input)  # (B, 16, 64, 200)
        feature_map = self.cnn(stem_map)  # (B, 128, 8, 100)   40 ms frames
        series = self.fold(feature_map)  # (B, 1024, 100)
        return self.proj(series)  # (B, 160, 100)

    def frames(self, x):
        """Waveform or spectrogram -> frame series after the temporal module, (B, d, T / 4)."""
        return self.temporal(self.local_frames(x))

    def forward(self, x):
        # Shape comments: default arguments, 4 s of audio.
        local = self.local_frames(x)  # (B, 160, 100)   each frame on its own
        frames = self.temporal(local)  # (B, 160, 100)   each frame with its surroundings

        # --- song and completeness from the clip embedding
        pooled, frame_weights = self.pool(frames)  # (B, 320), (B, 100)
        embedding = self.emb(pooled)  # (B, 128)
        song_and_complete = self.cls(self.drop(embedding))  # (B, 2)

        # --- dialect from the last two elements
        relation = self.relation(local, frames)  # dialect_logits (B, 5), two maps (B, 100)

        outputs = compose_factorized(
            song_and_complete[:, 0], song_and_complete[:, 1], relation['dialect_logits']
        )
        frame_logits = self.frame_head(frames).squeeze(1)  # (B, 100)
        outputs.update(
            emb=embedding,
            att=frame_weights,
            frames=frames,
            frame_logits=frame_logits,
            att_last=relation['att_last'],
            att_previous=relation['att_previous'],
        )
        if self.token_head is not None:
            token_logits = self.token_head(frames).transpose(1, 2)  # (B, 100, n_tokens)
            outputs['token_log_probs'] = token_logits.float().log_softmax(-1)
        if self.element_head is not None:
            outputs['element_logits'] = self.element_head(frames)  # (B, n_tags, 100)
        return outputs


# %% Quick look: build the model and show what it returns for 4 s of audio
if __name__ == '__main__':
    from model.base import describe

    describe(RelationalStrnadNet())
