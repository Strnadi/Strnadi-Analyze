"""Detect, then zoom with a transformer: fine patches on the high-resolution crop around the end
of the song.

`EndingZoomNet` with its zoom CNN replaced by a small transformer. The coarse network, the rule
that finds the song end and the crop are inherited:

1. Coarse branch: a small StrnadNet on the whole window -> clip embedding.
2. Song end (energy rule or the coarse attention peak), and the 1.8 s of waveform around it,
   analysed at 64 ms window / 5 ms hop on 256 linear bins, 2.5-9.5 kHz (27 Hz per bin).
3. NEW: the crop's spectrogram (256 x 360) is cut into tall-thin patches of 4 frequency bins x
   2 frames (109 Hz x 10 ms: about the width of a whistle's trace and a fraction of a syllable),
   64 x 180 = 11,520 tokens. Position is added in two parts: a learned vector per patch ROW,
   which is an absolute frequency (the crop moves in time only, row r is always the same
   109 Hz band), and a learned vector per patch COLUMN, the time relative to the crop start
   (i.e. to the detected song end).
4. `depth` axial blocks (`AxialAttentionBlock`): attention along time within every frequency
   row, then along frequency within every column. Full attention over 11,520 tokens is out of
   reach; two axial steps still connect any two patches.
5. The token grid becomes a frame series as in StrnadNet: each token is reduced to `fold_dim`
   numbers and the 64 rows of a column are folded into channels (absolute pitch survives), then
   attentive statistics pooling over the 180 columns.
6. Zoom and coarse embeddings are fused into a factorised head, as in `EndingZoomNet`.

Why: the dialect criteria are differences of 100-250 Hz and the order of two short elements. A
convolution sees them through a growing local window; attention can compare the trace of the B
element with the trace of what follows it directly, wherever both are in the crop.

Trained from scratch. Initialisation from a pretrained audio transformer is NOT implemented (the
patch size, the frequency axis and the crop are unlike those of any released model), and
transformers are data-hungry: `PatchTransformer` on the whole window was expected to lose to the
CNNs for that reason. Here the transformer only refines a crop next to a convolutional coarse
branch.

Status: proposed (2026-11-29). Untrained.
"""

import torch
import torch.nn as nn

from layers.axial_attention_block import AxialAttentionBlock

from .ending_zoom import EndingZoomNet

ZOOM_BINS = 256  # frequency bins of the zoom spectrogram (fixed by `EndingZoomNet`)
ZOOM_HOP = 160  # its hop in samples (5 ms)


class EndingPatchTransformer(EndingZoomNet):
    """Whole-clip StrnadNet + an axial transformer on fine patches of a crop around the song end.

    Args:
        n_classes: number of output classes.
        coarse_widths: stage widths of the coarse branch (the `widths` of its `StrnadNet`).
        patch: (frequency bins, time frames) of one patch of the zoom spectrogram; both must
            divide its size (256 bins, 360 frames for the default crop).
        dim: size of a patch token.
        depth: number of axial transformer blocks.
        heads: attention heads per block.
        mlp_ratio: width of a block's MLP relative to `dim`.
        fold_dim: numbers kept per token when the patch rows are folded into channels.
        d: channels of the frame series, in both branches.
        emb_dim: size of the coarse clip embedding and of the fused embedding.
        before_s, after_s: seconds of audio the crop keeps before / after the detected song end.
        rel_threshold: threshold of the song-end rule (see `EndingZoomNet`).
        drop: dropout on the fused embedding (also passed to the coarse branch).
        token_drop: dropout inside the transformer blocks.
        head, head_kw: classifier head (`layers.registry.build_head`).
        locate: 'energy' or 'attention', where the crop is centred (see `EndingZoomNet`).

    The input must be a waveform (B, N) of at least `before_s + after_s` seconds. `forward`
    returns the dict of `EndingZoomNet`: `logits` (B, n_classes), `emb` (B, emb_dim) and whatever
    the head adds; `att`, `frames`, `frame_logits` from the coarse branch; `zoom_start` (B,), the
    first sample of each crop; `zoom_att` (B, 180), the weight of every 10 ms patch column.
    """

    def __init__(
        self,
        n_classes=7,
        coarse_widths=(16, 32, 64, 96),
        patch=(4, 2),
        dim=64,
        depth=4,
        heads=4,
        mlp_ratio=2,
        fold_dim=16,
        d=128,
        emb_dim=128,
        before_s=0.6,
        after_s=1.2,
        rel_threshold=0.3,
        drop=0.2,
        token_drop=0.0,
        head='factorized',
        head_kw=None,
        locate='energy',
    ):
        # --- everything but the zoom network: coarse branch, song-end rule, zoom front-end,
        #     zoom pooling, fusion and head. The parent also builds its zoom CNN (made as small
        #     as it goes here), which is removed again below.
        super().__init__(
            n_classes=n_classes,
            coarse_widths=coarse_widths,
            zoom_widths=(8,),
            d=d,
            emb_dim=emb_dim,
            before_s=before_s,
            after_s=after_s,
            rel_threshold=rel_threshold,
            drop=drop,
            head=head,
            head_kw=head_kw,
            locate=locate,
        )
        del self.zoom_cnn, self.zoom_proj, self.coord

        # --- patch embedding: one strided convolution cuts the zoom spectrogram into tokens
        crop_frames = (self.before + self.after) // ZOOM_HOP  # 360
        assert ZOOM_BINS % patch[0] == 0 and crop_frames % patch[1] == 0, 'patch must tile the crop'
        patch_rows = ZOOM_BINS // patch[0]  # 64
        patch_columns = crop_frames // patch[1]  # 180
        self.patch_embed = nn.Conv2d(1, dim, patch, patch)

        # --- position: a vector per row (absolute frequency) plus a vector per column (time
        #     relative to the crop start)
        self.freq_position = nn.Parameter(torch.zeros(1, patch_rows, 1, dim))
        self.time_position = nn.Parameter(torch.zeros(1, 1, patch_columns, dim))
        nn.init.trunc_normal_(self.freq_position, std=0.02)
        nn.init.trunc_normal_(self.time_position, std=0.02)

        # --- transformer over the token grid
        self.blocks = nn.Sequential(
            *[AxialAttentionBlock(dim, heads, mlp_ratio, token_drop) for _ in range(depth)]
        )
        self.token_norm = nn.LayerNorm(dim)

        # --- token grid -> frame series: shrink every token, fold the rows into channels
        self.token_reduce = nn.Linear(dim, fold_dim)
        self.zoom_proj = nn.Sequential(
            nn.Conv1d(fold_dim * patch_rows, d, 1, bias=False),
            nn.BatchNorm1d(d),
            nn.SiLU(),
        )

    def ending_crop(self, wave, coarse):
        """The waveform around the end of the song: steps 2 and 3 of `EndingZoomNet.forward`.

        Args:
            wave: (B, N) waveform.
            coarse: output dict of the coarse branch for `wave`.

        Returns (crop, start): (B, before + after) samples, and (B,) the first sample of each crop.
        """
        if self.locate == 'attention':
            samples_per_frame = wave.shape[1] // coarse['att'].shape[1]
            end = coarse['att'].detach().argmax(1) * samples_per_frame  # (B,)   in samples
        else:
            coarse_spectrogram = self.frontend(wave)  # (B, 1, 128, 400)
            end = self.song_end(coarse_spectrogram)  # (B,)   in samples

        crop_length = self.before + self.after  # 57600 samples = 1.8 s
        start = (end - self.before).clamp(0, wave.shape[1] - crop_length)  # (B,)
        offsets = torch.arange(crop_length, device=wave.device)  # (57600,)
        sample_index = start[:, None] + offsets[None]  # (B, 57600)
        return wave.gather(1, sample_index), start

    def forward(self, wave):
        # Shape comments: default arguments, 4 s of audio.

        # --- coarse branch on the whole clip, and the crop around the song end
        coarse = self.coarse(wave)  # dict: emb (B, 128), att (B, 100), frames (B, 128, 100), ...
        crop, start = self.ending_crop(wave, coarse)  # (B, 57600), (B,)

        # --- fine patches of the crop's spectrogram
        zoom_spectrogram = self.zoom_frontend(crop)  # (B, 1, 256, 360)   27 Hz bins, 5 ms frames
        tokens = self.patch_embed(zoom_spectrogram)  # (B, 64, 64, 180)   (B, dim, rows, columns)
        tokens = tokens.permute(0, 2, 3, 1)  # (B, 64, 180, 64)   (B, rows, columns, dim)
        tokens = tokens + self.freq_position + self.time_position  # (B, 64, 180, 64)

        # --- axial transformer
        tokens = self.blocks(tokens)  # (B, 64, 180, 64)
        tokens = self.token_norm(tokens)  # (B, 64, 180, 64)

        # --- token grid -> frame series -> zoom embedding
        reduced = self.token_reduce(tokens)  # (B, 64, 180, 16)
        feature_map = reduced.permute(0, 3, 1, 2)  # (B, 16, 64, 180)   (B, C, rows, columns)
        zoom_series = self.fold(feature_map)  # (B, 1024, 180)   rows folded into channels
        zoom_series = self.zoom_proj(zoom_series)  # (B, 128, 180)
        zoom_pooled, zoom_weights = self.zoom_pool(zoom_series)  # (B, 256), (B, 180)

        # --- fuse both branches and classify
        both = torch.cat([zoom_pooled, coarse['emb']], 1)  # (B, 384)
        embedding = self.fuse(both)  # (B, 128)
        outputs = self.cls(self.drop(embedding))  # dict with `logits` (B, n_classes)
        outputs.update(
            emb=embedding,
            att=coarse['att'],
            frames=coarse['frames'],
            frame_logits=coarse['frame_logits'],
            zoom_start=start,
            zoom_att=zoom_weights,
        )
        return outputs


# %% Quick look: build the model and show what it returns for 4 s of audio
if __name__ == '__main__':
    from model.base import describe

    describe(EndingPatchTransformer())
