"""Causal StrnadNet for live feedback: a decision after every 40 ms frame, from the past only.

The standard network needs the whole 4 s window before it can say anything: its convolutions and
temporal module look both ways, the pooling runs over all frames and the front-end subtracts a
median over the window. On a phone the observer should see "song ... B ... BC" while the bird
sings. Here every operation along TIME uses the present and the past:

    front-end      STFT frame t = the last 32 ms at the end of hop t (`CausalStftPower`);
                   per-band noise floor tracked from the past (`LogRunningFloorNorm`)
    stem, stages   3x3 convolutions padded on the left only in time (`CausalConvBNAct`,
                   `CausalResBlock`); frequency is treated as in StrnadNet
    temporal       dilated depthwise convolutions over the present and past frames
                   (`CausalTemporalBlock`), 1.12 s back
    pooling        running attentive statistics (`RunningAttentiveStatsPool`): the embedding and
                   the class head are evaluated at every frame on the statistics so far

**Look-ahead: 0.000 s.** Output frame j stands for the audio [0.04 j, 0.04 (j + 1)) s and
depends on no sample after 0.04 (j + 1) s: the decision for a frame exists as soon as the frame
is complete, so the algorithmic delay is the 40 ms frame itself plus computing time.
(`tests/test_models.py::test_causal_model_ignores_the_future` changes the waveform after a time
t0 and checks that every earlier frame is unchanged.) What a frame sees of the past: about 0.73 s
through the convolutional stages and 1.12 s more through the temporal module; the running
pooling and the noise floor remember the whole window.

Not causal, by choice or by nature:

- `frontend=dict(norm='median')` puts the project's default normalisation back (per-band median
  over the WHOLE window), to measure what the causal floor costs. With it nothing is causal.
- BatchNorm uses batch statistics in training mode only; in evaluation mode it is a fixed scale
  and shift per channel.

Limits. The model recomputes the whole window; a streaming implementation that keeps the
convolution inputs, the floor and the running sums between frames gives the same numbers, but is
not written. The trainer's class loss reaches only the last frame (`logits`); the earlier frames
of `running_logits` share its head but are not supervised themselves. Untrained.

Origin: review idea "streaming model for the phone", 2026-11-29.
"""

import torch.nn as nn

from layers.causal_conv_bn_act import CausalConvBNAct
from layers.causal_res_block import CausalResBlock
from layers.causal_spec_frontend import build_causal_frontend
from layers.causal_temporal_block import CausalTemporalBlock
from layers.coord_freq import CoordFreq
from layers.frame_tag_head import FrameTagHead
from layers.freq_to_channels import FreqToChannels
from layers.registry import build_head
from layers.running_attentive_stats_pool import RunningAttentiveStatsPool
from losses.element_ctc import FRAME_TAGS
from model.base import Model


class CausalStrnadNet(Model):
    """Waveform (or spectrogram) -> a running class decision per frame, and the clip decision.

    Args:
        n_classes: number of output classes.
        frontend: dict of keyword arguments for `layers.causal_spec_frontend.build_causal_frontend`
            (norm, n_bins, fmin, fmax, n_fft, hop, and the normalisation's own arguments). None
            gives 128 mel bins on 1.5-11 kHz, 32 ms window, 10 ms hop, running noise floor.
        widths: output channels of the residual stages, one entry per stage.
        depths: number of residual blocks in each stage.
        d: channels of the frame series, i.e. the width of the temporal module.
        n_temporal: number of layers of the temporal module (dilation 1, 2, 4, ...).
        emb_dim: size of the embedding.
        drop: dropout on the embedding before the classifier; the temporal module uses half.
        stem_stride: (frequency, time) stride of the stem.
        time_strides: time stride of the first block of each stage.
        head: kind of classifier head (`layers.registry.build_head`).
        head_kw: dict of extra keyword arguments for the head.
        element_frames: True adds the per-frame element tags, `element_logits` (B, n_tags, T).

    `forward` returns a dict. Per frame: `running_logits` (B, n_classes, T), the class head on
    the statistics of frames 0 .. t; `frames` (B, d, T); `frame_logits` (B, T). For the clip, as
    every model: `logits` (B, n_classes) = the last frame of `running_logits`, `emb` (B, emb_dim)
    the last frame's embedding, `att` (B, T) the pooling weights at the end of the window, and
    whatever the head adds (for 'factorized': `log_song`, `log_complete`, `log_dialect` of the
    last frame).

    `lookahead_samples` (0) is how far past its own end an output frame may see;
    `samples_per_frame` is the length of an output frame in samples.
    """

    lookahead_samples = 0

    def __init__(
        self,
        n_classes=7,
        frontend=None,
        widths=(16, 32, 64, 128),
        depths=(1, 1, 2, 1),
        d=160,
        n_temporal=3,
        emb_dim=128,
        drop=0.2,
        stem_stride=(2, 2),
        time_strides=(1, 2, 1, 1),
        head='factorized',
        head_kw=None,
        element_frames=False,
    ):
        super().__init__()

        # --- front-end: waveform -> spectrogram, every frame from the past only
        frontend_config = frontend or {}
        self.frontend = build_causal_frontend(**frontend_config)
        self.coord = CoordFreq()  # frequency-coordinate channel: 1 -> 2 input channels

        # --- stem and residual stages: as StrnadNet, with left-padded convolutions in time
        stem_stride = tuple(stem_stride)
        self.stem = CausalConvBNAct(self.frontend.out_channels + 1, widths[0], 3, stem_stride)
        first_stage_halving_freq = 1 if stem_stride[0] == 2 else 0
        blocks = []
        channels = widths[0]
        time_stride_total = stem_stride[1]
        for stage, (stage_width, n_blocks) in enumerate(zip(widths, depths)):
            for block_index in range(n_blocks):
                # only the first block of a stage downsamples
                if block_index == 0:
                    freq_stride = 2 if stage >= first_stage_halving_freq else 1
                    block_stride = (freq_stride, time_strides[stage])
                    time_stride_total *= time_strides[stage]
                else:
                    block_stride = (1, 1)
                blocks.append(CausalResBlock(channels, stage_width, block_stride))
                channels = stage_width
        self.cnn = nn.Sequential(*blocks)
        self.samples_per_frame = self.frontend.hop * time_stride_total  # 1280 = 40 ms

        # --- feature map -> frame series: fold the remaining frequency bins into channels
        self.fold = FreqToChannels()
        freq_bins_left = self.frontend.n_bins // (2 ** len(widths))
        self.proj = nn.Sequential(
            nn.Conv1d(channels * freq_bins_left, d, 1, bias=False),
            nn.BatchNorm1d(d),
            nn.SiLU(),
        )

        # --- temporal module: the present frame and up to 1.12 s before it
        self.temporal = nn.Sequential(
            *[CausalTemporalBlock(d, 5, 2**layer, drop=drop / 2) for layer in range(n_temporal)]
        )

        # --- frame series -> an embedding at every frame, from the statistics so far
        self.pool = RunningAttentiveStatsPool(d)
        self.frame_head = nn.Conv1d(d, 1, 1)  # per-frame song-activity logit
        self.element_head = FrameTagHead(d, len(FRAME_TAGS)) if element_frames else None
        self.emb = nn.Sequential(
            nn.Conv1d(2 * d, emb_dim, 1),
            nn.BatchNorm1d(emb_dim),
        )

        # --- classifier head, applied at every frame
        self.drop = nn.Dropout(drop)
        head_config = head_kw or {}
        self.cls = build_head(head, emb_dim, n_classes, **head_config)

    def frames(self, x):
        """Waveform (B, N) or spectrogram (B, C, F, T) -> frame series (B, d, T / 4).

        Shape comments: default arguments, 4 s of audio.
        """
        if x.dim() == 2:
            spectrogram = self.frontend(x)  # (B, 1, 128, 400)   10 ms frames
        else:
            spectrogram = x  # already a spectrogram from `self.frontend`
        cnn_input = self.coord(spectrogram)  # (B, 2, 128, 400)   + frequency coordinate
        stem_map = self.stem(cnn_input)  # (B, 16, 64, 200)
        feature_map = self.cnn(stem_map)  # (B, 128, 8, 100)   40 ms frames
        series = self.fold(feature_map)  # (B, 1024, 100)
        series = self.proj(series)  # (B, 160, 100)
        series = self.temporal(series)  # (B, 160, 100)
        return series

    def forward(self, x):
        frames = self.frames(x)  # (B, 160, 100)
        running_pooled, frame_weights = self.pool(frames)  # (B, 320, 100), (B, 100)
        running_embedding = self.emb(running_pooled)  # (B, 128, 100)

        # the class head on every frame: frames become rows of one large batch
        batch, emb_dim, n_frames = running_embedding.shape
        rows = running_embedding.transpose(1, 2).reshape(batch * n_frames, emb_dim)
        head_outputs = self.cls(self.drop(rows))  # dict of (B * 100, ...) tensors
        per_frame = {
            name: value.reshape(batch, n_frames, *value.shape[1:])  # (B, 100, ...)
            for name, value in head_outputs.items()
        }

        # the clip-level outputs are those of the last frame, which has seen the whole window
        outputs = {name: value[:, -1] for name, value in per_frame.items()}
        frame_logits = self.frame_head(frames).squeeze(1)  # (B, 100)
        outputs.update(
            running_logits=per_frame['logits'].transpose(1, 2),  # (B, n_classes, 100)
            emb=running_embedding[:, :, -1],
            att=frame_weights,
            frames=frames,
            frame_logits=frame_logits,
        )
        if self.element_head is not None:
            outputs['element_logits'] = self.element_head(frames)  # (B, n_tags, 100)
        return outputs


# %% Quick look: build the model and show what it returns for 4 s of audio
if __name__ == '__main__':
    from model.base import describe

    describe(CausalStrnadNet())
