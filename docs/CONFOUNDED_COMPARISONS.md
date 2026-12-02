# Comparisons that changed more than one thing

Written 2026-11-29 from the stored settings (`runs/<run>/settings.json`) and model arguments of the
finished runs. Each entry is a pair of runs that was read as "the effect of X" although the runs
differ in more than X. None of this changes a number; it changes what the number can be said to
show. `tools/experiment_matrix.py` trains the missing cells so that every comparison differs in one
thing (`python -m tools.experiment_matrix plan --matrix <name>`).

| # | Comparison as it was read | What actually differs | Matrix that separates it |
|---|---|---|---|
| 1 | `frontend_delta_channels` vs the reference: "derivative channels cost 3 points" | (a) two derivative channels added, (b) the per-frequency median subtraction dropped, (c) dB scaled to [0, 1] per clip instead of log / 4 | `delta_channels` (median / db / median_delta / db_delta); single experiments `frontend_db_no_median`, `frontend_median_delta_channels` |
| 2 | `legacy_mobilenetv3_delta` (92.8 %): "the delta design is weak" | architecture, ImageNet weights, 224-bin 3-9 kHz front-end with deltas and no median, the legacy recipe (clip labels only, lr 1e-4, wide masks, inverse-frequency balancing) | `architecture_x_frontend`, row `legacy_mobilenetv3` |
| 3 | Architecture table: one block "reference noise", one block "ending noise" | `bc_resnet_tiny`, `fdy_crnn`, `strnadnet_tonal`, `ending_zoom`, `zoom_on_attention` were trained with noise set by the song ending (6-26 dB); `contour_tcn`, `patch_transformer`, `temporal_gru`, `temporal_attention`, `speed_depthwise`, the sizes and the ImageNet backbones with band noise (0-20 dB). BC-ResNet stands in the band-noise block of the thesis table although it had the better noise (against its matched baseline it is 1.5 points behind, not 0.4) | `architecture_x_recipe` |
| 4 | `strnadnet_tonal`: "long kernels for tones" | the tonal stem, three STFT windows as channels, the percentile floor instead of the median | rows `strnadnet_tonal_stem`, columns `multires`, `percentile`, `multires_percentile` of `architecture_x_frontend` |
| 5 | `frontend_linear_hires`: "a finer linear frequency axis" | linear axis, 256 bins, 2-9.7 kHz range, 64 ms window, the percentile floor | columns `linear256` (median) and `linear256_percentile` |
| 6 | `frontend_multires`: "three window lengths" | three windows and the percentile floor | columns `multires` (median) and `multires_percentile` |
| 7 | `speed_half_resolution`, `golf_*`, `final_combined_170k_half_resolution`: "half resolution costs 0.8 points" | 64 instead of 128 bands and 20 instead of 10 ms steps, together | `resolution` (half_time / half_frequency / half_both) |
| 8 | `final_combined_tuned` vs `final_combined`: "the tuned settings add 0.28 points" | seven changes at once: learning rate, weight decay, epochs with early stopping, batch size, weight-averaging decay, speed jitter 2 -> 4 %, dropout 0.2 -> 0.3 | `tuned_bundle` (each change removed from the winner, each added to the reference alone) |
| 9 | `head_cosine_margin` vs `ablation_flat_head` vs the factorised head | the cosine head was trained with the combined recipe, the flat head with the reference recipe | `head_x_recipe`, `architecture_x_head` |
| 10 | `contour_ridge` vs `contour_tcn`: "a finer contour does not help" | ridge features, a linear 192-bin 2-9.5 kHz front-end with the percentile floor and a 64 ms window, and the combined instead of the reference recipe | not a matrix cell (the ridge needs its front-end); train `contour_tcn` with the combined recipe: `architecture_x_recipe` |
| 11 | `legacy_densenet121` (96.5 %) vs StrnadNet: "the old architecture is as good" | architecture, ImageNet weights, its own front-end (magma colour map) and the legacy recipe without weak songs | rows `legacy_densenet121_attnpool`, `timm_densenet121` of `architecture_x_recipe` / `architecture_x_frontend` |
| 12 | `fdy_crnn` vs StrnadNet: "frequency-dynamic convolutions add nothing" | frequency-dynamic convolutions and a bidirectional GRU instead of the dilated convolutions | compare with row `strnadnet_gru`; frequency-dynamic stages inside StrnadNet are not implemented |
| 13 | `element_frames_from_tones` vs `final_combined`: "the tags cost nothing" | the tag loss, and 10 % of the draws moved from the weak songs to labelled clips (the span table) | recipes `combined_span_rows_no_tags` and `combined_tags` |
| 14 | `final_field_ready` vs `final_combined`: "the field additions cost 0.27 points" | machine-labelled songs, three field augmentations and the CTC output together (each was tried alone on the reference recipe only) | recipe `combined_field`; machine labels and CTC as single additions are ordinary experiments |
| 15 | `perch_frozen_temporal` (95.1 %) vs StrnadNet | frozen encoder, 5 s windows, no waveform augmentation, its own learning rate, batch size and epochs | cannot be a matched cell with cached embeddings; fine-tuned encoders are rows of the matrix |

Two more things hold for most rows of every results table and are marked by the tool, not fixed
by it: comparisons with one seed per side (the tool prints the interval and takes `--seeds 3`),
and runs trained on an earlier version of the label table and re-scored on the final one (marked
`*`; the earlier table had 3,604 clips against 3,597 and a few different labels).

Clean single changes, for the record: `frontend_pcen`, `frontend_percentile_floor`, the size
runs, `temporal_gru`, `temporal_attention`, `speed_depthwise`, `ablation_flat_head`,
`ablation_clip_labels_only`, `augment_ending_referenced_noise`, `counterfactual_treble_cut`, the
loss experiments, `folds_by_recording_blocks`, the `pretrained_*` initialisations,
`embedding_fixed_prototypes`, `final_combined_40_epochs`.
