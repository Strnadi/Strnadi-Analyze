"""The power spectrogram of the windows of a scan, computed once where they overlap.

A graph exported with `--network-only` (`serving/export_onnx.py`) takes the STFT power of a 4 s
window instead of its waveform. In the ordinary graphs the STFT is about half of the classifier's
time and nearly all of a small detector's, and a scan repeats it ten times over: the windows are
0.4 s apart and 4 s long. Here the frames are computed once for a run of overlapping windows and
every window takes its slice. Each graph gets frames at its own hop (10 ms for a classifier, 20 ms
for a detector), so that it sees exactly what its own STFT would give it.

The result is the same as `layers/stft_power.py` gives for each window on its own
(`tests/check_serving_spectrogram.py`), including two details:

- a window computed alone is padded with zeros, so its first and last two frames see silence where
  the recording has sound. Those frames are recomputed per window the same way;
- the graph's loudness normalisation (peak of the window to 0.5) is a factor on the power, applied
  here to each window's slice.

A window whose start is not a multiple of the hop cannot share frames and is computed alone.

Measured on 25 held-out recordings (138 min, 4 threads, the two kinds of graph taking turns on a
busy machine): the same segments, labels and element sequences, probabilities within 1e-4; a scan
takes 3.45 s per minute of audio instead of 4.99, and with a network-only detector as a gate 2.39.

What made it fast in the service (on a machine whose memory was busy):

- the result is laid out (window, frame, bin), the order the frames are computed in, and holds
  only the bins the model's filterbank uses. Handing ONNX Runtime the transposed array of all
  bins cost more than the STFT it saved;
- the FFT is taken 64 frames at a time, so that its working arrays stay in the processor's cache
  (four times faster than one call for the whole block; more FFT threads gained nothing);
- a window's loudest sample is the largest of the loudest samples of its hops, found once per run.
"""

import numpy as np
from scipy import fft

N_FFT, HOP = 1024, 320
#: Frames per FFT call: their working arrays (windowed frames, spectrum) then fit in the cache.
CHUNK_FRAMES = 64


def hann(n_fft):
    """Periodic Hann window, as `torch.hann_window(n_fft, periodic=True)`."""
    return (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)).astype(np.float32)


def power_of_frames(frames, bins):
    """Frames of samples (n, n_fft) -> power of the STFT bins [bins[0], bins[1]): (n, bins)."""
    window = hann(frames.shape[1])
    power = np.empty((len(frames), bins[1] - bins[0]), np.float32)
    for first in range(0, len(frames), CHUNK_FRAMES):
        chunk = slice(first, first + CHUNK_FRAMES)
        spectrum = fft.rfft(frames[chunk] * window, axis=1)[:, bins[0] : bins[1]]
        np.add(spectrum.real**2, spectrum.imag**2, out=power[chunk])
    return power


def frames_power(samples, first_frame, n_frames, n_fft=N_FFT, hop=HOP, bins=None):
    """STFT power of the frames [first_frame, first_frame + n_frames) of `samples`.

    Frame f covers samples [f * hop - left, f * hop - left + n_fft) with left = (n_fft - hop) // 2,
    zeros outside the array: the framing of `StftPower` (n_fft - hop samples of padding, split
    between both ends, no centring). Returns (n_frames, bins), float32.
    """
    bins = bins or (0, n_fft // 2 + 1)
    left = (n_fft - hop) // 2
    first_sample = first_frame * hop - left
    end_sample = (first_frame + n_frames - 1) * hop - left + n_fft
    source_first, source_end = max(first_sample, 0), min(end_sample, len(samples))
    if source_first == first_sample and source_end == end_sample:
        segment = samples[first_sample:end_sample]
    else:
        segment = np.zeros(end_sample - first_sample, np.float32)
        if source_end > source_first:
            segment[source_first - first_sample : source_end - first_sample] = samples[
                source_first:source_end
            ]
    frames = np.lib.stride_tricks.sliding_window_view(segment, n_fft)[::hop]
    return power_of_frames(frames, bins)


def gain_of(peak):
    """The loudness normalisation of the waveform graphs (peak to 0.5), as a factor on the power."""
    return (0.5 / max(float(peak), 1e-6)) ** 2


def windows_power(samples, starts, window_samples, n_fft=N_FFT, hop=HOP, bins=None):
    """Power of the windows that start at the samples `starts`: (W, frames, bins), float32.

    Each window is scaled as the waveform graphs scale it (peak to 0.5), and is exactly what
    `StftPower` returns for the window alone (there with the two last axes the other way round).

    Args:
        samples: the recording, float32; every window must lie whole inside it.
        bins: (first, end) STFT bins to keep, the ones the model's filterbank uses; default all.
    """
    bins = bins or (0, n_fft // 2 + 1)
    assert window_samples % hop == 0, 'a window must be a whole number of frames'
    assert min(starts) >= 0 and max(starts) + window_samples <= len(samples), 'window outside'
    n_frames = window_samples // hop
    left = (n_fft - hop) // 2
    # frames of a lone window that reach past its edges into the zero padding
    n_left = -(-left // hop)
    n_right = n_frames - (window_samples + left - n_fft) // hop - 1
    edge_frames = list(range(n_left)) + list(range(n_frames - n_right, n_frames))
    result = np.empty((len(starts), n_frames, bins[1] - bins[0]), np.float32)
    gains = np.empty(len(starts), np.float32)

    aligned = [index for index, start in enumerate(starts) if start % hop == 0]
    # runs of windows that overlap share one block of frames
    runs = []
    for index in sorted(aligned, key=lambda index: starts[index]):
        if runs and starts[index] - starts[runs[-1][-1]] < window_samples:
            runs[-1].append(index)
        else:
            runs.append([index])
    for run in runs:
        first_frame = starts[run[0]] // hop
        last_frame = starts[run[-1]] // hop + n_frames
        block = frames_power(samples, first_frame, last_frame - first_frame, n_fft, hop, bins)
        hops = samples[first_frame * hop : last_frame * hop].reshape(-1, hop)
        hop_peaks = np.maximum(hops.max(1), -hops.min(1))  # the loudest sample of every hop
        for index in run:
            offset = starts[index] // hop - first_frame
            gains[index] = gain_of(hop_peaks[offset : offset + n_frames].max())
            np.multiply(block[offset : offset + n_frames], gains[index], out=result[index])

    # the edge frames of all aligned windows in one go: each as the window alone would see it
    if aligned and edge_frames:
        edges = np.zeros((len(aligned), len(edge_frames), n_fft), np.float32)
        for position, frame in enumerate(edge_frames):
            first = frame * hop - left  # the frame's first sample, counted from the window's start
            source_first, source_end = max(first, 0), min(first + n_fft, window_samples)
            for row, index in enumerate(aligned):
                edges[row, position, source_first - first : source_end - first] = samples[
                    starts[index] + source_first : starts[index] + source_end
                ]
        edge_power = power_of_frames(edges.reshape(-1, n_fft), bins)
        edge_power = edge_power.reshape(len(aligned), len(edge_frames), -1)
        for row, index in enumerate(aligned):
            result[index, edge_frames] = edge_power[row] * gains[index]

    for index, start in enumerate(starts):
        if start % hop:  # no frames to share: the window alone
            window = samples[start : start + window_samples]
            gains[index] = gain_of(max(window.max(), -window.min()))
            result[index] = frames_power(window, 0, n_frames, n_fft, hop, bins)
            result[index] *= gains[index]
    return result
