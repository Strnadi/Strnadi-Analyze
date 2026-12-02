"""Waveform -> spectrogram front-end without look-ahead: causal STFT -> mel filterbank ->
normalisation.

`SpecFrontend` with the STFT replaced by `CausalStftPower` (frame t ends at sample
(t + 1) * hop). Whether the whole front-end is causal then depends on the normalisation:
`LogRunningFloorNorm` is; `LogMedianNorm` takes its median over the whole window and is not.
Origin: streaming variant (`model/strnadnet_causal.py`), 2026-11-29.
"""

from .causal_stft_power import CausalStftPower
from .log_median_norm import LogMedianNorm
from .log_running_floor_norm import LogRunningFloorNorm
from .mel_filterbank import MelFilterbank
from .spec_frontend import SpecFrontend


class CausalSpecFrontend(SpecFrontend):
    def __init__(self, bank, norm, n_fft=1024, hop=320):
        super().__init__(bank, norm, n_fft, hop)
        first_bin, end_bin = bank.bin_range
        self.stft = CausalStftPower(n_fft, hop, first_bin, end_bin)


def build_causal_frontend(
    norm='running_floor',
    n_bins=128,
    fmin=1500.0,
    fmax=11000.0,
    n_fft=1024,
    hop=320,
    sr=32000,
    **norm_kw,
):
    """Waveform (B, N) -> spectrogram (B, 1, n_bins, N / hop), frame t ending at (t + 1) * hop.

    norm: running_floor (causal; `norm_kw` goes to `LogRunningFloorNorm`) | median (the default
    normalisation of the project, NOT causal: for measuring what the causal floor costs).
    """
    filterbank = MelFilterbank(n_bins=n_bins, fmin=fmin, fmax=fmax, n_fft=n_fft, sr=sr)
    if norm == 'running_floor':
        normalisation = LogRunningFloorNorm(frame_s=hop / sr, **norm_kw)
    elif norm == 'median':
        normalisation = LogMedianNorm(**norm_kw)
    else:
        raise ValueError(norm)
    return CausalSpecFrontend(filterbank, normalisation, n_fft, hop)
