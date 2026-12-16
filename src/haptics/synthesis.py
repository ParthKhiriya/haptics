"""From a predicted spectrum to a playable waveform (docs/05 D8 A: noise shaped by the predicted spectrum).

A spectral method predicts a log-PSD on the metric grid (84 Welch bins, 20-1000 Hz, ``metrics.log_psd``).
To play it, and to score it with the frozen waveform metrics, white Gaussian noise is filtered so that its
expected PSD equals the prediction:

* unit-variance white noise at fs has the one-sided PSD 2 / fs, so the filter gain is sqrt(P * fs / 2);
* the gain is applied in the frequency domain on the full clip (circular filtering of stationary noise);
* the predicted dB spectrum is linearly interpolated onto the FFT grid and held constant outside the
  84-bin grid (0-23 Hz and 996-1500 Hz), so the Welch estimate near the band edges is not pulled down
  by empty neighbouring bins. Band-limiting for the actuator is done later by the playback chain.

Every spectral method (B1, our models) uses this function with the **same seed per test recording**
(common random numbers), so differences between methods come from the predicted spectra, not from the
noise draw. One draw is scored, exactly as it would be played; the noise adds about 1 dB of estimation
error, as it does for a real recording.
"""
from __future__ import annotations

import zlib

import numpy as np

from haptics.metrics import BAND, FS, NPERSEG


def metric_freqs() -> np.ndarray:
    """Centre frequencies (Hz) of the metric grid: the Welch bins in 20-1000 Hz (84 values)."""
    f = np.fft.rfftfreq(NPERSEG, 1.0 / FS)
    return f[(f >= BAND[0]) & (f <= BAND[1])]


def noise_seed(rec_id: str, seed: int) -> int:
    """Deterministic per-recording seed, shared by all spectral methods."""
    return (zlib.crc32(rec_id.encode("utf-8")) + int(seed)) % (2 ** 32)


def shaped_noise(log_psd_db: np.ndarray, seeds, n: int = FS) -> np.ndarray:
    """Waveforms (len(seeds), n) at 3 kHz whose expected Welch PSD is 10 ** (log_psd_db / 10).

    `log_psd_db` is (84,) or (len(seeds), 84) on the metric grid; `seeds` is a sequence of ints.
    """
    seeds = list(seeds)
    db = np.broadcast_to(np.asarray(log_psd_db, dtype=float), (len(seeds), len(metric_freqs())))
    f_fft = np.fft.rfftfreq(n, 1.0 / FS)
    out = np.empty((len(seeds), n))
    for i, s in enumerate(seeds):
        w = np.random.default_rng(s).standard_normal(n)
        target = np.interp(f_fft, metric_freqs(), db[i])          # constant beyond the grid ends
        gain = np.sqrt(10.0 ** (target / 10.0) * FS / 2.0)
        gain[0] = 0.0                                             # no DC
        out[i] = np.fft.irfft(np.fft.rfft(w) * gain, n)
    return out
