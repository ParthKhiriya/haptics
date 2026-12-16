"""Small signal-processing helpers shared by the data pipeline, the alignment check and the metrics."""
from __future__ import annotations

from functools import lru_cache
from math import gcd

import numpy as np
import scipy.signal as ss

from haptics.data.lmt184 import FS_ACCEL, FS_SOUND


@lru_cache(maxsize=None)
def butter_sos(order: int, cutoff: tuple[float, ...] | float, btype: str, fs: float) -> np.ndarray:
    return ss.butter(order, cutoff, btype, fs=fs, output="sos")


def highpass_accel(a: np.ndarray, fc: float = 20.0) -> np.ndarray:
    """Zero-phase 4th-order Butterworth high-pass of a 3 kHz vibration signal (removes drift / DC)."""
    return ss.sosfiltfilt(butter_sos(4, fc, "highpass", FS_ACCEL), np.asarray(a, dtype=float), axis=-1)


def sound_to_accel_rate(s: np.ndarray, band: tuple[float, float] = (20.0, 1400.0)) -> np.ndarray:
    """Band-pass a 44.1 kHz sound to `band` and resample it to the 3 kHz vibration rate.

    The 1400 Hz upper edge keeps the band below the 1500 Hz Nyquist limit of 3 kHz.
    """
    x = ss.sosfiltfilt(butter_sos(4, band, "bandpass", FS_SOUND), np.asarray(s, dtype=float), axis=-1)
    g = gcd(FS_ACCEL, FS_SOUND)
    return ss.resample_poly(x, FS_ACCEL // g, FS_SOUND // g, axis=-1)


def coherence_at_shift(a: np.ndarray, s: np.ndarray, shift_ms: float, fs: int = FS_ACCEL,
                       band: tuple[float, float] = (20.0, 1000.0), nperseg: int = 256) -> float:
    """Mean magnitude-squared coherence in `band` after delaying `s` by `shift_ms` (negative = advance).

    Both signals must already be at `fs`. Positive shift means the sound arrives later than the vibration.
    """
    k = int(round(shift_ms * fs / 1000.0))
    n = min(len(a), len(s))
    if k >= 0:
        a, s = a[: n - k], s[k:n]
    else:
        a, s = a[-k:n], s[: n + k]
    f, c = ss.coherence(a, s, fs=fs, nperseg=nperseg)
    m = (f >= band[0]) & (f <= band[1])
    return float(c[m].mean())
