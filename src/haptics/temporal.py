"""Time-varying strength from the sound envelope (docs/13, candidate P5).

Our spectral methods play stationary shaped noise. Real sliding vibration fluctuates about twice as much
(envelope SD 1.8 vs 0.95 dB), and the sound envelope follows part of it (r ≈ 0.34 on aligned clips,
analysis/step3_posthoc/envelope_check.py). Here the shaped noise is multiplied by a gain that follows
the sound envelope:

    gain(t) = 10 ** (beta * e_s(t + lag) / 20),   e_s = detrended sound envelope in dB

* envelope: frame RMS in dB, 30 ms window, 10 ms hop, on the 20-1400 Hz sound resampled to 3 kHz, linear
  trend removed over the part that overlaps the vibration clip;
* lag: the recording's sound -> vibration alignment lag (data/alignment.py). It corrects a cutting offset in
  the dataset; in a live system sound and vibration are simultaneous. Outside the overlap the gain is 1;
* beta is fitted on training recordings: "regression" (least squares of the vibration envelope on the
  sound envelope: best guess of the time course) or "match_sd" (scaled so the output fluctuates as much as
  real vibration on average: realistic size, partly wrong timing);
* after modulation the waveform is rescaled to its original energy, so level and spectrum stay as predicted.
"""
from __future__ import annotations

import numpy as np

FS = 3000
WIN, HOP = 90, 30          # 30 ms, 10 ms


def frame_db(x: np.ndarray) -> np.ndarray:
    """Frame RMS in dB; frame i covers samples [i*HOP, i*HOP + WIN)."""
    n = (len(x) - WIN) // HOP + 1
    fr = np.lib.stride_tricks.sliding_window_view(x, WIN)[::HOP][:n]
    return 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-20)


def _detrend(e: np.ndarray) -> np.ndarray:
    t = np.arange(len(e))
    return e - np.polyval(np.polyfit(t, e, 1), t) if len(e) > 2 else e - e.mean()


def overlap(n: int, lag_ms: float) -> tuple[int, int, int]:
    """Vibration samples [j0, j1) overlap the sound; vibration sample j <-> sound sample j + k."""
    k = int(round(lag_ms * FS / 1000.0))
    return max(0, -k), min(n, n - k), k


def envelopes(vib: np.ndarray, snd: np.ndarray, lag_ms: float) -> tuple[np.ndarray, np.ndarray]:
    """Detrended envelopes (dB) of a vibration and its sound (both at 3 kHz) over their overlap."""
    j0, j1, k = overlap(len(vib), lag_ms)
    return _detrend(frame_db(vib[j0:j1])), _detrend(frame_db(snd[j0 + k:j1 + k]))


def fit_beta(vibs, snds, lags, noise_sd_db: float | None = None, mode: str = "regression") -> float:
    """Pooled gain from training recordings. match_sd needs the envelope SD of unmodulated shaped noise."""
    ev, es = zip(*(envelopes(v, s, l) for v, s, l in zip(vibs, snds, lags)))
    ev, es = np.concatenate(ev), np.concatenate(es)
    if mode == "regression":
        return float(ev @ es / (es @ es))
    if mode == "match_sd":
        extra = max(0.0, ev.var() - noise_sd_db ** 2)
        return float(np.sqrt(extra / es.var()))
    raise ValueError(mode)


def modulate(wave: np.ndarray, snd: np.ndarray, lag_ms: float, beta: float) -> np.ndarray:
    """Multiply `wave` (3 kHz) by the sound-envelope gain; keep its energy."""
    n = len(wave)
    j0, j1, k = overlap(n, lag_ms)
    e = _detrend(frame_db(snd[j0 + k:j1 + k]))
    centres = j0 + np.arange(len(e)) * HOP + WIN / 2
    g_db = np.interp(np.arange(n), centres, beta * e, left=0.0, right=0.0)
    g_db[:j0] = 0.0
    g_db[j1:] = 0.0
    out = wave * 10 ** (g_db / 20)
    return out * np.sqrt(np.sum(wave ** 2) / np.sum(out ** 2))
