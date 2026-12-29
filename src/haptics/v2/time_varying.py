"""Time-varying output (candidate I2, docs/17 §4). The predicted spectrum is untouched; only its course in time changes.

Our models play stationary noise; real sliding fluctuates about twice as much (docs/13 P5). Three ways to add this:

* ``env-reg`` / ``env-sd``: temporal.py of round 1. The gain follows the envelope of the contact sound; its strength is
  fitted on the training recordings (least squares / matched fluctuation).
* ``frames``: the network already predicts one spectrum per 10 ms frame, and playback only used their mean. Here each
  frame's deviation from the mean is applied to the noise as a time-varying filter.

The output follows the *sound's* clock, as in live use, where sound and vibration are simultaneous. The cutting offset
between the two in the database is used only to fit the gain and, in the metrics, to line the clips up
(prior_metrics.py). The wrapper predicts with an already fitted base model, which must come earlier in the method list.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import istft, stft

from haptics.dsp import highpass_accel, sound_to_accel_rate
from haptics.metrics import FS, NPERSEG
from haptics.synthesis import metric_freqs, shaped_noise
from haptics.temporal import HOP, _detrend, fit_beta, frame_db, modulate

MODES = ("env-reg", "env-sd", "frames")


def envelope_signals(ctx) -> tuple[np.ndarray, np.ndarray]:
    """(high-passed vibrations, sounds at 3 kHz) of all recordings, computed once per context."""
    if not hasattr(ctx, "_env_signals"):
        ctx._env_signals = (highpass_accel(ctx.data.accel), sound_to_accel_rate(ctx.data.sound))
    return ctx._env_signals


def apply_frames(wave: np.ndarray, frames_db: np.ndarray, spec_db: np.ndarray) -> np.ndarray:
    """Filter ``wave`` (3000 samples) with the frame-wise deviation frames_db (84, 101) - spec_db (84,); keep its energy."""
    f, _, Z = stft(wave, FS, nperseg=NPERSEG, noverlap=NPERSEG - HOP)
    dev = frames_db - spec_db[:, None]
    dev = dev[:, np.minimum(np.arange(Z.shape[1]), dev.shape[1] - 1)]
    g = np.stack([np.interp(f, metric_freqs(), d) for d in dev.T], axis=1)
    _, out = istft(Z * 10.0 ** (g / 20.0), FS, nperseg=NPERSEG, noverlap=NPERSEG - HOP)
    out = out[:len(wave)]
    return out * np.sqrt(np.sum(wave ** 2) / np.sum(out ** 2))


class TimeVarying:
    def __init__(self, base, mode: str, short: str):
        if mode not in MODES:
            raise ValueError(mode)
        self.base, self.mode, self.name, self.betas = base, mode, f"TV-{mode}-{short}", []

    def fit(self, ctx, train_idx, val_idx=None) -> "TimeVarying":
        if self.mode != "frames":
            A, S = envelope_signals(ctx)
            t = ctx.table
            tr = np.asarray(train_idx)[t["align_coupled"][train_idx].astype(bool)]
            lags = t["align_lag_ms"][tr].astype(float)
            if self.mode == "env-reg":
                b = fit_beta(A[tr], S[tr], lags)
            else:
                noise = highpass_accel(shaped_noise(ctx.accel_db[tr], ctx.seeds(tr)))
                sd = float(np.sqrt(np.mean([_detrend(frame_db(x)).var() for x in noise])))
                b = fit_beta(A[tr], S[tr], lags, noise_sd_db=sd, mode="match_sd")
            self.betas.append(b)
        return self

    def predict(self, ctx, idx):
        idx = np.asarray(idx)
        wave, spec = self.base.predict(ctx, idx)
        if self.mode == "frames":
            fr = self.base.predict_frames(ctx, idx)
            out = [apply_frames(w, f, s) for w, f, s in zip(wave, fr, spec)]
        else:
            S = envelope_signals(ctx)[1]
            out = [modulate(w, S[k], 0.0, self.betas[-1]) for w, k in zip(wave, idx)]
        return np.stack(out), spec
