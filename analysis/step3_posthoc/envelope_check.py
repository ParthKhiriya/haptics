"""P5 check (docs/13): does the sound's envelope predict the vibration's envelope over time?

    python analysis/step3_posthoc/envelope_check.py

Bare-finger sliding, one recording per vibration copy group, aligned clips only (align_coupled = 1),
sound shifted by its alignment lag (data/alignment.py).
* Envelope = frame RMS in dB (30 ms window, 10 ms hop) of the 20-1000 Hz vibration and of the 20-1400 Hz sound
  resampled to 3 kHz; the linear trend is removed, so only fluctuations count.
* Real: Pearson r between the two envelopes. Control: the same vibration against the sound of a random recording
  from a different material group, treated the same way. Coupled if r > 95th percentile of the control.
* Also: how much the vibration envelope fluctuates (SD, dB) for real recordings vs shaped noise with the same
  spectrum (what our spectral methods play). If real ≈ noise, there is no temporal structure to add.
Writes analysis/step3_posthoc/out/envelope_check.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from haptics.config import load_config
from haptics.context import load_context
from haptics.dsp import highpass_accel, sound_to_accel_rate
from haptics.synthesis import shaped_noise

FS = 3000
WIN, HOP = 90, 30          # 30 ms, 10 ms at 3 kHz
OUT = Path(__file__).parent / "out"


def envelope_db(x: np.ndarray) -> np.ndarray:
    idx = np.arange(0, len(x) - WIN + 1, HOP)
    rms = np.sqrt(np.array([np.mean(x[i:i + WIN] ** 2) for i in idx]) + 1e-20)
    e = 20 * np.log10(rms)
    t = np.arange(len(e))
    return e - np.polyval(np.polyfit(t, e, 1), t)


def aligned(a: np.ndarray, s: np.ndarray, lag_ms: float) -> tuple[np.ndarray, np.ndarray]:
    k = int(round(lag_ms * FS / 1000.0))
    n = min(len(a), len(s))
    return (a[: n - k], s[k:n]) if k >= 0 else (a[-k:n], s[: n + k])


def corr(a: np.ndarray, s: np.ndarray, lag_ms: float) -> float:
    a, s = aligned(a, s, lag_ms)
    return float(np.corrcoef(envelope_db(a), envelope_db(s))[0, 1])


def main():
    cfg = load_config()
    ctx = load_context(cfg)
    t = ctx.table
    A = highpass_accel(ctx.data.accel)
    S = sound_to_accel_rate(ctx.data.sound)
    keep = np.flatnonzero((t["vib_is_rep"] == 1) & (t["align_coupled"] == 1))
    rng = np.random.default_rng(cfg.seed)
    real, ctrl = [], []
    for k in keep:
        lag = float(t["align_lag_ms"][k])
        real.append(corr(A[k], S[k], lag))
        other = rng.choice(keep[t["group"][keep] != t["group"][k]])
        ctrl.append(corr(A[k], S[other], lag))
    real, ctrl = np.array(real), np.array(ctrl)
    thr = float(np.percentile(ctrl, 95))

    rep = np.flatnonzero(t["vib_is_rep"] == 1)
    sd_real = np.array([envelope_db(A[k]).std() for k in rep])
    noise = shaped_noise(ctx.accel_db[rep], ctx.seeds(rep))
    sd_noise = np.array([envelope_db(highpass_accel(x)).std() for x in noise])

    res = dict(
        n_aligned=int(len(keep)),
        env_corr_real=dict(median=float(np.median(real)), mean=float(real.mean())),
        env_corr_control=dict(median=float(np.median(ctrl)), mean=float(ctrl.mean()), p95=thr),
        frac_above_control_p95=float((real > thr).mean()),
        r2_median_real=float(np.median(real ** 2)),
        n_rep=int(len(rep)),
        env_sd_db_real=dict(median=float(np.median(sd_real)), mean=float(sd_real.mean())),
        env_sd_db_shaped_noise=dict(median=float(np.median(sd_noise)), mean=float(sd_noise.mean())),
        frac_real_sd_above_noise=float((sd_real > sd_noise).mean()),
    )
    OUT.mkdir(exist_ok=True)
    (OUT / "envelope_check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    sys.exit(main())
