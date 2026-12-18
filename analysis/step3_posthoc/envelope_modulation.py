"""P5 on the unseen-material VALIDATION folds (docs/13): does sound-envelope modulation make the output's time
course more like the real vibration, without hurting LSD?

    python analysis/step3_posthoc/envelope_modulation.py

Per fold, beta is fitted on the training recordings that are aligned (temporal.fit_beta, both modes). Every
distinct validation recording is then synthesised as shaped noise from **its own real spectrum** (isolates the
timing from spectral error; the same noise seed as the metric pipeline) and modulated with its own sound.
Scores, per recording then mean over materials:
* env_sd: envelope SD of the output vs the real vibration (dB);
* env_r: correlation of the output envelope with the real vibration envelope over the sound overlap;
* lsd_raw / lsd_shape of the waveform (frozen metric) to check modulation does not hurt it.
Writes analysis/step3_posthoc/out/envelope_modulation.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from haptics.config import load_config
from haptics.context import load_context
from haptics.data.metadata import distinct_indices
from haptics.data.splits import fold_indices, load_split
from haptics.dsp import highpass_accel, sound_to_accel_rate
from haptics.evaluation import score
from haptics.stats import per_material_mean
from haptics.synthesis import shaped_noise
from haptics.temporal import _detrend, fit_beta, frame_db, modulate, overlap

OUT = Path(__file__).parent / "out"


def env_stats(out: np.ndarray, real: np.ndarray, lag: float) -> tuple[float, float]:
    """Envelope SD of the output (whole clip) and its correlation with the real envelope over the overlap."""
    sd = _detrend(frame_db(highpass_accel(out))).std()
    j0, j1, _ = overlap(len(real), lag)
    a = _detrend(frame_db(highpass_accel(out)[j0:j1]))
    b = _detrend(frame_db(real[j0:j1]))
    return float(sd), float(np.corrcoef(a, b)[0, 1])


def main():
    cfg = load_config()
    ctx = load_context(cfg)
    t = ctx.table
    A = highpass_accel(ctx.data.accel)
    S = sound_to_accel_rate(ctx.data.sound)
    split = load_split(cfg.splits_dir / "unseen_material_5fold.json")
    variants = ("stationary", "regression", "match_sd")
    per = {v: dict(env_sd=[], env_r=[], lsd_raw=[], lsd_shape=[]) for v in variants}
    real_sd, mats, coupled, betas = [], [], [], []
    for f in split["folds"]:
        idx = fold_indices(t, split, f["fold"])
        tr = distinct_indices(t, idx["train"])
        tr = tr[t["align_coupled"][tr] == 1]
        noise_tr = shaped_noise(ctx.accel_db[tr], ctx.seeds(tr))
        noise_sd = float(np.sqrt(np.mean([_detrend(frame_db(highpass_accel(x))).var() for x in noise_tr])))
        lags_tr = t["align_lag_ms"][tr].astype(float)
        beta = {"stationary": 0.0,
                "regression": fit_beta(A[tr], S[tr], lags_tr),
                "match_sd": fit_beta(A[tr], S[tr], lags_tr, noise_sd_db=noise_sd, mode="match_sd")}
        betas.append(dict(fold=f["fold"], noise_sd=noise_sd, **{k: beta[k] for k in variants[1:]}))
        va = distinct_indices(t, idx["val"])
        base = shaped_noise(ctx.accel_db[va], ctx.seeds(va))
        for v in variants:
            waves = np.stack([modulate(w, S[k], float(t["align_lag_ms"][k]), beta[v]) for w, k in zip(base, va)])
            s = score(ctx, va, waves, None)
            per[v]["lsd_raw"] += list(s["lsd_raw"])
            per[v]["lsd_shape"] += list(s["lsd_shape"])
            for w, k in zip(waves, va):
                sd, r = env_stats(w, A[k], float(t["align_lag_ms"][k]))
                per[v]["env_sd"].append(sd)
                per[v]["env_r"].append(r)
        real_sd += [float(_detrend(frame_db(A[k])).std()) for k in va]
        mats += list(t["material"][va])
        coupled += list(t["align_coupled"][va] == 1)
    mats, coupled = np.array(mats), np.array(coupled)

    def mm(x, sel=None):
        x = np.asarray(x)
        sel = np.ones(len(x), bool) if sel is None else sel
        return float(np.nanmean(per_material_mean(x[sel], mats[sel])[1]))

    res = dict(betas=betas, real_env_sd=mm(real_sd))
    for v in variants:
        d = per[v]
        res[v] = dict(env_sd=mm(d["env_sd"]), env_sd_abs_err=mm(np.abs(np.array(d["env_sd"]) - real_sd)),
                      env_r_all=mm(d["env_r"]), env_r_aligned=mm(d["env_r"], coupled),
                      lsd_raw=mm(d["lsd_raw"]), lsd_shape=mm(d["lsd_shape"]))
    OUT.mkdir(exist_ok=True)
    (OUT / "envelope_modulation.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    sys.exit(main())
