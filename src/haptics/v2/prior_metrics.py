"""The metrics of the prior papers, computed the same way for every method from its generated waveform (docs/17 §2).

Zhan et al. 2024 (Sec. V-A): RMSE, MAE and *global* SSIM on the log-mel spectrogram (LMS) and on the waveform, both
scaled to [-1, 1]. Here: the LMS of B4 (128 mel, 10 ms hop), one scale from the *training* recordings of the fold,
never per signal (that would delete the vibration level). Plus the usual 7 x 7 windowed SSIM, ST-SIM / SPQI (TUM) and
two envelope measures.

**Time alignment.** LSD ignores time; these metrics do not. The database cut sound and vibration at different places
(lag -277 ... +363 ms, data/alignment.py), so the output of a method that follows the sound frame by frame (B0, B4,
our time-varying variants) starts at *sound* time, while the reference is in *vibration* time. The main columns undo
the lag and compare only the overlap, on the recordings whose lag is known (align_coupled = 1). The same window of the
reference is used for every method. The columns ``*_stored`` compare the clips as stored, on all recordings.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.signal import resample_poly

from haptics.data.metadata import distinct_indices
from haptics.dsp import highpass_accel
from haptics.metrics import log_psd, lsd
from haptics.models.zhan import vibration_lms
from haptics.temporal import _detrend, frame_db, overlap

L_RANGE = 2.0                                   # data range of [-1, 1]
C1, C2 = (0.01 * L_RANGE) ** 2, (0.03 * L_RANGE) ** 2
SOUND_TIME = ("B0-", "B4-", "TV-", "S-")        # name prefixes of methods whose output follows the sound's clock (S- = round 3)

PAIRED = ("lms_rmse", "lms_mae", "lms_ssim", "lms_ssim_win", "wav_rmse", "wav_mae", "wav_ssim", "st_sim", "spqi")
HIGHER_IS_BETTER = {"lms_ssim", "lms_ssim_win", "wav_ssim", "st_sim", "spqi", "env_r", "clf_top1", "clf_top5", "cat_acc"}
LABEL = {"lsd_raw": "LSD raw (dB, frozen)", "lms_rmse": "LMS RMSE", "lms_mae": "LMS MAE", "lms_ssim": "LMS SSIM (global, Zhan)",
         "lms_ssim_win": "LMS SSIM (7x7 window)", "wav_rmse": "waveform RMSE", "wav_mae": "waveform MAE",
         "wav_ssim": "waveform SSIM (global, Zhan)", "st_sim": "ST-SIM", "spqi": "SPQI",
         "env_sd_err": "envelope SD error (dB)", "env_r": "envelope correlation",
         "clf_top1": "classifier top-1 (material)", "clf_top5": "classifier top-5 (material)", "cat_acc": "classifier accuracy (8 categories)"}


def time_base(method: str) -> str:
    return "sound" if method.startswith(SOUND_TIME) else "vibration"


def global_ssim(x: np.ndarray, y: np.ndarray) -> float:
    """Zhan Eq. 7: one SSIM from the mean, variance and covariance of the whole array."""
    mx, my = x.mean(), y.mean()
    vx, vy, cxy = x.var(), y.var(), ((x - mx) * (y - my)).mean()
    return float((2 * mx * my + C1) * (2 * cxy + C2) / ((mx ** 2 + my ** 2 + C1) * (vx + vy + C2)))


def windowed_ssim(x: np.ndarray, y: np.ndarray, win: int = 7) -> float:
    """Mean SSIM over uniform win x win windows (sample covariance, border removed), as in scikit-image."""
    f = lambda a: uniform_filter(a, win)
    n = win * win
    k = n / (n - 1)
    mx, my = f(x), f(y)
    vx, vy, cxy = k * (f(x * x) - mx * mx), k * (f(y * y) - my * my), k * (f(x * y) - mx * my)
    s = (2 * mx * my + C1) * (2 * cxy + C2) / ((mx ** 2 + my ** 2 + C1) * (vx + vy + C2))
    p = win // 2
    return float(s[p:-p, p:-p].mean())


def errors(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    d = x - y
    return float(np.sqrt(np.mean(d ** 2))), float(np.mean(np.abs(d)))


def to_unit(x, r):
    """Linear map of the training range r = (lo, hi) to [-1, 1], clipped (B4's output range, tanh)."""
    return np.clip(2.0 * (np.asarray(x, float) - r[0]) / (r[1] - r[0]) - 1.0, -1.0, 1.0)


def centred(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x - x.mean(axis=-1, keepdims=True)


def fold_scales(accel: np.ndarray, real_lms: np.ndarray, train_idx: np.ndarray) -> dict:
    """One range per representation from the training recordings (0.5-99.5 percentile, as B4; symmetric for waves)."""
    lo, hi = np.percentile(real_lms[train_idx], [0.5, 99.5])
    a = float(np.percentile(np.abs(centred(accel[train_idx])), 99.5))
    return dict(lms=(float(lo), float(hi)), wave=(-a, a))


# ---------------------------------------------------------------- ST-SIM / SPQI (package vibromaf, optional)

def vibromaf_available() -> bool:
    try:
        import vibromaf.metrics.stsim  # noqa: F401
        return True
    except ImportError:
        return False


def haptic_quality(gen: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    """ST-SIM and SPQI. vibromaf assumes 8 kHz (its perceptual threshold is fixed to it), so both 3 kHz signals are
    resampled first. ST-SIM raises the temporal similarity to the power 2/3; for unrelated noise this similarity is
    about 0 and can be negative, where the power is not a real number. Such cases are scored 0 (no similarity)."""
    from vibromaf.metrics.spqi import spqi
    from vibromaf.metrics.stsim import st_sim
    g, r = resample_poly(gen, 8, 3), resample_poly(ref, 8, 3)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        s, q = st_sim(g, r), spqi(g, r)
    return dict(st_sim=0.0 if isinstance(s, complex) or not np.isfinite(s) else float(s), spqi=float(q))


# ---------------------------------------------------------------- scores of one pair

def _paired(gen: np.ndarray, ref: np.ndarray, scales: dict, quality: bool) -> dict[str, float]:
    gen, ref = centred(gen), centred(ref)
    a, b = (to_unit(m, scales["lms"]) for m in vibration_lms(np.stack([gen, ref])))
    out = dict(zip(("lms_rmse", "lms_mae"), errors(a, b)), lms_ssim=global_ssim(a, b), lms_ssim_win=windowed_ssim(a, b))
    a, b = to_unit(gen, scales["wave"]), to_unit(ref, scales["wave"])
    out.update(zip(("wav_rmse", "wav_mae"), errors(a, b)), wav_ssim=global_ssim(a, b))
    out.update(haptic_quality(gen, ref) if quality else dict(st_sim=np.nan, spqi=np.nan))
    return out


def envelope_sd(x: np.ndarray) -> float:
    return float(_detrend(frame_db(highpass_accel(x))).std())


def in_overlap(gen: np.ndarray, ref: np.ndarray, lag_ms: float, base: str) -> tuple[np.ndarray, np.ndarray]:
    """The two clips on the same clock: only the part where sound and vibration of the recording overlap."""
    j0, j1, k = overlap(len(ref), lag_ms)
    return (gen[j0 + k:j1 + k] if base == "sound" else gen[j0:j1]), ref[j0:j1]


def envelope_scores(gen: np.ndarray, ref: np.ndarray, lag_ms: float, coupled: bool, base: str) -> dict[str, float]:
    """Fluctuation: |SD difference| of the two dB envelopes (whole clip), and their correlation (aligned clips only)."""
    sd = envelope_sd(gen) - envelope_sd(ref)
    r = np.nan
    if coupled:
        a, b = (_detrend(frame_db(highpass_accel(x))) for x in in_overlap(gen, ref, lag_ms, base))
        r = float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-9 and b.std() > 1e-9 else 0.0
    return dict(env_sd_signed=sd, env_sd_err=abs(sd), env_r=r)


def score_pair(gen: np.ndarray, ref: np.ndarray, lag_ms: float, coupled: bool, base: str, scales: dict,
               quality: bool = True) -> dict[str, float]:
    """All paired metrics of one generated and one real 1 s clip at 3 kHz."""
    out = {f"{k}_stored": v for k, v in _paired(gen, ref, scales, quality).items()}
    out.update(envelope_scores(gen, ref, lag_ms, coupled, base))
    out.update(_paired(*in_overlap(gen, ref, lag_ms, base), scales, quality) if coupled else dict.fromkeys(PAIRED, np.nan))
    return out


def score_outputs(ctx, idx: np.ndarray, wave: np.ndarray, fold: np.ndarray, method: str, scales: dict[int, dict],
                  quality: bool = True, n_jobs: int = 1) -> list[dict[str, float]]:
    """One dict per generated clip: paired metrics + the frozen raw / shape LSD."""
    from joblib import Parallel, delayed
    t, base = ctx.table, time_base(method)
    jobs = [(np.asarray(w, np.float64), np.asarray(ctx.data.accel[k], np.float64), float(t["align_lag_ms"][k]),
             bool(t["align_coupled"][k]), base, scales[int(f)], quality) for k, w, f in zip(idx, wave, fold)]
    res = (Parallel(n_jobs=n_jobs)(delayed(score_pair)(*j) for j in jobs) if n_jobs != 1
           else [score_pair(*j) for j in jobs])
    raw, shape = lsd(log_psd(wave), ctx.accel_db[idx])
    for r, a, b in zip(res, raw, shape):
        r.update(lsd_raw=float(a), lsd_shape=float(b))
    return res


# ---------------------------------------------------------------- reference rows

def reference_outputs(ctx, shared_vib: set, test_idx: np.ndarray, seed: int, draws: int = 5) -> dict[str, dict]:
    """Real recordings played in place of a generated one, for the validity check (docs/17 §2.4):

    REF-ceiling  another recording of the same material that shares no samples with the target;
    REF-floor    a recording of another material group.
    Up to ``draws`` recordings per target (different draws are averaged per target).
    """
    t = ctx.table
    pool = distinct_indices(t)
    rng = np.random.default_rng(seed)
    acc = {"REF-ceiling": ([], [], []), "REF-floor": ([], [], [])}
    for k in test_idx:
        same = [j for j in pool if t["material"][j] == t["material"][k] and t["vib_copy_group"][j] != t["vib_copy_group"][k]
                and frozenset((t["rec_id"][j], t["rec_id"][k])) not in shared_vib]
        other = pool[t["group"][pool] != t["group"][k]]
        for name, cand in (("REF-ceiling", np.array(same, int)), ("REF-floor", other)):
            for d, j in enumerate(rng.permutation(cand)[:draws]):
                for lst, v in zip(acc[name], (k, j, d)):
                    lst.append(v)
    return {n: dict(idx=np.array(i, int), wave=ctx.data.accel[np.array(j, int)], draw=np.array(d, int), source=np.array(j, int))
            for n, (i, j, d) in acc.items()}


def real_sources(ctx, wave: np.ndarray) -> np.ndarray:
    """Index of the real recording a waveform is a copy of (retrieval methods), else -1."""
    if not hasattr(ctx, "_wave_index"):
        ctx._wave_index = {np.asarray(a, np.float32).tobytes(): i for i, a in reversed(list(enumerate(ctx.data.accel)))}
    return np.array([ctx._wave_index.get(np.asarray(w, np.float32).tobytes(), -1) for w in wave])
