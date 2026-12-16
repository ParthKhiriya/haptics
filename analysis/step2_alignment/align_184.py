"""Can sound and vibration of the LMT-184 sliding recordings be aligned, and are they truly paired?

Uses the cache written by analysis/step1_dataset/cross_duplicates_184.py
(out/sliding_184_cache.npz: ids + accelDFT, accelDFTSteelTooltip, sound, soundSteelTooltip).

Part 1  Pairing consistency: inside each material, do sound copies and vibration copies coincide?
        If sound I1 == sound I2 but accel I1 != accel I2, at least one instance carries a sound
        that was not recorded with its vibration.
Part 2  Alignment tests on every instance pair (bare finger and steel tip), each against a
        CONTROL made of the same vibration paired with the sound of a different material:
          a) waveform cross-correlation (sound band-passed 20-1400 Hz, resampled to 3 kHz),
          b) log-envelope cross-correlation (5 ms frames),
          c) Zhan et al. (TIM 2024) style: first canonical correlation between MFCC frames,
             maximised over lag (regularised CCA),
          d) magnitude-squared coherence 20-1000 Hz at zero lag and at a 43 ms audio shift.
        A real, recoverable alignment would show (i) real >> control and (ii) best lags that
        cluster (e.g. near the +43 ms latency measured on taps).
Writes out/align_184.csv and prints a summary.
"""
import csv
import os
import re
from math import gcd

import librosa
import numpy as np
import scipy.signal as ss

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "..", "step1_dataset", "out", "sliding_184_cache.npz")
OUT = os.path.join(HERE, "out")
FS_A, FS_S = 3000, 44100
MAX_LAG_S = 0.15
RNG = np.random.default_rng(0)

d = np.load(CACHE)
ids = d["ids"]
mat = np.array([re.sub(r"_I\d+$", "", s) for s in ids])
inst = np.array([int(s.rsplit("_I", 1)[1]) for s in ids])

# ---------------------------------------------------------------- Part 1: pairing consistency
def dup_pairs(x_list, thr=0.97):
    """Instance pairs whose max |normalised cross-correlation| >= thr (copies, incl. sign flips)."""
    pairs = set()
    for i in range(len(x_list)):
        for j in range(i + 1, len(x_list)):
            a, b = x_list[i], x_list[j]
            c = ss.correlate(a, b, "full", method="fft")
            r = np.max(np.abs(c)) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
            if r >= thr:
                pairs.add((i, j))
    return pairs


print("Part 1: pairing consistency (copies in sound vs copies in vibration)")
p1 = {}
for tip, (fa, fs) in {"finger": ("accelDFT", "sound"), "steel": ("accelDFTSteelTooltip", "soundSteelTooltip")}.items():
    n_same = n_diff = n_bad_inst = 0
    for m in np.unique(mat):
        idx = np.where(mat == m)[0]
        idx = idx[np.argsort(inst[idx])]
        pa = dup_pairs([d[fa][k].astype(float) for k in idx])
        ps = dup_pairs([d[fs][k].astype(float)[::7] for k in idx])  # decimated: copies survive
        if pa == ps:
            n_same += 1
        else:
            n_diff += 1
            # instances involved in a sound copy that is not also a vibration copy
            n_bad_inst += len({i for p in (ps - pa) for i in p})
    p1[tip] = (n_same, n_diff, n_bad_inst)
    print(f"  {tip:6s}: materials with identical copy structure {n_same}, different {n_diff}; "
          f"instances in a sound-only copy {n_bad_inst}")

# ---------------------------------------------------------------- Part 2: alignment tests
g = gcd(FS_A, FS_S)
SOS_S = ss.butter(4, [20, 1400], "bandpass", fs=FS_S, output="sos")
SOS_A = ss.butter(4, 20, "highpass", fs=FS_A, output="sos")
L = int(MAX_LAG_S * FS_A)


def prep(a, s):
    a = ss.sosfiltfilt(SOS_A, a.astype(float))
    s = ss.resample_poly(ss.sosfiltfilt(SOS_S, s.astype(float)), FS_A // g, FS_S // g)
    n = min(len(a), len(s))
    return a[:n], s[:n]


def xcorr_lag(a, s, max_lag):
    """Normalised cross-correlation; positive lag = sound arrives later than vibration."""
    best, lag = -1.0, 0
    for k in range(-max_lag, max_lag + 1):
        x, y = (a[: len(a) - k], s[k:]) if k >= 0 else (a[-k:], s[: len(s) + k])
        r = abs(np.corrcoef(x, y)[0, 1])
        if r > best:
            best, lag = r, k
    return best, lag


def env(x, hop):
    n = len(x) // hop
    e = np.log10(np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    return e


def cca1(X, Y, reg=1e-3):
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    n = len(X)
    Cxx = X.T @ X / n + reg * np.eye(X.shape[1])
    Cyy = Y.T @ Y / n + reg * np.eye(Y.shape[1])
    Cxy = X.T @ Y / n
    Wx = np.linalg.inv(np.linalg.cholesky(Cxx))
    Wy = np.linalg.inv(np.linalg.cholesky(Cyy))
    return float(np.linalg.svd(Wx @ Cxy @ Wy.T, compute_uv=False)[0])


HOP = 15  # 5 ms at 3 kHz
def mfcc(x):
    return librosa.feature.mfcc(y=x.astype(np.float32), sr=FS_A, n_mfcc=13, n_fft=128,
                                hop_length=HOP, n_mels=24, fmin=20, fmax=1400).T


def cca_lag(a, s, max_lag_frames):
    A, S = mfcc(a), mfcc(s)
    best, lag = -1.0, 0
    for k in range(-max_lag_frames, max_lag_frames + 1):
        x, y = (A[: len(A) - k], S[k:]) if k >= 0 else (A[-k:], S[: len(S) + k])
        n = min(len(x), len(y))
        r = cca1(x[:n], y[:n])
        if r > best:
            best, lag = r, k
    return best, lag


def coh(a, s, shift):
    if shift > 0:
        a, s = a[: len(a) - shift], s[shift:]
    f, c = ss.coherence(a, s, fs=FS_A, nperseg=256)
    m = (f >= 20) & (f <= 1000)
    return float(c[m].mean())


S43 = int(0.043 * FS_A)
rows = []
for tip, (fa, fs) in {"finger": ("accelDFT", "sound"), "steel": ("accelDFTSteelTooltip", "soundSteelTooltip")}.items():
    for k in range(len(ids)):
        other = RNG.choice(np.where(mat != mat[k])[0])
        for cond, ks in (("real", k), ("control", other)):
            a, s = prep(d[fa][k], d[fs][ks])
            wr, wl = xcorr_lag(a, s, L)
            er, el = xcorr_lag(env(a, HOP), env(s, HOP), L // HOP)
            cr, cl = cca_lag(a, s, L // HOP)
            rows.append(dict(tip=tip, id=ids[k], cond=cond,
                             wave_r=wr, wave_lag_ms=1000 * wl / FS_A,
                             env_r=er, env_lag_ms=1000 * el * HOP / FS_A,
                             cca_r=cr, cca_lag_ms=1000 * cl * HOP / FS_A,
                             coh0=coh(a, s, 0), coh43=coh(a, s, S43)))
        if k % 100 == 0:
            print(f"  {tip} {k}/{len(ids)}", flush=True)

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "align_184.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

print("\nPart 2: medians [5%, 95%]   (real = own sound, control = sound of another material)")
for tip in ("finger", "steel"):
    print(f"--- {tip}")
    for key in ("wave_r", "env_r", "cca_r", "coh0", "coh43"):
        out = []
        for cond in ("real", "control"):
            v = np.array([r[key] for r in rows if r["tip"] == tip and r["cond"] == cond])
            out.append(f"{cond} {np.median(v):.3f} [{np.percentile(v, 5):.3f},{np.percentile(v, 95):.3f}]")
        print(f"  {key:7s} " + "   ".join(out))
    for key in ("wave_lag_ms", "env_lag_ms", "cca_lag_ms"):
        v = np.array([r[key] for r in rows if r["tip"] == tip and r["cond"] == "real"])
        near = np.mean(np.abs(v - 43) <= 10)
        print(f"  {key:11s} real: median {np.median(v):6.1f} ms, IQR [{np.percentile(v, 25):.1f},"
              f"{np.percentile(v, 75):.1f}], within 43±10 ms: {near:.0%}")
