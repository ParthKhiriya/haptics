"""Reference bounds for the frozen objective metric (log-spectral distance, LSD) on LMT-184 sliding.

Bare-finger vibration (`accelDFT`, 3 kHz), official 184 materials x 5 instances.

    ceiling : real vs real, two *distinct* recordings of the same material
              (copies removed: max |normalised cross-correlation| over all lags >= 0.97 counts as a copy)
    floor   : real vs real, the test recording vs a recording of a random *other* material
    B1      : the mean log-PSD of all *other* materials (leave-one-material-out), i.e. the
              "global mean" baseline as it would behave on an unseen material

LSD (dB) = sqrt( mean_f ( 10 log10 P_a(f) - 10 log10 P_b(f) )^2 ), f in 20-1000 Hz, Welch PSD
(Hann, 256 samples = 85 ms, 50 % overlap; ~84 bins). Reported twice:
    raw   : includes the overall level difference
    shape : after removing the mean dB offset (spectral shape only, level-normalised)

Output: printed medians [IQR] per reference, and analysis/step2_baseline/out/reference_bounds_184.csv
"""
import csv
import os
import re

import numpy as np
import scipy.signal as ss

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "..", "step1_dataset", "out", "sliding_184_cache.npz")
OUT = os.path.join(HERE, "out")
FS = 3000
BAND = (20, 1000)
DUP_THR = 0.97
rng = np.random.default_rng(0)


def log_psd(x):
    f, p = ss.welch(x - x.mean(), fs=FS, nperseg=256, noverlap=128, window="hann")
    m = (f >= BAND[0]) & (f <= BAND[1])
    return 10 * np.log10(p[m] + 1e-20)


def lsd(a, b):
    d = a - b
    return float(np.sqrt(np.mean(d ** 2))), float(np.sqrt(np.mean((d - d.mean()) ** 2)))


def max_ncc(x, y):
    x = (x - x.mean()) / (np.linalg.norm(x - x.mean()) + 1e-12)
    y = (y - y.mean()) / (np.linalg.norm(y - y.mean()) + 1e-12)
    n = len(x) + len(y) - 1
    c = np.fft.irfft(np.fft.rfft(x, n) * np.conj(np.fft.rfft(y, n)), n)
    return float(np.abs(c).max())


def summary(name, v):
    v = np.asarray(v)
    q = np.percentile(v, [25, 50, 75], axis=0)
    print(f"  {name:8s} raw {q[1, 0]:5.2f} dB [{q[0, 0]:.2f}, {q[2, 0]:.2f}]   "
          f"shape {q[1, 1]:5.2f} dB [{q[0, 1]:.2f}, {q[2, 1]:.2f}]   n={len(v)}")


def main():
    os.makedirs(OUT, exist_ok=True)
    d = np.load(CACHE)
    ids = d["ids"]
    acc = d["accelDFT"].astype(float)
    mat = np.array([re.sub(r"_I\d+$", "", s) for s in ids])
    L = np.array([log_psd(x) for x in acc])
    mats = np.unique(mat)
    mat_mean = {m: L[mat == m].mean(0) for m in mats}

    rows, ceil, floor, b1 = [], [], [], []
    for k in range(len(ids)):
        same = [j for j in np.where(mat == mat[k])[0] if j != k and max_ncc(acc[k], acc[j]) < DUP_THR]
        if same:
            c = np.mean([lsd(L[k], L[j]) for j in same], axis=0)
            ceil.append(c)
        else:
            c = (np.nan, np.nan)
        o = rng.choice(np.where(mat != mat[k])[0])
        fl = lsd(L[k], L[o])
        floor.append(fl)
        others = np.mean([mat_mean[m] for m in mats if m != mat[k]], axis=0)
        bb = lsd(L[k], others)
        b1.append(bb)
        rows.append(dict(id=ids[k], material=mat[k], n_distinct_same=len(same),
                         ceil_raw=c[0], ceil_shape=c[1], floor_raw=fl[0], floor_shape=fl[1],
                         b1_raw=bb[0], b1_shape=bb[1]))

    print("LSD on bare-finger sliding vibration, 20-1000 Hz (median [IQR] over recordings)")
    summary("ceiling", ceil)
    summary("B1-mean", b1)
    summary("floor", floor)
    print(f"  recordings without a distinct same-material partner: {sum(np.isnan(r['ceil_raw']) for r in rows)}")

    # Level as material information: RMS (20-1000 Hz) between vs within materials,
    # and how well the sound level (20-7500 Hz, the microphone's band) predicts it.
    sos_a = ss.butter(4, [20, 1000], "bandpass", fs=FS, output="sos")
    sos_s = ss.butter(4, [20, 7500], "bandpass", fs=44100, output="sos")
    va = np.array([20 * np.log10(np.std(ss.sosfiltfilt(sos_a, x)) + 1e-12) for x in acc])
    vs = np.array([20 * np.log10(np.std(ss.sosfiltfilt(sos_s, x.astype(float))) + 1e-12) for x in d["sound"]])
    mm = {m: va[mat == m].mean() for m in mats}
    within = np.sqrt(np.mean([(va[k] - mm[mat[k]]) ** 2 for k in range(len(va))]))
    between = np.std(list(mm.values()))
    print(f"Vibration level: between-material SD {between:.2f} dB, within {within:.2f} dB, "
          f"range of material means {np.ptp(list(mm.values())):.1f} dB, "
          f"share between {between ** 2 / (between ** 2 + within ** 2):.2f}")
    A = np.array([va[mat == m].mean() for m in mats])
    S = np.array([vs[mat == m].mean() for m in mats])
    print(f"Sound level vs vibration level: r = {np.corrcoef(va, vs)[0, 1]:.2f} per recording, "
          f"{np.corrcoef(A, S)[0, 1]:.2f} per material")
    with open(os.path.join(OUT, "reference_bounds_184.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
