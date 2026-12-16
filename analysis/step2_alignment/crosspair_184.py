"""Cross-pairing test for the 184 sliding recordings (bare finger and steel tip).

For every material, compare the vibration of instance i with the sound of instance j
(all 5 x 5 combinations). Score = mean magnitude-squared coherence in 20-1000 Hz after
shifting the sound by 43 ms (the latency measured on the taps and confirmed by align_184.py).
If the stored pairing were correct, the diagonal (i == j) would carry the high scores.

The threshold is the 99th percentile of the control distribution from align_184.py
(sound of a random other material), so ~1 % of unrelated pairs pass by chance.

Output: analysis/step2_alignment/out/crosspair_184.csv and a printed summary.
"""
import csv
import os
import re
from collections import Counter
from math import gcd

import numpy as np
import scipy.signal as ss

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "..", "step1_dataset", "out", "sliding_184_cache.npz")
ALIGN = os.path.join(HERE, "out", "align_184.csv")
OUT = os.path.join(HERE, "out")
FS_A, FS_S = 3000, 44100
g = gcd(FS_A, FS_S)
SOS_A = ss.butter(4, 20, "highpass", fs=FS_A, output="sos")
SOS_S = ss.butter(4, [20, 1400], "bandpass", fs=FS_S, output="sos")
S43 = int(0.043 * FS_A)


def prep_a(a):
    return ss.sosfiltfilt(SOS_A, a.astype(float))


def prep_s(s):
    return ss.resample_poly(ss.sosfiltfilt(SOS_S, s.astype(float)), FS_A // g, FS_S // g)


def coh43(a, s):
    n = min(len(a), len(s))
    a, s = a[: n - S43], s[S43:n]
    f, c = ss.coherence(a, s, fs=FS_A, nperseg=256)
    m = (f >= 20) & (f <= 1000)
    return float(c[m].mean())


def main():
    d = np.load(CACHE)
    ids = d["ids"]
    mat = np.array([re.sub(r"_I\d+$", "", s) for s in ids])
    inst = np.array([int(s.rsplit("_I", 1)[1]) for s in ids])
    align = list(csv.DictReader(open(ALIGN)))

    rows = []
    for tip, (fa, fs) in {"finger": ("accelDFT", "sound"),
                          "steel": ("accelDFTSteelTooltip", "soundSteelTooltip")}.items():
        thr = np.percentile([float(r["coh43"]) for r in align
                             if r["tip"] == tip and r["cond"] == "control"], 99)
        va, vs = d[fa], d[fs]         # load each array once (npz re-reads on every d[key])
        A = {k: prep_a(va[k]) for k in range(len(ids))}
        S = {k: prep_s(vs[k]) for k in range(len(ids))}
        M = np.zeros((5, 5))          # counts of (vib instance, sound instance) passing threshold
        best_is_diag = Counter()
        rescued = 0                   # vibrations with no aligned own sound but an aligned other sound
        any_match = 0
        for m in np.unique(mat):
            ks = {inst[k]: k for k in np.where(mat == m)[0]}
            for i, ka in ks.items():
                sc = {j: coh43(A[ka], S[ks_]) for j, ks_ in ks.items()}
                for j, v in sc.items():
                    rows.append(dict(tip=tip, material=m, vib_inst=i, sound_inst=j, coh43=v))
                    if v > thr:
                        M[i - 1, j - 1] += 1
                jbest = max(sc, key=sc.get)
                if sc[jbest] > thr:
                    any_match += 1
                    best_is_diag["own" if jbest == i else "other"] += 1
                    if sc[i] <= thr:
                        rescued += 1
        print(f"--- {tip}  (threshold {thr:.3f} = 99th pct of control)")
        print("  rows = vibration instance I1..I5, cols = sound instance I1..I5; count of materials passing")
        for i in range(5):
            print("   I%d " % (i + 1) + " ".join(f"{int(x):4d}" for x in M[i]))
        print(f"  vibrations with >=1 matching sound in their material: {any_match}/920; "
              f"best match is own sound {best_is_diag['own']}, another instance's sound {best_is_diag['other']}; "
              f"rescued by re-pairing: {rescued}")

    with open(os.path.join(OUT, "crosspair_184.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
