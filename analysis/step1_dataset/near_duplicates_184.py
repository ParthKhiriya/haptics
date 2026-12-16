"""LMT-184: find NEAR-duplicate sliding recordings among the 5 instances of each material.

Byte hashing (duplicates_184.py) only catches exact copies. Here we compare signals: for every pair of
instances of one material, the maximum normalised cross-correlation (any time shift) of accelDFT and
of sound. Independent strokes over a texture give low values (random-like signals). A value >= 0.97
means the same recorded signal (possibly re-cut, shifted or slightly re-processed) appears twice.
Control: the same statistic between instances of *different* materials.

Usage: python analysis/step1_dataset/near_duplicates_184.py <CBM_FinalDatabase dir> [n_materials]
Output: analysis/step1_dataset/out/near_duplicates_184.csv
"""
import csv
import glob
import os
import sys

import numpy as np
import scipy.io as sio
import scipy.signal as ss

FIELDS = ["accelDFT", "accelDFTSteelTooltip", "sound", "soundSteelTooltip"]
OUT = os.path.join(os.path.dirname(__file__), "out")


def ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    c = ss.correlate(a, b, "full", method="fft")
    return float(np.max(np.abs(c)) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main(root, n):
    textum = os.path.join(os.path.dirname(__file__), "..", "..", "dataset_184", "TexTUM_Adjusted_193200",
                          "TexTUM_Adjusted_193200")
    official = sorted(os.listdir(textum))
    if n:
        official = sorted(np.random.default_rng(1).choice(official, n, replace=False))
    rows, prev = [], None
    ctrl = {k: [] for k in FIELDS}
    for key in official:
        c, s, m = key.split("_")
        files = sorted(f for f in glob.glob(os.path.join(root, c, s, f"M{int(m[1:])}", "*.mat"))
                       if not os.path.basename(f).startswith("tmp"))
        sig = {k: [] for k in FIELDS}
        for f in files:
            r = sio.loadmat(f, squeeze_me=True, struct_as_record=False)["finalMaterialRecording"]
            for k in FIELDS:
                x = np.asarray(getattr(r, k), float)
                if k.startswith("sound"):  # compare sound in the 20 Hz-7.5 kHz band at 22.05 kHz
                    x = ss.resample_poly(x, 1, 2)
                sig[k].append(x)
        row = {"material": key}
        for k in FIELDS:
            v = sig[k]
            vals = [(i, j, ncc(v[i], v[j])) for i in range(len(v)) for j in range(i + 1, len(v))]
            dup = [f"I{i+1}~I{j+1}" for i, j, x in vals if x >= 0.97]
            row[k + "_max_ncc"] = max(x for _, _, x in vals)
            row[k + "_near_dup_pairs"] = " ".join(dup)
            parent = list(range(len(v)))  # union-find over near-duplicate pairs

            def find(x):
                while parent[x] != x:
                    x = parent[x]
                return x

            for i, j, x in vals:
                if x >= 0.97:
                    parent[find(i)] = find(j)
            row[k + "_n_distinct_est"] = len({find(i) for i in range(len(v))})
            if prev is not None:
                ctrl[k].append(ncc(v[0], prev[k][0]))
        rows.append(row)
        prev = sig
        print(key, {k: round(row[k + "_max_ncc"], 2) for k in FIELDS}, flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "near_duplicates_184.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{len(rows)} materials")
    for k in FIELDS:
        mx = np.array([r[k + "_max_ncc"] for r in rows])
        npairs = sum(len(r[k + "_near_dup_pairs"].split()) for r in rows)
        print(f"  {k:22s} materials with a near-duplicate pair: {np.sum(mx >= 0.97):3d}/{len(rows)}; "
              f"near-dup pairs: {npairs}; control (different materials) max NCC median "
              f"{np.median(ctrl[k]):.2f}, max {np.max(ctrl[k]):.2f}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0)
