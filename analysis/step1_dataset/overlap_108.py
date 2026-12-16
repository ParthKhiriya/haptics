"""LMT-108: are some recordings overlapping cut-outs of the same continuous recording?

Method: high-pass every signal at 20 Hz (removes slow hand motion, which would make unrelated
recordings look alike), take a 0.3 s chunk from recording A, slide it over recording B and compute the
normalised cross-correlation. Texture vibration is random-like, so two *different* strokes give
values well below 0.9. A value >= 0.97 means the same physical signal appears in both files.
Each recording is probed at 4 positions. As a control, the same test is run between recordings of
*different* materials, where no overlap can exist.

Usage: python analysis/step1_dataset/overlap_108.py <LMT_108_SurfaceMaterials_Database dir> [n_materials]
"""
import collections
import glob
import os
import sys

import numpy as np
import scipy.signal as ss
import soundfile as sf

THRESH = 0.97


def load(path, fs):
    x = sf.read(path)[0] if path.endswith(".wav") else np.loadtxt(path)
    sos = ss.butter(4, 20, "highpass", fs=fs, output="sos")
    return ss.sosfiltfilt(sos, x - x.mean())


def max_ncc(q, x):
    c = ss.correlate(x, q, "valid", method="fft")
    cs = np.concatenate([[0.0], np.cumsum(x ** 2)])  # sliding energy in O(N)
    e = np.sqrt(np.maximum(cs[len(q):] - cs[:-len(q)], 0))
    return float(np.max(np.abs(c) / (e * np.linalg.norm(q) + 1e-12)))


def probe(recs, names, chunk):
    pairs = collections.Counter()
    for a, xa in enumerate(recs):
        L = len(xa)
        starts = [int(L * f) for f in (0.1, 0.35, 0.6, 0.85) if int(L * f) + chunk <= L] or [0]
        for b, xb in enumerate(recs):
            if a == b:
                continue
            if max(max_ncc(xa[s:s + chunk], xb) for s in starts) >= THRESH:
                pairs[tuple(sorted((names[a], names[b])))] += 1
    return pairs


def main(R, n):
    mats = sorted({os.path.basename(p).split("_")[0]
                   for p in glob.glob(f"{R}/SoundScans/Movement/Training/*.wav")})
    sel = list(np.random.default_rng(5).choice(mats, n, replace=False))
    names = [f"tr{i}" for i in range(1, 11)] + [f"te{i}" for i in range(1, 11)]
    kinds = {
        "accel movement (Z)": ("{R}/AccelScansComponents/Movement/{sp}/{m}_Movement_Z_{t}{i}.txt", 10000, 3000),
        "sound movement": ("{R}/SoundScans/Movement/{sp}/{m}_Sound_Movement_{t}{i}.wav", 44100, 13230),
        "accel tap (Z)": ("{R}/AccelScansComponents/Tapping/{sp}/{m}_Tapping_Z_{t}{i}.txt", 10000, 400),
        "sound tap": ("{R}/SoundScans/Tapping/{sp}/{m}_Sound_Tapping_{t}{i}.wav", 44100, 2000),
    }
    for kind, (fmt, fs, chunk) in kinds.items():
        total = collections.Counter()
        per_mat_tt, per_mat_any = 0, 0
        cache = {}
        for m in sel:
            recs = [load(fmt.format(R=R, sp=sp, m=m, t=t, i=i), fs)
                    for sp, t in (("Training", "train"), ("Testing", "test")) for i in range(1, 11)]
            cache[m] = recs
            p = probe(recs, names, chunk)
            total.update(p)
            per_mat_any += bool(p)
            per_mat_tt += any(("tr" in a) != ("tr" in b) for a, b in p)
        # control: recording i of material A vs recording i of material B (cannot overlap)
        ctrl = []
        for j in range(len(sel) - 1):
            a, b = cache[sel[j]], cache[sel[j + 1]]
            for i in range(0, 20, 5):
                s = len(a[i]) // 3
                ctrl.append(max_ncc(a[i][s:s + chunk], b[i]))
        print(f"\n== {kind}: {len(sel)} materials")
        print(f"   materials with any overlapping pair: {per_mat_any}/{len(sel)}; "
              f"with a TRAIN<->TEST overlap: {per_mat_tt}/{len(sel)}")
        print(f"   control (different materials): max NCC median {np.median(ctrl):.2f}, max {np.max(ctrl):.2f}")
        print("   most frequent overlapping pairs:", total.most_common(12))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 15)
