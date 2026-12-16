"""LMT-184: search ALL pairs of sliding recordings (920 x 920) for near-duplicates, within and across
materials. Caches the 1-D sliding signals to out/sliding_184_cache.npz (useful later as well).

A pair counts as a near-duplicate when the max normalised cross-correlation (any shift) is >= 0.97.
Unrelated recordings typically score 0.1-0.2 (see near_duplicates_184.py control).

Usage: python analysis/step1_dataset/cross_duplicates_184.py <CBM_FinalDatabase dir>
Output: out/cross_duplicates_184.csv (one row per near-duplicate pair)
"""
import csv
import glob
import os
import sys

import numpy as np
import scipy.io as sio
import scipy.signal as ss

OUT = os.path.join(os.path.dirname(__file__), "out")
FIELDS = ["accelDFT", "accelDFTSteelTooltip", "sound", "soundSteelTooltip"]


def load_cache(root):
    path = os.path.join(OUT, "sliding_184_cache.npz")
    if os.path.exists(path):
        d = np.load(path, allow_pickle=False)
        return list(d["ids"]), {k: d[k] for k in FIELDS}
    textum = os.path.join(os.path.dirname(__file__), "..", "..", "dataset_184", "TexTUM_Adjusted_193200",
                          "TexTUM_Adjusted_193200")
    ids, sig = [], {k: [] for k in FIELDS}
    for key in sorted(os.listdir(textum)):
        c, s, m = key.split("_")
        for f in sorted(x for x in glob.glob(os.path.join(root, c, s, f"M{int(m[1:])}", "*.mat"))
                        if not os.path.basename(x).startswith("tmp")):
            r = sio.loadmat(f, squeeze_me=True, struct_as_record=False)["finalMaterialRecording"]
            ids.append(f"{key}_I{int(r.instance)}")
            for k in FIELDS:
                sig[k].append(np.asarray(getattr(r, k), np.float32))
        print("cached", key, flush=True)
    sig = {k: np.stack(v) for k, v in sig.items()}
    np.savez_compressed(path, ids=np.array(ids), **sig)
    return ids, sig


def main(root):
    ids, sig = load_cache(root)
    mat = [i.rsplit("_I", 1)[0] for i in ids]
    rows = []
    for k in FIELDS:
        X = sig[k].astype(np.float64)
        if k.startswith("sound"):
            X = ss.resample_poly(X, 1, 2, axis=1)
        X = X - X.mean(1, keepdims=True)
        X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
        n, L = X.shape
        nfft = 1 << int(np.ceil(np.log2(2 * L)))
        F = np.fft.rfft(X, nfft, axis=1)
        within = across = 0
        for a in range(n):
            # circular-free cross-correlation of a against all b via zero-padded FFT
            cc = np.fft.irfft(F[a][None, :] * np.conj(F[a + 1:]), nfft, axis=1)
            best = np.max(np.abs(cc), axis=1)
            for j in np.nonzero(best >= 0.97)[0]:
                b = a + 1 + j
                same = mat[a] == mat[b]
                within += same
                across += not same
                rows.append(dict(signal=k, rec_a=ids[a], rec_b=ids[b], ncc=round(float(best[j]), 4),
                                 same_material=same))
        print(f"{k:22s} near-duplicate pairs within material: {within}, ACROSS materials: {across}", flush=True)
    with open(os.path.join(OUT, "cross_duplicates_184.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["signal", "rec_a", "rec_b", "ncc", "same_material"])
        w.writeheader()
        w.writerows(rows)
    across = sorted({(r["rec_a"].rsplit("_I", 1)[0], r["rec_b"].rsplit("_I", 1)[0])
                     for r in rows if not r["same_material"]})
    print("material pairs sharing recordings:", across)


if __name__ == "__main__":
    main(sys.argv[1])
