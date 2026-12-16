"""Per-recording sound->vibration lag for the 184 sliding data (bare finger and steel tip).

For each recording: mean magnitude-squared coherence (20-1000 Hz) between the vibration and its
own stored sound, as a function of the shift of the sound (-450..+450 ms; coarse 10 ms grid, then
refined to 1 ms around the best coarse shift). The best shift is the lag estimate; positive = the
sound must be delayed (sound arrives later than vibration).

Control: the same search with the sound of a random other material (coarse grid only). A recording
counts as coupled if its best coherence exceeds the 99th percentile of the control maxima of the
same tip (≈1 % false positives).

Output: analysis/step2_alignment/out/lag_per_instance_184.csv  (tip, id, instance, best_coh,
lag_ms, ctrl_best_coh, coupled) and a printed summary per instance index.
"""
import csv
import os
import re

import numpy as np
import scipy.signal as ss

from crosspair_184 import CACHE, OUT, FS_A, prep_a, prep_s

COARSE = np.arange(-450, 451, 10)


def coh_shift(a, s, ms):
    k = int(round(ms * FS_A / 1000))
    n = min(len(a), len(s))
    a, s = (a[: n - k], s[k:n]) if k >= 0 else (a[-k:n], s[: n + k])
    f, c = ss.coherence(a, s, fs=FS_A, nperseg=256)
    m = (f >= 20) & (f <= 1000)
    return float(c[m].mean())


def best_lag(a, s, refine=True):
    c = np.array([coh_shift(a, s, x) for x in COARSE])
    x0 = COARSE[int(c.argmax())]
    if not refine:
        return float(c.max()), float(x0)
    fine = np.arange(x0 - 9, x0 + 10, 1)
    cf = np.array([coh_shift(a, s, x) for x in fine])
    return float(cf.max()), float(fine[int(cf.argmax())])


def main():
    rng = np.random.default_rng(0)
    d = np.load(CACHE)
    ids = d["ids"]
    mat = np.array([re.sub(r"_I\d+$", "", s) for s in ids])
    inst = np.array([int(s.rsplit("_I", 1)[1]) for s in ids])
    rows = []
    for tip, (fa, fs) in {"finger": ("accelDFT", "sound"),
                          "steel": ("accelDFTSteelTooltip", "soundSteelTooltip")}.items():
        va, vs = d[fa], d[fs]
        tr = []
        for k in range(len(ids)):
            a = prep_a(va[k])
            bc, bl = best_lag(a, prep_s(vs[k]))
            o = rng.choice(np.where(mat != mat[k])[0])
            cc, _ = best_lag(a, prep_s(vs[o]), refine=False)
            tr.append(dict(tip=tip, id=ids[k], instance=int(inst[k]), best_coh=bc, lag_ms=bl, ctrl_best_coh=cc))
            if k % 100 == 0:
                print(f"  {tip} {k}/{len(ids)}", flush=True)
        thr = np.percentile([r["ctrl_best_coh"] for r in tr], 99)
        for r in tr:
            r["coupled"] = int(r["best_coh"] > thr)
        rows += tr
        print(f"--- {tip}: threshold {thr:.3f} (99th pct of control maxima)")
        for i in sorted(set(inst)):
            sel = [r for r in tr if r["instance"] == i]
            ok = [r["lag_ms"] for r in sel if r["coupled"]]
            if ok:
                q = np.percentile(ok, [25, 50, 75])
                print(f"  I{i}: coupled {len(ok)}/{len(sel)}  lag median {q[1]:.0f} ms, IQR [{q[0]:.0f}, {q[2]:.0f}]")
            else:
                print(f"  I{i}: coupled 0/{len(sel)}")
        n_mat = len({r["id"].rsplit("_I", 1)[0] for r in tr if r["coupled"]})
        print(f"  any instance: coupled {sum(r['coupled'] for r in tr)}/{len(tr)}; "
              f"materials with >=1 coupled: {n_mat}")
    with open(os.path.join(OUT, "lag_per_instance_184.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
