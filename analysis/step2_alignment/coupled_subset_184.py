"""Coupled (alignable) subset of the 184 sliding recordings.

Finding from lag_per_instance_184.py: the sound->vibration lag of the bare-finger recordings depends
on the instance index, lag(I_n) ≈ 43 + 160 * (n - 3) ms, i.e. I1 -277, I2 -117, I3 43, I4 203,
I5 363 ms (positive = sound delayed). Some I1/I2 clips instead sit at 43 ms (they share content
with I3, see near_duplicates_184.py).

Here every recording is scored at its predicted lag and at 43 ms (max of the two), against a
control (sound of a random other material, same two lags). Coupled = above the 99th percentile of
the control scores (≈1 % false positives).

Output: analysis/step2_alignment/out/coupled_184.csv
    tip, id, material, instance, coh, lag_ms (the winning lag), usable_s (overlap after shifting), coupled
"""
import csv
import os
import re
from collections import Counter

import numpy as np

from crosspair_184 import CACHE, OUT, prep_a, prep_s
from lag_per_instance_184 import coh_shift

PRED_LAG_MS = {1: -277, 2: -117, 3: 43, 4: 203, 5: 363}


def main():
    rng = np.random.default_rng(3)
    d = np.load(CACHE)
    ids = d["ids"]
    mat = np.array([re.sub(r"_I\d+$", "", s) for s in ids])
    inst = np.array([int(s.rsplit("_I", 1)[1]) for s in ids])
    rows = []
    for tip, (fa, fs) in {"finger": ("accelDFT", "sound"),
                          "steel": ("accelDFTSteelTooltip", "soundSteelTooltip")}.items():
        va, vs = d[fa], d[fs]
        tr, ctrl = [], []
        for k in range(len(ids)):
            a, s = prep_a(va[k]), prep_s(vs[k])
            o = prep_s(vs[rng.choice(np.where(mat != mat[k])[0])])
            lags = [PRED_LAG_MS[inst[k]], 43]
            c = [coh_shift(a, s, x) for x in lags]
            j = int(np.argmax(c))
            ctrl.append(max(coh_shift(a, o, x) for x in lags))
            tr.append(dict(tip=tip, id=ids[k], material=mat[k], instance=int(inst[k]), coh=c[j],
                           lag_ms=lags[j], usable_s=1 - abs(lags[j]) / 1000))
        thr = np.percentile(ctrl, 99)
        for r in tr:
            r["coupled"] = int(r["coh"] > thr)
        ok = [r for r in tr if r["coupled"]]
        per_mat = Counter(r["material"] for r in ok)
        print(f"--- {tip}: threshold {thr:.3f}; coupled {len(ok)}/{len(tr)} in {len(per_mat)} materials; "
              f"usable aligned audio {sum(r['usable_s'] for r in ok) / 60:.1f} min")
        print("  per instance:", {i: sum(r["instance"] == i for r in ok) for i in range(1, 6)})
        print("  coupled instances per material:",
              sorted(Counter(per_mat.get(m, 0) for m in set(mat)).items()))
        if ok:
            print(f"  coherence of coupled: median {np.median([r['coh'] for r in ok]):.3f}")
        rows += tr
    with open(os.path.join(OUT, "coupled_184.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
