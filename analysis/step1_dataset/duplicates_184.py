"""Find duplicated signals across the 5 instances of each LMT-184 material.

For every official material and every signal/image field, hash the array of each instance and count
how many *distinct* versions exist among the 5 instances. 5 = all instances genuinely different;
1 = all five are the same copy. Duplicates inflate the apparent data size and leak between train and
test if instances are split.

Usage: python analysis/step1_dataset/duplicates_184.py <CBM_FinalDatabase dir>
Output: analysis/step1_dataset/out/duplicates_184.csv (one row per material, distinct-count per field)
"""
import csv
import glob
import hashlib
import os
import sys

import numpy as np
import scipy.io as sio

FIELDS = ["accelDFT", "accelDFTSteelTooltip", "sound", "soundSteelTooltip",
          "accelTap", "accelTapSteelTooltip", "soundTap", "soundTapSteelTooltip",
          "normalForce", "frictionForce", "pressure", "foldingAngle", "temperatureData",
          "metalData", "reflectance", "magneticData", "displayImage", "macroImage", "illuminatedImage"]
OUT = os.path.join(os.path.dirname(__file__), "out")


def h(a):
    a = np.ascontiguousarray(np.asarray(a))
    return hashlib.md5(a.tobytes()).hexdigest() if a.size else "EMPTY"


def main(root):
    textum = os.path.join(os.path.dirname(__file__), "..", "..", "dataset_184", "TexTUM_Adjusted_193200",
                          "TexTUM_Adjusted_193200")
    official = sorted(os.listdir(textum))
    rows = []
    for n, key in enumerate(official):
        c, s, m = key.split("_")
        files = sorted(f for f in glob.glob(os.path.join(root, c, s, f"M{int(m[1:])}", "*.mat"))
                       if not os.path.basename(f).startswith("tmp"))
        hashes = {k: [] for k in FIELDS}
        for f in files:
            r = sio.loadmat(f, squeeze_me=True, struct_as_record=False)["finalMaterialRecording"]
            for k in FIELDS:
                hashes[k].append(h(getattr(r, k)) if k in r._fieldnames else "MISSING")
        row = {"material": key, "n_instances": len(files)}
        for k in FIELDS:
            row[k] = len(set(hashes[k]))
            # which instances share a copy, e.g. "I1=I3=I5"
            groups = {}
            for i, hv in enumerate(hashes[k], 1):
                groups.setdefault(hv, []).append(f"I{i}")
            row[k + "_groups"] = " ".join("=".join(g) for g in groups.values() if len(g) > 1)
        rows.append(row)
        if n % 20 == 0:
            print(n, "/", len(official), flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "duplicates_184.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\nField                     materials with all 5 distinct | with any duplicate | "
          "distinct instances in total (of 920)")
    for k in FIELDS:
        v = np.array([r[k] for r in rows])
        print(f"  {k:24s} {np.sum(v == 5):4d} | {np.sum(v < 5):4d} | {v.sum():4d}")


if __name__ == "__main__":
    main(sys.argv[1])
