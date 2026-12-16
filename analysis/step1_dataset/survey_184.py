"""Survey every .mat file of the LMT 184 (CBM_FinalDatabase) and write one CSV row per file.

Records, for each recording instance: labels, material name, and the length / RMS / peak of every
1-D signal, plus image shapes. Used to verify sample counts, find anomalies and count materials.

Usage:
    python analysis/step1_dataset/survey_184.py <CBM_FinalDatabase dir> <out.csv>
"""
import csv
import glob
import os
import sys
import time

import numpy as np
import scipy.io as sio

SIGNALS = [
    "accelDFT", "accelDFTSteelTooltip", "sound", "soundSteelTooltip",
    "accelTap", "accelTapSteelTooltip", "soundTap", "soundTapSteelTooltip",
    "normalForce", "frictionForce", "pressure", "pressureFolding", "foldingAngle",
    "temperatureData", "metalData", "reflectance", "magneticData",
]
SCALARS = ["materialID", "materialNameEnglish", "class", "subclass", "material", "processing",
           "extra", "instance", "density", "ambientTemperature", "labelFinePX"]
IMAGES = ["displayImage", "macroImage", "illuminatedImage"]


def main(root: str, out: str) -> None:
    files = sorted(glob.glob(os.path.join(root, "C*", "S*", "M*", "*.mat")))
    cols = ["file"] + SCALARS + [f"{s}_{k}" for s in SIGNALS for k in ("len", "rms", "peak")] + \
           [f"{i}_shape" for i in IMAGES] + ["error"]
    t0 = time.time()
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for n, f in enumerate(files):
            row = {"file": os.path.relpath(f, root)}
            try:
                r = sio.loadmat(f, squeeze_me=True, struct_as_record=False)["finalMaterialRecording"]
                fields = set(r._fieldnames)
                for s in SCALARS:
                    row[s] = getattr(r, s) if s in fields else ""
                for s in SIGNALS:
                    if s in fields:
                        a = np.asarray(getattr(r, s), dtype=float).ravel()
                        row[f"{s}_len"] = a.size
                        row[f"{s}_rms"] = float(np.sqrt(np.mean((a - a.mean()) ** 2))) if a.size else ""
                        row[f"{s}_peak"] = float(np.max(np.abs(a))) if a.size else ""
                for i in IMAGES:
                    if i in fields:
                        row[f"{i}_shape"] = "x".join(map(str, np.asarray(getattr(r, i)).shape))
            except Exception as e:  # keep going; record the failure
                row["error"] = repr(e)
            w.writerow(row)
            fh.flush()
            if n % 50 == 0:
                print(f"{n}/{len(files)}  {time.time() - t0:.0f}s", flush=True)
    print("done", len(files), "files", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
