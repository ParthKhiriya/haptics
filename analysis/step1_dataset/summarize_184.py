"""Summarise survey_184.csv and tap_sync_184.csv into the numbers quoted in docs/01_dataset_guide.md.

Usage: python analysis/step1_dataset/summarize_184.py
"""
import collections
import csv
import os
import re

import numpy as np

OUT = os.path.join(os.path.dirname(__file__), "out")
CLASSES = {1: "Wood", 2: "Biodegradable", 3: "Polymers", 4: "Ceramics", 5: "Glasses",
           6: "Stones", 7: "Metals", 8: "Composites"}


TEXTUM = os.path.join(os.path.dirname(__file__), "..", "..", "dataset_184", "TexTUM_Adjusted_193200",
                      "TexTUM_Adjusted_193200")


def coverage(ok, mats):
    """How many instances per material actually contain each modality (pairs need both sides)."""
    has = {
        "slide pair (accelDFT+sound)": lambda r: r["accelDFT_len"] and r["sound_len"],
        "slide pair steel tip": lambda r: r["accelDFTSteelTooltip_len"] and r["soundSteelTooltip_len"],
        "tap pair (accelTap+soundTap)": lambda r: r["accelTap_len"] and r["soundTap_len"],
        "tap pair steel tip": lambda r: r["accelTapSteelTooltip_len"] and r["soundTapSteelTooltip_len"],
        "displayImage": lambda r: r["displayImage_shape"] not in ("", "0"),
        "slide pair + displayImage": lambda r: r["accelDFT_len"] and r["sound_len"] and
                                                r["displayImage_shape"] not in ("", "0"),
    }
    official = set(os.listdir(TEXTUM)) if os.path.isdir(TEXTUM) else set()
    print("\nCoverage (instances with the modality; materials with >=1 / with all 5):")
    for name, f in has.items():
        n_inst = sum(1 for r in ok if f(r))
        per_mat = {k: sum(1 for r in v if f(r)) for k, v in mats.items()}
        ge1 = sum(1 for v in per_mat.values() if v >= 1)
        all5 = sum(1 for v in per_mat.values() if v >= 5)
        off = sum(1 for k, v in per_mat.items() if v >= 1 and k in official)
        print(f"  {name:30s} instances {n_inst:4d} | materials >=1: {ge1:3d} (official-184: {off:3d}) | all 5: {all5:3d}")
    no_slide = sorted(k for k, v in mats.items() if not any(has["slide pair (accelDFT+sound)"](r) for r in v))
    no_tap = sorted(k for k, v in mats.items() if not any(has["tap pair (accelTap+soundTap)"](r) for r in v))
    print(f"  materials with NO sliding pair: {len(no_slide)} {no_slide}")
    print(f"  materials with NO tap pair: {len(no_tap)} (official among them: {len([k for k in no_tap if k in official])})")


def survey():
    rows = list(csv.DictReader(open(os.path.join(OUT, "survey_184.csv"), encoding="utf-8")))
    print(f"files: {len(rows)}   errors: {sum(1 for r in rows if r['error'])}")
    for r in rows:
        if r["error"]:
            print("  ERROR", r["file"], r["error"][:120])
    ok = [r for r in rows if not r["error"]]
    tmp = [r["file"] for r in rows if "tmp" in os.path.basename(r["file"])]
    print(f"leftover tmp*.mat files (ignored): {tmp}")
    ok = [r for r in ok if "tmp" not in os.path.basename(r["file"])]
    for r in ok:  # material key from the folder path, robust to missing label fields
        c, s_, m = re.split(r"[\\/]", r["file"])[:3]
        r["key"] = f"{c}_{s_}_M{int(m[1:]):02d}"
    print(f"real recording files: {len(ok)}")
    sigs = sorted({k[:-4] for k in ok[0] if k.endswith("_len")})
    print("\nSignal lengths (value: count of files):")
    for s in sigs:
        c = collections.Counter(r[f"{s}_len"] for r in ok)
        print(f"  {s:24s} {dict(c)}")
    print("\nImage shapes:")
    for i in ("displayImage", "macroImage", "illuminatedImage"):
        print(f"  {i:18s} {dict(collections.Counter(r[f'{i}_shape'] for r in ok))}")

    mats = collections.defaultdict(list)
    for r in ok:
        mats[r["key"]].append(r)
    print(f"\nmaterials: {len(mats)}")
    per_class = collections.Counter(int(k[1]) for k in mats)
    for c in sorted(per_class):
        print(f"  C{c} {CLASSES.get(c, '?'):14s} {per_class[c]} materials")
    coverage(ok, mats)
    names = collections.Counter(r["materialNameEnglish"] for r in ok)
    print(f"distinct English names: {len(names)}")
    ids_with_mat = sum(1 for r in ok if str(r["materialID"]).endswith(".mat"))
    print(f"materialID strings ending in '.mat': {ids_with_mat}")

    def stat(field):
        v = np.array([float(r[field]) for r in ok if r[field] not in ("", "nan")])
        return f"median {np.median(v):.3g}, 5–95% [{np.percentile(v, 5):.3g}, {np.percentile(v, 95):.3g}]"

    print("\nAmplitude statistics (RMS):")
    for s in ("accelDFT", "accelDFTSteelTooltip", "sound", "accelTap", "soundTap"):
        print(f"  {s:22s} {stat(s + '_rms')}")
    print(f"  normalForce peak       {stat('normalForce_peak')}")
    print(f"  frictionForce peak     {stat('frictionForce_peak')}")
    dead = [r["file"] for r in ok if r["accelDFT_rms"] and (float(r["accelDFT_rms"]) < 1e-4 or float(r["sound_rms"]) < 1e-5)]
    print(f"near-silent sliding recordings: {len(dead)} {dead[:10]}")

    # per-class sliding vibration level: does hardness/roughness show up in level?
    print("\nSliding accel RMS by class (default tip):")
    for c in sorted(per_class):
        v = [float(r["accelDFT_rms"]) for r in ok if r["key"][1] == str(c) and r["accelDFT_rms"]]
        print(f"  C{c} {CLASSES[c]:14s} median {np.median(v):.3f}")


def taps():
    p = os.path.join(OUT, "tap_sync_184.csv")
    if not os.path.exists(p):
        return
    rows = list(csv.DictReader(open(p)))
    print("\n=== Tap timing (sound minus accel) ===")
    for tip in ("default", "steel"):
        r = [x for x in rows if x["tip"] == tip]
        pk = np.array([float(x["peak_offset_ms"]) for x in r])
        on = np.array([float(x["onset_offset_ms"]) for x in r])
        na = collections.Counter(int(x["n_acc"]) for x in r)
        ns = collections.Counter(int(x["n_snd"]) for x in r)
        q = lambda v: np.nanpercentile(v, [5, 25, 50, 75, 95]).round(1)
        print(f"{tip:8s} n={len(r)}  peak offset ms [5,25,50,75,95]%={q(pk)}  onset offset={q(on)}")
        print(f"          taps detected accel {dict(na)}  sound {dict(ns)}")
        print(f"          |onset offset - median| <= 5 ms: {np.mean(np.abs(on - np.nanmedian(on)) <= 5):.2f}")


if __name__ == "__main__":
    survey()
    taps()
