"""Ceiling and floor of the frozen metric on the unseen-material 5-fold split (docs/06 §4-5).

    python scripts/reference_bounds.py

Uses the frozen aggregation (haptics.stats): per distinct recording -> per material mean -> summary
over materials pooled across folds, plus per-fold means. Also prints the S2 target: the raw LSD that
corresponds to a 60 % closed gap under this aggregation.

Also the post-hoc oracle material mean (references.oracle_mean_lsd), the fair upper reference for
averaging models.

Writes results/reference_bounds.json and results/reference_bounds_per_material.csv.
"""
from __future__ import annotations

import csv
import json
import sys

import numpy as np

from haptics.config import load_config
from haptics.data.lmt184 import load_cache
from haptics.data.metadata import read_recordings_table, read_shared_pairs
from haptics.data.splits import load_split
from haptics.metrics import closed_gap, log_psd
from haptics.references import oracle_mean_lsd, reference_lsd
from haptics.stats import per_material_mean, summarize

KEYS = ("ceiling_raw", "ceiling_shape", "floor_raw", "floor_shape", "oracle_raw", "oracle_shape")
S2_CLOSED_GAP = 0.60


def main():
    cfg = load_config()
    data = load_cache(cfg.cache_file)
    table = read_recordings_table(cfg.recordings_csv)
    assert (table["rec_id"] == data.rec_id).all(), "metadata table and cache are out of sync"
    split = load_split(cfg.splits_dir / "unseen_material_5fold.json")

    db, shared = log_psd(data.accel), read_shared_pairs(cfg.shared_pairs_csv, "vibration")
    ref = reference_lsd(db, table, shared)
    oracle = oracle_mean_lsd(db, table, shared, cfg.seed)          # post hoc (docs/06 Day 3 amendment)
    assert (oracle["index"] == ref["index"]).all()
    ref.update(oracle_raw=oracle["oracle_raw"], oracle_shape=oracle["oracle_shape"])
    rec_mat = table["material"][ref["index"]]
    fold_of = {m: f["fold"] for f in split["folds"] for m in f["test_materials"]}

    per_mat = {}
    for k in KEYS:
        mats, per_mat[k] = per_material_mean(ref[k], rec_mat)
    folds = np.array([fold_of[m] for m in mats])

    result = {"n_materials": len(mats), "n_distinct_recordings": int(len(ref["index"])), "pooled": {}, "per_fold": {}}
    for k in KEYS:
        result["pooled"][k] = summarize(per_mat[k], folds)
        result["per_fold"][k] = [float(np.nanmean(per_mat[k][folds == f])) for f in range(len(split["folds"]))]
    for kind in ("raw", "shape"):
        fl, ce = result["pooled"][f"floor_{kind}"]["mean"], result["pooled"][f"ceiling_{kind}"]["mean"]
        result[f"s2_target_lsd_{kind}"] = fl - S2_CLOSED_GAP * (fl - ce)
        assert abs(closed_gap(result[f"s2_target_lsd_{kind}"], fl, ce) - S2_CLOSED_GAP) < 1e-9

    no_ceil = int(np.isnan(ref["ceiling_raw"]).sum())
    result["recordings_without_ceiling_partner"] = no_ceil
    result["materials_without_ceiling"] = int(np.isnan(per_mat["ceiling_raw"]).sum())
    print(f"{result['n_materials']} materials, {result['n_distinct_recordings']} distinct recordings; "
          f"{no_ceil} recordings and {result['materials_without_ceiling']} materials have no sample-disjoint "
          f"same-material partner (left out of the ceiling)")
    print("pooled over materials: mean | median [IQR] | SD of fold means")
    for k in KEYS:
        s = result["pooled"][k]
        print(f"  {k:14s} {s['mean']:5.2f} | {s['median']:5.2f} [{s['q25']:.2f}, {s['q75']:.2f}] | {s['fold_sd']:.2f}")
    print("per-fold means:")
    for k in KEYS:
        print(f"  {k:14s} " + "  ".join(f"{v:5.2f}" for v in result["per_fold"][k]))
    print(f"S2 target (60 % closed gap): raw LSD <= {result['s2_target_lsd_raw']:.2f} dB, "
          f"shape LSD <= {result['s2_target_lsd_shape']:.2f} dB")

    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    with open(cfg.results_dir / "reference_bounds.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    with open(cfg.results_dir / "reference_bounds_per_material.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["material", "fold", *KEYS])
        for i, m in enumerate(mats):
            w.writerow([m, int(folds[i]), *(f"{per_mat[k][i]:.4f}" for k in KEYS)])


if __name__ == "__main__":
    sys.exit(main())
