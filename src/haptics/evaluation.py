"""Evaluation harness shared by the baselines and our models (docs/06 §4-5 and the Day 1 amendment).

    rows = run_split(ctx, methods, split)       # one row per (method, fold, role, distinct recording)
    summary = summarize_rows(rows, references)  # frozen aggregation, per method and role

* Queries are the **distinct** recordings of the role (one per vibration copy group), as in the
  reference bounds. A method is fitted on the distinct training recordings of the fold.
* Every role with recordings is scored: ``val`` (for choices between variants) and ``test``.
* Scores per recording: the frozen metrics on the generated waveform (metrics.evaluate), the
  material-retrieval rank among the materials of the same role and fold, and two diagnostic columns
  ``lsd_raw_spec`` / ``lsd_shape_spec``: the LSD of the *predicted spectrum before synthesis* (equal to
  the spectrum of the waveform for waveform methods). Diagnostics are never used for decisions.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from haptics.data.metadata import distinct_indices
from haptics.data.splits import fold_indices
from haptics.metrics import closed_gap, evaluate, log_psd, lsd, material_retrieval_ranks
from haptics.stats import holm, per_material_mean, summarize, wilcoxon_paired

METRICS = ("lsd_raw", "lsd_shape", "rms_err_db", "rms_err_db_signed", "ra_err_db", "pc_err_db",
           "centroid_err_hz", "lsd_raw_spec", "lsd_shape_spec", "material_rank")
ROLES = ("val", "test")


def score(ctx, idx: np.ndarray, wave: np.ndarray, spec: np.ndarray | None) -> dict[str, np.ndarray]:
    """Per-recording scores of generated waveforms `wave` against the real recordings `idx`."""
    ref_db = ctx.accel_db[idx]
    m = evaluate(wave, ctx.data.accel[idx])
    gen_db = log_psd(wave)
    out = {k: np.asarray(m[k]) for k in METRICS if k in m}
    out["lsd_raw_spec"], out["lsd_shape_spec"] = lsd(gen_db if spec is None else spec, ref_db)
    mat = ctx.table["material"][idx]
    out["material_rank"] = material_retrieval_ranks(gen_db, mat, ref_db, mat).astype(float)
    return out


def run_split(ctx, methods, split: dict, log=print, roles=ROLES) -> list[dict]:
    """Fit every method per fold and score the given roles. Use roles=("val",) while tuning, so test
    folds are never scored before the configuration is fixed."""
    folds = [f["fold"] for f in split["folds"]] if "folds" in split else [0]
    rows = []
    for fold in folds:
        idx = fold_indices(ctx.table, split, fold if "folds" in split else None)
        train = distinct_indices(ctx.table, idx["train"])
        val = distinct_indices(ctx.table, idx["val"]) if len(idx["val"]) else np.array([], dtype=int)
        for method in methods:
            method.fit(ctx, train, val_idx=val)     # val only for early stopping / inner choices
            for role in roles:
                if len(idx[role]) == 0:
                    continue
                q = distinct_indices(ctx.table, idx[role])
                wave, spec = method.predict(ctx, q)
                s = score(ctx, q, wave, spec)
                for i, k in enumerate(q):
                    rows.append(dict(method=method.name, split=split["name"], fold=fold, role=role,
                                     rec_id=ctx.table["rec_id"][k], material=ctx.table["material"][k],
                                     **{m: float(s[m][i]) for m in METRICS}))
        log(f"  {split['name']} fold {fold}: {len(train)} training recordings, {len(methods)} methods")
    return rows


def write_rows(rows: list[dict], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in r.items()})


def read_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["fold"] = int(r["fold"])
        for m in METRICS:
            r[m] = float(r[m])
    return rows


def per_material(rows: list[dict], method: str, role: str, metric: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(materials, per-material mean, fold of each material) for one method and role."""
    sel = [r for r in rows if r["method"] == method and r["role"] == role]
    mat = np.array([r["material"] for r in sel])
    if metric == "top1":
        v = np.array([r["material_rank"] == 1 for r in sel], dtype=float)
    elif metric == "top5":
        v = np.array([r["material_rank"] <= 5 for r in sel], dtype=float)
    else:
        v = np.array([r[metric] for r in sel])
    mats, pm = per_material_mean(v, mat)
    fold_of = {r["material"]: r["fold"] for r in sel}
    return mats, pm, np.array([fold_of[m] for m in mats])


SUMMARY_METRICS = ("lsd_raw", "lsd_shape", "rms_err_db", "rms_err_db_signed", "pc_err_db", "centroid_err_hz",
                   "top1", "top5", "lsd_raw_spec", "lsd_shape_spec")


def summarize_rows(rows: list[dict], references: dict | None = None) -> dict:
    """Frozen aggregation per method and role; closed gap from `references` (pooled means of
    floor_raw / ceiling_raw / floor_shape / ceiling_shape), when given."""
    methods = list(dict.fromkeys(r["method"] for r in rows))
    out = {}
    for method in methods:
        for role in ROLES:
            if not any(r["method"] == method and r["role"] == role for r in rows):
                continue
            s = {}
            for metric in SUMMARY_METRICS:
                _, pm, folds = per_material(rows, method, role, metric)
                s[metric] = summarize(pm, folds if len(set(folds)) > 1 else None)
            if references:
                for kind in ("raw", "shape"):
                    s[f"closed_gap_{kind}"] = float(closed_gap(s[f"lsd_{kind}"]["mean"],
                                                               references[f"floor_{kind}"],
                                                               references[f"ceiling_{kind}"]))
            out[f"{method}|{role}"] = s
    return out


def compare(rows: list[dict], pairs: list[tuple[str, str]], role: str = "test", metric: str = "lsd_raw") -> list[dict]:
    """Paired Wilcoxon (two-sided) over materials for each (a, b) pair, Holm-corrected over the list."""
    res = []
    for a, b in pairs:
        ma, va, _ = per_material(rows, a, role, metric)
        mb, vb, _ = per_material(rows, b, role, metric)
        assert (ma == mb).all(), "methods were scored on different materials"
        ok = np.isfinite(va) & np.isfinite(vb)
        res.append(dict(a=a, b=b, mean_a=float(va[ok].mean()), mean_b=float(vb[ok].mean()),
                        **wilcoxon_paired(va[ok], vb[ok])))
    for r, p in zip(res, holm([r["p"] for r in res])):
        r["p_holm"] = float(p)
    return res
