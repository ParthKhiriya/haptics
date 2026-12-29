"""Aggregation for the round-2 tables. Same rule as the frozen one (stats.py): recording -> material -> mean."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from haptics.stats import holm, paired_bootstrap_ci, per_material_mean, wilcoxon_paired


def by_material(rows: list[dict], method: str, metric: str, recs: set | None = None) -> dict[str, float]:
    """{material: mean}; several draws of one recording are averaged first; NaN entries are ignored."""
    per_rec: dict[tuple, list] = {}
    for r in rows:
        if r["method"] == method and (recs is None or r["rec_id"] in recs) and np.isfinite(r.get(metric, np.nan)):
            per_rec.setdefault((r["material"], r["rec_id"]), []).append(r[metric])
    if not per_rec:
        return {}
    mats, v = per_material_mean(np.array([np.mean(x) for x in per_rec.values()]), np.array([k[0] for k in per_rec]))
    return dict(zip(mats.tolist(), v.tolist()))


def mean_of(d: dict[str, float]) -> float:
    return float(np.mean(list(d.values()))) if d else float("nan")


def paired(a: dict[str, float], b: dict[str, float], seed: int = 0) -> dict:
    """a - b over the common materials: means, 95 % bootstrap CI, Wilcoxon."""
    m = sorted(set(a) & set(b))
    if len(m) < 2:
        return dict(n=len(m), mean_a=float("nan"), mean_b=float("nan"), mean_diff=float("nan"), lo=float("nan"),
                    hi=float("nan"), p=float("nan"), rank_biserial=float("nan"))
    x, y = np.array([a[k] for k in m]), np.array([b[k] for k in m])
    w = (wilcoxon_paired(x, y) if np.count_nonzero(x - y) else dict(p=1.0, rank_biserial=0.0))
    return dict(n=len(m), mean_a=float(x.mean()), mean_b=float(y.mean()), **paired_bootstrap_ci(x, y, seed=seed),
                p=w["p"], rank_biserial=w["rank_biserial"])


def with_holm(tests: list[dict]) -> list[dict]:
    ok = [t for t in tests if np.isfinite(t["p"])]
    for t in tests:
        t["p_holm"] = float("nan")
    for t, p in zip(ok, holm([t["p"] for t in ok]) if ok else []):
        t["p_holm"] = float(p)
    return tests


def write_csv(path: Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5f}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})
