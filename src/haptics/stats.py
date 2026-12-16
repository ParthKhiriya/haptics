"""Aggregation and statistics (docs/05 D15, docs/06 §5).

Aggregation rule (amendment 2026-12-16 to docs/06):
1. A metric is computed per test recording, using only **distinct** recordings (one per vibration copy
   group within a material).
2. It is averaged **per material**. The material is the unit of analysis.
3. Summaries are over materials, pooled over the 5 test folds (each material is tested exactly once):
   mean (primary), median and IQR; plus the SD of the per-fold means.
4. Comparisons between two methods are paired over materials: Wilcoxon signed-rank (two-sided),
   Holm correction across the family of comparisons, rank-biserial effect size; and a paired bootstrap
   95 % CI of the mean difference (S3).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata, wilcoxon


def per_material_mean(values: np.ndarray, materials: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean per material, ignoring NaN entries (NaN if a material has no finite value)."""
    mats = np.array(sorted(set(materials.tolist())))
    out = []
    for m in mats:
        v = values[materials == m]
        v = v[np.isfinite(v)]
        out.append(v.mean() if len(v) else np.nan)
    return mats, np.array(out)


def summarize(per_material: np.ndarray, fold_of_material: np.ndarray | None = None) -> dict[str, float]:
    """Summary over materials; materials with NaN are dropped (their count is reported as n_missing)."""
    v = np.asarray(per_material, dtype=float)
    ok = np.isfinite(v)
    n_missing = int((~ok).sum())
    v = v[ok]
    if fold_of_material is not None:
        fold_of_material = np.asarray(fold_of_material)[ok]
    q25, med, q75 = np.percentile(v, [25, 50, 75])
    out = dict(mean=float(v.mean()), median=float(med), q25=float(q25), q75=float(q75), n=int(len(v)),
               n_missing=n_missing)
    if fold_of_material is not None:
        fm = [v[fold_of_material == f].mean() for f in np.unique(fold_of_material)]
        out["fold_sd"] = float(np.std(fm, ddof=1)) if len(fm) > 1 else float("nan")
    return out


def wilcoxon_paired(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Two-sided Wilcoxon signed-rank test of a vs b (paired over materials), with rank-biserial r.

    r = (W+ - W-) / (W+ + W-), where W+ sums the ranks of positive differences a - b. r < 0 means a is
    smaller (better, for distances) than b.
    """
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[d != 0]
    res = wilcoxon(d, alternative="two-sided")
    ranks = rankdata(np.abs(d))
    wp, wm = ranks[d > 0].sum(), ranks[d < 0].sum()
    return dict(statistic=float(res.statistic), p=float(res.pvalue), n=int(len(d)),
                median_diff=float(np.median(d)), rank_biserial=float((wp - wm) / (wp + wm)))


def holm(pvalues) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, alpha: float = 0.05,
                        seed: int = 0) -> dict[str, float]:
    """Mean of a - b over materials with a percentile bootstrap (1 - alpha) CI (resampling materials)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return dict(mean_diff=float(d.mean()), lo=float(lo), hi=float(hi))
