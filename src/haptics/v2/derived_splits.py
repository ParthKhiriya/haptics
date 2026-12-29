"""Splits derived from the frozen ones (docs/17). The test folds never change.

Each keeps the frozen ``name`` inside the dict, because fold_indices() recognises splits by it; the runner stores
its results under a separate label.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

from haptics.data.splits import VAL_FRACTION, _group_classes, _materials_of


def learning_curve_split(table: dict, split: dict, fraction: float, seed: int) -> dict:
    """Same validation and test materials; only a fraction of each fold's training material groups. For one seed the
    subsets are nested (25 % is part of 50 %) and spread evenly over the eight categories."""
    groups, cls = _group_classes(table)
    folds = []
    for f in split["folds"]:
        g = np.array(sorted(set(table["group"][np.isin(table["material"], f["train_materials"])].tolist())))
        c = cls[np.searchsorted(groups, g)]
        rng = np.random.default_rng([seed, f["fold"]])
        q = np.empty(len(g))
        for k in np.unique(c):
            i = rng.permutation(np.flatnonzero(c == k))
            q[i] = (np.arange(len(i)) + rng.random()) / len(i)         # even ranks inside the category
        keep = g[np.argsort(q, kind="stable")[:max(2, int(round(fraction * len(g))))]]
        folds.append({**f, "train_materials": _materials_of(table, keep)})
    return {**split, "folds": folds, "derived": f"training fraction {fraction}, seed {seed}"}


def second_validation_split(table: dict, split: dict, seed: int) -> dict:
    """Same test folds; a second validation set, disjoint from the first and equally stratified, drawn from the
    training materials. The first validation materials become training materials."""
    groups, cls = _group_classes(table)
    folds = []
    for f in split["folds"]:
        g = np.array(sorted(set(table["group"][np.isin(table["material"], f["train_materials"])].tolist())))
        n_val = len(set(table["group"][np.isin(table["material"], f["val_materials"])].tolist()))
        c = cls[np.searchsorted(groups, g)]
        few = np.isin(c, [k for k in np.unique(c) if (c == k).sum() < 2])     # a class with one group stays in training
        size = min(n_val, int((~few).sum()) - 1)
        strat = c[~few] if size >= len(np.unique(c[~few])) and (~few).sum() - size >= len(np.unique(c[~few])) else None
        _, va = train_test_split(g[~few], test_size=size, stratify=strat, random_state=seed + f["fold"])
        va_m = _materials_of(table, va)
        tr_m = sorted((set(f["train_materials"]) | set(f["val_materials"])) - set(va_m))
        folds.append({**f, "train_materials": tr_m, "val_materials": va_m})
    return {**split, "folds": folds, "derived": f"second validation split, seed {seed}, val fraction {VAL_FRACTION}"}


def leaking_split(table: dict, seed: int) -> dict:
    """ILLUSTRATION ONLY: the random 8 : 1 : 1 split over recordings used by the prior work. Copies and overlapping
    windows of one recording fall on both sides, so scores on it are not results."""
    rid = np.array(sorted(table["rec_id"].tolist()))
    p = np.random.default_rng(seed).permutation(len(rid))
    n = len(rid) // 10
    part = dict(test=p[:n], val=p[n:2 * n], train=p[2 * n:])
    return dict(name="seen_material_heldout_piece", seed=seed, derived="ILLUSTRATION: random 8:1:1 over recordings, leaks by design",
                **{f"{k}_recordings": sorted(rid[v].tolist()) for k, v in part.items()})
