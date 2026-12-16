"""Frozen data splits (docs/05 D5).

Primary: **unseen-material 5-fold cross-validation.**
* The unit is the material *group* (materials sharing recordings are merged: brass + bronze), so no
  recording, and no copy of one, appears on both sides of a split.
* Folds are stratified by class (C1-C8). Classes with fewer than 5 groups (C4, C5) cannot appear in
  every fold.
* Inside each fold, 15 % of the training groups (stratified by class) are held out for validation:
  model selection and early stopping only. Test folds are never used for any choice.

Secondary: **seen-material, held-out piece** (amended 2026-12-16; awaiting confirmation).
* Many LMT-184 instances are overlapping windows of one recording (vibration cut every 0.5 s, sound
  every 0.34 s), so holding out an "instance" is not enough. The unit is the *joint piece*: recordings
  in different joint pieces share no vibration and no sound samples (metadata.py).
* Only material groups with >= 2 joint pieces can be tested (53 of 184 materials). For each, one joint
  piece is the test set; all other pieces of all materials are training data.
* No separate validation set: hyperparameters come from the primary protocol's validation folds.
"""
from __future__ import annotations

import json
import warnings
from datetime import date
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

N_FOLDS = 5
VAL_FRACTION = 0.15


def _group_classes(table) -> tuple[np.ndarray, np.ndarray]:
    groups = np.array(sorted(set(table["group"].tolist())))
    cls = []
    for g in groups:
        c = np.unique(table["cls"][table["group"] == g])
        if len(c) != 1:
            raise ValueError(f"group {g} spans several classes: {c}")
        cls.append(c[0])
    return groups, np.array(cls)


def _materials_of(table, groups) -> list[str]:
    sel = np.isin(table["group"], list(groups))
    return sorted(set(table["material"][sel].tolist()))


def make_unseen_material_folds(table, seed: int) -> dict:
    groups, cls = _group_classes(table)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    with warnings.catch_warnings():   # expected: C4 and C5 have 4 materials, fewer than 5 folds
        warnings.filterwarnings("ignore", message="The least populated class", category=UserWarning)
        fold_splits = list(skf.split(np.zeros(len(groups)), cls))
    folds = []
    for fold, (tr, te) in enumerate(fold_splits):
        tr_g, va_g = train_test_split(groups[tr], test_size=VAL_FRACTION, stratify=cls[tr],
                                      random_state=seed + fold)
        folds.append(dict(
            fold=fold,
            train_materials=_materials_of(table, tr_g),
            val_materials=_materials_of(table, va_g),
            test_materials=_materials_of(table, groups[te]),
        ))
    return dict(name="unseen_material_5fold", protocol="docs/05 D5 (primary)", created=str(date.today()),
                seed=seed, n_folds=N_FOLDS, val_fraction=VAL_FRACTION, folds=folds)


def make_seen_material_split(table, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    test = []
    for g in sorted(set(table["group"].tolist())):
        idx = np.flatnonzero(table["group"] == g)
        pieces = sorted(set(table["joint_piece"][idx].tolist()))
        if len(pieces) < 2:
            continue
        p = rng.choice(pieces)
        test += idx[table["joint_piece"][idx] == p].tolist()
    test_pieces = set(table["joint_piece"][test].tolist())
    train = [k for k in range(len(table["rec_id"])) if table["joint_piece"][k] not in test_pieces]
    rid = table["rec_id"]
    return dict(name="seen_material_heldout_piece", protocol="docs/05 D5 (secondary, amended 2026-12-16)",
                created=str(date.today()), seed=seed,
                test_materials=sorted(set(table["material"][test].tolist())),
                train_recordings=sorted(rid[train].tolist()),
                val_recordings=[],
                test_recordings=sorted(rid[test].tolist()))


def save_split(split: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(split, f, indent=1)
        f.write("\n")


def load_split(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def fold_indices(table, split: dict, fold: int | None = None) -> dict[str, np.ndarray]:
    """Recording indices (into the metadata table / cache) for train, val and test."""
    if split["name"] == "unseen_material_5fold":
        f = split["folds"][fold]
        return {role: np.flatnonzero(np.isin(table["material"], f[f"{role}_materials"]))
                for role in ("train", "val", "test")}
    if split["name"] == "seen_material_heldout_piece":
        return {role: np.flatnonzero(np.isin(table["rec_id"], split[f"{role}_recordings"]))
                for role in ("train", "val", "test")}
    raise ValueError(f"unknown split {split['name']}")


def check_split(table, split: dict) -> None:
    """Raise AssertionError if the split leaks. Used by the tests and by make_splits.py."""
    if split["name"] == "unseen_material_5fold":
        all_mats = set(table["material"].tolist())
        seen_test = []
        for f in split["folds"]:
            tr, va, te = (set(f[f"{r}_materials"]) for r in ("train", "val", "test"))
            assert not (tr & va or tr & te or va & te), f"fold {f['fold']}: material in two roles"
            assert tr | va | te == all_mats, f"fold {f['fold']}: materials missing"
            for role in (tr, va, te):   # a material group must not be cut across roles
                grp = set(table["group"][np.isin(table["material"], list(role))].tolist())
                members = set(table["material"][np.isin(table["group"], list(grp))].tolist())
                assert members <= role, f"fold {f['fold']}: a material group is split across roles"
            seen_test += list(te)
        assert sorted(seen_test) == sorted(all_mats), "every material must be in exactly one test fold"
    else:
        idx = fold_indices(table, split)
        tr, va, te = idx["train"], idx["val"], idx["test"]
        assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te)), "recording in two roles"
        for col in ("vib_copy_group", "snd_copy_group", "joint_piece"):
            assert not set(table[col][tr]) & set(table[col][np.r_[va, te]]), f"{col} shared with train"
        assert set(table["material"][te]) <= set(table["material"][tr]), "a test material has no training data"
