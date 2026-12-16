"""Split logic on a synthetic table (no dataset needed)."""
import copy

import numpy as np
import pytest

from haptics.data.splits import (check_split, fold_indices, make_seen_material_split,
                                 make_unseen_material_folds)


def fake_table():
    rows = []
    cg = 0
    mats = [(f"C{c}_S1_M{m:02d}", c) for c in (1, 2, 3) for m in range(1, 11)]
    for key, c in mats:
        base = cg
        for i in range(1, 6):
            # I2 is a copy of I1 (as in LMT-184); the others are distinct
            vcg = base if i == 2 else cg
            if i != 2:
                cg += 1
            group = "C3_S1_M01+C3_S1_M02" if key in ("C3_S1_M01", "C3_S1_M02") else key
            rows.append(dict(rec_id=f"{key}_I{i}", material=key, group=group, cls=c,
                             vib_copy_group=vcg, snd_copy_group=vcg, joint_piece=vcg))
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def test_unseen_folds_are_leak_free_and_deterministic():
    t = fake_table()
    s1 = make_unseen_material_folds(t, seed=7)
    check_split(t, s1)
    assert s1["folds"] == make_unseen_material_folds(t, seed=7)["folds"]
    assert s1["folds"] != make_unseen_material_folds(t, seed=8)["folds"]
    for f in s1["folds"]:   # the merged pair is always together
        for role in ("train_materials", "val_materials", "test_materials"):
            assert ("C3_S1_M01" in f[role]) == ("C3_S1_M02" in f[role])
        assert len(f["val_materials"]) >= 1


def test_leak_is_detected():
    t = fake_table()
    s = make_unseen_material_folds(t, seed=7)
    bad = copy.deepcopy(s)
    bad["folds"][0]["train_materials"].append(bad["folds"][0]["test_materials"][0])
    with pytest.raises(AssertionError):
        check_split(t, bad)


def test_seen_split_holds_out_whole_pieces():
    t = fake_table()
    s = make_seen_material_split(t, seed=7)
    check_split(t, s)
    idx = fold_indices(t, s)
    assert not set(t["joint_piece"][idx["train"]]) & set(t["joint_piece"][idx["test"]])
    assert len(s["test_materials"]) == 29 and len(idx["val"]) == 0   # merged pair = one group, one tested


def test_seen_split_skips_single_piece_materials():
    t = fake_table()
    single = t["material"] == "C1_S1_M01"
    t["joint_piece"] = t["joint_piece"].copy()
    t["joint_piece"][single] = t["joint_piece"][single][0]     # all five windows from one recording
    s = make_seen_material_split(t, seed=7)
    check_split(t, s)
    assert "C1_S1_M01" not in s["test_materials"]
