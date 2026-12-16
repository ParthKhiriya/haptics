"""Checks against the real LMT-184 cache and metadata (skipped when they are not present).

Expected values come from the Step 1-2 analyses (docs/01, docs/02, docs/04).
"""
import numpy as np

from haptics.data.splits import (check_split, load_split, make_seen_material_split,
                                 make_unseen_material_folds)


def test_cache_contents(data):
    assert len(data) == 920 and len(data.materials) == 184
    assert len(set(data.rec_id.tolist())) == 920
    assert data.accel.shape == (920, 3000) and data.sound.shape == (920, 44100)
    for m in data.materials:
        assert sorted(data.instance[data.material == m].tolist()) == [1, 2, 3, 4, 5]
    assert np.isfinite(data.accel).all() and np.isfinite(data.sound).all()


def test_metadata_matches_cache_and_step1_facts(data, table):
    assert (table["rec_id"] == data.rec_id).all()
    # 838 copy groups (max |NCC| >= 0.97, keyed by file name). docs/01 said 797; that count could not
    # be reproduced (the same 112 copy pairs give 838; corrected 2026-12-16).
    assert len(np.unique(table["vib_copy_group"])) == 838
    assert table["n_distinct_vib"].min() >= 3                       # every material keeps >= 3
    merged = sorted({g for g in table["group"].tolist() if "+" in g})
    assert merged == ["C7_S3_M02+C7_S3_M03"]                       # brass/bronze share recordings
    assert len(set(table["group"].tolist())) == 183


def test_overlapping_windows(table):
    """Many instances are windows of one recording; 53 materials have >= 2 independent joint pieces."""
    n_joint = [len(set(table["joint_piece"][table["material"] == m].tolist()))
               for m in sorted(set(table["material"].tolist()))]
    assert sum(n >= 2 for n in n_joint) == 53
    for col in ("vib_piece", "snd_piece"):      # pieces never cross material groups
        for p in np.unique(table[col]):
            assert len(set(table["group"][table[col] == p].tolist())) == 1


def test_alignment_matches_step2(table):
    coupled = table["align_coupled"].astype(bool)
    assert 700 <= coupled.sum() <= 800                              # docs/04: 743/920 (by struct field)
    for i in range(1, 6):
        assert coupled[table["instance"] == i].sum() > 100
    rule = {1: -277, 2: -117, 3: 43, 4: 203, 5: 363}
    assert set(np.unique(table["align_lag_ms"]).tolist()) <= set(map(float, rule.values()))


def test_saved_splits_are_valid_and_reproducible(cfg, table):
    for name, make in (("unseen_material_5fold", make_unseen_material_folds),
                       ("seen_material_heldout_piece", make_seen_material_split)):
        saved = load_split(cfg.splits_dir / f"{name}.json")
        check_split(table, saved)
        again = make(table, seed=saved["seed"])
        saved.pop("created"), again.pop("created")
        assert saved == again, f"{name}: saved split differs from a fresh rebuild"
