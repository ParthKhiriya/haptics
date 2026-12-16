"""Build the frozen splits from meta/lmt184_recordings.csv and save them to splits/.

    python scripts/make_splits.py

Writes splits/unseen_material_5fold.json and splits/seen_material_heldout_piece.json, checks them
for leakage, and prints a per-fold summary. Re-running with the same seed reproduces identical files.
"""
from __future__ import annotations

import sys
from collections import Counter

import numpy as np

from haptics.config import load_config
from haptics.data.metadata import read_recordings_table
from haptics.data.splits import (check_split, fold_indices, make_seen_material_split,
                                 make_unseen_material_folds, save_split)


def main():
    cfg = load_config()
    table = read_recordings_table(cfg.recordings_csv)

    unseen = make_unseen_material_folds(table, seed=cfg.seed)
    check_split(table, unseen)
    save_split(unseen, cfg.splits_dir / "unseen_material_5fold.json")
    print("unseen-material 5-fold (materials: train / val / test; test classes C1..C8):")
    for f in unseen["folds"]:
        te = np.isin(table["material"], f["test_materials"])
        mat_cls = {m: c for m, c in zip(table["material"][te], table["cls"][te])}
        cnt = Counter(mat_cls.values())
        print(f"  fold {f['fold']}: {len(f['train_materials']):3d} / {len(f['val_materials']):2d} / "
              f"{len(f['test_materials']):2d}   test per class {[cnt.get(c, 0) for c in range(1, 9)]}")

    seen = make_seen_material_split(table, seed=cfg.seed)
    check_split(table, seen)
    save_split(seen, cfg.splits_dir / "seen_material_heldout_piece.json")
    idx = fold_indices(table, seen)
    print(f"seen-material held-out piece: {len(seen['test_materials'])} test materials; recordings "
          f"train {len(idx['train'])}, test {len(idx['test'])}")


if __name__ == "__main__":
    sys.exit(main())
