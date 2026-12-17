"""B4: Zhan et al. 2024 re-implementation (docs/09) on the frozen splits.

    python scripts/run_b4_zhan.py check     # unseen fold 0, validation only (sanity check of training)
    python scripts/run_b4_zhan.py final     # all unseen folds (val + test) and the seen split

The schedule is the paper's (50 epochs, decay after 25) and is not tuned, so there is no tuning mode.
Writes results/b4_zhan/: <split>_per_recording.csv, summary.json, training losses.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from haptics.config import load_config
from haptics.context import load_context
from haptics.data.splits import load_split
from haptics.evaluation import run_split, summarize_rows, write_rows
from haptics.models.zhan import ZhanB4

SPLITS = ("unseen_material_5fold", "seen_material_heldout_piece")


class _LossLog(ZhanB4):
    """Keeps the per-epoch training loss of every fit."""
    all_losses: list = []

    def fit(self, ctx, train_idx, val_idx=None):
        t = time.time()
        super().fit(ctx, train_idx, val_idx)
        self.all_losses.append(dict(n_train=int(len(train_idx)), seconds=round(time.time() - t, 1),
                                    losses=[round(x, 5) for x in self.losses]))
        print(f"    fit: {len(train_idx)} training recordings, {time.time() - t:.0f} s, "
              f"loss {self.losses[0]:.4f} -> {self.losses[-1]:.4f}")
        return self


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("check", "final"))
    args = ap.parse_args()
    cfg = load_config()
    ctx = load_context(cfg, zhan=True)
    out = cfg.results_dir / "b4_zhan"
    out.mkdir(parents=True, exist_ok=True)
    base = json.loads((cfg.results_dir / "baselines" / "summary.json").read_text(encoding="utf-8"))
    m = _LossLog()

    if args.mode == "check":
        split = load_split(cfg.splits_dir / f"{SPLITS[0]}.json")
        split = {**split, "folds": split["folds"][:1]}
        rows = run_split(ctx, [m], split, roles=("val",))
        s = summarize_rows(rows)[f"{m.name}|val"]
        print(f"fold 0 validation: raw {s['lsd_raw']['mean']:.2f} (spectrum, no Griffin-Lim "
              f"{s['lsd_raw_spec']['mean']:.2f}), shape {s['lsd_shape']['mean']:.2f}, level bias "
              f"{s['rms_err_db_signed']['mean']:+.2f} dB")
        return

    result = {}
    for split_name in SPLITS:
        split = load_split(cfg.splits_dir / f"{split_name}.json")
        rows = run_split(ctx, [m], split)
        write_rows(rows, out / f"{split_name}_per_recording.csv")
        summary = summarize_rows(rows, base[split_name]["references"])
        result[split_name] = summary
        for role in ("val", "test"):
            s = summary.get(f"{m.name}|{role}")
            if s:
                print(f"{split_name} {role}: raw {s['lsd_raw']['mean']:.2f} (median {s['lsd_raw']['median']:.2f}; "
                      f"spectrum {s['lsd_raw_spec']['mean']:.2f}), shape {s['lsd_shape']['mean']:.2f}, "
                      f"level err {s['rms_err_db']['mean']:.2f} / bias {s['rms_err_db_signed']['mean']:+.2f} dB")
    result["training"] = m.all_losses
    (out / "summary.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
