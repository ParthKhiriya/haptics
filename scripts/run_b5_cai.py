"""B5: Cai et al. 2021 re-implementation (docs/11) on the frozen splits.

    python scripts/run_b5_cai.py check [--iters N]   # unseen fold 0, validation only (training sanity, speed)
    python scripts/run_b5_cai.py final               # all unseen folds (val + test) and the seen split

Their schedule (400 epochs) does not fit our GPU; the iteration budget is fixed in this script before the
final run, and the checkpoint is chosen on the validation materials every `val_every` iterations. The seen
split has no validation set: it trains for the median best iteration of the unseen folds.
Writes results/b5_cai/: <split>_per_recording.csv, summary.json (incl. training history).
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from haptics.config import git_hash, load_config
from haptics.context import load_context
from haptics.data.splits import load_split
from haptics.evaluation import run_split, summarize_rows, write_rows
from haptics.models.cai import CaiB5

SPLITS = ("unseen_material_5fold", "seen_material_heldout_piece")
ITERS, VAL_EVERY = 6000, 1000           # fixed 2026-12-18 from the fold-0 check (docs/11 §3)


class _Logged(CaiB5):
    runs: list = []

    def fit(self, ctx, train_idx, val_idx=None):
        t = time.time()
        super().fit(ctx, train_idx, val_idx)
        sec = time.time() - t
        self.runs.append(dict(n_train=int(len(train_idx)), seconds=round(sec, 1), history=self.history,
                              best_iter=self.best_iters[-1] if self.best_iters and val_idx is not None and len(val_idx) else None))
        h = self.history
        print(f"    fit: {len(train_idx)} training recordings, {sec:.0f} s ({1000 * sec / max(1, h[-1]['iter']):.0f} ms/iter); "
              f"val by iteration: {[(r['iter'], r.get('val_lsd_raw_spec')) for r in h]}")
        return self


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("check", "final"))
    ap.add_argument("--iters", type=int, default=ITERS)
    args = ap.parse_args()
    cfg = load_config()
    ctx = load_context(cfg, images=True, cai=True)
    out = cfg.results_dir / "b5_cai"
    out.mkdir(parents=True, exist_ok=True)
    base = json.loads((cfg.results_dir / "baselines" / "summary.json").read_text(encoding="utf-8"))

    if args.mode == "check":
        m = _Logged(iters=args.iters, val_every=VAL_EVERY)
        split = load_split(cfg.splits_dir / f"{SPLITS[0]}.json")
        split = {**split, "folds": split["folds"][:1]}
        rows = run_split(ctx, [m], split, roles=("val",))
        s = summarize_rows(rows)[f"{m.name}|val"]
        print(f"fold 0 validation: raw {s['lsd_raw']['mean']:.2f} (spectrum, no Griffin-Lim "
              f"{s['lsd_raw_spec']['mean']:.2f}), shape {s['lsd_shape']['mean']:.2f}, level bias "
              f"{s['rms_err_db_signed']['mean']:+.2f} dB; best iteration {m.best_iters}")
        (out / "check.json").write_text(json.dumps(dict(git=git_hash(), iters=args.iters, runs=m.runs,
                                                        val=s), indent=1), encoding="utf-8")
        return

    m = _Logged(iters=ITERS, val_every=VAL_EVERY)
    result = {"git": git_hash(), "iters": ITERS, "val_every": VAL_EVERY}
    for split_name in SPLITS:
        split = load_split(cfg.splits_dir / f"{split_name}.json")
        if split_name == SPLITS[1]:
            m.fixed_iters = int(np.median(m.best_iters))
            print(f"  seen split: fixed budget {m.fixed_iters} iterations (median best of the unseen folds)")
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
    result["best_iters"] = m.best_iters
    result["training"] = m.runs
    (out / "summary.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
