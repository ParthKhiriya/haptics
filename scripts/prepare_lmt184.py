"""Prepare LMT-184 for the pipeline.

Stage 1 (cache): read the 920 raw sliding recordings of the official 184 materials into one
    compressed array file (cache/lmt184_sliding.npz, git-ignored). Slow (~20-30 min), done once.
Stage 2 (meta): from the cache, compute per-recording metadata and write meta/lmt184_recordings.csv:
    vibration and sound copy groups, merged material groups (materials that share recordings),
    windows that share samples (overlapping cuts) and the resulting independent pieces, and the
    sound->vibration alignment (lag and coupled flag, docs/04). Also meta/lmt184_shared_samples.csv.

Usage:
    python scripts/prepare_lmt184.py                 # both stages (stage 1 skipped if the cache exists)
    python scripts/prepare_lmt184.py --stage cache --force
    python scripts/prepare_lmt184.py --stage meta
"""
from __future__ import annotations

import argparse
import sys
import time

from haptics.config import load_config
from haptics.data import lmt184


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["all", "cache", "meta"], default="all")
    ap.add_argument("--force", action="store_true", help="rebuild the cache even if it exists")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)

    if args.stage in ("all", "cache"):
        if cfg.cache_file.exists() and not args.force:
            print(f"cache exists: {cfg.cache_file} (use --force to rebuild)")
        else:
            t0 = time.time()
            lmt184.build_cache(cfg.dataset_184_root, cfg.cache_file, log=lambda m: print(m, flush=True))
            print(f"cache written: {cfg.cache_file} ({(time.time() - t0) / 60:.1f} min)")

    if args.stage in ("all", "meta"):
        from haptics.data.metadata import build_recordings_table, write_recordings_table, write_shared_pairs

        data = lmt184.load_cache(cfg.cache_file)
        table, shared, summary = build_recordings_table(data, seed=cfg.seed)
        write_recordings_table(table, cfg.recordings_csv)
        write_shared_pairs(shared, cfg.shared_pairs_csv)
        print(f"metadata written: {cfg.recordings_csv}, {cfg.shared_pairs_csv}")
        for k, v in summary.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    sys.exit(main())
