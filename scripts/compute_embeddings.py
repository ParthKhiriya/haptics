"""Pretrained embeddings for retrieval (src/haptics/embeddings.py) -> cache/embeddings/ (git-ignored).

    python scripts/compute_embeddings.py [--only audio|image] [--force]

Writes one row per recording (920, aligned with the cache), which run_baselines.py picks up:
  audio_ast_pool.npy, audio_ast_mean.npy          per recording (its own sound)
  image_dinov2s.npy, image_resnet50.npy           per recording = its material's mean crop embedding
and the per-material image arrays in cache/embeddings/materials/.
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from haptics.config import load_config
from haptics.data.lmt184 import load_cache
from haptics.embeddings import ast_embeddings, image_embeddings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=("audio", "image"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    data = load_cache(cfg.cache_file)
    out = cfg.cache_dir / "embeddings"
    (out / "materials").mkdir(parents=True, exist_ok=True)

    if args.only in (None, "audio") and (args.force or not (out / "audio_ast_mean.npy").exists()):
        t = time.time()
        for k, v in ast_embeddings(data.sound).items():
            np.save(out / f"audio_{k}.npy", v.astype(np.float32))
            print(f"  audio_{k}: {v.shape}")
        print(f"  AST done in {time.time() - t:.0f} s")

    if args.only in (None, "image") and (args.force or not (out / "image_dinov2s.npy").exists()):
        t = time.time()
        mats = data.materials
        emb = image_embeddings(cfg.dataset_184_root, mats)
        assert (emb["n_crops"] == 350).all(), f"unexpected crop counts {set(emb['n_crops'].tolist())}"
        row = {m: i for i, m in enumerate(mats)}
        per_rec = np.array([row[m] for m in data.material])
        for k in ("dinov2s", "resnet50"):
            np.save(out / "materials" / f"image_{k}.npy", emb[k].astype(np.float32))
            np.save(out / f"image_{k}.npy", emb[k][per_rec].astype(np.float32))
            print(f"  image_{k}: {emb[k].shape} per material")
        np.save(out / "materials" / "materials.npy", np.array(mats))
        print(f"  images done in {time.time() - t:.0f} s")


if __name__ == "__main__":
    sys.exit(main())
