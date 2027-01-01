"""Round 3, final exam: read the 15 untouched materials and compute their inputs (docs/19 W5). No model is run here.

    python scripts/v3/prepare_new.py check      # re-cut crops of 12 official materials against the official features
    python scripts/v3/prepare_new.py build      # signals, metadata, sound and photo features -> cache/v3/new_materials/
"""
from __future__ import annotations

import sys

import numpy as np

from haptics.config import load_config
from haptics.data.metadata import build_recordings_table, read_recordings_table, write_recordings_table
from haptics.embeddings import ast_embeddings
from haptics.v2.common import write_json
from haptics.v3.new_materials import check_crops, display_photo, material_features, new_material_files, read_signals


def check(cfg) -> None:
    mats = [str(m) for m in np.load(cfg.cache_dir / "embeddings" / "materials" / "materials.npy")]
    crops = np.load(cfg.cache_dir / "embeddings" / "crops" / "image_dinov2s.npy")
    keys = mats[7::16]                                          # evenly spread, fixed in advance
    res = check_crops(cfg.dataset_184_root, keys, crops, mats)
    for r in res:
        print(f"{r['material']}: own {r['own']:.2f}, nearest other {r['nearest_other']:.2f}, typical other {r['typical_other']:.2f}, rank {r['rank']}")
    write_json(cfg.results_dir / "v3" / "crop_check.json", res)


def build(cfg) -> None:
    out = cfg.cache_dir / "v3" / "new_materials"
    out.mkdir(parents=True, exist_ok=True)
    files = new_material_files(cfg.dataset_184_root)
    print(f"{len(files)} new materials: {', '.join(files)}")
    data = read_signals(files)
    table, _, summary = build_recordings_table(data, seed=cfg.seed)
    off = read_recordings_table(cfg.recordings_csv)
    c = off["align_coupled"] == 1                                # the official threshold, not one from 75 clips
    thr = (off["align_coh"][c].min() + off["align_coh"][~c].max()) / 2
    table["align_coupled"] = (table["align_coh"] > thr).astype(int)
    meta = cfg.meta_dir / "new_materials"
    write_recordings_table(table, meta / "lmt184_recordings.csv")
    np.savez(out / "signals.npz", **{k: getattr(data, k) for k in data.__dataclass_fields__})
    np.save(out / "audio_ast_mean.npy", ast_embeddings(data.sound, log=lambda *_: None)["ast_mean"].astype(np.float32))
    photos = {k: sum(display_photo(p) is not None for p in fs) for k, fs in files.items()}
    print(f"photos per material: {photos}")
    write_json(out / "photos.json", photos)
    np.save(out / "crops_dinov2s.npy", np.stack([material_features(fs) for fs in files.values()]).astype(np.float16))
    print(f"threshold {thr:.4f}: {table['align_coupled'].sum()} of {len(data)} clips aligned; distinct vibrations {summary['distinct vibrations (copy groups)']}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config()
    {"check": check, "build": build}[sys.argv[1]](cfg)
