"""Load everything the methods read (cache, metadata, real spectra, input features) into one Context.

Input transforms are computed once and cached in cache/ (git-ignored).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from haptics.baselines import Context
from haptics.data.lmt184 import load_cache
from haptics.data.metadata import read_recordings_table
from haptics.features import log_mel, log_mel_stats, resample_sound
from haptics.metrics import log_psd


def cached(path: Path, compute):
    if path.exists():
        return np.load(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = compute()
    np.save(path, x)
    return x


IMAGE_MODELS = ("dinov2s", "resnet50")


def load_context(cfg, zhan: bool = False, images: bool = False, cai: bool = False) -> Context:
    data = load_cache(cfg.cache_file)
    table = read_recordings_table(cfg.recordings_csv)
    assert (table["rec_id"] == data.rec_id).all(), "metadata table and cache are out of sync"
    ctx = Context(data=data, table=table, accel_db=log_psd(data.accel), seed=cfg.seed)
    feat = cfg.cache_dir / "features"
    ctx.features["audio_logmel"] = cached(feat / "logmel_stats.npy", lambda: log_mel_stats(data.sound))
    ctx.features["spec_logmel"] = cached(feat / "logmel_full.npy",
                                         lambda: log_mel(resample_sound(data.sound)).astype(np.float32))
    if zhan:
        from haptics.models.zhan import sound_lms, vibration_lms
        ctx.features["zhan_sound_lms"] = cached(feat / "zhan_sound_lms.npy", lambda: sound_lms(data.sound))
        ctx.features["zhan_vib_lms"] = cached(feat / "zhan_vib_lms.npy", lambda: vibration_lms(data.accel))
    if images:      # scripts/compute_embeddings.py (default run, then --only crops)
        emb = cfg.cache_dir / "embeddings"
        mats = list(np.load(emb / "materials" / "materials.npy"))
        row = {m: i for i, m in enumerate(mats)}
        ctx.crop_row = np.array([row[m] for m in data.material])
        for k in IMAGE_MODELS:
            ctx.features[f"image_{k}"] = np.load(emb / f"image_{k}.npy")           # material mean, per recording
            ctx.crops[k] = np.load(emb / "crops" / f"image_{k}.npy")                # float16 (184, 350, d)
    if cai:         # B5 inputs (models/cai.py); needs images=True for crop_row
        from haptics.models.cai import gray_crops, vibration_logstft
        mats = list(np.load(cfg.cache_dir / "embeddings" / "materials" / "materials.npy"))
        ctx.features["cai_vib_logstft"] = cached(feat / "cai_vib_logstft.npy", lambda: vibration_logstft(data.accel))
        path = feat / "cai_gray128.npy"
        cached(path, lambda: gray_crops(cfg.dataset_184_root, mats))
        ctx.features["cai_gray128"] = np.load(path)                                    # ~1 GB in RAM
    return ctx
