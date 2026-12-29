"""A small synthetic stand-in for LMT-184 (same structure, invented signals), to run the round-2 pipeline without the data.

Structure copied from the real database: five instances per material that are overlapping windows of one or two longer
recordings, vibration windows cut every 0.50 s and sound windows every 0.34 s (hence the instance-dependent lag), a
coupled finger pair, an uncoupled steel pair, one photo and one tap per material.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import scipy.signal as ss
import yaml

from haptics.config import load_config

FA, FS = 3000, 44100
LAG = (-0.277, -0.117, 0.043, 0.203, 0.363)
SELECTED = {"B0": "B0-freqshift", "B1-global-mean": "B1-global-mean", "B2-A": "B2-A-logmel", "B2-I": "B2-I-resnet50",
            "B2-AI": "B2-AI-logmel+resnet50", "B3": "B3-spectrum-logmel-k20"}


def _texture(rng, fc, q, level, seconds, fs_hi=FS):
    """(vibration at 3 kHz, sound at 44.1 kHz) of one long stroke; the sound contains the vibration plus noise."""
    n = int(seconds * FA)
    env = 1 + 0.5 * ss.sosfiltfilt(ss.butter(2, 4, fs=FA, output="sos"), rng.standard_normal(n)) * 8
    b, a = ss.iirpeak(fc, q, fs=FA)
    v = (ss.lfilter(b, a, rng.standard_normal(n)) + 0.05 * rng.standard_normal(n)) * np.clip(env, 0.2, 3) * 10 ** (level / 20)
    s = ss.resample_poly(v, 147, 10)[:int(seconds * fs_hi)] * 0.3
    return v, s + 0.02 * s.std() * rng.standard_normal(len(s))


def build(root: Path, per_class: int = 9, n_crops: int = 10, seed: int = 0) -> Path:
    """Write cache, metadata, splits and image features under ``root``; returns the path of its data config."""
    from haptics.data.lmt184 import load_cache
    from haptics.data.metadata import build_recordings_table, write_recordings_table, write_shared_pairs
    from haptics.data.splits import make_seen_material_split, make_unseen_material_folds, save_split
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    conf = root / "data.yaml"
    conf.write_text(yaml.safe_dump(dict(dataset_184_root=str(root / "raw"), cache_dir=str(root / "cache"), meta_dir=str(root / "meta"),
                                        splits_dir=str(root / "splits"), results_dir=str(root / "results"), seed=20261216)), encoding="utf-8")
    cfg = load_config(conf)
    cols = {k: [] for k in ("rec_id", "material", "cls", "subclass", "instance", "name_en", "accel", "sound", "accel_steel", "sound_steel")}
    taps, look = [], []
    for c in range(1, 9):
        for m in range(1, per_class + 1):
            key, fc, level = f"C{c}_S1_M{m:02d}", 60 + 90 * c + 12 * m, float(rng.uniform(-30, -5))
            parts = [_texture(rng, fc, 1.5, level, 5) for _ in range(2 if m % 2 else 1)]
            steel_v = [_texture(rng, fc * 1.2, 3, level - 6, 5)[0] for _ in range(2)]
            steel_s = [_texture(rng, fc * 1.2, 3, level - 6, 5)[1] for _ in range(2)]
            for i in range(5):
                v, s = parts[-1] if i >= 3 else parts[0]
                a = 0.5 + 0.5 * i
                b = a - LAG[i]
                cut = lambda x, t, fs: x[int(round(t * fs)):int(round(t * fs)) + fs].astype(np.float32)
                p = 0 if i < 3 else 1
                for k, x in dict(rec_id=f"C{c}_S1_M{m}_P1_X1_I{i + 1}", material=key, cls=c, subclass=1, instance=i + 1, name_en=f"material {c}-{m}",
                                 accel=cut(v, a, FA), sound=cut(s, b, FS), accel_steel=cut(steel_v[p], a, FA), sound_steel=cut(steel_s[p], b, FS)).items():
                    cols[k].append(x)
            t = np.zeros(16000 * 5, np.float32)
            t[10000:14000] = np.exp(-np.arange(4000) / (200 + 60 * c)) * rng.standard_normal(4000) * 10 ** (level / 40)
            taps.append(t)
            look.append(np.r_[np.eye(8)[c - 1] * 3, level / 10, rng.standard_normal(7)])
    cfg.cache_dir.mkdir()
    np.savez(cfg.cache_file, **{k: np.array(v) for k, v in cols.items()}, instance_field=np.array(cols["instance"]))
    data = load_cache(cfg.cache_file)
    table, shared, _ = build_recordings_table(data, seed=cfg.seed)
    write_recordings_table(table, cfg.recordings_csv)
    write_shared_pairs(shared, cfg.shared_pairs_csv)
    for s in (make_unseen_material_folds(table, cfg.seed), make_seen_material_split(table, cfg.seed)):
        save_split(s, cfg.splits_dir / f"{s['name']}.json")
    mats = data.materials
    row = {m: i for i, m in enumerate(mats)}
    per_rec = np.array([row[m] for m in data.material])
    emb = cfg.cache_dir / "embeddings"
    for d in ("materials", "crops"):
        (emb / d).mkdir(parents=True)
    np.save(emb / "materials" / "materials.npy", np.array(mats))
    for k in ("dinov2s", "resnet50"):
        crops = np.stack(look)[:, None] + 0.3 * rng.standard_normal((len(mats), n_crops, 16))
        np.save(emb / "crops" / f"image_{k}.npy", crops.astype(np.float16))
        np.save(emb / f"image_{k}.npy", crops.mean(1)[per_rec].astype(np.float32))
    (cfg.cache_dir / "features").mkdir()
    np.save(cfg.cache_dir / "features" / "cai_gray128.npy", rng.integers(0, 256, (len(mats), n_crops, 128, 128), dtype=np.uint8))
    (cfg.cache_dir / "v2").mkdir()
    np.savez(cfg.cache_dir / "v2" / "tap_sounds.npz", material=np.array(mats), finger=np.stack(taps), steel=np.stack(taps))
    (cfg.results_dir / "baselines").mkdir(parents=True)
    (cfg.results_dir / "baselines" / "summary.json").write_text(json.dumps(dict(selected_variants=SELECTED)), encoding="utf-8")
    return conf


def write_committed(run, rows_by_group: dict) -> None:
    """Store smoke-run rows where the committed results of the real project are."""
    from haptics.evaluation import write_rows
    from haptics.v2.common import COMMITTED
    for (split, _), rows in rows_by_group.items():
        folder = COMMITTED.get(rows[0]["method"], "baselines")
        write_rows(rows, run.cfg.results_dir / folder / f"{split}_per_recording.csv")
