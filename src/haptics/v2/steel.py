"""Steel tooltip (plan §6): the second half of LMT-184, recorded with a 6 mm steel hemisphere instead of the finger.

The steel signals are already in the sliding cache (accel_steel, sound_steel). They get their *own* cache folder, metadata
and splits, because the frozen code caches features by name in the cache folder and because the copy structure of the
steel recordings differs from the finger's in most materials (docs/04).

Sound and vibration of the steel tip are not coupled at any lag (docs/04). So nothing can be trained on aligned pairs:
* our models use the material-level target (M1's training, docs/08), not M2's segments;
* B4 (Zhan) is trained on random pairs within a material, the weak pairing of Cai et al.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from haptics.config import DataConfig
from haptics.models.audio_methods import AudioCNN, CNNConfig, fit_seed
from haptics.models.image_methods import ImageCNN, ImageConfig
from haptics.models.zhan import ZhanB4
from haptics.v2.common import SEEN, UNSEEN

M1S, I1S, AI1S, B4S = "M1-steel", "I1-steel", "AI1m-steel", "B4-zhan-weak"
CROSS = "M1-steel-from-finger-sound"
M1F, AI1F = "M1-finger", "AI1m-finger"                 # same training on the finger data, for the finger/steel comparison


def steel_config(cfg: DataConfig) -> DataConfig:
    return replace(cfg, cache_dir=cfg.cache_dir / "steel", meta_dir=cfg.meta_dir / "steel", splits_dir=cfg.splits_dir / "steel")


def prepare(cfg: DataConfig, force: bool = False, log=print) -> DataConfig:
    """Steel cache, metadata and splits. The steel cache holds the steel signals in the fields the frozen code reads
    (accel, sound); the finger signals sit in accel_steel / sound_steel, i.e. the two tips are swapped."""
    from haptics.data.lmt184 import LMT184Sliding, load_cache
    from haptics.data.metadata import build_recordings_table, read_recordings_table, write_recordings_table, write_shared_pairs
    from haptics.data.splits import check_split, load_split, make_seen_material_split, make_unseen_material_folds, save_split
    sc = steel_config(cfg)
    if force or not sc.cache_file.exists():
        d = load_cache(cfg.cache_file)
        s = replace(d, accel=d.accel_steel, sound=d.sound_steel, accel_steel=d.accel, sound_steel=d.sound)
        for name in ("accel", "sound"):
            x = getattr(s, name)
            if not np.isfinite(x).all() or (x.std(axis=1) == 0).any():
                raise RuntimeError(f"steel {name}: empty or non-finite recordings")
        sc.cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = sc.cache_file.with_name("steel.part.npz")
        np.savez(tmp, **{k: getattr(s, k) for k in LMT184Sliding.__dataclass_fields__})
        tmp.replace(sc.cache_file)
        log(f"wrote {sc.cache_file}")
    files = [sc.recordings_csv, sc.shared_pairs_csv, *(sc.splits_dir / f"{n}.json" for n in (UNSEEN, SEEN))]
    if force or not all(f.exists() for f in files):
        table, shared, summary = build_recordings_table(load_cache(sc.cache_file), seed=cfg.seed)
        write_recordings_table(table, sc.recordings_csv)
        write_shared_pairs(shared, sc.shared_pairs_csv)
        for k, v in summary.items():
            log(f"  {k}: {v}")
        table = read_recordings_table(sc.recordings_csv)
        unseen = load_split(cfg.splits_dir / f"{UNSEEN}.json")        # the finger's folds, so the tips can be compared
        try:
            check_split(table, unseen)
            log("  unseen split: the finger's folds are leak-free for the steel tip too and are used")
        except AssertionError as e:
            unseen = make_unseen_material_folds(table, seed=cfg.seed)
            check_split(table, unseen)
            log(f"  unseen split: the finger's folds would leak for the steel tip ({e}); new folds were made")
        seen = make_seen_material_split(table, seed=cfg.seed)
        check_split(table, seen)
        save_split(unseen, sc.splits_dir / f"{UNSEEN}.json")
        save_split(seen, sc.splits_dir / f"{SEEN}.json")
        log(f"  seen split: {len(seen['test_materials'])} test materials, {len(seen['test_recordings'])} test recordings")
    return sc


def steel_context(cfg: DataConfig, sc: DataConfig, b0: str, n_jobs: int = -1):
    """Context of the steel tip with images (from the main cache), B4's spectrograms, the rule-based conversion of the
    steel sound and, for the cross-probe, the finger sound's log-mel."""
    from joblib import Parallel, delayed

    from haptics.baselines import CONVERTERS
    from haptics.context import IMAGE_MODELS, cached, load_context
    ctx = load_context(sc, zhan=True)
    fin = load_context(cfg, images=True)
    if not (fin.data.rec_id == ctx.data.rec_id).all():
        raise RuntimeError("steel and finger caches list different recordings: run prepare with --force")
    ctx.crop_row, ctx.crops = fin.crop_row, fin.crops
    for k in IMAGE_MODELS:
        ctx.features[f"image_{k}"] = fin.features[f"image_{k}"]
    ctx.features["spec_logmel_finger"] = fin.features["spec_logmel"]
    ctx.converted[b0] = cached(Path(sc.cache_dir) / f"b0_{b0}.npy", lambda: np.stack(
        Parallel(n_jobs=n_jobs)(delayed(CONVERTERS[b0])(s) for s in ctx.data.sound)))
    return ctx, fin


class CrossSoundCNN(AudioCNN):
    """M1 that hears the *finger's* sound and predicts the *steel tip's* vibration of the same material."""
    feature = "spec_logmel_finger"


class ZhanWeak(ZhanB4):
    """B4 without aligned pairs: every distinct training vibration gets a random sound of its material."""
    name = B4S

    def _pairs(self, ctx, train_idx):
        from haptics.data.metadata import distinct_indices
        rng = np.random.default_rng(fit_seed(train_idx, ctx.seed))
        train_idx, mat = np.asarray(train_idx), ctx.table["material"]
        S, V = ctx.features[self.sound_key], ctx.features[self.vib_key]
        return [(S[rng.choice(train_idx[mat[train_idx] == mat[k]])], V[k]) for k in distinct_indices(ctx.table, train_idx)]


def weak_methods(names, cnn: dict, img: dict) -> list:
    """Material-level training (M1) for all inputs, with the frozen hyperparameters."""
    c = CNNConfig(**{**cnn, "target": "material", "n_seg": 1})
    enc = img["encoder"]
    make = {
        M1S: lambda n: AudioCNN(n, c), M1F: lambda n: AudioCNN(n, c), CROSS: lambda n: CrossSoundCNN(n, c),
        I1S: lambda n: ImageCNN(n, c, ImageConfig(encoder=enc, use_audio=False, **img["image_only"])),
        AI1S: lambda n: ImageCNN(n, c, ImageConfig(encoder=enc, use_audio=True, **img["audio_image"])),
        AI1F: lambda n: ImageCNN(n, c, ImageConfig(encoder=enc, use_audio=True, **img["audio_image"])),
    }
    return [make[n](n) for n in names]
