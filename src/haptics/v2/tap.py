"""Tap sound as an extra audio input (candidate I1 of the plan, docs/17 §4).

LMT-184 holds one tap per material and tip (the same tap is copied into the five instance files, docs/02), so the tap
is a *material-level* input, like the photo. A tap says how hard and how damped a material is, which the sliding sound
only shows indirectly. Whether a tap is a fair input is a question for the supervisor (decision D-F): every variant that
uses it has "tap" in its name and can be left out with --no-tap.

Features per material: the tap is found by its peak; log-mel frames (as features.py) are averaged over the impact
(-10 ... +30 ms), the early decay (30 ... 100 ms) and the late decay (100 ... 300 ms), 3 x 64 values in dB, plus the
decay of each band from impact to late decay in 8 groups of bands. No gain normalisation: the level may matter.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from haptics.features import HOP, log_mel, resample_sound

FIELDS = {"finger": "soundTap", "steel": "soundTapSteelTooltip"}
WINDOWS = ((-1, 3), (3, 10), (10, 30))           # frames of 10 ms relative to the peak


def tap_features(tap_16k: np.ndarray) -> np.ndarray:
    """(200,) features of one tap recording at 16 kHz."""
    x = np.asarray(tap_16k, dtype=np.float64)
    x = x - np.median(x)
    env = np.convolve(x ** 2, np.ones(HOP) / HOP, mode="same")
    pad = 40 * HOP
    p = int(np.argmax(env)) + pad
    seg = np.pad(x, pad)[p - 5 * HOP:p + 35 * HOP]
    lm = log_mel(seg)                                           # frame 5 is centred on the peak
    parts = [lm[:, 5 + a:5 + b].mean(axis=1) for a, b in WINDOWS]
    decay = (parts[0] - parts[2]).reshape(8, -1).mean(axis=1)
    return np.concatenate([*parts, decay]).astype(np.float32)


def build_tap_cache(root: Path, path: Path, log=print) -> None:
    """Read the tap sounds of the 184 materials from the raw files (one file each) and save them at 16 kHz."""
    import scipy.io as sio

    from haptics.data.lmt184 import official_materials, recording_files
    mats, taps = official_materials(root), {t: [] for t in FIELDS}
    for i, m in enumerate(mats):
        f = recording_files(root, m)[0]
        r = sio.loadmat(f, squeeze_me=True, struct_as_record=False)["finalMaterialRecording"]
        for tip, field in FIELDS.items():
            if field not in r._fieldnames:
                raise RuntimeError(f"{f.name}: field {field} is missing")
            x = np.asarray(getattr(r, field), dtype=np.float64).ravel()
            if len(x) < 44100 or not np.isfinite(x).all() or x.std() == 0:
                raise RuntimeError(f"{f.name}: unusable {field} (length {len(x)})")
            taps[tip].append(resample_sound(x).astype(np.float32))
        if (i + 1) % 20 == 0 or i + 1 == len(mats):
            log(f"  tap sounds: {i + 1}/{len(mats)}")
    out = {"material": np.array(mats)}
    for tip, v in taps.items():
        n = max(len(x) for x in v)
        out[tip] = np.stack([np.pad(x, (0, n - len(x))) for x in v])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".part.npz")
    np.savez(tmp, **out)
    tmp.replace(path)


def tap_matrix(path: Path, materials, tip: str = "finger") -> np.ndarray:
    """(n_materials, 200) features in the given material order."""
    with np.load(path, allow_pickle=False) as d:
        row = {m: i for i, m in enumerate(d["material"].tolist())}
        x = d[tip]
        return np.stack([tap_features(x[row[m]]) for m in materials])


def add_tap_inputs(ctx, tap: np.ndarray, encoder: str) -> None:
    """Register the tap as 'crop embeddings', so the frozen fusion model (image_methods.ImageCNN) can take it as its
    second branch without any change: "tap" = tap only, "<encoder>+tap" = photo embedding and tap, concatenated."""
    ctx.crops["tap"] = tap[:, None, :].astype(np.float32)
    c = ctx.crops[encoder]
    ctx.crops[f"{encoder}+tap"] = np.concatenate(
        [c, np.repeat(tap[:, None, :], c.shape[1], axis=1).astype(c.dtype)], axis=-1)
