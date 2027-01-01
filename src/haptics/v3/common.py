"""Round-3 set-up: one context with everything the methods read, resumable storage, playback and scoring of many clips."""
from __future__ import annotations

import hashlib
import json
import os
import zipfile
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from haptics.config import REPO_ROOT, load_config
from haptics.context import load_context
from haptics.metrics import evaluate, log_psd, lsd
from haptics.models.audio_methods import CNNConfig
from haptics.models.image_methods import ImageConfig
from haptics.v2.common import frozen_params
from haptics.v2.prior_metrics import score_pair
from haptics.v3.playback import carrier_signal, full_log_psd, play, play_noise
from haptics.v3.two_output import TwoOutputCNN

METRICS = ("lsd_raw", "lsd_shape", "rms_err_db", "lms_rmse", "lms_ssim", "env_r", "env_sd_err")
CODE = ("playback.py", "two_output.py", "kernel.py")
N_JOBS = 8


def load_round3(zhan: bool = True):
    """(config, context): the frozen context + full-band spectra, AST features and 3 kHz sound carriers."""
    cfg = load_config()
    ctx = load_context(cfg, zhan=zhan, images=True)
    ctx.features["audio_ast_mean"] = np.load(cfg.cache_dir / "embeddings" / "audio_ast_mean.npy")
    ctx.full_db = full_log_psd(ctx.data.accel)
    ctx.carrier = carrier_signal(ctx.data.sound)
    return cfg, ctx


def two_output(name: str, **kw) -> TwoOutputCNN:
    """AI2 / A2 with the frozen trainer settings of M2 and the frozen photo branch of AI1."""
    cnn, img = frozen_params()
    return TwoOutputCNN(name, CNNConfig(**{**cnn, "target": "paired", "n_seg": 3}),
                        ImageConfig(encoder=img["encoder"], use_audio=True, **img["audio_image"]), **kw)


# ---------------------------------------------------------------- storage

def code_hash(*files: str) -> str:
    h = hashlib.sha1()
    for f in files:
        h.update((REPO_ROOT / "src" / "haptics" / "v3" / f).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def signature(**settings) -> str:
    return hashlib.sha1(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()[:16]


def load_unit(path: Path, sig: str) -> dict | None:
    """Saved arrays of a finished fit, or None if missing, damaged or made with other settings or code."""
    try:
        with np.load(path, allow_pickle=False) as d:
            return {k: d[k] for k in d.files} if str(d["sig"]) == sig else None
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return None


def save_unit(path: Path, sig: str, **arrays) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".part.npz")
    np.savez(tmp, sig=np.array(sig), **arrays)
    os.replace(tmp, path)
    return arrays


# ---------------------------------------------------------------- playback and scores

def play_all(ctx, idx, full_db, mode: str = "sound", frames=None, net_share: float = 0.0) -> np.ndarray:
    """(n, 3000) waveforms. mode "sound": the recording's own sound is the carrier; "noise": exact spectrum, no sound."""
    idx = np.asarray(idx)
    seeds = ctx.seeds(idx)
    if mode == "noise":
        jobs = [delayed(play_noise)(t, s) for t, s in zip(full_db, seeds)]
    elif mode == "sound":
        fr = [None] * len(idx) if frames is None else frames
        jobs = [delayed(play)(t, ctx.carrier[k], s, f, net_share) for t, k, s, f in zip(full_db, idx, seeds, fr)]
    else:
        raise ValueError(mode)
    return np.stack(Parallel(n_jobs=N_JOBS)(jobs))


def score_all(ctx, idx, wave, base: str, scales: dict, quality: bool = False) -> list[dict]:
    """One dict per clip: raw / shape LSD, level error and the paired metrics of v2/prior_metrics.py.
    ``base`` is the clock of the output: "sound" for anything that follows the sound, else "vibration"."""
    t, idx = ctx.table, np.asarray(idx)
    res = Parallel(n_jobs=N_JOBS)(
        delayed(score_pair)(np.asarray(w, np.float64), np.asarray(ctx.data.accel[k], np.float64), float(t["align_lag_ms"][k]),
                            bool(t["align_coupled"][k]), base, scales, quality) for k, w in zip(idx, wave))
    m = evaluate(np.asarray(wave, np.float64), ctx.data.accel[idx])
    raw, shape = lsd(log_psd(wave), ctx.accel_db[idx])
    for i, (r, k) in enumerate(zip(res, idx)):
        r.update(rec_id=str(t["rec_id"][k]), material=str(t["material"][k]), lsd_raw=float(raw[i]), lsd_shape=float(shape[i]),
                 rms_err_db=float(m["rms_err_db"][i]), rms_err_db_signed=float(m["rms_err_db_signed"][i]))
    return res
