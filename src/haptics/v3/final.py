"""The chosen model of round 3 on test materials, next to the earlier methods with the same playback (docs/19 W4-W6).

Row names: ``S-x`` = spectrum of method x played with the sound as carrier, ``N-x`` = the same spectrum played as noise with
exactly that spectrum (methods that do not hear the sound, and one control row). Rows without prefix are round-2 outputs.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from haptics.config import REPO_ROOT
from haptics.data.lmt184 import LMT184Sliding
from haptics.data.metadata import read_recordings_table
from haptics.metrics import log_psd
from haptics.models.zhan import sound_lms, vibration_lms
from haptics.features import log_mel, log_mel_stats, resample_sound
from haptics.v3.common import play_all, two_output
from haptics.v3.kernel import KernelSpectrum
from haptics.v3.playback import full_log_psd, carrier_signal

OPTIONS = {"AI2-lsd": dict(clip_loss="lsd"), "AI2-speed": dict(speed=True)}
MIX = 0.7                                                    # share of the network's time course, if the mix was chosen


def read_choice(cfg) -> dict:
    return json.loads((cfg.results_dir / "v3" / "selection.json").read_text(encoding="utf-8"))["choice"]


def uncommitted(paths=("src", "scripts", "configs", "splits", "meta", "results/v3/selection.json")) -> list[str]:
    """Files that differ from the last commit: the test run is only allowed when everything is committed (docs/19 §4)."""
    r = subprocess.run(["git", "status", "--porcelain", "--", *paths], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    return [x for x in r.stdout.splitlines() if x.strip()]


def check_no_leak(ctx, learn: np.ndarray, test: np.ndarray, seen: bool) -> None:
    """``learn`` = everything a model may use. Unseen: no shared material group. Seen: no shared vibration or sound samples."""
    key = ctx.table["joint_piece" if seen else "group"]
    shared = set(key[learn].tolist()) & set(key[test].tolist())
    if shared:
        raise RuntimeError(f"leak: {len(shared)} {'pieces' if seen else 'material groups'} are in training and test")


def guard(out: Path, done: str) -> str | None:
    """Reason not to run, or None. ``done`` is the last file a finished run writes."""
    if (out / done).exists():
        return f"{out} already holds results: the test run happens once (docs/19 §4)"
    dirty = uncommitted()
    return "commit first, these files are not committed:\n  " + "\n  ".join(dirty) if dirty else None


def names(choice: dict) -> dict[str, str]:
    """Names of the chosen networks: with the photo and sound only."""
    n = choice["network"]
    return dict(photo=n, sound="M2" if n == "AI1" else n.replace("AI2", "A2"))


def new_networks(choice: dict, quick: bool = False) -> dict:
    """{name: unfitted two-output network}: with the photo and sound only. Empty if AI1 was kept. quick: rehearsal only."""
    if choice["network"] == "AI1":
        return {}
    kw, n = OPTIONS.get(choice["network"], {}), names(choice)
    nets = {n["photo"]: two_output(n["photo"], **kw), n["sound"]: two_output(n["sound"], use_image=False, **kw)}
    for m in nets.values():
        if quick:
            m.cfg.max_epochs, m.cfg.n_ensemble = 3, 2
    return nets


def predict_new(ctx, choice: dict, train: np.ndarray, stop: np.ndarray | None, test: np.ndarray, epochs: dict | None = None,
                quick: bool = False):
    """Spectra of the new models on ``test``: ({name: (full, frames or None)}, {name: best epochs}).
    The kernel models have no stopping set and learn from train + stop."""
    out, ep = {}, {}
    for name, m in new_networks(choice, quick).items():
        if stop is None:
            m.fixed_epochs = int(np.median(epochs[name]))
            m.fit(ctx, train)
        else:
            m.fit(ctx, train, stop)
        out[name], ep[name] = m.predict_both(ctx, test), list(m.best_epochs)
    both = train if stop is None else np.concatenate([train, stop])
    out["K"] = (KernelSpectrum().fit(ctx, both).predict_full(ctx, test), None)
    out["K-sound"] = (KernelSpectrum(use_image=False).fit(ctx, both).predict_full(ctx, test), None)
    return out, ep


def add_blends(specs: dict, choice: dict) -> dict:
    """Adds "<network>+K" (average with the kernel model that has the same inputs)."""
    n = names(choice)
    for net, k in ((n["photo"], "K"), (n["sound"], "K-sound")):
        full, frames = specs[net]
        specs[f"{net}+K"] = ((full + specs[k][0]) / 2, frames)
    return specs


def final_rows(choice: dict) -> tuple[str, str]:
    """(final model, its sound-only version) as row names."""
    n, k = names(choice), "+K" if choice["kernel"] else ""
    return f"S-{n['photo']}{k}", f"S-{n['sound']}{k}"


def render(ctx, idx, specs: dict, choice: dict, noise_only=(), noise_too=()) -> dict[str, np.ndarray]:
    """{row name: waveforms}. ``noise_only``: methods without sound input; ``noise_too``: also played as noise (control)."""
    out = {}
    for name, (full, frames) in specs.items():
        if name not in noise_only:
            mix = MIX if choice["mix"] and frames is not None else 0.0
            out[f"S-{name}"] = play_all(ctx, idx, full, frames=frames if mix else None, net_share=mix)
        if name in noise_only or name in noise_too:
            out[f"N-{name}"] = play_all(ctx, idx, full, mode="noise")
    return out


def load_with_new(cfg, ctx):
    """Extend the context by the 15 new materials (scripts/v3/prepare_new.py build). Returns (ctx, indices of the new clips)."""
    d = cfg.cache_dir / "v3" / "new_materials"
    with np.load(d / "signals.npz", allow_pickle=False) as z:
        new = LMT184Sliding(**{k: z[k] for k in LMT184Sliding.__dataclass_fields__})
    table = read_recordings_table(cfg.meta_dir / "new_materials" / "lmt184_recordings.csv")
    assert (table["rec_id"] == new.rec_id).all() and not set(new.material) & set(ctx.data.material)
    n0 = len(ctx.data)
    ctx.data = LMT184Sliding(**{k: np.concatenate([getattr(ctx.data, k), getattr(new, k)]) for k in LMT184Sliding.__dataclass_fields__})
    shift = {k: 100000 for k in ("vib_copy_group", "snd_copy_group", "vib_piece", "snd_piece", "joint_piece")}
    ctx.table = {k: np.concatenate([v, table[k] + shift[k] if k in shift else table[k]]) for k, v in ctx.table.items()}
    crops = np.load(d / "crops_dinov2s.npy")
    mats = list(dict.fromkeys(new.material.tolist()))
    row = np.array([mats.index(m) for m in new.material])
    add = dict(audio_logmel=log_mel_stats(new.sound), spec_logmel=log_mel(resample_sound(new.sound)).astype(np.float32),
               zhan_sound_lms=sound_lms(new.sound), zhan_vib_lms=vibration_lms(new.accel), audio_ast_mean=np.load(d / "audio_ast_mean.npy"),
               image_dinov2s=crops.astype(np.float32).mean(axis=1)[row])
    ctx.features = {k: np.concatenate([ctx.features[k], v]) for k, v in add.items()}
    ctx.crop_row = np.concatenate([ctx.crop_row, row + len(ctx.crops["dinov2s"])])
    ctx.crops = {"dinov2s": np.concatenate([ctx.crops["dinov2s"], crops])}
    ctx.accel_db = np.concatenate([ctx.accel_db, log_psd(new.accel)])
    ctx.full_db = np.concatenate([ctx.full_db, full_log_psd(new.accel)])
    ctx.carrier = np.concatenate([ctx.carrier, carrier_signal(new.sound)])
    return ctx, np.arange(n0, n0 + len(new))
