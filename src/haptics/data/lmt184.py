"""Reading the LMT-184 database (Strese et al., IEEE ToH 2020) and caching the sliding signals.

Facts this module relies on (verified in docs/01, docs/02 and docs/04):

* The **official 184 materials** are the folder names of
  ``TexTUM_Adjusted_193200/TexTUM_Adjusted_193200/`` (e.g. ``C1_S1_M01``). ``LMT_FinalDatabase`` holds
  38 further, incomplete materials and five ``tmp*.mat`` files; both are ignored.
* Raw recordings live in ``LMT_FinalDatabase/CBM_FinalDatabase/C<c>/S<s>/M<m>/`` (no zero padding),
  five files per material, named ``C<c>_S<s>_M<m>_P<p>_X<x>_I<i>.mat``. Each file holds one struct
  ``finalMaterialRecording``.
* **The instance index is taken from the file name** (``_I<i>``). The struct field ``instance`` repeats a
  value in 11 materials (e.g. 1,5,3,4,5), and the file-name index predicts the sound offset better
  (checked 2026-12-16), so the field is kept only for reference (``instance_field``).
* Sliding signals: ``accelDFT`` (bare finger, 3 kHz, 3000 samples, DFT321-combined), ``sound``
  (44.1 kHz, 44100 samples), and the steel-tip versions ``*SteelTooltip``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io as sio

FS_ACCEL = 3000
FS_SOUND = 44100
N_ACCEL = 3000
N_SOUND = 44100
SLIDING_FIELDS = ("accelDFT", "sound", "accelDFTSteelTooltip", "soundSteelTooltip")

_NAME_RE = re.compile(r"^C(\d+)_S(\d+)_M(\d+)_P(\d+)_X(\d+)_I(\d+)$")
_KEY_RE = re.compile(r"^C(\d+)_S(\d+)_M(\d+)$")


def official_materials(root: Path) -> list[str]:
    """Sorted keys of the official 184 materials, e.g. ``['C1_S1_M01', ...]``."""
    d = Path(root) / "TexTUM_Adjusted_193200" / "TexTUM_Adjusted_193200"
    keys = sorted(p.name for p in d.iterdir() if p.is_dir() and _KEY_RE.match(p.name))
    if len(keys) != 184:
        raise RuntimeError(f"expected 184 official materials in {d}, found {len(keys)}")
    return keys


def raw_material_dir(root: Path, key: str) -> Path:
    c, s, m = (int(x) for x in _KEY_RE.match(key).groups())
    return Path(root) / "LMT_FinalDatabase" / "CBM_FinalDatabase" / f"C{c}" / f"S{s}" / f"M{m}"


def parse_recording_name(stem: str) -> dict[str, int]:
    m = _NAME_RE.match(stem)
    if not m:
        raise ValueError(f"unexpected recording name: {stem}")
    return dict(zip(("C", "S", "M", "P", "X", "I"), (int(x) for x in m.groups())))


def recording_files(root: Path, key: str) -> list[Path]:
    """The five raw files of one material, sorted by instance index."""
    files = [p for p in raw_material_dir(root, key).glob("*.mat") if not p.name.startswith("tmp")]
    files.sort(key=lambda p: parse_recording_name(p.stem)["I"])
    if [parse_recording_name(p.stem)["I"] for p in files] != [1, 2, 3, 4, 5]:
        raise RuntimeError(f"{key}: expected instances I1..I5, got {[p.name for p in files]}")
    return files


def load_raw_recording(path: Path) -> dict:
    """Load one raw file and return the metadata and sliding signals we use."""
    r = sio.loadmat(path, squeeze_me=True, struct_as_record=False)["finalMaterialRecording"]
    out = dict(
        rec_id=path.stem,
        instance=parse_recording_name(path.stem)["I"],
        instance_field=int(r.instance),
        cls=int(r.__dict__["class"]),
        subclass=int(r.subclass),
        name_en=str(r.materialNameEnglish),
    )
    for f in SLIDING_FIELDS:
        out[f] = np.asarray(getattr(r, f), dtype=np.float32)
    return out


@dataclass
class LMT184Sliding:
    """All 920 sliding recordings of the official 184 materials, in a fixed order (material, instance)."""

    rec_id: np.ndarray          # (920,) str, file stem, unique
    material: np.ndarray        # (920,) str, official key, e.g. C1_S1_M01
    cls: np.ndarray             # (920,) int, class 1..8
    subclass: np.ndarray        # (920,) int
    instance: np.ndarray        # (920,) int 1..5, from the file name
    instance_field: np.ndarray  # (920,) int, struct field (unreliable, kept for reference)
    name_en: np.ndarray         # (920,) str
    accel: np.ndarray           # (920, 3000) float32, bare finger (accelDFT)
    sound: np.ndarray           # (920, 44100) float32, bare finger
    accel_steel: np.ndarray     # (920, 3000) float32
    sound_steel: np.ndarray     # (920, 44100) float32

    def __len__(self) -> int:
        return len(self.rec_id)

    @property
    def materials(self) -> list[str]:
        return sorted(set(self.material.tolist()))


def build_cache(root: Path, cache_file: Path, log=print) -> None:
    """Read all official raw files once (slow: each file holds three 12 MP photos) and save the arrays."""
    rows = []
    for k, key in enumerate(official_materials(root)):
        for p in recording_files(root, key):
            r = load_raw_recording(p)
            r["material"] = key
            rows.append(r)
        log(f"[{k + 1:3d}/184] {key}")
    for r in rows:
        if r["accelDFT"].shape != (N_ACCEL,) or r["sound"].shape != (N_SOUND,):
            raise RuntimeError(f"{r['rec_id']}: unexpected signal length")
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_file,
        rec_id=np.array([r["rec_id"] for r in rows]),
        material=np.array([r["material"] for r in rows]),
        cls=np.array([r["cls"] for r in rows]),
        subclass=np.array([r["subclass"] for r in rows]),
        instance=np.array([r["instance"] for r in rows]),
        instance_field=np.array([r["instance_field"] for r in rows]),
        name_en=np.array([r["name_en"] for r in rows]),
        accel=np.stack([r["accelDFT"] for r in rows]),
        sound=np.stack([r["sound"] for r in rows]),
        accel_steel=np.stack([r["accelDFTSteelTooltip"] for r in rows]),
        sound_steel=np.stack([r["soundSteelTooltip"] for r in rows]),
    )


def load_cache(cache_file: Path) -> LMT184Sliding:
    if not Path(cache_file).exists():
        raise FileNotFoundError(f"{cache_file} not found: run `python scripts/prepare_lmt184.py` first")
    d = np.load(cache_file, allow_pickle=False)
    return LMT184Sliding(**{k: d[k] for k in LMT184Sliding.__dataclass_fields__})
