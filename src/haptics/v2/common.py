"""Shared set-up of the round-2 scripts: paths, smoke mode, loading the existing run scripts, small tables."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import yaml

from haptics.config import REPO_ROOT, DataConfig, load_config

UNSEEN, SEEN = "unseen_material_5fold", "seen_material_heldout_piece"
SPLITS = (UNSEEN, SEEN)
M2, AI1, I1 = "M2-cnn-segments-paired", "AI1-cnn-audio+image", "I1-cnn-image"
B4, B5 = "B4-zhan", "B5-cai"
COMMITTED = {**dict.fromkeys((M2,), "audio_models"), **dict.fromkeys((I1, AI1), "image_models"),
             B4: "b4_zhan", B5: "b5_cai"}          # result folder of each frozen method; baselines otherwise


@dataclass(frozen=True)
class Run:
    """Where a round-2 script reads and writes. ``smoke`` = tiny data and epochs, written to cache/smoke/ only."""
    cfg: DataConfig
    smoke: bool

    @property
    def out(self) -> Path:                                      # result tables (committed)
        return (self.cfg.cache_dir / "smoke" / "results" if self.smoke else self.cfg.results_dir) / "v2"

    @property
    def store(self) -> Path:                                    # generated waveforms (git-ignored)
        return (self.cfg.cache_dir / "smoke" if self.smoke else self.cfg.cache_dir) / "outputs"

    @property
    def feat(self) -> Path:                                     # new input features (git-ignored)
        return self.cfg.cache_dir / "v2"

    def split(self, name: str) -> dict:
        from haptics.data.splits import load_split
        s = load_split(self.cfg.splits_dir / f"{name}.json")
        return smoke_split(s, load_split(self.cfg.splits_dir / f"{UNSEEN}.json")) if self.smoke else s


def material_of(rec_id: str) -> str:
    """C1_S1_M1_P1_X1_I1 -> C1_S1_M01 (the official material key)."""
    c, s, m = rec_id.split("_")[:3]
    return f"{c}_{s}_M{int(m[1:]):02d}"


def smoke_split(split: dict, unseen: dict | None = None, n_train: int = 14, n_other: int = 6) -> dict:
    """A few materials of the first two folds (or of the seen split); only used by --smoke. The seen split keeps the
    recordings whose materials are also in the small unseen test folds, so the two can be compared."""
    if "folds" in split:
        folds = [{**f, "train_materials": f["train_materials"][::max(1, len(f["train_materials"]) // n_train)][:n_train],
                  "val_materials": f["val_materials"][:n_other], "test_materials": f["test_materials"][:n_other]}
                 for f in split["folds"][:2]]
        return {**split, "folds": folds}
    both = {m for f in smoke_split(unseen)["folds"] for m in f["test_materials"]} if unseen else set()
    test = sorted(split["test_recordings"], key=lambda r: material_of(r) not in both)[:n_other * 2]      # stable: shared first
    mats = {material_of(r) for r in test}
    same = [r for r in split["train_recordings"] if material_of(r) in mats]
    return {**split, "test_recordings": sorted(test), "train_recordings": sorted({*same, *split["train_recordings"][::20]})}


def parser(doc: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="data config (default configs/data.yaml)")
    ap.add_argument("--smoke", action="store_true", help="tiny run on a few materials, written to cache/smoke/")
    return ap


def open_run(args) -> Run:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
        except Exception:                                       # e.g. captured output in the tests
            pass
    return Run(load_config(args.config), args.smoke)


def with_cache(cfg: DataConfig, **paths) -> DataConfig:
    return replace(cfg, **paths)


def load_script(name: str):
    """Import scripts/<name>.py as a module, so the frozen methods are built by the frozen code itself."""
    path = REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"haptics_script_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def frozen_params(smoke: bool = False) -> tuple[dict, dict]:
    """(CNN trainer config, image config) exactly as frozen in configs/; smoke only shortens the training."""
    cnn = yaml.safe_load((REPO_ROOT / "configs" / "audio_model.yaml").read_text(encoding="utf-8"))["cnn"]
    img = yaml.safe_load((REPO_ROOT / "configs" / "image_model.yaml").read_text(encoding="utf-8"))
    if smoke:
        cnn = {**cnn, "max_epochs": 2, "n_ensemble": 1}
    return cnn, img


def baseline_summary(cfg: DataConfig) -> dict:
    return json.loads((cfg.results_dir / "baselines" / "summary.json").read_text(encoding="utf-8"))


def selected_baselines(cfg: DataConfig) -> dict[str, str]:
    """{'B0': ..., 'B1': ..., 'B2-A': ..., 'B2-I': ..., 'B2-AI': ..., 'B3': ...} as selected on validation."""
    s = baseline_summary(cfg)["selected_variants"]
    return {("B1" if k == "B1-global-mean" else k): v for k, v in s.items()}


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=_np), encoding="utf-8")


def _np(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def write_md(path: Path, lines: list[str], echo: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if echo:
        print("\n".join(lines))
        print(f"\nwrote {path}")


def md_table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(str(c) for c in r) + " |" for r in rows)]


def fmt(x, nd: int = 2, sign: bool = False) -> str:
    if x is None or not np.isfinite(x):
        return "n/a"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
