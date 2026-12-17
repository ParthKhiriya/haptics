"""Configuration and repository paths."""
from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "data.yaml"


@dataclass(frozen=True)
class DataConfig:
    dataset_184_root: Path
    cache_dir: Path
    meta_dir: Path
    splits_dir: Path
    results_dir: Path
    seed: int

    @property
    def cache_file(self) -> Path:
        return self.cache_dir / "lmt184_sliding.npz"

    @property
    def recordings_csv(self) -> Path:
        return self.meta_dir / "lmt184_recordings.csv"

    @property
    def shared_pairs_csv(self) -> Path:
        return self.meta_dir / "lmt184_shared_samples.csv"


def _resolve(p: str | os.PathLike) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def load_config(path: str | os.PathLike | None = None) -> DataConfig:
    """Read the YAML data config. The environment variable HAPTICS_DATA_184 overrides the dataset path."""
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    root = os.environ.get("HAPTICS_DATA_184", raw["dataset_184_root"])
    return DataConfig(
        dataset_184_root=_resolve(root),
        cache_dir=_resolve(raw["cache_dir"]),
        meta_dir=_resolve(raw["meta_dir"]),
        splits_dir=_resolve(raw["splits_dir"]),
        results_dir=_resolve(raw["results_dir"]),
        seed=int(raw["seed"]),
    )


def git_hash() -> str:
    """Short hash of the checked-out commit (logged with every result)."""
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                              text=True, timeout=10).stdout.strip()
    except Exception:
        return "unknown"


def parse_sets(items) -> dict:
    """Command-line overrides ``key=value`` (values parsed as YAML) -> dict."""
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k] = yaml.safe_load(v)
    return out
