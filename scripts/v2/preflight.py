"""Check, in about a minute, that everything the round-2 runs need is in place. Changes nothing.

    python scripts/v2/preflight.py

Exit code 0: ready. 1: something required is missing (each problem is printed with its fix).
"""
from __future__ import annotations

import importlib
import json
import shutil
import subprocess
import sys

import numpy as np

from haptics.config import REPO_ROOT
from haptics.v2.common import COMMITTED, SPLITS, open_run, parser

BASE_COMMIT = "5091944"                                   # last commit before round 2


def main(argv=None) -> int:
    ap = parser(__doc__)
    ap.add_argument("--allow-cpu", action="store_true", help="do not insist on a CUDA GPU")
    args = ap.parse_args(argv)
    run = open_run(args)
    cfg, errors, warnings = run.cfg, [], []

    def check(ok, good, bad, required=True):
        print(f"  [{'ok' if ok else 'MISSING' if required else 'note'}] {good if ok else bad}")
        if not ok:
            (errors if required else warnings).append(bad)

    print("software")
    for m in ("torch", "torchvision", "librosa", "sklearn", "joblib", "yaml", "matplotlib"):
        try:
            importlib.import_module(m)
        except Exception as e:
            check(False, "", f"package {m} does not import ({type(e).__name__}: {e}): run `uv sync`")
    import torch
    cuda = torch.cuda.is_available()
    check(cuda, f"GPU: {torch.cuda.get_device_name(0) if cuda else ''}", "no CUDA GPU: training would take days (--allow-cpu to continue)",
          required=not args.allow_cpu)
    try:
        import vibromaf.metrics.stsim  # noqa: F401
        check(True, "vibromaf (ST-SIM, SPQI)", "")
    except ImportError:
        check(False, "", "vibromaf not found: ST-SIM and SPQI will be left out. Start with `uv run --with vibromaf==0.0.8 python ...`", required=False)
    w = torch.hub.get_dir() + "/checkpoints"
    from pathlib import Path
    check(any(Path(w).glob("inception_v3_google*")), "Inception-v3 weights", "Inception-v3 weights not cached: torchvision downloads them once (about "
          "100 MB, internet needed) for FID / KID", required=False)

    print("data")
    check(cfg.cache_file.exists(), f"signal cache {cfg.cache_file}", f"{cfg.cache_file} missing: python scripts/prepare_lmt184.py --stage cache")
    emb = cfg.cache_dir / "embeddings"
    for f, how in ((emb / "materials" / "materials.npy", ""), (emb / "image_dinov2s.npy", ""), (emb / "image_resnet50.npy", ""),
                   (emb / "crops" / "image_dinov2s.npy", " --only crops"), (emb / "crops" / "image_resnet50.npy", " --only crops")):
        check(f.exists(), f"{f.relative_to(cfg.cache_dir)}", f"{f} missing: python scripts/compute_embeddings.py{how}")
    raw = cfg.dataset_184_root / "LMT_FinalDatabase"
    tap = run.feat / "tap_sounds.npz"
    check(tap.exists() or raw.exists(), "tap sounds (cached or raw files present)", f"raw dataset not found at {raw}: set HAPTICS_DATA_184, or run with --no-tap",
          required=False)
    gray = cfg.cache_dir / "features" / "cai_gray128.npy"
    check(gray.exists() or raw.exists(), "photo crops for B5", f"{gray} missing and no raw dataset to rebuild it", required=True)
    if cfg.cache_file.exists():
        from haptics.data.metadata import read_recordings_table
        from haptics.data.splits import check_split, load_split
        table = read_recordings_table(cfg.recordings_csv)
        with np.load(cfg.cache_file, allow_pickle=False) as d:
            check(np.array_equal(d["rec_id"], table["rec_id"]), "cache and metadata list the same recordings",
                  "cache and meta/lmt184_recordings.csv differ: python scripts/prepare_lmt184.py --stage meta")
        for s in SPLITS:
            try:
                check_split(table, load_split(cfg.splits_dir / f"{s}.json"))
                check(True, f"split {s} is leak-free", "")
            except Exception as e:
                check(False, "", f"split {s}: {e}")

    print("committed results used for comparison")
    folders = {*COMMITTED.values(), "baselines"}
    for f in sorted(folders):
        check(all((cfg.results_dir / f / f"{s}_per_recording.csv").exists() for s in SPLITS), f"results/{f}", f"results/{f} is incomplete: git checkout -- results/{f}")
    try:
        json.loads((cfg.results_dir / "baselines" / "summary.json").read_text(encoding="utf-8"))["selected_variants"]
    except Exception as e:
        check(False, "", f"results/baselines/summary.json: {e}")

    print("frozen code")
    g = subprocess.run(["git", "diff", "--name-status", BASE_COMMIT, "--", "src", "scripts", "configs", "splits", "results", "meta"], cwd=REPO_ROOT,
                       capture_output=True, text=True)
    changed = [x for x in g.stdout.splitlines() if x and not x.startswith("A")]
    check(g.returncode == 0 and not changed, f"no file of the frozen pipeline differs from {BASE_COMMIT}",
          "frozen files differ: " + ("; ".join(changed) or g.stderr.strip()[:200]), required=False)
    free = shutil.disk_usage(REPO_ROOT).free / 1e9
    check(free > 5, f"{free:.0f} GB free disk space", f"only {free:.1f} GB free (about 5 GB needed)")

    print(f"\n{'READY' if not errors else 'NOT READY: ' + str(len(errors)) + ' problem(s)'}" + (f", {len(warnings)} note(s)" if warnings else ""))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
