"""How much does B4 (Zhan re-implementation) move between identical fits on the seen split?

    uv run python analysis/step4_round2/b4_seen_refits.py [number of refits, default 3]

B4 uses reflection padding, whose GPU backward pass has no deterministic version in PyTorch, so the same seed gives a
different network each time. The round-2 re-run of the seen split differed from the committed scores by +0.27 dB. This
script repeats the committed fit (same class, harness, split and seed as scripts/run_b4_zhan.py; no round-2 code) and
reports the spread. Every refit is kept; none replaces a committed or a round-2 result. Finished refits are reused.
Output: results/v2/rerun_check/b4_seen_refits.json
"""
import json
import sys
import time
from collections import defaultdict

import numpy as np

from haptics.config import load_config
from haptics.context import load_context
from haptics.data.splits import load_split
from haptics.evaluation import read_rows, run_split
from haptics.models.zhan import ZhanB4

SPLIT = "seen_material_heldout_piece"
METRICS = ("lsd_raw", "lsd_shape", "rms_err_db", "rms_err_db_signed")


def material_means(rows) -> dict:
    out = {}
    for m in METRICS:
        d = defaultdict(list)
        for r in rows:
            if r["method"] == "B4-zhan" and r["role"] == "test":
                d[r["material"]].append(float(r[m]))
        out[m] = {k: float(np.mean(v)) for k, v in d.items()}
    return out


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    cfg = load_config()
    path = cfg.results_dir / "v2" / "rerun_check" / "b4_seen_refits.json"
    runs = json.loads(path.read_text(encoding="utf-8"))["refits"] if path.exists() else []
    ctx, split = load_context(cfg, zhan=True), load_split(cfg.splits_dir / f"{SPLIT}.json")
    committed = material_means(read_rows(cfg.results_dir / "b4_zhan" / f"{SPLIT}_per_recording.csv"))
    while len(runs) < n:
        t, m = time.time(), ZhanB4()
        pm = material_means(run_split(ctx, [m], split))
        runs.append(dict(mean={k: float(np.mean(list(v.values()))) for k, v in pm.items()},
                         minutes=round((time.time() - t) / 60, 1), losses=[round(x, 5) for x in m.losses], per_material=pm))
        path.write_text(json.dumps(dict(split=SPLIT, committed_mean={k: float(np.mean(list(v.values()))) for k, v in committed.items()},
                                        refits=runs), indent=1), encoding="utf-8")
        r = runs[-1]
        print(f"refit {len(runs)}: " + ", ".join(f"{k} {r['mean'][k]:+.3f}" for k in METRICS)
              + f", last loss {r['losses'][-1]}, {r['minutes']} min", flush=True)


if __name__ == "__main__":
    main()
