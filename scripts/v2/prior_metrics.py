"""Part B (supervisor point 1): every method on the metrics of Zhan 2024 and Cai 2021, both splits.

    uv run --with vibromaf==0.0.8 python scripts/v2/prior_metrics.py

Needs the saved outputs (scripts/v2/save_outputs.py for all groups; the adopted improvements of improve.py are added
when present). The metric list was fixed before anything was computed (docs/17 §2). Writes results/v2/prior_metrics/.
"""
from __future__ import annotations

import sys

from haptics.context import load_context
from haptics.data.metadata import read_shared_pairs
from haptics.v2.common import AI1, B4, B5, I1, M2, SPLITS, open_run, parser, selected_baselines
from haptics.v2.groups import GROUPS
from haptics.v2.prior_report import run_prior_metrics


def main(argv=None, features=None) -> int:
    ap = parser(__doc__)
    ap.add_argument("--allow-missing", action="store_true", help="score the methods that are there even if some are missing")
    args = ap.parse_args(argv)
    run = open_run(args)
    missing = [g for g in GROUPS for s in SPLITS if not list((run.store / g).glob(f"{s}_fold*.npz"))]
    if missing and not args.allow_missing:
        print(f"missing outputs: {sorted(set(missing))}. Run scripts/v2/save_outputs.py --group <name> first (or --allow-missing).")
        return 2
    sel = selected_baselines(run.cfg)
    order = [*(sel[k] for k in ("B0", "B1", "B2-A", "B2-I", "B2-AI", "B3")), B4, B5, M2, I1, AI1]
    run_prior_metrics(load_context(run.cfg), run.out / "prior_metrics", run.store, [*GROUPS, "improve_final"],
                      {s: run.split(s) for s in SPLITS}, read_shared_pairs(run.cfg.shared_pairs_csv, "vibration"), run.cfg.seed,
                      ours=[M2, AI1], prior=[B4, B5], b1=sel["B1"], title="Prior-work metrics, bare finger", smoke=run.smoke,
                      features=features, order=order)
    return 0


if __name__ == "__main__":
    sys.exit(main())
