"""Part A: re-run the frozen methods unchanged and keep the vibrations they generate.

    python scripts/v2/save_outputs.py --group baselines|audio|image|zhan|cai

The committed per-recording files hold scores only, and the prior papers' metrics need the waveforms. Methods, settings
and splits are the frozen ones, built by the frozen scripts. Waveforms go to cache/outputs/<group>/ (git-ignored); no
committed result is overwritten. The new scores are compared with the committed ones (results/v2/rerun_check/<group>.json);
if the mean differs by more than the tolerance in v2/groups.py, the script stops with exit code 3.
Finished folds are reused, so the script can be restarted at any time.
"""
from __future__ import annotations

import sys

from haptics.evaluation import read_rows
from haptics.v2.common import COMMITTED, SPLITS, UNSEEN, open_run, parser, write_json
from haptics.v2.groups import GROUPS, TOLERANCE, group_context, group_factory
from haptics.v2.runner import check_against_committed, run_group


def main(argv=None) -> int:
    ap = parser(__doc__)
    ap.add_argument("--group", required=True, choices=GROUPS)
    ap.add_argument("--accept-differences", action="store_true", help="report a mismatch with the committed scores, do not stop")
    args = ap.parse_args(argv)
    run = open_run(args)
    ctx = group_context(run, args.group)
    factory, settings, before = group_factory(run, args.group, ctx)
    checks, states = [], None
    for name in SPLITS:
        rows, st = run_group(ctx, run.split(name), factory, run.store, args.group, settings, states=states,
                             before_fold=before)
        if name == UNSEEN:
            states = st
        for m in dict.fromkeys(r["method"] for r in rows):
            ref = read_rows(run.cfg.results_dir / COMMITTED.get(m, "baselines") / f"{name}_per_recording.csv")
            checks.append(dict(split=name, **check_against_committed(rows, ref, m, TOLERANCE.get(m, 0.005))))
    print(f"\nre-run vs committed raw LSD ({'smoke run: differences are expected' if run.smoke else 'same machine: should match'}):")
    for c in checks:
        print(f"  {c['split'][:6]} {c['method']:28s} mean diff {c['mean_diff_db']:+.4f} dB, mean |diff| "
              f"{c['mean_abs_diff_db']:.4f} (tolerance {c['tolerance_db']}) {'ok' if c['ok'] else 'DIFFERENT'}")
    write_json(run.out / "rerun_check" / f"{args.group}.json", checks)
    if not run.smoke and not args.accept_differences and not all(c["ok"] for c in checks):
        print("\nSTOP: the re-run does not reproduce the committed results. Outputs are kept in cache/outputs/. Find the cause "
              "first (other machine, other package versions, rebuilt cache?), or repeat with --accept-differences.")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
