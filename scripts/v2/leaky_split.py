"""ILLUSTRATION, never a result (plan, decision D-B): what the prior work's kind of split does to the scores.

    python scripts/v2/leaky_split.py [--with-b5]

Zhan and Cai split their pairs at random (8 : 1 : 1), so windows and copies of one recording fall on both sides. We do
the same with our 920 recordings and compare with the leak-free unseen split on the same recordings.
Writes results/v2/leaky_split/. Every output says that the numbers are inflated on purpose.
"""
from __future__ import annotations

import sys

from haptics.data.metadata import distinct_indices
from haptics.evaluation import read_rows
from haptics.v2.common import AI1, B4, B5, I1, M2, UNSEEN, COMMITTED, fmt, md_table, open_run, parser, selected_baselines, write_json, write_md
from haptics.v2.derived_splits import leaking_split
from haptics.v2.groups import group_context, group_factory
from haptics.v2.runner import run_group
from haptics.v2.tables import by_material, paired, with_holm, write_csv


def main(argv=None) -> int:
    ap = parser(__doc__)
    ap.add_argument("--with-b5", action="store_true", help="also B5 (about one more hour)")
    args = ap.parse_args(argv)
    run = open_run(args)
    rows, split = [], None
    for g in ("baselines", "audio", "image", "zhan", *(("cai",) if args.with_b5 else ())):
        ctx = group_context(run, g)
        split = split or leaking_split(ctx.table, run.cfg.seed)
        if run.smoke:
            split = {**split, "train_recordings": split["train_recordings"][::8], "val_recordings": split["val_recordings"][:12],
                     "test_recordings": split["test_recordings"][:16]}
        factory, settings, before = group_factory(run, g, ctx)
        rows += run_group(ctx, split, factory, run.store, g, settings, roles=("test",), label="leaky_random_8_1_1",
                          before_fold=before, save_waves=False)[0]
    # the committed files hold one recording per copy group: map each test clip to that representative
    t = ctx.table
    rep = {(t["material"][k], int(t["vib_copy_group"][k])): t["rec_id"][k] for k in distinct_indices(t)}
    to_rep = {r: rep[(m, int(g))] for r, m, g in zip(t["rec_id"], t["material"], t["vib_copy_group"])}
    for r in rows:
        r["rec_id"] = str(to_rep[r["rec_id"]])
    recs = {r["rec_id"] for r in rows}
    sel = selected_baselines(run.cfg)
    methods = [*(sel[k] for k in ("B0", "B1", "B2-A", "B2-I", "B2-AI", "B3")), B4, *((B5,) if args.with_b5 else ()), M2, I1, AI1]
    tests = []
    for m in methods:
        ref = read_rows(run.cfg.results_dir / COMMITTED.get(m, "baselines") / f"{UNSEEN}_per_recording.csv")
        ref = [r for r in ref if r["role"] == "test"]
        tests.append(dict(method=m, **paired(by_material(ref, m, "lsd_raw", recs), by_material(rows, m, "lsd_raw"), run.cfg.seed)))
    out = run.out / "leaky_split"
    write_csv(out / "per_recording.csv", rows)
    write_json(out / "summary.json", dict(warning="illustration only: this split leaks by design", tests=with_holm(tests)))
    write_md(out / "summary.md", [
        "# Illustration only: a random split that leaks", "",
        "**These are not results.** The split mixes copies and overlapping windows of one recording between training and test, as the "
        "random 8 : 1 : 1 splits of the prior work do. It only shows how much such a split flatters each method. Raw LSD (dB), same recordings.", "",
        *md_table(["Method", "leak-free, unseen materials", "leaking random split", "flattered by [95 % CI]"],
                  [[t["method"], fmt(t["mean_a"]), fmt(t["mean_b"]), f"{fmt(t['mean_diff'], 2, True)} [{fmt(t['lo'], 2, True)}, {fmt(t['hi'], 2, True)}]"]
                   for t in tests])])
    return 0


if __name__ == "__main__":
    sys.exit(main())
