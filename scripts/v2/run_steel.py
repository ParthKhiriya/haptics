"""Part F (supervisor point 4): the steel tooltip, on both splits, with the same metrics.

    python scripts/v2/run_steel.py prepare            # steel cache, metadata, splits (minutes, no GPU)
    python scripts/v2/run_steel.py models             # baselines, our models, cross-probe (GPU)
    python scripts/v2/run_steel.py zhan               # B4 with weak pairing (GPU, the longest step)
    python scripts/v2/run_steel.py report             # tables, reference bounds, prior-work metrics

Differences from the finger pipeline and the reasons are in v2/steel.py. Hyperparameters are the frozen finger ones;
nothing is tuned on the steel data. B5 is left out. Writes meta/steel/, splits/steel/ and results/v2/steel/.
"""
from __future__ import annotations

import sys

import numpy as np

from haptics.data.metadata import read_shared_pairs
from haptics.data.splits import fold_indices, load_split
from haptics.evaluation import summarize_rows
from haptics.v2.common import SEEN, SPLITS, UNSEEN, fmt, frozen_params, load_script, md_table, open_run, parser, selected_baselines, smoke_split, write_json, write_md
from haptics.v2.runner import run_group
from haptics.v2.steel import AI1F, AI1S, B4S, CROSS, I1S, M1F, M1S, ZhanWeak, prepare, steel_config, steel_context, weak_methods
from haptics.v2.tables import by_material, paired, with_holm, write_csv

GROUPS = ("baselines", "ours", "zhan")


class Steel:
    def __init__(self, run):
        self.run, self.cfg, self.sc = run, run.cfg, steel_config(run.cfg)
        if not (self.sc.splits_dir / f"{SEEN}.json").exists() or not self.sc.cache_file.exists():
            raise SystemExit("run `run_steel.py prepare` first")
        self.sel = selected_baselines(self.cfg)
        self.ctx, self.finger = steel_context(self.cfg, self.sc, self.sel["B0"].split("-", 1)[1], n_jobs=1 if run.smoke else -1)
        self.cnn, self.img = frozen_params(run.smoke)
        self.store, self.out = run.store / "steel", run.out / "steel"

    def split(self, name):
        s = load_split(self.sc.splits_dir / f"{name}.json")
        return smoke_split(s, load_split(self.sc.splits_dir / f"{UNSEEN}.json")) if self.run.smoke else s

    def factory(self, group):
        if group == "baselines":
            build, want = load_script("run_baselines").build_methods, set(self.sel.values())

            def make():
                keep, self.ctx.converted = self.ctx.converted, {k: self.ctx.converted.get(k) for k in ("freqshift", "carrier")}
                ms = [m for m in build(self.ctx) if m.name in want]
                self.ctx.converted = keep
                return ms
            return make, dict(variants=sorted(want))
        if group == "ours":
            return lambda: weak_methods([M1S, I1S, AI1S, CROSS], self.cnn, self.img), dict(cnn=self.cnn, img=self.img)
        kw = dict(epochs=1, decay_start=0, crops_per_pair=1) if self.run.smoke else {}
        return lambda: [ZhanWeak(**kw)], dict(zhan=kw)

    def run_both(self, group) -> dict[str, list[dict]]:
        make, settings = self.factory(group)
        rows, states = {}, None
        for name in SPLITS:
            rows[name], st = run_group(self.ctx, self.split(name), make, self.store, group, settings, states=states)
            states = states or st
        return rows

    def finger_reference(self) -> list[dict]:
        """M1 and audio+image with the same material-level training on the finger data (unseen split)."""
        return run_group(self.finger, self.run.split(UNSEEN), lambda: weak_methods([M1F, AI1F], self.cnn, self.img), self.store,
                         "finger_weak", dict(cnn=self.cnn, img=self.img), roles=("test",), save_waves=False)[0]


def report(st: Steel, features=None) -> None:
    from haptics.references import reference_lsd
    from haptics.stats import per_material_mean
    from haptics.v2.prior_report import run_prior_metrics
    ctx, seed = st.ctx, st.cfg.seed
    shared = read_shared_pairs(st.sc.shared_pairs_csv, "vibration")
    parts = {g: st.run_both(g) for g in GROUPS}                          # finished folds are only read
    b1, b2a, b3 = st.sel["B1"], st.sel["B2-A"], st.sel["B3"]
    order = [*(st.sel[k] for k in ("B0", "B1", "B2-A", "B2-I", "B2-AI", "B3")), B4S, M1S, I1S, AI1S, CROSS]
    result, md = {}, ["# Steel tooltip", "", "Generated file. Mean over materials, raw and shape LSD in dB, test recordings. Sound and vibration of the "
                      "steel tip are not aligned, so every model is trained at the material level.", ""]
    for name in SPLITS:
        rows = [r for g in GROUPS for r in parts[g][name]]
        write_csv(st.out / f"{name}_per_recording.csv", rows)
        split = st.split(name)
        folds = [f["fold"] for f in split["folds"]] if "folds" in split else [None]
        test = np.concatenate([fold_indices(ctx.table, split, f)["test"] for f in folds])
        r = reference_lsd(ctx.accel_db, ctx.table, shared, np.sort(test))
        refs = {k: float(np.nanmean(per_material_mean(r[k], ctx.table["material"][r["index"]])[1]))
                for k in ("ceiling_raw", "ceiling_shape", "floor_raw", "floor_shape")}
        s = summarize_rows(rows, refs)
        t = [x for x in rows if x["role"] == "test"]
        pair = lambda a, b: dict(a=a, b=b, **paired(by_material(t, a, "lsd_raw"), by_material(t, b, "lsd_raw"), seed))
        tests = with_holm([pair(M1S, b) for b in (b1, b2a, b3, B4S)] + [pair(AI1S, M1S), pair(I1S, b1), pair(CROSS, M1S), pair(CROSS, b1)])
        result[name] = dict(references=refs, methods=s, tests=tests)
        md += [f"## {name}", "", f"Bounds: another real recording of the material {refs['ceiling_raw']:.2f} dB raw / {refs['ceiling_shape']:.2f} shape; "
               f"wrong material {refs['floor_raw']:.2f} / {refs['floor_shape']:.2f}.", ""]
        md += md_table(["Method", "raw LSD ↓", "shape LSD ↓", "closed gap raw ↑", "level error ↓", "level bias", "top-5 ↑"],
                       [[m, fmt(x["lsd_raw"]["mean"]), fmt(x["lsd_shape"]["mean"]), f"{100 * x['closed_gap_raw']:.0f} %", fmt(x["rms_err_db"]["mean"]),
                         fmt(x["rms_err_db_signed"]["mean"], 2, True), f"{100 * x['top5']['mean']:.0f} %"] for m in order for x in [s[f"{m}|test"]]])
        md += ["", "Raw LSD, Wilcoxon over materials, Holm over the table:", ""]
        md += md_table(["A", "B", "A", "B", "A − B [95 % CI]", "p (Holm)"],
                       [[x["a"], x["b"], fmt(x["mean_a"]), fmt(x["mean_b"]), f"{fmt(x['mean_diff'], 2, True)} [{fmt(x['lo'], 2, True)}, {fmt(x['hi'], 2, True)}]",
                         f"{x['p_holm']:.2g}"] for x in tests])
        md.append("")
    # does the photo help more with a tool than with the finger? same training for both tips
    steel = [x for x in parts["ours"][UNSEEN] if x["role"] == "test"]
    finger = st.finger_reference()
    gain = {}
    for tip, rows, a, m in (("steel", steel, AI1S, M1S), ("finger", finger, AI1F, M1F)):
        x, y = by_material(rows, a, "lsd_raw"), by_material(rows, m, "lsd_raw")
        gain[tip] = {k: y[k] - x[k] for k in x}
    d = paired(gain["steel"], gain["finger"], seed)
    result["image_gain_steel_vs_finger"] = d
    md += ["## Does the photo help more with the steel tip than with the finger?", "",
           f"Gain from adding the photo (unseen materials, same material-level training): steel {fmt(d['mean_a'], 2, True)} dB, finger "
           f"{fmt(d['mean_b'], 2, True)} dB; difference {fmt(d['mean_diff'], 2, True)} dB, 95 % CI [{fmt(d['lo'], 2, True)}, {fmt(d['hi'], 2, True)}], "
           f"p = {d['p']:.2g} (exploratory).", "", "The cross-probe row (steel vibration from the finger's sound) shows whether one recording with the "
           "finger is enough to predict what the tool would feel."]
    write_json(st.out / "summary.json", result)
    write_md(st.out / "summary.md", md)
    run_prior_metrics(ctx, st.out / "prior_metrics", st.store, GROUPS, {s: st.split(s) for s in SPLITS}, shared, seed, ours=[M1S, AI1S], prior=[B4S],
                      b1=b1, title="Prior-work metrics, steel tooltip", smoke=st.run.smoke, features=features, order=order)


def main(argv=None, features=None) -> int:
    ap = parser(__doc__)
    ap.add_argument("mode", choices=("prepare", "models", "zhan", "report"))
    ap.add_argument("--force", action="store_true", help="prepare: rebuild the steel cache, metadata and splits")
    args = ap.parse_args(argv)
    run = open_run(args)
    if args.mode == "prepare":
        prepare(run.cfg, args.force)
        return 0
    st = Steel(run)
    if args.mode == "models":
        st.run_both("baselines")
        st.run_both("ours")
        st.finger_reference()
    elif args.mode == "zhan":
        st.run_both("zhan")
    else:
        report(st, features)
    return 0


if __name__ == "__main__":
    sys.exit(main())
