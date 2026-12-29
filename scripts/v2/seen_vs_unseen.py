"""Part D (supervisor point 3): seen vs unseen materials, compared on the same materials and recordings.

    python scripts/v2/seen_vs_unseen.py

Reads only the committed per-recording scores of the frozen runs: no training, no GPU (seconds). The two published
columns (unseen: 184 materials, seen: 53) average different materials. Here every method is compared on the 53
materials of the seen split and on exactly the recordings that were tested in both splits.

gap = LSD(unseen) - LSD(seen) per material; 95 % bootstrap CI and Wilcoxon over materials, Holm over the methods.
Caveat, printed with the table: in the seen split the models also train on more materials (all 184 instead of about
125). B1 ignores its input, so B1's gap shows the size of this effect; "beyond B1" subtracts it per material.
Writes results/v2/seen_vs_unseen/.
"""
from __future__ import annotations

import sys

import numpy as np

from haptics.data.metadata import read_recordings_table, read_shared_pairs
from haptics.evaluation import read_rows
from haptics.v2.common import (AI1, B4, B5, I1, M2, SEEN, UNSEEN, COMMITTED, fmt, md_table, open_run, parser,
                               selected_baselines, write_json, write_md)
from haptics.v2.tables import by_material, paired, with_holm, write_csv


def figure(res, refs, path):
    from haptics.v2.plotting import INK2, STYLE, plt, role, save
    with plt.rc_context(STYLE):
        rows = sorted(res, key=lambda r: r["mean_b"])                 # best seen score on top
        fig, ax = plt.subplots(figsize=(8.2, 0.42 * len(rows) + 1.7))
        for y, r in enumerate(rows):
            c = role(r["method"])
            ax.plot([r["mean_b"], r["mean_a"]], [y, y], color=c, lw=2, zorder=2)
            ax.scatter(r["mean_b"], y, s=62, facecolor="white", edgecolor=c, linewidth=2, zorder=3)
            ax.scatter(r["mean_a"], y, s=62, facecolor=c, edgecolor="white", linewidth=1.2, zorder=3)
            ax.annotate(f"+{r['mean_diff']:.2f} dB" if r["mean_diff"] >= 0 else f"{r['mean_diff']:.2f} dB",
                        (max(r["mean_a"], r["mean_b"]), y), xytext=(9, 0), textcoords="offset points", va="center",
                        color=INK2, fontsize=9)
        if refs:
            ax.axvline(refs["ceiling_raw"], color=INK2, lw=1.2, ls=(0, (4, 3)), zorder=1)
            ax.annotate("another real recording\nof the same material", (refs["ceiling_raw"], len(rows) - 0.45), xytext=(-5, 0),
                        textcoords="offset points", fontsize=8.5, color=INK2, va="top", ha="right")
        ax.scatter([], [], s=62, facecolor="white", edgecolor=INK2, linewidth=2, label="material seen in training")
        ax.scatter([], [], s=62, facecolor=INK2, edgecolor="white", label="material unseen")
        ax.set_yticks(range(len(rows)), [r["method"] for r in rows])
        ax.set_ylim(len(rows) - 0.4, -0.6)
        ax.set_xlim(left=min(r["mean_b"] for r in rows) - 1.4, right=max(r["mean_a"] for r in rows) + 0.9)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("raw LSD (dB), lower is better")
        ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2)
        ax.set_title(f"Seen vs unseen on the same {rows[0]['n']} materials", pad=30)
        save(fig, path)


def main(argv=None) -> int:
    run = open_run(parser(__doc__).parse_args(argv))
    cfg = run.cfg
    sel = selected_baselines(cfg)
    methods = [*(sel[k] for k in ("B0", "B1", "B2-A", "B2-I", "B2-AI", "B3")), B4, B5, M2, I1, AI1]
    rows = {}
    for s in (UNSEEN, SEEN):
        rows[s] = [r for folder in dict.fromkeys(COMMITTED.get(m, "baselines") for m in methods)
                   for r in read_rows(cfg.results_dir / folder / f"{s}_per_recording.csv")
                   if r["role"] == "test" and r["method"] in methods]
    recs = {r["rec_id"] for r in rows[SEEN]} & {r["rec_id"] for r in rows[UNSEEN]}
    out, res, per_mat = run.out / "seen_vs_unseen", {}, []
    for metric in ("lsd_raw", "lsd_shape", "rms_err_db"):
        b1 = {s: by_material(rows[s], sel["B1"], metric, recs) for s in rows}
        tests = []
        for m in methods:
            u, s = (by_material(rows[x], m, metric, recs) for x in (UNSEEN, SEEN))
            t = dict(method=m, metric=metric, **paired(u, s, cfg.seed))
            extra = paired({k: u[k] - s[k] for k in u}, {k: b1[UNSEEN][k] - b1[SEEN][k] for k in u}, cfg.seed)
            t.update(beyond_b1=extra["mean_diff"], beyond_b1_lo=extra["lo"], beyond_b1_hi=extra["hi"])
            tests.append(t)
            if metric == "lsd_raw":
                per_mat += [dict(material=k, method=m, unseen=u[k], seen=s[k], gap=u[k] - s[k]) for k in sorted(u)]
        res[metric] = with_holm(tests)

    refs = None
    if cfg.cache_file.exists():                                       # bounds on the same recordings
        from haptics.context import load_context
        from haptics.references import reference_lsd
        from haptics.stats import per_material_mean
        ctx = load_context(cfg)
        idx = np.flatnonzero(np.isin(ctx.table["rec_id"], sorted(recs)))
        r = reference_lsd(ctx.accel_db, ctx.table, read_shared_pairs(cfg.shared_pairs_csv, "vibration"), idx)
        refs = {k: float(np.nanmean(per_material_mean(r[k], ctx.table["material"][r["index"]])[1]))
                for k in ("ceiling_raw", "floor_raw", "ceiling_shape", "floor_shape")}

    names = dict(zip(*(read_recordings_table(cfg.recordings_csv)[c].tolist() for c in ("material", "name_en"))))
    md = ["# Seen vs unseen materials on the same recordings", "",
          f"Generated file. {res['lsd_raw'][0]['n']} materials, {len(recs)} distinct recordings, each tested in both splits. "
          "gap = unseen − seen.", ""]
    if refs:
        md += [f"Bounds on these recordings, raw LSD: another real recording {refs['ceiling_raw']:.2f} dB, wrong material "
               f"{refs['floor_raw']:.2f} dB.", ""]
    for metric, title in (("lsd_raw", "Raw LSD (primary)"), ("lsd_shape", "Shape LSD"), ("rms_err_db", "Level error")):
        md += [f"## {title}, dB", ""]
        md += md_table(["Method", "unseen", "seen", "gap [95 % CI]", "p (Holm)", "gap beyond B1 [95 % CI]"],
                       [[t["method"], fmt(t["mean_a"]), fmt(t["mean_b"]), f"{fmt(t['mean_diff'], 2, True)} [{fmt(t['lo'], 2, True)}, {fmt(t['hi'], 2, True)}]",
                         f"{t['p_holm']:.2g}", f"{fmt(t['beyond_b1'], 2, True)} [{fmt(t['beyond_b1_lo'], 2, True)}, {fmt(t['beyond_b1_hi'], 2, True)}]"]
                        for t in res[metric]])
        md.append("")
    md += ["Caveat: with the seen split the models also train on more materials (all 184 instead of about 125 per fold). B1 ignores "
           "its input, so its gap is the size of that effect; the last column removes it.", "", "## Materials that gain most from being seen (M2)", ""]
    top = sorted((r for r in per_mat if r["method"] == M2), key=lambda r: -r["gap"])[:10]
    md += md_table(["Material", "Name", "unseen", "seen", "gap"], [[r["material"], names[r["material"]], fmt(r["unseen"]), fmt(r["seen"]),
                                                                   fmt(r["gap"], 2, True)] for r in top])
    write_csv(out / "per_material.csv", per_mat)
    write_json(out / "summary.json", dict(references=refs, tests=res, n_recordings=len(recs)))
    write_md(out / "summary.md", md)
    if res["lsd_raw"][0]["n"] < 2:
        print("fewer than two shared materials: no figure")
        return 0
    figure([t for t in res["lsd_raw"] if t["method"] != sel["B0"]], refs, out / "seen_vs_unseen")   # B0: 21 dB, off the scale
    return 0


if __name__ == "__main__":
    sys.exit(main())
