"""Part D: would more training materials help? Unseen-split error when training on 25 / 50 / 75 / 100 % of them.

    python scripts/v2/learning_curve.py [--draws 2]

Test and validation materials stay those of the frozen folds; hyperparameters are frozen. The 100 % point is the
committed run (M2, I1 and AI1 repeat exactly on the same machine). Subsets are nested and balanced over categories.
Writes results/v2/learning_curve/.
"""
from __future__ import annotations

import sys

from haptics.baselines import GlobalMean
from haptics.evaluation import read_rows
from haptics.v2.common import AI1, I1, M2, UNSEEN, COMMITTED, fmt, frozen_params, load_script, md_table, open_run, parser, write_json, write_md
from haptics.v2.derived_splits import learning_curve_split
from haptics.v2.runner import run_group
from haptics.v2.tables import by_material, mean_of, paired, write_csv

FRACTIONS = (0.25, 0.5, 0.75)
B1 = GlobalMean.name


def figure(table, methods, n_train, path):
    from haptics.v2.plotting import BASE, INK2, OURS, STYLE, plt, save, spread
    style = {B1: (BASE, "-", "o"), I1: (OURS, ":", "s"), M2: (OURS, "--", "D"), AI1: (OURS, "-", "o")}
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        for m in methods:
            c, ls, mk = style[m]
            y = [table[f][m]["mean"] for f in table]
            ax.plot([n_train[f] for f in table], y, color=c, ls=ls, marker=mk, ms=7, mec="white", mew=1.2)
        ends = [table[1.0][m]["mean"] for m in methods]
        lo, hi = ax.get_ylim()
        for m, y0, y1 in zip(methods, ends, spread(ends, 0.055 * (hi - lo))):
            ax.annotate(m, (n_train[1.0], y0), xytext=(n_train[1.0] + 0.035 * (n_train[1.0] - n_train[0.25]), y1), textcoords="data", va="center",
                        color=INK2, fontsize=9, annotation_clip=False)
        ax.set_xticks([n_train[f] for f in table], [f"{n_train[f]:.0f}\n({100 * f:.0f} %)" for f in table])
        ax.set_xlabel("training materials per fold")
        ax.set_ylabel("raw LSD on unseen materials (dB)")
        ax.set_title("Error against the number of training materials")
        ax.grid(axis="x", visible=False)
        save(fig, path)


def main(argv=None) -> int:
    ap = parser(__doc__)
    ap.add_argument("--draws", type=int, default=2, help="random subsets per fraction")
    args = ap.parse_args(argv)
    run = open_run(args)
    from haptics.context import load_context
    ctx = load_context(run.cfg, images=True)
    cnn, img = frozen_params(run.smoke)
    audio, image = load_script("run_audio_models").build, load_script("run_image_models").build
    split, draws = run.split(UNSEEN), 1 if run.smoke else args.draws
    factory = lambda: [GlobalMean(), *audio(["M3"], cnn), *image(["I1", "AI1"], cnn, img)]
    rows, sizes = {}, {1.0: [len(f["train_materials"]) for f in split["folds"]]}
    for f in FRACTIONS:
        for d in range(draws):
            sub = learning_curve_split(ctx.table, split, f, run.cfg.seed + d)
            r, _ = run_group(ctx, sub, factory, run.store, "learning_curve", dict(cnn=cnn, img=img), roles=("test",),
                             label=f"train{int(100 * f):03d}_draw{d}", save_waves=False)
            rows.setdefault(f, []).extend(r)
            sizes.setdefault(f, []).extend(len(x["train_materials"]) for x in sub["folds"])
    methods = [B1, I1, M2, AI1]
    test = {m for f in split["folds"] for m in f["test_materials"]}
    rows[1.0] = [r for m in methods for r in read_rows(run.cfg.results_dir / COMMITTED.get(m, "baselines") / f"{UNSEEN}_per_recording.csv")
                 if r["method"] == m and r["role"] == "test" and r["material"] in test]
    fr = [*FRACTIONS, 1.0]
    pm = {f: {m: by_material(rows[f], m, "lsd_raw") for m in methods} for f in fr}
    table = {f: {m: dict(mean=mean_of(pm[f][m])) for m in methods} for f in fr}
    n_train = {f: sum(sizes[f]) / len(sizes[f]) for f in fr}
    last = {m: paired(pm[0.75][m], pm[1.0][m], run.cfg.seed) for m in methods}
    out = run.out / "learning_curve"
    write_csv(out / "per_recording.csv", [dict(fraction=f, **r) for f in fr for r in rows[f]])
    write_json(out / "summary.json", dict(n_train=n_train, draws=draws, mean_lsd_raw=table, gain_75_to_100=last))
    md = ["# Learning curve (unseen materials, raw LSD in dB)", "", f"Generated file. {draws} random nested subsets per fraction; the 100 % column is the "
          "committed run.", ""]
    md += md_table(["Method", *(f"{100 * f:.0f} % ({n_train[f]:.0f} materials)" for f in fr), "gain from 75 to 100 % [95 % CI]"],
                   [[m, *(fmt(table[f][m]["mean"]) for f in fr),
                     f"{fmt(last[m]['mean_diff'], 2, True)} [{fmt(last[m]['lo'], 2, True)}, {fmt(last[m]['hi'], 2, True)}]"] for m in methods])
    md += ["", "A gain whose interval lies above 0 means the error was still falling when all materials were used, so more materials "
           "would be expected to help. An interval that includes 0 leaves that open."]
    write_md(out / "summary.md", md)
    figure(table, methods, n_train, out / "learning_curve")
    return 0


if __name__ == "__main__":
    sys.exit(main())
