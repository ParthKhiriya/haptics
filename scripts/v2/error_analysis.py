"""Candidate I0 of the plan: where do the frozen models fail, and what could predict it? (no training, about a minute)

    python scripts/v2/error_analysis.py

Descriptive tables use the test folds. Everything that could guide a *choice* (which cue explains the level error) uses
the validation materials only. Writes results/v2/error_analysis/.
"""
from __future__ import annotations

import sys

import numpy as np
from scipy.stats import spearmanr

from haptics.baselines import band_level_db
from haptics.context import load_context
from haptics.data.metadata import distinct_indices
from haptics.evaluation import read_rows
from haptics.v2.common import AI1, B4, M2, UNSEEN, COMMITTED, fmt, md_table, open_run, parser, write_json, write_md
from haptics.v2.tables import by_material, write_csv


def figure(level, err, path):
    from haptics.v2.plotting import INK2, OURS, STYLE, plt, save
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7, 4.4))
        m = sorted(err)
        x, y = np.array([level[k] for k in m]), np.array([err[k] for k in m])
        ax.axhline(0, color=INK2, lw=1.2)
        ax.scatter(x, y, s=34, color=OURS, alpha=0.75, edgecolor="white", linewidth=0.8)
        ax.set_xlabel("vibration level of the material (dB)")
        ax.set_ylabel("level error of M2 (dB, predicted − real)")
        ax.set_title("Quiet materials are overestimated, loud ones underestimated" if spearmanr(x, y)[0] < -0.2 else "Level error by material")
        save(fig, path)


def main(argv=None) -> int:
    run = open_run(parser(__doc__).parse_args(argv))
    ctx = load_context(run.cfg)
    t, idx = ctx.table, distinct_indices(ctx.table)
    names = dict(zip(t["material"].tolist(), t["name_en"].tolist()))
    vib, snd = band_level_db(ctx.data.accel), 10 * np.log10(np.mean(ctx.data.sound.astype(float) ** 2, axis=1) + 1e-20)
    mean = lambda v: {m: float(v[idx[t["material"][idx] == m]].mean()) for m in sorted(set(t["material"].tolist()))}
    level, sound = mean(vib), mean(snd)
    methods = (M2, AI1, B4)
    rows = [r for m in methods for r in read_rows(run.cfg.results_dir / COMMITTED[m] / f"{UNSEEN}_per_recording.csv") if r["method"] == m]
    test, val = ([r for r in rows if r["role"] == x] for x in ("test", "val"))
    pm = {m: {k: by_material(test, m, k) for k in ("lsd_raw", "lsd_shape", "rms_err_db", "rms_err_db_signed")} for m in methods}
    mats = sorted(pm[M2]["lsd_raw"])
    vec = lambda d: np.array([d[m] for m in mats])
    res = {}
    e = np.sort(vec(pm[M2]["rms_err_db"]))[::-1]
    res["share_of_level_error_in_worst_20_percent"] = float(e[:max(1, len(e) // 5)].sum() / e.sum())
    res["raw_vs_level_error_r"] = {m: float(np.corrcoef(vec(pm[m]["lsd_raw"]), vec(pm[m]["rms_err_db"]))[0, 1]) for m in methods}
    res["level_error_M2_vs_B4_r"] = float(np.corrcoef(vec(pm[M2]["rms_err_db_signed"]), vec(pm[B4]["rms_err_db_signed"]))[0, 1])
    res["level_error_vs_real_level_rho"] = {m: float(spearmanr(vec(level), vec(pm[m]["rms_err_db_signed"]))[0]) for m in methods}
    res["sound_level_vs_vibration_level_rho"] = float(spearmanr(vec(sound), vec(level))[0])
    cues = {"sound level": sound}                                    # known before the vibration is recorded
    tap_file = run.feat / "tap_sounds.npz"
    if tap_file.exists():
        from haptics.v2.tap import tap_matrix
        every = sorted(level)
        x = tap_matrix(tap_file, every)
        for name, v in (("tap: impact level", x[:, :64].mean(1)), ("tap: late level", x[:, 128:192].mean(1)), ("tap: decay", x[:, 192:].mean(1)),
                        ("tap: high minus low bands", x[:, 32:64].mean(1) - x[:, :32].mean(1))):
            cues[name] = dict(zip(every, v.tolist()))
    ev = by_material(val, M2, "rms_err_db_signed")
    vm = [m for m in sorted(ev) if m in cues["sound level"]]
    res["cue_vs_M2_level_error_validation"] = {}
    for c, d in cues.items():
        r = spearmanr([d[m] for m in vm if m in d], [ev[m] for m in vm if m in d])
        res["cue_vs_M2_level_error_validation"][c] = dict(rho=float(r[0]), p=float(r[1]), n=sum(m in d for m in vm))

    out = run.out / "error_analysis"
    cat = {}
    for m in mats:
        cat.setdefault(m.split("_")[0], []).append(m)
    md = ["# Error analysis of the frozen models (unseen materials)", "", "Generated file. Descriptive; test folds unless stated.", "",
          "## By category", ""]
    md += md_table(["Category", "materials", *(f"{m.split('-')[0]} raw LSD" for m in methods), *(f"{m.split('-')[0]} level bias" for m in methods)],
                   [[c, len(ms), *(fmt(np.mean([pm[m]["lsd_raw"][k] for k in ms])) for m in methods),
                     *(fmt(np.mean([pm[m]["rms_err_db_signed"][k] for k in ms]), 2, True) for m in methods)] for c, ms in sorted(cat.items())])
    md += ["", "## Fifteen worst materials of M2", ""]
    worst = sorted(mats, key=lambda k: -pm[M2]["lsd_raw"][k])[:15]
    md += md_table(["Material", "Name", "real level (dB)", "M2 raw", "M2 level bias", "AI1 raw", "B4 raw"],
                   [[k, names[k], fmt(level[k], 1), fmt(pm[M2]["lsd_raw"][k]), fmt(pm[M2]["rms_err_db_signed"][k], 1, True), fmt(pm[AI1]["lsd_raw"][k]),
                     fmt(pm[B4]["lsd_raw"][k])] for k in worst])
    md += ["", "## What the error is made of", "",
           f"- The worst 20 % of the materials hold {100 * res['share_of_level_error_in_worst_20_percent']:.0f} % of M2's level error.",
           f"- Raw LSD and level error go together across materials: r = {res['raw_vs_level_error_r'][M2]:.2f} (M2), {res['raw_vs_level_error_r'][B4]:.2f} (B4).",
           f"- M2 and B4 miss the level in the same direction on the same materials: r = {res['level_error_M2_vs_B4_r']:.2f}.",
           f"- Level error against the real level: rho = {res['level_error_vs_real_level_rho'][M2]:.2f} (negative = predictions pulled to the average).",
           f"- Sound level against vibration level over materials: rho = {res['sound_level_vs_vibration_level_rho']:.2f}.", "",
           "## Which cue is related to M2's level error? (validation materials only)", ""]
    md += md_table(["Cue", "Spearman rho", "p (uncorrected)", "materials"],
                   [[c, fmt(d["rho"], 2, True), f"{d['p']:.2g}", d["n"]] for c, d in res["cue_vs_M2_level_error_validation"].items()])
    if not tap_file.exists():
        md += ["", "Tap cues are missing: run scripts/v2/prepare_tap.py, then this script again."]
    write_csv(out / "per_material.csv", [dict(material=k, name=names[k], vibration_level_db=level[k], sound_level_db=sound[k],
                                              **{f"{m.split('-')[0]}_{q}": pm[m][q][k] for m in methods for q in pm[m]}) for k in mats])
    write_json(out / "summary.json", res)
    write_md(out / "summary.md", md)
    figure(level, pm[M2]["rms_err_db_signed"], out / "level_error")
    return 0


if __name__ == "__main__":
    sys.exit(main())
