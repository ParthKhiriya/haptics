"""S1 / S2 report for the audio task (docs/06 §5 with the Day 2b and Day 3 amendments).

    python scripts/s1_report.py

Reads the per-recording scores written by run_baselines.py, run_audio_models.py and run_b4_zhan.py.
* S1: the main audio model (chosen on validation, results/audio_models/summary.json) vs the selected
  B0, B1, B2-A, B3 and B4 on test raw LSD; paired two-sided Wilcoxon over materials, Holm over the five.
  Shape LSD is reported the same way as secondary.
* S2 and the two closed-gap scales: ceiling (frozen) and B1 -> oracle material mean (post hoc).
Writes results/s1_audio.json and results/s1_audio.md.
"""
from __future__ import annotations

import json
import sys

from haptics.config import load_config
from haptics.evaluation import compare, read_rows, summarize_rows

SPLIT = "unseen_material_5fold"


def main():
    cfg = load_config()
    r = cfg.results_dir
    base = json.loads((r / "baselines" / "summary.json").read_text(encoding="utf-8"))
    audio = json.loads((r / "audio_models" / "summary.json").read_text(encoding="utf-8"))
    refs_all = json.loads((r / "reference_bounds.json").read_text(encoding="utf-8"))["pooled"]
    refs = {k: v["mean"] for k, v in refs_all.items()}
    sel = base["selected_variants"]
    main_model = audio["main_model"]
    others = [sel["B0"], sel["B1-global-mean"], sel["B2-A"], sel["B3"], "B4-zhan"]

    rows = (read_rows(r / "audio_models" / f"{SPLIT}_per_recording.csv")
            + read_rows(r / "baselines" / f"{SPLIT}_per_recording.csv")
            + read_rows(r / "b4_zhan" / f"{SPLIT}_per_recording.csv"))
    rows = [x for x in rows if x["method"] in [main_model, *others] and x["role"] == "test"]
    summary = summarize_rows(rows, refs)

    def oracle_gap(v, kind):
        b1 = summary[f"{sel['B1-global-mean']}|test"][f"lsd_{kind}"]["mean"]
        return (b1 - v) / (b1 - refs[f"oracle_{kind}"])

    table = []
    for m in [*others, main_model]:
        s = summary[f"{m}|test"]
        table.append(dict(method=m, lsd_raw=s["lsd_raw"]["mean"], lsd_raw_median=s["lsd_raw"]["median"],
                          lsd_shape=s["lsd_shape"]["mean"], lsd_raw_spec=s["lsd_raw_spec"]["mean"],
                          level_err=s["rms_err_db"]["mean"], gap_ceiling_raw=s["closed_gap_raw"],
                          gap_oracle_raw=oracle_gap(s["lsd_raw"]["mean"], "raw"), fold_sd=s["lsd_raw"]["fold_sd"]))
    s1 = compare(rows, [(main_model, o) for o in others], metric="lsd_raw")
    s1_shape = compare(rows, [(main_model, o) for o in others], metric="lsd_shape")
    passed = all(t["p_holm"] < 0.05 and t["mean_a"] < t["mean_b"] for t in s1)
    s2 = summary[f"{main_model}|test"]["closed_gap_raw"] >= 0.60

    md = ["# S1 / S2: audio → vibration, unseen materials (test folds, 184 materials)", "",
          f"References: ceiling {refs['ceiling_raw']:.2f} / floor {refs['floor_raw']:.2f} / oracle material mean "
          f"{refs['oracle_raw']:.2f} dB raw.", "",
          "| Method | LSD raw mean (median) | LSD shape | spectrum only | level err | closed gap: ceiling / oracle | fold SD |",
          "|---|---|---|---|---|---|---|"]
    for t in table:
        md.append(f"| {t['method']} | {t['lsd_raw']:.2f} ({t['lsd_raw_median']:.2f}) | {t['lsd_shape']:.2f} | "
                  f"{t['lsd_raw_spec']:.2f} | {t['level_err']:.2f} | {100 * t['gap_ceiling_raw']:.0f} % / "
                  f"{100 * t['gap_oracle_raw']:.0f} % | {t['fold_sd']:.2f} |")
    md += ["", f"**S1 ({'met' if passed else 'NOT met'})**: {main_model} vs each baseline, raw LSD, Wilcoxon, Holm over five:", ""]
    md += [f"- vs {t['b']}: {t['mean_a']:.2f} vs {t['mean_b']:.2f} dB, p_holm = {t['p_holm']:.2g}, "
           f"rank-biserial r = {t['rank_biserial']:+.2f}" for t in s1]
    md += ["", "Shape LSD (secondary):", ""]
    md += [f"- vs {t['b']}: {t['mean_a']:.2f} vs {t['mean_b']:.2f} dB, p_holm = {t['p_holm']:.2g}" for t in s1_shape]
    md += ["", f"**S2 ({'met' if s2 else 'NOT met'})**: closed gap to the ceiling "
           f"{100 * summary[f'{main_model}|test']['closed_gap_raw']:.0f} % (target ≥ 60 %).", ""]
    (r / "s1_audio.md").write_text("\n".join(md), encoding="utf-8")
    (r / "s1_audio.json").write_text(json.dumps(dict(main_model=main_model, table=table, s1=s1, s1_shape=s1_shape,
                                                     s1_met=passed, s2_met=s2, references=refs), indent=1),
                                     encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    sys.exit(main())
