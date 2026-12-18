"""The paper's main table (docs/06 §4) and the prior-work questions of docs/06 §3, unseen-material test folds.

    python scripts/main_table.py

Reads every per-recording result file (baselines, audio models, B4, B5, image models). Writes
results/main_table.{md,json}:
* references (floor, ceiling, oracle material mean), B0-B5 and our audio / image / audio + image models:
  raw and shape LSD (mean and median over materials), closed gap to the ceiling, level error;
* docs/06 §3 "does fusion beat the best single-modality prior work?": AI1 vs B4 and AI1 vs B5,
  test raw LSD, paired two-sided Wilcoxon over materials, Holm over the two (shape LSD as secondary);
* exploratory: our image-only model vs B5 (both image -> vibration), and B5 vs the global mean B1.
"""
from __future__ import annotations

import json
import sys

from haptics.config import git_hash, load_config
from haptics.evaluation import compare, read_rows, summarize_rows

SPLIT = "unseen_material_5fold"
SOURCES = ("baselines", "audio_models", "b4_zhan", "b5_cai", "image_models")
OURS = {"audio": "M2-cnn-segments-paired", "image": "I1-cnn-image", "audio + image": "AI1-cnn-audio+image"}


def main():
    cfg = load_config()
    r = cfg.results_dir
    base = json.loads((r / "baselines" / "summary.json").read_text(encoding="utf-8"))
    refs = {k: v["mean"] for k, v in json.loads((r / "reference_bounds.json").read_text(encoding="utf-8"))["pooled"].items()}
    sel = base["selected_variants"]
    rows_ = [("B0 rule-based", sel["B0"]), ("B1 global mean", sel["B1-global-mean"]),
             ("B2-A audio retrieval", sel["B2-A"]), ("B2-I image retrieval", sel["B2-I"]),
             ("B2-AI audio + image retrieval", sel["B2-AI"]), ("B3 neighbour average (audio)", sel["B3"]),
             ("B4 Zhan 2024, audio (re-impl.)", "B4-zhan"), ("B5 Cai 2021, image (re-impl.)", "B5-cai"),
             *[(f"**Ours: {k}**", v) for k, v in OURS.items()]]
    wanted = {m for _, m in rows_}
    rows = [x for src in SOURCES for x in read_rows(r / src / f"{SPLIT}_per_recording.csv")
            if x["method"] in wanted and x["role"] == "test"]
    summary = summarize_rows(rows, refs)

    md = ["# Main table: unseen materials, test folds (184 materials, 5 folds)", "",
          f"git {git_hash()}. Mean (median) over materials; lower LSD is better. Closed gap: floor = 0 %, ceiling = 100 %.", "",
          "| Method | LSD raw | LSD shape | closed gap raw | level err dB |", "|---|---|---|---|---|",
          f"| Floor (other material) | {refs['floor_raw']:.2f} | {refs['floor_shape']:.2f} | 0 % | — |"]
    table = []
    for label, m in rows_:
        s = summary[f"{m}|test"]
        table.append(dict(label=label, method=m, lsd_raw=s["lsd_raw"]["mean"], lsd_raw_median=s["lsd_raw"]["median"],
                          lsd_shape=s["lsd_shape"]["mean"], gap_raw=s["closed_gap_raw"], level_err=s["rms_err_db"]["mean"]))
        md.append(f"| {label} | {s['lsd_raw']['mean']:.2f} ({s['lsd_raw']['median']:.2f}) | {s['lsd_shape']['mean']:.2f} | "
                  f"{100 * s['closed_gap_raw']:.0f} % | {s['rms_err_db']['mean']:.2f} |")
    md += [f"| Oracle material mean (post hoc) | {refs['oracle_raw']:.2f} | {refs['oracle_shape']:.2f} | — | — |",
           f"| Ceiling (same material, other recording) | {refs['ceiling_raw']:.2f} | {refs['ceiling_shape']:.2f} | 100 % | — |", ""]

    fusion = compare(rows, [(OURS["audio + image"], "B4-zhan"), (OURS["audio + image"], "B5-cai")])
    fusion_shape = compare(rows, [(OURS["audio + image"], "B4-zhan"), (OURS["audio + image"], "B5-cai")], metric="lsd_shape")
    image = compare(rows, [(OURS["image"], "B5-cai"), ("B5-cai", sel["B1-global-mean"])])
    image_shape = compare(rows, [(OURS["image"], "B5-cai"), ("B5-cai", sel["B1-global-mean"])], metric="lsd_shape")
    md += ["**Does fusion beat the best single-modality prior work?** (docs/06 §3; raw LSD, Wilcoxon, Holm over the two)", ""]
    md += [f"- {x['a']} vs {x['b']}: {x['mean_a']:.2f} vs {x['mean_b']:.2f} dB, p_holm = {x['p_holm']:.2g}, "
           f"r = {x['rank_biserial']:+.2f} (shape: {y['mean_a']:.2f} vs {y['mean_b']:.2f}, p_holm = {y['p_holm']:.2g})"
           for x, y in zip(fusion, fusion_shape)]
    md += ["", "Exploratory (no correction), image -> vibration:", ""]
    md += [f"- {x['a']} vs {x['b']}: {x['mean_a']:.2f} vs {x['mean_b']:.2f} dB, p = {x['p']:.2g}, r = {x['rank_biserial']:+.2f} "
           f"(shape: {y['mean_a']:.2f} vs {y['mean_b']:.2f}, p = {y['p']:.2g})"
           for x, y in zip(image, image_shape)]
    (r / "main_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (r / "main_table.json").write_text(json.dumps(dict(git=git_hash(), references=refs, table=table, fusion=fusion,
                                                       fusion_shape=fusion_shape, image_exploratory=image,
                                                       image_exploratory_shape=image_shape), indent=1),
                                       encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    sys.exit(main())
