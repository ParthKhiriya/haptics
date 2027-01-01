"""Statistics and the short summary of the round-3 test run and of the exam on new materials."""
from __future__ import annotations

import csv
from pathlib import Path

from haptics.config import git_hash
from haptics.v2.common import SEEN, UNSEEN, fmt, md_table, write_json, write_md
from haptics.v2.tables import by_material, mean_of, paired, with_holm
from haptics.v3.final import final_rows, names

SHOW = (("lsd_raw", "raw LSD ↓", 2), ("lsd_shape", "shape LSD ↓", 2), ("lms_rmse", "spectrogram RMSE ↓", 3), ("lms_ssim", "spectrogram SSIM ↑", 3),
        ("env_r", "correlation over time ↑", 2), ("env_sd_err", "fluctuation error ↓", 2))
SECONDARY = ("lsd_shape", "lms_rmse", "lms_ssim", "env_r", "env_sd_err")


def read_scores(out: Path, labels) -> dict[str, list[dict]]:
    """The per-recording files written by v2/prior_report.py."""
    res = {}
    for s in labels:
        with open(out / f"{s}_per_recording.csv", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            for k, v in r.items():
                if k not in ("method", "split", "material", "rec_id"):
                    r[k] = float(v) if v not in ("", None) else float("nan")
        res[s] = rows
    return res


def without(rows: list[dict], material: str | None) -> list[dict]:
    return rows if material is None else [r for r in rows if r["material"] != material]


def family(rows, pairs, metric, seed) -> list[dict]:
    return with_holm([dict(metric=metric, a=a, b=b, **paired(by_material(rows, a, metric), by_material(rows, b, metric), seed)) for a, b in pairs])


def test_table(tests: list[dict]) -> list[str]:
    return md_table(["Comparison", "Metric", "materials", "first", "second", "difference [95 % CI]", "p (Holm)"],
                    [[f"{t['a']} vs {t['b']}", t["metric"], t["n"], fmt(t["mean_a"], 3), fmt(t["mean_b"], 3),
                      f"{t['mean_diff']:+.3f} [{t['lo']:+.3f}, {t['hi']:+.3f}]", f"{t['p_holm']:.2g}"] for t in tests])


def score_table(rows, methods) -> list[str]:
    have = {r["method"] for r in rows}
    return md_table(["Method", *(h for _, h, _ in SHOW)],
                    [[m, *(fmt(mean_of(by_material(rows, m, k)), d) for k, _, d in SHOW)] for m in methods if m in have])


def summarise(scores: dict[str, list[dict]], choice: dict, out: Path, seed: int, tar: str, old: dict, res: dict) -> dict:
    final, sound = final_rows(choice)
    n, u = names(choice), scores[UNSEEN]
    b4 = (old["B4"], "S-B4")
    main = family(u, [(final, b) for b in b4], "lsd_raw", seed)
    like = family(u, [(sound, b) for b in b4], "lsd_raw", seed)
    no_tar = family(without(u, tar), [(final, b) for b in b4], "lsd_raw", seed)
    second = [t for m in SECONDARY for t in family(u, [(a, b) for a in dict.fromkeys((final, sound)) for b in b4], m, seed)]
    steps = list(dict.fromkeys([old["AI1"], "S-AI1", f"S-{n['photo']}", final]))
    ablation = family(u, list(zip(steps[1:], steps[:-1])), "lsd_raw", seed)
    seen = family(scores[SEEN], [(final, b) for b in b4], "lsd_raw", seed) if SEEN in scores else []
    rows = ["REF-ceiling", "S-B1", old["B4"], "S-B4", old["M2"], "S-M2", old["AI1"], "S-AI1", "S-K-sound", "S-K", f"S-{n['sound']}", sound, f"S-{n['photo']}", final, f"N-{final[2:]}"]
    rows = list(dict.fromkeys(rows))
    kid = {m: res[UNSEEN]["distribution"][m]["kid"] for m in rows if res[UNSEEN]["distribution"] and m in res[UNSEEN]["distribution"]}
    md = ["# Round 3: test run", "", "Generated file. Post hoc: S1-S3 do not change. S- = played with the sound as carrier, N- = exact spectrum with noise,",
          f"+K = averaged with the kernel model. Final model: **{final}**; sound only: **{sound}**.", "",
          "## Unseen materials (184, 5 folds)", "", *score_table(u, rows), "",
          "KID x 1000 (realism of the whole set, lower is better): " + ", ".join(f"{k} {v:.0f}" for k, v in kid.items()), "",
          "## Main question: final model against Zhan, raw LSD", "", *test_table(main), "", f"Without {tar} (probably mislabelled):", "", *test_table(no_tar), "",
          "## Like for like: sound only against Zhan, raw LSD", "", *test_table(like), "",
          "## What each step adds (raw LSD)", "", *test_table(ablation), "", "## Secondary metrics (Holm within each metric)", "", *test_table(second), ""]
    if seen:
        md += ["## Seen materials (53)", "", *score_table(scores[SEEN], rows), "", *test_table(seen), ""]
    obj = dict(commit=git_hash(), choice=choice, final=final, sound=sound, main=main, main_without_tar=no_tar, like_for_like=like, ablation=ablation, secondary=second, seen=seen, kid=kid,
               means={s: {m: {k: mean_of(by_material(r, m, k)) for k, _, _ in SHOW} for m in rows} for s, r in scores.items()})
    write_json(out / "round3.json", obj)
    write_md(out / "round3.md", md)
    return obj
