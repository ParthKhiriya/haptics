"""Baselines B0, B1, B2 on both frozen splits (docs/06 §3-4).

    python scripts/run_baselines.py

Input-only transforms are computed once and cached in cache/ (git-ignored):
  cache/features/logmel_stats.npy      hand-crafted audio embedding (features.py)
  cache/b0_<converter>.npy             rule-based conversions (baselines.py), unscaled
Pretrained embeddings, if present, are picked up from cache/embeddings/<name>.npy (one row per
recording): names starting with "audio_" give a B2-A variant, "image_" a B2-I variant, and every
audio x image pair a B2-AI variant.

Selection rule (fixed before looking at test numbers): where a baseline has several variants (B0:
freqshift / carrier; B2-A, B2-I, B2-AI: one per embedding), the variant with the lower mean
**validation** raw LSD on the unseen-material folds is the one used in S1. All variants are reported.

Writes results/baselines/: <split>_per_recording.csv, summary.json, summary.md.
"""
from __future__ import annotations

import json
import sys
import time
from itertools import product

import numpy as np
from joblib import Parallel, delayed

from haptics.baselines import CONVERTERS, Context, GlobalMean, NeighbourLevel, Retrieval, RuleBased
from haptics.config import load_config
from haptics.data.lmt184 import load_cache
from haptics.data.metadata import read_recordings_table, read_shared_pairs
from haptics.data.splits import fold_indices, load_split
from haptics.evaluation import compare, run_split, summarize_rows, write_rows
from haptics.features import log_mel_stats
from haptics.metrics import log_psd
from haptics.references import reference_lsd
from haptics.stats import per_material_mean

SPLITS = ("unseen_material_5fold", "seen_material_heldout_piece")
B3_K = (5, 10, 20)                  # fixed grid; the variant is chosen on validation
B3_MODES = ("level", "spectrum")


def cached(path, compute):
    if path.exists():
        return np.load(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    x = compute()
    np.save(path, x)
    print(f"  computed {path.name} in {time.time() - t:.0f} s")
    return x


def build_methods(ctx):
    methods = [RuleBased(c) for c in CONVERTERS] + [GlobalMean()]
    audio = sorted(k for k in ctx.features if k.startswith("audio_"))
    image = sorted(k for k in ctx.features if k.startswith("image_"))
    methods += [Retrieval(f"B2-A-{a[6:]}", (a,)) for a in audio]
    methods += [Retrieval(f"B2-I-{i[6:]}", (i,), material_level=True) for i in image]
    methods += [Retrieval(f"B2-AI-{a[6:]}+{i[6:]}", (a, i)) for a, i in product(audio, image)]
    b3_audio = [a for a in ("audio_logmel", "audio_ast_mean") if a in ctx.features]
    methods += [NeighbourLevel(f"B3-{mode}-{a[6:]}-k{k}", (a,), k, mode)
                for mode, a, k in product(B3_MODES, b3_audio, B3_K)]
    return methods


def seen_references(ctx, cfg, split) -> dict:
    """Ceiling / floor pooled means on the seen split's test recordings (same frozen aggregation)."""
    te = fold_indices(ctx.table, split)["test"]
    ref = reference_lsd(ctx.accel_db, ctx.table, read_shared_pairs(cfg.shared_pairs_csv, "vibration"), te)
    mat = ctx.table["material"][ref["index"]]
    return {k: float(np.nanmean(per_material_mean(ref[k], mat)[1]))
            for k in ("ceiling_raw", "ceiling_shape", "floor_raw", "floor_shape")}


def variant_family(name: str) -> str:
    """B0-freqshift -> B0, B2-A-logmel -> B2-A, B2-AI-x+y -> B2-AI; B1 is its own family."""
    if name.startswith("B0-"):
        return "B0"
    if name.startswith("B3-"):
        return "B3"
    for prefix in ("B2-AI-", "B2-A-", "B2-I-"):
        if name.startswith(prefix):
            return prefix[:-1]
    return name


def markdown(summary: dict, refs: dict, selected: dict, split: str) -> str:
    lines = [f"### {split}", "",
             f"References (pooled means): ceiling raw {refs['ceiling_raw']:.2f} / shape {refs['ceiling_shape']:.2f} dB, "
             f"floor raw {refs['floor_raw']:.2f} / shape {refs['floor_shape']:.2f} dB.", "",
             "| Method | val LSD raw | LSD raw mean (median) | LSD shape mean | closed gap raw | closed gap shape "
             "| level err dB | level bias dB | centroid err Hz | top-1 | top-5 | fold SD (raw) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    names = list(dict.fromkeys(k.split("|")[0] for k in summary))
    for n in names:
        t = summary.get(f"{n}|test")
        v = summary.get(f"{n}|val")
        if t is None:
            continue
        mark = " **(S1)**" if selected.get(variant_family(n)) == n else ""
        val = f"{v['lsd_raw']['mean']:.2f}" if v else "n/a"
        lines.append(f"| {n}{mark} | {val} |"
                     f" {t['lsd_raw']['mean']:.2f} ({t['lsd_raw']['median']:.2f}) | {t['lsd_shape']['mean']:.2f} |"
                     f" {100 * t['closed_gap_raw']:.0f} % | {100 * t['closed_gap_shape']:.0f} % |"
                     f" {t['rms_err_db']['mean']:.2f} | {t['rms_err_db_signed']['mean']:+.2f} |"
                     f" {t['centroid_err_hz']['mean']:.0f} | {100 * t['top1']['mean']:.0f} % |"
                     f" {100 * t['top5']['mean']:.0f} % | {t['lsd_raw'].get('fold_sd', float('nan')):.2f} |")
    return "\n".join(lines) + "\n"


def main():
    cfg = load_config()
    data = load_cache(cfg.cache_file)
    table = read_recordings_table(cfg.recordings_csv)
    assert (table["rec_id"] == data.rec_id).all(), "metadata table and cache are out of sync"
    ctx = Context(data=data, table=table, accel_db=log_psd(data.accel), seed=cfg.seed)

    print("input transforms:")
    ctx.features["audio_logmel"] = cached(cfg.cache_dir / "features" / "logmel_stats.npy",
                                          lambda: log_mel_stats(data.sound))
    for name, fn in CONVERTERS.items():
        ctx.converted[name] = cached(cfg.cache_dir / f"b0_{name}.npy",
                                     lambda fn=fn: np.stack(Parallel(n_jobs=-1)(delayed(fn)(s) for s in data.sound)))
    emb_dir = cfg.cache_dir / "embeddings"
    for p in sorted(emb_dir.glob("*.npy")) if emb_dir.exists() else []:
        ctx.features[p.stem] = np.load(p)
        assert len(ctx.features[p.stem]) == len(data), p
    print("  embeddings:", ", ".join(sorted(ctx.features)))

    methods = build_methods(ctx)
    out_dir = cfg.results_dir / "baselines"
    unseen_refs = json.loads((cfg.results_dir / "reference_bounds.json").read_text(encoding="utf-8"))["pooled"]
    unseen_refs = {k: v["mean"] for k, v in unseen_refs.items()}

    report, all_summary = ["# Baselines (generated by scripts/run_baselines.py)", ""], {}
    selected = {}
    for split_name in SPLITS:
        split = load_split(cfg.splits_dir / f"{split_name}.json")
        refs = unseen_refs if split_name == SPLITS[0] else seen_references(ctx, cfg, split)
        rows = run_split(ctx, methods, split)
        write_rows(rows, out_dir / f"{split_name}_per_recording.csv")
        summary = summarize_rows(rows, refs)

        if split_name == SPLITS[0]:   # selection on validation, unseen folds only
            fams = {}
            for m in methods:
                fams.setdefault(variant_family(m.name), []).append(m.name)
            for fam, names in fams.items():
                selected[fam] = min(names, key=lambda n: summary[f"{n}|val"]["lsd_raw"]["mean"])
            pairs = [(selected[f], "B1-global-mean") for f in selected if f != "B1-global-mean"]
            pairs.append((selected["B3"], selected["B2-A"]))
            tests = compare(rows, pairs)
        all_summary[split_name] = dict(references=refs, methods=summary,
                                       comparisons=tests if split_name == SPLITS[0] else None)
        report.append(markdown(summary, refs, selected, split_name))

    all_summary["selected_variants"] = selected
    report += ["Selected variants (lower validation raw LSD, unseen folds): "
               + ", ".join(f"{k} = {v}" for k, v in selected.items()), "",
               "Paired Wilcoxon on test raw LSD (unseen, per material, two-sided, Holm over the list):", ""]
    for t in all_summary[SPLITS[0]]["comparisons"]:
        report.append(f"- {t['a']} vs {t['b']}: {t['mean_a']:.2f} vs {t['mean_b']:.2f} dB, p_holm = {t['p_holm']:.2g}, "
                      f"rank-biserial r = {t['rank_biserial']:+.2f}")
    report.append("")
    (out_dir / "summary.json").write_text(json.dumps(all_summary, indent=1), encoding="utf-8")
    (out_dir / "summary.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    sys.exit(main())
