"""Our audio models (M0-M3, docs/08) on the frozen splits.

    python scripts/run_audio_models.py tune  [--set key=value ...] [--variants M1 M3]
    python scripts/run_audio_models.py final

* ``tune`` scores **validation folds only** (test folds are never scored), prints the mean validation
  raw LSD per variant and appends every trial to results/audio_models/tuning_log.jsonl.
* ``final`` reads the frozen hyperparameters from configs/audio_model.yaml and scores validation + test
  on both splits. The main model is the variant with the lowest mean validation raw LSD on the unseen
  folds (docs/05 D6 rule). It then runs S1: main model vs the selected B0, B1, B2-A and B3 (paired
  Wilcoxon over materials, Holm), using results/baselines/.
  The seen split has no validation set: CNNs train for the median best epoch of the unseen folds and the
  ridge alpha is the median chosen alpha.

Writes results/audio_models/: <split>_per_recording.csv, summary.json, summary.md.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime

import numpy as np
import yaml

from haptics.baselines import Context
from haptics.config import REPO_ROOT, load_config
from haptics.data.lmt184 import load_cache
from haptics.data.metadata import read_recordings_table
from haptics.data.splits import load_split
from haptics.evaluation import compare, read_rows, run_split, summarize_rows, write_rows
from haptics.features import log_mel, log_mel_stats, resample_sound
from haptics.metrics import log_psd
from haptics.models.audio_methods import AudioCNN, CNNConfig, RidgeAudio

SPLITS = ("unseen_material_5fold", "seen_material_heldout_piece")
VARIANTS = {   # name -> (kind, CNNConfig overrides)
    "M0": ("ridge", {}),
    "M1": ("cnn", dict(target="material", n_seg=1)),
    "M2": ("cnn", dict(target="paired", n_seg=1)),
    "M3": ("cnn", dict(target="paired", n_seg=3)),
}
LONG_NAME = {"M0": "M0-ridge-logmel", "M1": "M1-cnn-clip-material", "M2": "M1b-cnn-clip-paired",
             "M3": "M2-cnn-segments-paired"}


def cached(path, compute):
    if path.exists():
        return np.load(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = compute()
    np.save(path, x)
    return x


def load_context(cfg) -> Context:
    data = load_cache(cfg.cache_file)
    table = read_recordings_table(cfg.recordings_csv)
    assert (table["rec_id"] == data.rec_id).all(), "metadata table and cache are out of sync"
    ctx = Context(data=data, table=table, accel_db=log_psd(data.accel), seed=cfg.seed)
    ctx.features["audio_logmel"] = cached(cfg.cache_dir / "features" / "logmel_stats.npy",
                                          lambda: log_mel_stats(data.sound))
    ctx.features["spec_logmel"] = cached(cfg.cache_dir / "features" / "logmel_full.npy",
                                         lambda: log_mel(resample_sound(data.sound)).astype(np.float32))
    return ctx


def build(variants, cnn_params: dict):
    out = []
    for v in variants:
        kind, over = VARIANTS[v]
        name = LONG_NAME[v]
        out.append(RidgeAudio(name) if kind == "ridge" else AudioCNN(name, CNNConfig(**{**cnn_params, **over})))
    return out


def parse_sets(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k] = yaml.safe_load(v)
    return out


def git_hash() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                              text=True, timeout=10).stdout.strip()
    except Exception:
        return "unknown"


def tune(cfg, ctx, args):
    params = {**yaml.safe_load((REPO_ROOT / "configs" / "audio_model.yaml").read_text())["cnn"], **parse_sets(args.set)}
    methods = build(args.variants, params)
    split = load_split(cfg.splits_dir / f"{SPLITS[0]}.json")
    t = time.time()
    rows = run_split(ctx, methods, split, roles=("val",))
    summary = summarize_rows(rows)
    out_dir = cfg.results_dir / "audio_models"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "tuning_log.jsonl", "a", encoding="utf-8") as f:
        for m in methods:
            s = summary[f"{m.name}|val"]
            rec = dict(time=datetime.now().isoformat(timespec="seconds"), git=git_hash(), method=m.name,
                       params=params if isinstance(m, AudioCNN) else {}, val_lsd_raw=s["lsd_raw"]["mean"],
                       val_lsd_shape=s["lsd_shape"]["mean"], val_lsd_raw_spec=s["lsd_raw_spec"]["mean"],
                       best_epochs=getattr(m, "best_epochs", None), alphas=getattr(m, "chosen_alphas", None))
            f.write(json.dumps(rec) + "\n")
            print(f"{m.name:26s} val raw {rec['val_lsd_raw']:.3f} (spectrum {rec['val_lsd_raw_spec']:.3f}) "
                  f"shape {rec['val_lsd_shape']:.3f}  epochs {rec['best_epochs']}  alphas {rec['alphas']}")
    print(f"({time.time() - t:.0f} s) params: {params}")


def final(cfg, ctx, args):
    params = yaml.safe_load((REPO_ROOT / "configs" / "audio_model.yaml").read_text())["cnn"]
    methods = build(list(VARIANTS), params)
    out_dir = cfg.results_dir / "audio_models"
    base = json.loads((cfg.results_dir / "baselines" / "summary.json").read_text(encoding="utf-8"))
    report = ["# Audio models (generated by scripts/run_audio_models.py final)", "",
              f"git {git_hash()}; CNN params: `{params}`", ""]
    result = {"params": params, "git": git_hash()}
    for split_name in SPLITS:
        split = load_split(cfg.splits_dir / f"{split_name}.json")
        if split_name == SPLITS[1]:
            for m in methods:
                if isinstance(m, AudioCNN):
                    m.fixed_epochs = int(np.median(m.best_epochs))
                else:
                    m.fixed_alpha = float(np.median(m.chosen_alphas))
        rows = run_split(ctx, methods, split)
        write_rows(rows, out_dir / f"{split_name}_per_recording.csv")
        refs = base[split_name]["references"]
        summary = summarize_rows(rows, refs)
        result[split_name] = dict(methods=summary)
        report += [f"### {split_name}", "", "| Method | val LSD raw | LSD raw mean (median) | LSD shape | closed gap raw / shape "
                   "| level err dB | level bias dB | top-5 | fold SD |", "|---|---|---|---|---|---|---|---|---|"]
        for m in methods:
            t, v = summary[f"{m.name}|test"], summary.get(f"{m.name}|val")
            report.append(f"| {m.name} | {v['lsd_raw']['mean']:.2f} |" if v else f"| {m.name} | n/a |")
            report[-1] += (f" {t['lsd_raw']['mean']:.2f} ({t['lsd_raw']['median']:.2f}) | {t['lsd_shape']['mean']:.2f} |"
                           f" {100 * t['closed_gap_raw']:.0f} % / {100 * t['closed_gap_shape']:.0f} % |"
                           f" {t['rms_err_db']['mean']:.2f} | {t['rms_err_db_signed']['mean']:+.2f} |"
                           f" {100 * t['top5']['mean']:.0f} % | {t['lsd_raw'].get('fold_sd', float('nan')):.2f} |")
        report.append("")
        if split_name == SPLITS[0]:
            main = min(methods, key=lambda m: summary[f"{m.name}|val"]["lsd_raw"]["mean"]).name
            sel = base["selected_variants"]
            brows = read_rows(cfg.results_dir / "baselines" / f"{split_name}_per_recording.csv")
            allrows = rows + [r for r in brows if r["method"] in sel.values()]
            s1 = compare(allrows, [(main, sel[k]) for k in ("B0", "B1-global-mean", "B2-A", "B3")])
            ablation = compare(rows, [(LONG_NAME["M1"], LONG_NAME["M3"]), (LONG_NAME["M1"], LONG_NAME["M2"]),
                                      (LONG_NAME["M1"], LONG_NAME["M0"])])
            result.update(main_model=main, s1=s1, ablation=ablation,
                          epochs={m.name: m.best_epochs for m in methods if isinstance(m, AudioCNN)},
                          alphas={m.name: m.chosen_alphas for m in methods if isinstance(m, RidgeAudio)})
            report += [f"**Main model (lowest validation raw LSD, D6 rule): {main}**", "",
                       "S1, test raw LSD, paired Wilcoxon over materials (two-sided, Holm over the four):", ""]
            report += [f"- vs {r['b']}: {r['mean_a']:.2f} vs {r['mean_b']:.2f} dB, p_holm = {r['p_holm']:.2g}, "
                       f"rank-biserial r = {r['rank_biserial']:+.2f}" for r in s1]
            report += ["", "D6 ablation (test raw LSD, Holm over the three):", ""]
            report += [f"- {r['a']} vs {r['b']}: {r['mean_a']:.2f} vs {r['mean_b']:.2f} dB, p_holm = {r['p_holm']:.2g}"
                       for r in ablation]
            report.append("")
    (out_dir / "summary.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    (out_dir / "summary.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("tune", "final"))
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--set", nargs="*", help="CNN hyperparameter overrides for tuning, e.g. width=32")
    args = ap.parse_args()
    cfg = load_config()
    ctx = load_context(cfg)
    (tune if args.mode == "tune" else final)(cfg, ctx, args)


if __name__ == "__main__":
    sys.exit(main())
