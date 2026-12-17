"""Image-only and audio + image models (Day 5, docs/10) and the S3 modality ablation.

    python scripts/run_image_models.py tune  [--set encoder=resnet50 image_only.proj=16 ...] [--variants I1]
    python scripts/run_image_models.py final

* ``tune`` scores **validation folds only** and appends every trial to results/image_models/tuning_log.jsonl.
* ``final`` reads configs/audio_model.yaml (frozen trainer) and configs/image_model.yaml (image branch,
  frozen before this mode is run) and scores validation + test on both splits. Then:
  - **S3** (docs/06, frozen): audio + image (AI1) vs audio only (M2, results/audio_models/), test raw LSD,
    mean difference over materials with a 95 % paired bootstrap CI. "The image helps" only if the CI
    lies entirely below 0.
  - the modality table (retrieval B2-A / B2-I / B2-AI next to M2 / I1 / AI1) and exploratory Wilcoxon
    tests (Holm over the set).
  The seen split has no validation set: CNNs train for the median best epoch of the unseen folds and the
  ridge alpha is the median chosen alpha.

Writes results/image_models/: <split>_per_recording.csv, summary.json, summary.md.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime

import numpy as np
import yaml

from haptics.config import REPO_ROOT, git_hash, load_config, parse_sets
from haptics.context import load_context
from haptics.data.splits import load_split
from haptics.evaluation import compare, per_material, read_rows, run_split, summarize_rows, write_rows
from haptics.models.audio_methods import AudioCNN, CNNConfig, RidgeAudio
from haptics.models.image_methods import ImageCNN, ImageConfig
from haptics.stats import paired_bootstrap_ci

SPLITS = ("unseen_material_5fold", "seen_material_heldout_piece")
VARIANTS = ("I0", "I1", "AI1")
NAMES = {"I0": "I0-ridge-image", "I1": "I1-cnn-image", "AI1": "AI1-cnn-audio+image"}
M2 = "M2-cnn-segments-paired"          # frozen audio-only main model (results/audio_models/)
B4 = "B4-zhan"


def load_params(overrides: dict) -> tuple[dict, dict]:
    cnn = yaml.safe_load((REPO_ROOT / "configs" / "audio_model.yaml").read_text())["cnn"]
    img = yaml.safe_load((REPO_ROOT / "configs" / "image_model.yaml").read_text())
    for key, v in overrides.items():
        d = img
        *path, last = key.split(".")
        for p in path:
            d = d[p]
        if last not in d:
            raise KeyError(key)
        d[last] = v
    return cnn, img


def build(variants, cnn: dict, img: dict):
    enc, out = img["encoder"], []
    for v in variants:
        if v == "I0":
            # 768-2048 dims from ~125 materials: the audio grid (up to 1e4) was too weak (its edge was chosen)
            out.append(RidgeAudio(NAMES[v], feature=f"image_{enc}", alphas=np.logspace(2, 7, 11)))
        elif v == "I1":
            out.append(ImageCNN(NAMES[v], CNNConfig(**{**cnn, "target": "material", "n_seg": 1}),
                                ImageConfig(encoder=enc, use_audio=False, **img["image_only"])))
        else:
            out.append(ImageCNN(NAMES[v], CNNConfig(**{**cnn, "target": "paired", "n_seg": 3}),
                                ImageConfig(encoder=enc, use_audio=True, **img["audio_image"])))
    return out


def tune(cfg, ctx, args):
    cnn, img = load_params(parse_sets(args.set))
    methods = build(args.variants, cnn, img)
    split = load_split(cfg.splits_dir / f"{SPLITS[0]}.json")
    t = time.time()
    summary = summarize_rows(run_split(ctx, methods, split, roles=("val",)))
    out_dir = cfg.results_dir / "image_models"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "tuning_log.jsonl", "a", encoding="utf-8") as f:
        for m in methods:
            s = summary[f"{m.name}|val"]
            rec = dict(time=datetime.now().isoformat(timespec="seconds"), git=git_hash(), method=m.name, image=img,
                       val_lsd_raw=s["lsd_raw"]["mean"], val_lsd_shape=s["lsd_shape"]["mean"],
                       val_lsd_raw_spec=s["lsd_raw_spec"]["mean"], val_level_bias=s["rms_err_db_signed"]["mean"],
                       best_epochs=getattr(m, "best_epochs", None), alphas=getattr(m, "chosen_alphas", None))
            f.write(json.dumps(rec) + "\n")
            print(f"{m.name:22s} val raw {rec['val_lsd_raw']:.3f} (spectrum {rec['val_lsd_raw_spec']:.3f}) "
                  f"shape {rec['val_lsd_shape']:.3f} bias {rec['val_level_bias']:+.2f}  epochs {rec['best_epochs']}  "
                  f"alphas {rec['alphas']}")
    print(f"({time.time() - t:.0f} s) image: {img}")


def table_row(name: str, s: dict) -> str:
    return (f"| {name} | {s['lsd_raw']['mean']:.2f} ({s['lsd_raw']['median']:.2f}) | {s['lsd_shape']['mean']:.2f} | "
            f"{100 * s['closed_gap_raw']:.0f} % | {s['rms_err_db']['mean']:.2f} | {s['rms_err_db_signed']['mean']:+.2f} | "
            f"{100 * s['top5']['mean']:.0f} % | {s['lsd_raw'].get('fold_sd', float('nan')):.2f} |")


def final(cfg, ctx, args):
    cnn, img = load_params({})
    methods = build(VARIANTS, cnn, img)
    out_dir = cfg.results_dir / "image_models"
    out_dir.mkdir(parents=True, exist_ok=True)
    base = json.loads((cfg.results_dir / "baselines" / "summary.json").read_text(encoding="utf-8"))
    sel = base["selected_variants"]
    report = ["# Image and audio + image models (generated by scripts/run_image_models.py final)", "",
              f"git {git_hash()}; trainer: `{cnn}`; image: `{img}`", ""]
    result = {"cnn": cnn, "image": img, "git": git_hash()}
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
        others = [r for r in read_rows(cfg.results_dir / "baselines" / f"{split_name}_per_recording.csv")
                  if r["method"] in (sel["B1-global-mean"], sel["B2-A"], sel["B2-I"], sel["B2-AI"])]
        others += [r for r in read_rows(cfg.results_dir / "audio_models" / f"{split_name}_per_recording.csv")
                   if r["method"] == M2]
        others += [r for r in read_rows(cfg.results_dir / "b4_zhan" / f"{split_name}_per_recording.csv")
                   if r["method"] == B4]
        allrows = rows + others
        summary = summarize_rows(allrows, base[split_name]["references"])
        res = dict(methods={k: v for k, v in summary.items() if k.split("|")[0] in [m.name for m in methods]})

        # S3 (frozen): audio + image vs audio only, mean difference over materials, 95 % bootstrap CI
        s3 = {}
        for metric in ("lsd_raw", "lsd_shape"):
            ma, a, _ = per_material(allrows, NAMES["AI1"], "test", metric)
            mb, b, _ = per_material(allrows, M2, "test", metric)
            assert (ma == mb).all()
            s3[metric] = paired_bootstrap_ci(a, b, seed=cfg.seed)
        s3["image_helps"] = bool(s3["lsd_raw"]["hi"] < 0)
        res["s3"] = s3
        pairs = [(NAMES["AI1"], M2), (NAMES["I1"], sel["B1-global-mean"]), (NAMES["I1"], sel["B2-I"]),
                 (NAMES["AI1"], sel["B2-AI"]), (NAMES["AI1"], B4)]
        res["exploratory"] = compare(allrows, pairs)
        res["exploratory_shape"] = compare(allrows, pairs, metric="lsd_shape")
        result[split_name] = res

        hdr = ["| Method | LSD raw mean (median) | LSD shape | closed gap raw | level err dB | level bias dB | top-5 | fold SD |",
               "|---|---|---|---|---|---|---|---|"]
        report += [f"### {split_name} (test)", "", *hdr]
        for name in (sel["B1-global-mean"], sel["B2-A"], sel["B2-I"], sel["B2-AI"], B4, M2,
                     NAMES["I0"], NAMES["I1"], NAMES["AI1"]):
            report.append(table_row(name, summary[f"{name}|test"]))
        r = s3["lsd_raw"]
        report += ["", f"**S3 ({'image helps' if s3['image_helps'] else 'no significant gain from the image'})**: "
                   f"{NAMES['AI1']} - {M2}, raw LSD {r['mean_diff']:+.3f} dB, 95 % CI [{r['lo']:+.3f}, {r['hi']:+.3f}]; "
                   f"shape {s3['lsd_shape']['mean_diff']:+.3f} [{s3['lsd_shape']['lo']:+.3f}, {s3['lsd_shape']['hi']:+.3f}].",
                   "", "Exploratory, raw LSD (Wilcoxon over materials, Holm over the five):", ""]
        report += [f"- {x['a']} vs {x['b']}: {x['mean_a']:.2f} vs {x['mean_b']:.2f} dB, p_holm = {x['p_holm']:.2g}, "
                   f"r = {x['rank_biserial']:+.2f}" for x in res["exploratory"]]
        report.append("")
    result["epochs"] = {m.name: m.best_epochs for m in methods if isinstance(m, AudioCNN)}
    result["alphas"] = {m.name: m.chosen_alphas for m in methods if isinstance(m, RidgeAudio)}
    (out_dir / "summary.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    (out_dir / "summary.md").write_text("\n".join(report), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(report))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("tune", "final"))
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--set", nargs="*", help="image overrides for tuning, e.g. encoder=resnet50 image_only.proj=16")
    args = ap.parse_args()
    cfg = load_config()
    ctx = load_context(cfg, images=True)
    (tune if args.mode == "tune" else final)(cfg, ctx, args)


if __name__ == "__main__":
    sys.exit(main())
