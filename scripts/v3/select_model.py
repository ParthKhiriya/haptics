"""Round 3, selection on validation materials only (docs/19 §3-4). Test folds are never predicted or scored.

    python scripts/v3/select_model.py fit --model AI1 | AI2 | AI2-lsd | AI2-speed | kernel  [--folds 0 1 2 3 4]
    python scripts/v3/select_model.py score

Honest scoring: every network is trained on the training materials without both validation sets; the checkpoint stopped on
set 2 predicts set 1 and the other way round. The kernel model needs no stopping set and also trains on the other set.
``fit`` stores predictions per fold in cache/v3/select/ and skips finished folds; ``score`` plays them, applies the rules of
src/haptics/v3/rules.py and writes results/v3/selection.json and .md.
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from haptics.data.metadata import distinct_indices
from haptics.data.splits import fold_indices, load_split
from haptics.v2.common import UNSEEN, fmt, frozen_params, load_script, md_table, write_json, write_md
from haptics.v2.derived_splits import second_validation_split
from haptics.v2.distribution import images, inception, kid
from haptics.v2.prior_metrics import fold_scales
from haptics.v2.tables import by_material, mean_of, paired
from haptics.v3.common import METRICS, code_hash, load_round3, load_unit, play_all, save_unit, score_all, signature, two_output
from haptics.v3.final import MIX, OPTIONS
from haptics.v3.kernel import KernelSpectrum
from haptics.v3.playback import BandExtension
from haptics.v3.rules import choose

MODELS = ("AI1", "AI2", *OPTIONS, "kernel")


def fold_parts(ctx, cfg, fold: int) -> dict[str, np.ndarray]:
    """Distinct recordings: train (without both validation sets), val1, val2. The test fold is not returned."""
    first = load_split(cfg.splits_dir / f"{UNSEEN}.json")
    second = second_validation_split(ctx.table, first, cfg.seed)
    a, b = (fold_indices(ctx.table, s, fold) for s in (first, second))
    val1, val2 = a["val"], b["val"]
    train = np.setdiff1d(a["train"], val2)
    mats = [set(ctx.table["group"][x]) for x in (train, val1, val2, a["test"])]
    assert all(not mats[i] & mats[j] for i in range(4) for j in range(i)), "the parts share materials"
    return dict(train=distinct_indices(ctx.table, train), val1=distinct_indices(ctx.table, val1), val2=distinct_indices(ctx.table, val2))


def fit_fold(ctx, model: str, p: dict) -> dict[str, np.ndarray]:
    """Predictions for both validation sets: {val1_idx, val1_full, val1_frames (two-output networks), val2_...}."""
    out = {}
    if model in ("AI2", *OPTIONS):
        m = two_output(model, **OPTIONS.get(model, {})).fit(ctx, p["train"], p["val2"], p["val1"])
        for j, v in enumerate(("val1", "val2")):                     # checkpoint 0 was stopped on val2
            full, frames = m.predict_both(ctx, p[v], stop=j)
            out |= {f"{v}_idx": p[v], f"{v}_full": full, f"{v}_frames": frames.astype(np.float16)}
        return out | dict(epochs=np.array(m.best_epochs))
    for v, other in (("val1", "val2"), ("val2", "val1")):
        if model == "AI1":
            cnn, img = frozen_params()
            m = load_script("run_image_models").build(["AI1"], cnn, img)[0].fit(ctx, p["train"], p[other])
            ext = BandExtension().fit(ctx.full_db, np.concatenate([p["train"], p[other]]))
            full = ext(m.predict_spectrum(ctx, p[v]))
        else:
            full = KernelSpectrum().fit(ctx, np.concatenate([p["train"], p[other]])).predict_full(ctx, p[v])
        out |= {f"{v}_idx": p[v], f"{v}_full": full}
    return out


def unit(ctx, cfg, model: str, fold: int, p: dict):
    files = {"AI1": ("playback.py",), "kernel": ("kernel.py", "playback.py")}.get(model, ("two_output.py", "playback.py"))
    cfg_part = two_output(model, **OPTIONS.get(model, {})).config() if model.startswith("AI2") else frozen_params()
    sig = signature(model=model, code=code_hash(*files), config=cfg_part, seed=ctx.seed, parts={k: v.tolist() for k, v in p.items()})
    return cfg.cache_dir / "v3" / "select" / f"{model}_fold{fold}.npz", sig


def fit(ctx, cfg, model: str, folds: list[int]) -> None:
    for f in folds:
        p = fold_parts(ctx, cfg, f)
        path, sig = unit(ctx, cfg, model, f, p)
        if load_unit(path, sig) is not None:
            print(f"{model} fold {f}: already done", flush=True)
            continue
        t = time.time()
        save_unit(path, sig, **fit_fold(ctx, model, p))
        print(f"{model} fold {f}: {time.time() - t:.0f} s", flush=True)


def kid_of(ctx, clips: dict[str, list]) -> dict[str, float]:
    """KID x 1000 of each candidate's clips against the real recordings of the same validation materials (both sets, all folds)."""
    net = inception()
    idx = np.unique(np.concatenate([i for i, _ in next(iter(clips.values()))]))
    lms = tuple(float(v) for v in np.percentile(ctx.features["zhan_vib_lms"], [0.5, 99.5]))
    real, mat = net(images(ctx.data.accel[idx], lms)), ctx.table["material"]
    out = {}
    for name, parts in clips.items():
        i, w = np.concatenate([a for a, _ in parts]), np.concatenate([b for _, b in parts])
        out[name] = float(kid(net(images(w, lms)), real, mat[i], mat[idx])["kid"])
    return out


def score(ctx, cfg) -> int:
    rows: dict[str, list[list[dict]]] = {}
    clips: dict[str, list] = {}                               # every played clip, for KID
    for f in range(5):
        p = fold_parts(ctx, cfg, f)
        u = {}
        for m in MODELS:
            path, sig = unit(ctx, cfg, m, f, p)
            u[m] = load_unit(path, sig)
            if u[m] is None:
                print(f"missing or outdated: {path.name}")
                return 2
        scales = fold_scales(ctx.data.accel, ctx.features["zhan_vib_lms"], np.concatenate([p["train"], p["val1"], p["val2"]]))
        for j, v in enumerate(("val1", "val2")):
            todo = {}
            for m in MODELS[:-1]:
                spec, fr = u[m][f"{v}_full"], u[m].get(f"{v}_frames")
                blend = (spec + u["kernel"][f"{v}_full"]) / 2
                todo |= {m: (spec, None), m + "+K": (blend, None)}
                if fr is not None:
                    todo |= {m + "|mix": (spec, fr), m + "+K|mix": (blend, fr)}
            todo["K"] = (u["kernel"][f"{v}_full"], None)
            for name, (spec, fr) in todo.items():
                wave = play_all(ctx, p[v], spec, frames=fr, net_share=MIX if fr is not None else 0.0)
                clips.setdefault(name, []).append((p[v], wave))
                r = score_all(ctx, p[v], wave, "sound", scales)
                for x in r:
                    x.update(method=name, rec_id=f"{f}|{x['rec_id']}", material=f"{f}|{x['material']}")
                rows.setdefault(name, [[], []])[j] += r
        print(f"fold {f} scored", flush=True)
    scores = {m: [{k: mean_of(by_material(r, m, k)) for k in METRICS} for r in rr] for m, rr in rows.items()}
    kids = kid_of(ctx, clips)
    choice = choose(scores, list(OPTIONS), kids)
    tests = {}
    for a, b in [("AI2", "AI1"), *((o, "AI2") for o in OPTIONS), *((m + "+K", m) for m in MODELS[:-1]), (choice["final"], "AI1")]:
        d = [{}, {}]
        for side, name in enumerate((a, b)):                 # one value per material: a material can be validation in several folds
            acc: dict[str, list] = {}
            for r in rows[name]:
                for k, v in by_material(r, name, "lsd_raw").items():
                    acc.setdefault(k.split("|")[1], []).append(v)
            d[side] = {k: float(np.mean(v)) for k, v in acc.items()}
        if a != b:
            tests[f"{a} vs {b}"] = paired(*d, seed=cfg.seed)
    out = cfg.results_dir / "v3"
    write_json(out / "selection.json", dict(choice=choice, scores=scores, kid=kids, lsd_tests=tests))
    head = ["Candidate", "Set", "raw LSD ↓", "shape LSD ↓", "level error ↓", "spectrogram RMSE ↓", "spectrogram SSIM ↑", "correlation ↑", "fluctuation error ↓", "KID x 1000 ↓"]
    body = [[m if j == 0 else "", j + 1, *(fmt(s[j][k], 3 if k.startswith("lms") else 2) for k in METRICS), fmt(kids[m], 0) if j == 0 else ""] for m, s in scores.items() for j in (0, 1)]
    lines = ["# Round 3: selection on validation materials", "", "Generated file. Test folds were not predicted or scored. Networks are never scored on the materials that decided",
             "when to stop (docs/19 §4). All rows use the new playback. K = kernel model, +K = average with it, |mix = 70 % of the time",
             "course from the network.", "", *md_table(head, body), "", "## Decisions", "",
             *md_table(["Step", "Candidate", "Against", "Adopted"], [[e["step"], e["candidate"], e["against"], "**yes**" if e["adopted"] else "no"] for e in choice["log"]]),
             "", f"**Final model: {choice['final']}**", "", "## Raw LSD differences (both sets, one value per material, uncorrected)", "",
             *md_table(["Comparison", "materials", "difference [95 % CI]", "p"], [[k, t["n"], f"{t['mean_diff']:+.3f} [{t['lo']:+.3f}, {t['hi']:+.3f}]", f"{t['p']:.2g}"] for k, t in tests.items()])]
    write_md(out / "selection.md", lines)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("fit", "score"))
    ap.add_argument("--model", choices=MODELS)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    cfg, ctx = load_round3()
    if a.stage == "score":
        return score(ctx, cfg)
    if a.model is None:
        ap.error("fit needs --model")
    fit(ctx, cfg, a.model, a.folds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
