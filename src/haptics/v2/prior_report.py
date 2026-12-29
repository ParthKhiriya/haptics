"""Prior-work metrics for a set of saved outputs: scores, validity check, comparisons, seen vs unseen (docs/17 §2).

Used for the bare finger (scripts/v2/prior_metrics.py) and for the steel tip (scripts/v2/run_steel.py).
"""
from __future__ import annotations

import numpy as np

from haptics.data.metadata import distinct_indices
from haptics.data.splits import fold_indices
from haptics.models.zhan import vibration_lms
from haptics.v2.classifier import CrossFitClassifier
from haptics.v2.common import SEEN, UNSEEN, fmt, md_table, write_json, write_md
from haptics.v2.distribution import fid, images, inception, kid
from haptics.v2.prior_metrics import (HIGHER_IS_BETTER, LABEL, PAIRED, centred, fold_scales, real_sources,
                                      reference_outputs, score_outputs, vibromaf_available)
from haptics.v2.runner import load_outputs
from haptics.v2.tables import by_material, mean_of, paired, with_holm, write_csv

CLF = ("clf_top1", "clf_top5", "cat_acc")
SMALL = 0.05
N_JOBS = 4                    # each worker imports PyTorch; one per core can exhaust the memory on Windows


def collect(store, groups, label) -> dict[str, dict]:
    out = {}
    for g in groups:
        for m, d in load_outputs(store, g, label).items():
            out.setdefault(m, d)                                    # a method re-fitted in a later group counts once
    return out


def score_split(ctx, split: dict, outputs: dict[str, dict], shared: set, seed: int, clf, log=print, n_jobs: int = N_JOBS) -> list[dict]:
    """Rows (method, material, rec_id, draw, metrics) of every method and of the two reference rows."""
    t = ctx.table
    real_lms = vibration_lms(centred(ctx.data.accel))
    folds = [f["fold"] for f in split["folds"]] if "folds" in split else [0]
    scales, fold_of = {}, {}
    for f in folds:
        idx = fold_indices(t, split, f if "folds" in split else None)
        scales[f] = fold_scales(ctx.data.accel, real_lms, distinct_indices(t, idx["train"]))
        fold_of.update({int(k): f for k in distinct_indices(t, idx["test"])})
    test = np.array(sorted(fold_of))
    refs = reference_outputs(ctx, shared, test, seed)
    for r in refs.values():
        r["fold"] = np.array([fold_of[int(k)] for k in r["idx"]])
    refs["REF-self"] = dict(idx=test, wave=ctx.data.accel[test], fold=np.array([fold_of[int(k)] for k in test]))
    quality = vibromaf_available()
    if not quality:
        log("  vibromaf is not installed: ST-SIM and SPQI are left out (start with `uv run --with vibromaf==0.0.8 ...`)")
    rows = []
    for name, d in {**refs, **outputs}.items():
        s = d.get("source")
        judged = clf.judge(d["wave"], d["idx"], real_sources(ctx, d["wave"]) if s is None else s)
        self_row = name == "REF-self"                               # a clip against itself: only the classifier is meaningful
        sc = ([{}] * len(d["idx"]) if self_row else
              score_outputs(ctx, d["idx"], d["wave"], d["fold"], name, scales, quality, n_jobs))
        draw = d.get("draw", np.zeros(len(d["idx"]), int))
        for i, k in enumerate(d["idx"]):
            row = dict(method=name, split=split["name"], fold=int(d["fold"][i]), material=str(t["material"][k]),
                       cls=int(t["cls"][k]), rec_id=str(t["rec_id"][k]), draw=int(draw[i]), **sc[i])
            for c in CLF:                                           # scored only when the judge had not seen the clip
                row[c] = float(judged[c][i]) if judged["fair"][i] else float("nan")
            rows.append(row)
        log(f"  scored {name} ({len(d['idx'])} clips)")
    return rows


def category_accuracy(rows, method) -> float:
    """Balanced: recording -> material -> category -> mean over the categories."""
    pm = by_material(rows, method, "cat_acc")
    cats: dict[str, list] = {}
    for m, v in pm.items():
        cats.setdefault(m.split("_")[0], []).append(v)
    return float(np.mean([np.mean(v) for v in cats.values()])) if cats else float("nan")


def distribution_scores(ctx, outputs, shared, test, seed, features, log=print) -> dict[str, dict]:
    t = ctx.table
    lms = vibration_lms(centred(ctx.data.accel))
    rng_ = tuple(float(v) for v in np.percentile(lms, [0.5, 99.5]))
    real, gr = features(images(ctx.data.accel[test], rng_)), t["material"][test]
    res = {}
    refs = {n: {k: v[d["draw"] == 0] for k, v in d.items()} for n, d in reference_outputs(ctx, shared, test, seed).items()}
    for name, d in {**refs, **outputs}.items():
        x = features(images(d["wave"], rng_))
        res[name] = dict(fid=fid(x, real), n=len(x), **kid(x, real, t["material"][d["idx"]], gr))
        log(f"  FID / KID {name}: {res[name]['fid']:.1f} / {res[name]['kid']:.2f}")
    return res


def validity(rows, metrics, b1: str) -> list[dict]:
    """Can the metric rank  another real recording of the material > global mean B1 > a wrong material?"""
    out = []
    for m in metrics:
        c, b, f = (by_material(rows, n, m) for n in ("REF-ceiling", b1, "REF-floor"))
        s = -1.0 if m in HIGHER_IS_BETTER else 1.0
        cb, bf, cf = paired(c, b), paired(b, f), paired(c, f)
        good = lambda x: s * x["mean_diff"] < 0 and x["p"] < SMALL
        out.append(dict(metric=m, ceiling=mean_of(c), b1=mean_of(b), floor=mean_of(f), p_ceiling_b1=cb["p"], p_b1_floor=bf["p"],
                        p_ceiling_floor=cf["p"], separates_materials=bool(good(cf)), full_order=bool(good(cb) and good(bf)),
                        n=cf["n"]))
    return out


def run_prior_metrics(ctx, run_out, store, groups, splits: dict[str, dict], shared: set, seed: int, ours: list[str], prior: list[str],
                      b1: str, title: str, smoke=False, features=None, clf_epochs: int = 60, order=(), log=print) -> dict:
    """Writes <run_out>/{summary.md, summary.json, *_per_recording.csv}. ``order`` lists the methods of the table."""
    log("training the evaluation classifier (3 cross-fitted networks)")
    clf = CrossFitClassifier(epochs=2 if smoke else clf_epochs, seed=seed).fit(ctx.data.accel, ctx.table)
    has_aligned = bool(ctx.table["align_coupled"].astype(bool).mean() > 0.2)   # steel tip: about 1 % (chance)
    main = PAIRED if has_aligned else tuple(f"{m}_stored" for m in PAIRED)
    env = ("env_sd_err", "env_r") if has_aligned else ("env_sd_err",)
    base = lambda m: m.removesuffix("_stored")
    HIGHER_IS_BETTER.update({f"{m}_stored" for m in HIGHER_IS_BETTER if m in PAIRED})
    result, all_rows = {}, {}
    md = [f"# {title}", "", "Generated file. Mean over materials; ↑ higher is better, ↓ lower is better. Every number that was "
          "fixed in advance is shown, whichever method wins. These metrics are secondary: raw LSD stays the primary metric.", "",
          ("Paired metrics undo the sound–vibration cutting offset and use the overlap, on recordings with a known offset." if has_aligned
           else "Paired metrics compare the clips as stored: no time alignment exists for these recordings."), ""]
    for label, split in splits.items():
        outputs = collect(store, groups, label)
        if not outputs:
            log(f"no saved outputs for {label}")
            continue
        rows = all_rows[label] = score_split(ctx, split, outputs, shared, seed, clf, log)
        write_csv(run_out / f"{label}_per_recording.csv", rows)
        test = np.unique(np.concatenate([d["idx"] for d in outputs.values()]))
        dist = None
        try:
            features = features or inception()
            dist = distribution_scores(ctx, outputs, shared, test, seed, features, log)
        except Exception as e:                                      # e.g. no internet for the weights: keep the rest
            log(f"  FID / KID skipped: {type(e).__name__}: {e}")
        names = ["REF-self", "REF-ceiling", *[m for m in order if m in outputs], *[m for m in outputs if m not in order], "REF-floor"]
        metrics = ["lsd_raw", *main, *env, "clf_top1", "clf_top5"]
        table = {n: {**{m: mean_of(by_material(rows, n, m)) for m in [*metrics, *(f"{p}_stored" for p in PAIRED)]},
                     "cat_acc": category_accuracy(rows, n), **({} if dist is None or n not in dist else
                                                               {k: dist[n][k] for k in ("fid", "kid", "lo", "hi")})} for n in names}
        arrow = lambda m: "↑" if m in HIGHER_IS_BETTER else "↓"
        md += [f"## {label}", "", "### Zhan 2024 metrics and haptic quality indices", ""]
        md += md_table(["Method", *(f"{LABEL[base(m)]} {arrow(m)}" for m in ["lsd_raw", *main, *env])],
                       [[n, *(fmt(table[n][m], 2 if m in ("lsd_raw", "env_sd_err") else 3) for m in ["lsd_raw", *main, *env])]
                        for n in names if n != "REF-self"])
        md += ["", "### Cai 2021 metrics", "",
               "Classifier trained on real recordings; clips of materials without a second independent recording are left out.", ""]
        md += md_table(["Method", "top-1 ↑", "top-5 ↑", "8 categories, balanced ↑", "FID ↓", "KID x1000 [95 % CI] ↓"],
                       [[n, *(f"{100 * table[n][m]:.1f} %" if np.isfinite(table[n][m]) else "n/a" for m in CLF),
                         fmt(table[n].get("fid"), 1), f"{fmt(table[n].get('kid'))} [{fmt(table[n].get('lo'))}, {fmt(table[n].get('hi'))}]"
                         if "kid" in table[n] else "n/a"] for n in names])
        val = validity(rows, metrics, b1)
        md += ["", "### Can each metric judge fidelity on this data?", "",
               "A useful metric must rank another real recording of the same material (ceiling) above a recording of a wrong material "
               "(floor), ideally with the global mean B1 in between (p < 0.05, Wilcoxon over materials).", ""]
        md += md_table(["Metric", "ceiling", "B1", "floor", "right beats wrong material", "full order"],
                       [[LABEL[base(v["metric"])], fmt(v["ceiling"], 3), fmt(v["b1"], 3), fmt(v["floor"], 3),
                         "yes" if v["separates_materials"] else "**no**", "yes" if v["full_order"] else "no"] for v in val])
        tests = []
        for m in metrics:
            fam = [dict(metric=m, a=a, b=b, **paired(by_material(rows, a, m), by_material(rows, b, m), seed))
                   for a in ours for b in prior if a in outputs and b in outputs]
            tests += with_holm(fam)
        md += ["", "### Ours vs prior work (Wilcoxon over materials, Holm within each metric)", ""]
        md += md_table(["Metric", "Ours", "Prior", "ours", "prior", "p (Holm)", "better"],
                       [[LABEL[base(x["metric"])], x["a"], x["b"], fmt(x["mean_a"], 3), fmt(x["mean_b"], 3),
                         f"{x['p_holm']:.2g}", "n.s." if not x["p_holm"] < SMALL else
                         ("ours" if (x["mean_diff"] > 0) == (x["metric"] in HIGHER_IS_BETTER) else "prior")] for x in tests])
        md.append("")
        result[label] = dict(table=table, validity=val, tests=tests, distribution=dist)
    if UNSEEN in all_rows and SEEN in all_rows:
        u, s = all_rows[UNSEEN], all_rows[SEEN]
        recs = {r["rec_id"] for r in s}
        gaps = []
        methods = [m for m in dict.fromkeys(r["method"] for r in s) if not m.startswith("REF-")]
        for m in ["lsd_raw", *main, "clf_top1", "clf_top5"]:
            gaps += with_holm([dict(metric=m, method=n, **paired(by_material(u, n, m, recs), by_material(s, n, m, recs), seed)) for n in methods])
        result["seen_vs_unseen"] = gaps
        md += ["## Seen vs unseen materials, same recordings", "", "unseen − seen on the recordings tested in both splits (Holm within each metric).", ""]
        md += md_table(["Metric", "Method", "unseen", "seen", "difference [95 % CI]", "p (Holm)"],
                       [[LABEL[base(g["metric"])], g["method"], fmt(g["mean_a"], 3), fmt(g["mean_b"], 3),
                         f"{fmt(g['mean_diff'], 3, True)} [{fmt(g['lo'], 3, True)}, {fmt(g['hi'], 3, True)}]", f"{g['p_holm']:.2g}"] for g in gaps])
    write_json(run_out / "summary.json", result)
    write_md(run_out / "summary.md", md, echo=False)
    log(f"wrote {run_out / 'summary.md'}")
    return result
