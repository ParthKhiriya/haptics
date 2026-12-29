"""Part E: improvement round 2 (tap sound, time-varying output), with a selection rule fixed in advance.

    python scripts/v2/improve.py select [--no-tap]     # validation materials only; test folds are never scored
    python scripts/v2/improve.py final                 # one test run of the adopted candidates

Candidates, all on top of the frozen models with frozen hyperparameters (nothing is tuned):
  M2+tap, AI1+tap        the frozen fusion network with the tap sound as (part of) its second input (v2/tap.py)
  TV-<mode>-M2 / -AI1    time-varying playback of the unchanged predictions (v2/time_varying.py)
Rule (v2/selection.py): two different validation splits; an accuracy candidate must improve raw LSD by >= 0.10 dB on
both. Time-varying candidates must improve both envelope measures on both splits and cost at most 0.05 dB LSD.
All candidates are reported, adopted or not. The frozen M2 / AI1 stay the main, pre-registered results.
Writes results/v2/improve/.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from haptics.models.audio_methods import CNNConfig
from haptics.models.image_methods import ImageCNN, ImageConfig
from haptics.v2.common import AI1, M2, SEEN, SPLITS, UNSEEN, fmt, frozen_params, load_script, md_table, open_run, parser, write_json, write_md
from haptics.v2.derived_splits import second_validation_split
from haptics.v2.prior_metrics import envelope_scores, time_base
from haptics.v2.runner import load_outputs, run_group
from haptics.v2.selection import select
from haptics.v2.tables import by_material, mean_of, paired, with_holm, write_csv
from haptics.v2.tap import add_tap_inputs, tap_matrix
from haptics.v2.time_varying import MODES, TimeVarying

SHORT = {M2: "M2", AI1: "AI1"}
METRICS = ("lsd_raw", "lsd_shape", "rms_err_db", "env_sd_err", "env_r")


def candidates(tap: bool) -> dict[str, dict]:
    out = {f"{s}+tap": dict(base=b, kind="accuracy") for b, s in SHORT.items()} if tap else {}
    out.update({f"TV-{m}-{s}": dict(base=b, kind="time_varying") for b, s in SHORT.items() for m in MODES})
    return out


def make_factory(cnn: dict, img: dict, names):
    """Methods needed for the candidates ``names``: their base models first, then the candidates."""
    audio, image, enc = load_script("run_audio_models").build, load_script("run_image_models").build, img["encoder"]
    cand = candidates(True)
    paired_cfg = CNNConfig(**{**cnn, "target": "paired", "n_seg": 3})

    def factory():
        bases = {b for n in names for b in (cand[n]["base"],)}
        ms = {}
        if M2 in bases:
            ms[M2] = audio(["M3"], cnn)[0]
        if AI1 in bases:
            ms[AI1] = image(["AI1"], cnn, img)[0]
        for n in names:
            b = cand[n]["base"]
            if n.endswith("+tap"):
                e = "tap" if b == M2 else f"{enc}+tap"
                ms[n] = ImageCNN(n, paired_cfg, ImageConfig(encoder=e, use_audio=True, **img["audio_image"]))
            else:
                ms[n] = TimeVarying(ms[b], n[3:].rsplit("-", 1)[0], SHORT[b])
        return list(ms.values())
    return factory


def with_envelopes(ctx, rows: list[dict], store, group: str, label: str, roles) -> list[dict]:
    """Add the envelope measures, computed from the saved waveforms, to the harness rows."""
    t, env = ctx.table, {}
    for role in roles:
        for m, d in load_outputs(store, group, label, role).items():
            for k, w, f in zip(d["idx"], d["wave"], d["fold"]):
                env[(m, int(f), role, str(t["rec_id"][k]))] = envelope_scores(
                    w.astype(float), ctx.data.accel[k].astype(float), float(t["align_lag_ms"][k]), bool(t["align_coupled"][k]), time_base(m))
    return [{**r, **env[(r["method"], r["fold"], r["role"], r["rec_id"])]} for r in rows]


def scores_of(rows, method) -> dict[str, float]:
    return {m: mean_of(by_material(rows, method, m)) for m in METRICS}


def do_select(run, ctx, tap: bool) -> None:
    cnn, img = frozen_params(run.smoke)
    cand = candidates(tap)
    first = run.split(UNSEEN)
    splits = {"validation_1": first, "validation_2": second_validation_split(ctx.table, first, run.cfg.seed)}
    scores, all_rows = {}, []
    for label, s in splits.items():
        rows, _ = run_group(ctx, s, make_factory(cnn, img, list(cand)), run.store, "improve_select",
                            dict(cnn=cnn, img=img, candidates=list(cand)), roles=("val",), label=label)
        rows = with_envelopes(ctx, rows, run.store, "improve_select", label, ("val",))
        all_rows += rows
        for m in dict.fromkeys(r["method"] for r in rows):
            scores.setdefault(m, []).append(scores_of(rows, m))
    sel = select(scores, cand)
    if run.smoke:                                                   # so that the final step is exercised too
        sel["adopted"] = list(cand)
    out = run.out / "improve"
    write_csv(out / "selection_per_recording.csv", all_rows)
    write_json(out / "selection.json", dict(**sel, tap=tap, smoke=run.smoke))
    lines = ["# Improvement round 2: selection on validation materials", "",
             "Generated file. Test folds were not scored. Two different validation splits; every candidate is listed.", "",
             f"Rule: accuracy candidates need >= {sel['rule']['min_gain_db']:.2f} dB better raw LSD on both splits; time-varying candidates need "
             f"both envelope measures better on both splits at a raw-LSD cost of at most {sel['rule']['max_lsd_cost_db']:.2f} dB.", ""]
    body = []
    for c in sel["candidates"]:
        for i in (0, 1):
            b, s = c["base_scores"][i], c["scores"][i]
            body.append([c["name"] if i == 0 else "", i + 1, *(f"{fmt(b[m])} → {fmt(s[m])}" for m in ("lsd_raw", "rms_err_db", "env_sd_err", "env_r")),
                         ("**adopted**" if c["adopted"] else "passes, not the best" if c["passes_rule"] else "not adopted") if i == 0 else ""])
    lines += md_table(["Candidate", "Validation split", "raw LSD (dB)", "level error (dB)", "envelope SD error (dB)", "envelope correlation", "Decision"], body)
    write_md(out / "selection.md", lines)


def do_final(run, ctx) -> int:
    out = run.out / "improve"
    path = out / "selection.json"
    if not path.exists():
        print("run `improve.py select` first")
        return 2
    sel = json.loads(path.read_text(encoding="utf-8"))
    names = sel["adopted"]
    if not names:
        write_md(out / "final.md", ["# Improvement round 2: test run", "", "No candidate passed the selection rule, so nothing was run on the test "
                                    "folds. The frozen M2 and AI1 stand. See selection.md for every candidate."])
        return 0
    cnn, img = frozen_params(run.smoke)
    cand, states, result = candidates(True), None, dict(adopted=names)
    md = ["# Improvement round 2: test run of the adopted candidates (post hoc)", "",
          "Generated file. Post hoc: chosen on validation materials after the frozen models were evaluated. The frozen M2 and AI1 remain the main results.", ""]
    for name in SPLITS:
        roles = ("val", "test") if name == UNSEEN else ("test",)
        rows, st = run_group(ctx, run.split(name), make_factory(cnn, img, names), run.store, "improve_final",
                             dict(cnn=cnn, img=img, names=names), roles=roles, states=states)
        states = states or st
        rows = with_envelopes(ctx, rows, run.store, "improve_final", name, roles)
        write_csv(out / f"{name}_per_recording.csv", rows)
        test = [r for r in rows if r["role"] == "test"]
        methods = list(dict.fromkeys(r["method"] for r in test))
        tests = [t for metric in METRICS for t in with_holm(
            [dict(metric=metric, method=n, base=cand[n]["base"], **paired(by_material(test, n, metric), by_material(test, cand[n]["base"], metric), run.cfg.seed))
             for n in names])]
        result[name] = dict(scores={m: scores_of(test, m) for m in methods}, tests=tests)
        md += [f"## {name} (test)", ""]
        md += md_table(["Method", "raw LSD ↓", "shape LSD ↓", "level error ↓", "envelope SD error ↓", "envelope correlation ↑"],
                       [[m, *(fmt(result[name]["scores"][m][k]) for k in METRICS)] for m in methods])
        md += ["", "Difference to the base model (Wilcoxon over materials, Holm within each metric):", ""]
        md += md_table(["Metric", "Candidate", "Base", "difference [95 % CI]", "p (Holm)"],
                       [[t["metric"], t["method"], t["base"], f"{fmt(t['mean_diff'], 2, True)} [{fmt(t['lo'], 2, True)}, {fmt(t['hi'], 2, True)}]",
                         f"{t['p_holm']:.2g}"] for t in tests])
        md.append("")
    write_json(out / "final.json", result)
    write_md(out / "final.md", md)
    return 0


def main(argv=None) -> int:
    ap = parser(__doc__)
    ap.add_argument("mode", choices=("select", "final"))
    ap.add_argument("--no-tap", action="store_true", help="leave the tap candidates out")
    args = ap.parse_args(argv)
    run = open_run(args)
    from haptics.context import load_context
    ctx = load_context(run.cfg, images=True)
    tap = not args.no_tap
    if args.mode == "final":
        p = run.out / "improve" / "selection.json"
        tap = p.exists() and any(n.endswith("+tap") for n in json.loads(p.read_text(encoding="utf-8"))["adopted"])
    if tap:
        path = run.feat / "tap_sounds.npz"
        if not path.exists():
            print(f"{path} not found: run scripts/v2/prepare_tap.py first, or use --no-tap")
            return 2
        mats = list(np.load(run.cfg.cache_dir / "embeddings" / "materials" / "materials.npy"))
        add_tap_inputs(ctx, tap_matrix(path, mats), frozen_params()[1]["encoder"])
    if args.mode == "final":
        return do_final(run, ctx)
    do_select(run, ctx, tap)
    return 0


if __name__ == "__main__":
    sys.exit(main())
