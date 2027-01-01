"""Round 3, the final exam: 15 materials no model or decision of this project has used (docs/19 W5). Runs once, after commit.

    uv run --no-sync python scripts/v3/exam.py        # ~50 min: all models are trained on the 184, then scored on the 15

``--rehearse`` runs the same code with validation materials of fold 0 in place of the new ones -> cache/v3/rehearsal/exam/.

Same settings as everywhere; without a stopping set the networks train for the median number of epochs of the five unseen
folds (the frozen rule of the seen split). 15 materials are few: read the differences and intervals first, then the p-values.
Writes results/v3/exam/.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from haptics.baselines import material_mean_spectra
from haptics.config import git_hash
from haptics.data.metadata import distinct_indices
from haptics.data.splits import fold_indices
from haptics.models.zhan import ZhanB4
from haptics.v2.common import AI1, M2, UNSEEN, Run, frozen_params, load_script, write_json, write_md
from haptics.v2.prior_metrics import fold_scales
from haptics.v2.tables import by_material, mean_of, write_csv
from haptics.v3.common import load_round3, score_all
from haptics.v3.final import add_blends, check_no_leak, final_rows, guard, load_with_new, names, new_networks, predict_new, read_choice, render
from haptics.v3.playback import BandExtension
from haptics.v3.report import SHOW, family, score_table, test_table


def epochs_of(cfg, run: Run) -> dict[str, list[int]]:
    """Best epochs of the unseen folds: M2 and AI1 from the round-2 outputs, the new networks from the test run."""
    out: dict[str, list[int]] = {}
    for group, name, short in (("audio", M2, "M2"), ("image", AI1, "AI1")):
        for f in range(5):
            with np.load(run.store / group / f"{UNSEEN}_fold{f}.npz", allow_pickle=False) as d:
                out.setdefault(short, []).extend(json.loads(str(d["meta"]))["states"][name]["best_epochs"])
    for f in range(5):
        path = cfg.cache_dir / "v3" / "final" / f"{UNSEEN}_fold{f}.npz"
        with np.load(path, allow_pickle=False) as d:
            for k, v in json.loads(str(d["epochs"])).items():
                out.setdefault(k, []).extend(v)
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    cfg, ctx = load_round3()
    run, rehearse = Run(cfg, False), "--rehearse" in sys.argv
    if rehearse:
        out, choice, epochs = cfg.cache_dir / "v3" / "rehearsal" / "exam", read_choice(cfg), {k: [2] for k in ("M2", "AI1", *new_networks(read_choice(cfg)))}
        idx = fold_indices(ctx.table, run.split(UNSEEN), 0)
        train, test = distinct_indices(ctx.table, idx["train"]), distinct_indices(ctx.table, idx["val"])
    else:
        out, why = cfg.results_dir / "v3" / "exam", guard(cfg.results_dir / "v3" / "exam", "summary.json")
        if why:
            print(why)
            return 3
        choice, epochs, train = read_choice(cfg), epochs_of(cfg, run), distinct_indices(ctx.table)
        ctx, new = load_with_new(cfg, ctx)
        test = distinct_indices(ctx.table, new)
    check_no_leak(ctx, train, test, seen=False)
    print(f"training on {len(train)} recordings of 184 materials; exam: {len(test)} recordings of {len(set(ctx.table['material'][test]))} materials", flush=True)

    specs, _ = predict_new(ctx, choice, train, None, test, epochs, quick=rehearse)
    cnn, img = frozen_params()
    ext, none = BandExtension().fit(ctx.full_db, train), np.array([], int)
    for short, m in (("M2", load_script("run_audio_models").build(["M3"], cnn)[0]), ("AI1", load_script("run_image_models").build(["AI1"], cnn, img)[0])):
        m.fixed_epochs = int(np.median(epochs[short]))
        specs[short] = (ext(m.fit(ctx, train, none).predict_spectrum(ctx, test)), None)
        print(f"{short} done", flush=True)
    b1 = material_mean_spectra(ctx, train)[1].mean(axis=0)
    specs["B1"] = (ext(np.repeat(b1[None], len(test), axis=0)), None)
    wave_b4, spec_b4 = ZhanB4(**(dict(epochs=1, decay_start=0, crops_per_pair=1) if rehearse else {})).fit(ctx, train).predict(ctx, test)
    specs["B4"] = (ext(spec_b4), None)
    print("B4 done", flush=True)
    add_blends(specs, choice)
    final, sound = final_rows(choice)
    waves = {"B4-zhan": (wave_b4, "sound")}
    waves |= {k: (w, "sound" if k.startswith("S-") else "vibration") for k, w in render(ctx, test, specs, choice, noise_too=(final[2:], "AI1", "M2")).items()}

    scales, rows = fold_scales(ctx.data.accel, ctx.features["zhan_vib_lms"], train), []
    for k, (w, base) in waves.items():
        rows += [dict(x, method=k) for x in score_all(ctx, test, w, base, scales)]
    same = {}
    for k in test:                                            # yardstick: another real recording of the same material
        o = [j for j in test if ctx.table["material"][j] == ctx.table["material"][k] and ctx.table["vib_piece"][j] != ctx.table["vib_piece"][k]]
        for j in o:
            same.setdefault(int(k), []).append(int(j))
    for k, js in same.items():
        for j in js:
            rows += [dict(x, method="REF-ceiling") for x in score_all(ctx, [k], ctx.data.accel[[j]], "vibration", scales)]
    write_csv(out / "per_recording.csv", rows)
    n = names(choice)
    order = list(dict.fromkeys(["REF-ceiling", "S-B1", "B4-zhan", "S-B4", "N-M2", "S-M2", "N-AI1", "S-AI1", "S-K-sound", "S-K", f"S-{n['sound']}", sound, f"S-{n['photo']}", final, f"N-{final[2:]}"]))
    b4 = ("B4-zhan", "S-B4")
    main_t, like = family(rows, [(final, b) for b in b4], "lsd_raw", cfg.seed), family(rows, [(sound, b) for b in b4], "lsd_raw", cfg.seed)
    other = [t for m in ("lms_rmse", "lms_ssim", "env_r") for t in family(rows, [(final, b) for b in b4], m, cfg.seed)]
    mats = sorted(set(ctx.table["material"][test]))
    per = {m: {k: by_material(rows, k, "lsd_raw").get(m) for k in (final, "B4-zhan", "S-B4", "S-AI1")} for m in mats}
    name = {m: str(ctx.table["name_en"][ctx.table["material"] == m][0]) for m in mats}
    md = ["# Round 3: final exam on 15 untouched materials", "", f"Generated file. Trained on the 184, scored once on {len(test)} recordings of {len(mats)} new materials. Final model: **{final}**.", "",
          *score_table(rows, order), "", "## Final model against Zhan, raw LSD", "", *test_table(main_t), "", "## Sound only against Zhan, raw LSD", "", *test_table(like), "",
          "## Secondary (Holm within each metric)", "", *test_table(other), "", "## Per material, raw LSD", "",
          "| Material | " + " | ".join(next(iter(per.values()))) + " |", "|" + "---|" * 5,
          *(f"| {name[m]} ({m}) | " + " | ".join("n/a" if v is None else f"{v:.2f}" for v in d.values()) + " |" for m, d in per.items())]
    write_md(out / "exam.md", md)
    write_json(out / "summary.json", dict(commit=git_hash(), choice=choice, final=final, sound=sound, main=main_t, like_for_like=like, secondary=other, per_material=per,
                                          means={k: {m: mean_of(by_material(rows, k, m)) for m, _, _ in SHOW} for k in order}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
