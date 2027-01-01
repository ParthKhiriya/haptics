"""Round 3, the one test run of the chosen model (docs/19 §4, W4). Refuses to run with uncommitted code or a second time.

    uv run --no-sync --with vibromaf==0.0.8 python scripts/v3/test_run.py fit       # new models on both splits, ~35 min
    uv run --no-sync --with vibromaf==0.0.8 python scripts/v3/test_run.py report    # playback, all metrics, tests, ~40 min
    ... fit | report --rehearse      the same code on VALIDATION materials of two folds with tiny trainings -> cache/v3/rehearsal/

Main question: final model vs B4 as published and vs B4 with our playback, raw LSD on unseen materials (Wilcoxon over
materials, Holm over the two). The same two tests for the sound-only version are reported as a second family. Everything
else is secondary. Writes results/v3/test/. The generated clips stay in cache/outputs/round3/.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

from haptics.data.metadata import distinct_indices, read_shared_pairs
from haptics.data.splits import fold_indices
from haptics.v2.common import AI1, B4, B5, I1, M2, SEEN, SPLITS, UNSEEN, Run, selected_baselines
from haptics.v2.groups import GROUPS
from haptics.v2.prior_report import run_prior_metrics
from haptics.v3.common import code_hash, load_round3, load_unit, save_unit, signature
from haptics.v3.final import add_blends, check_no_leak, final_rows, guard, names, predict_new, read_choice, render
from haptics.v3.playback import BandExtension
from haptics.v3.report import read_scores, summarise

GROUP = "round3"
OLD = {"B1": "baselines", "M2": "audio", "AI1": "image", "I1": "image", "B4": "zhan", "B5": "cai"}   # method -> saved group
TAR = "C3_S1_M21"                                     # probably mislabelled (docs/19 §2)


class Rehearsal(Run):
    """Validation materials take the place of the test materials; nothing is read from or written to the real folders."""
    label = "rehearsal"

    def split(self, name: str) -> dict:
        s = super().split(name)
        return {**s, "folds": [{**f, "test_materials": f["val_materials"]} for f in s["folds"][:2]]}

    @property
    def target(self):
        return self.cfg.cache_dir / "v3" / "rehearsal"


def places(run: Run) -> dict:
    """Output folders, splits and the role of the saved round-2 outputs, for the real run and for the rehearsal."""
    if isinstance(run, Rehearsal):
        return dict(out=run.target / "test", fits=run.target / "final", clips=run.target / "outputs", splits=(UNSEEN,), role="val", quick=True)
    return dict(out=run.cfg.results_dir / "v3" / "test", fits=run.cfg.cache_dir / "v3" / "final", clips=run.store, splits=SPLITS, role="test", quick=False)


def parts(ctx, run: Run, label: str, fold: int) -> dict[str, np.ndarray]:
    s = run.split(label)
    idx = fold_indices(ctx.table, s, fold if "folds" in s else None)
    return {r: distinct_indices(ctx.table, idx[r]) if len(idx[r]) else np.array([], int) for r in ("train", "val", "test")}


def folds_of(run: Run, label: str) -> list[int]:
    s = run.split(label)
    return [f["fold"] for f in s["folds"]] if "folds" in s else [0]


def unit(run, choice, label, fold, p, epochs):
    sig = signature(choice=choice, code=code_hash("playback.py", "two_output.py", "kernel.py"), epochs=epochs,
                    parts={k: v.tolist() for k, v in p.items()})
    return places(run)["fits"] / f"{label}_fold{fold}.npz", sig


def fit(ctx, run: Run, choice: dict) -> None:
    pooled: dict[str, list] = {}
    for label in places(run)["splits"]:                   # the seen split has no stopping set: median epochs of the unseen folds
        for f in folds_of(run, label):
            p = parts(ctx, run, label, f)
            if not isinstance(run, Rehearsal):
                check_no_leak(ctx, np.concatenate([p["train"], p["val"]]), p["test"], seen=label == SEEN)
            ep = None if label == UNSEEN else pooled
            path, sig = unit(run, choice, label, f, p, ep)
            u = load_unit(path, sig)
            if u is None:
                t = time.time()
                specs, best = predict_new(ctx, choice, p["train"], p["val"] if len(p["val"]) else None, p["test"], ep,
                                          places(run)["quick"])
                u = dict(idx=p["test"], epochs=np.array(json.dumps(best)))
                for k, (full, frames) in specs.items():
                    u[f"full|{k}"] = full
                    if frames is not None:
                        u[f"frames|{k}"] = frames.astype(np.float16)
                save_unit(path, sig, **u)
                print(f"{label} fold {f}: {time.time() - t:.0f} s", flush=True)
            if label == UNSEEN:
                for k, v in json.loads(str(u["epochs"])).items():
                    pooled.setdefault(k, []).extend(v)


def saved_spectra(run: Run, ctx, label: str, fold: int, p: dict) -> dict:
    """Test spectra of the round-2 methods, extended to the full band with the fold's training vibrations."""
    ext = BandExtension().fit(ctx.full_db, p["train"])
    full = {"B1": selected_baselines(run.cfg)["B1"], "M2": M2, "AI1": AI1, "I1": I1, "B4": B4, "B5": B5}
    out, role = {}, places(run)["role"]
    for short, group in OLD.items():
        with np.load(run.store / group / f"{label}_fold{fold}.npz", allow_pickle=False) as d:
            i = json.loads(str(d["meta"]))["methods"].index(full[short])
            assert np.array_equal(d[f"m{i}_{role}_idx"], p["test"]), f"{short}: other test recordings"
            out[short] = (ext(d[f"m{i}_{role}_spec"]), None)
    return out


def saved_clips(run: Run, fold: int) -> dict[str, np.ndarray]:
    out = {}
    for group in dict.fromkeys(OLD.values()):
        with np.load(run.store / group / f"{UNSEEN}_fold{fold}.npz", allow_pickle=False) as d:
            for i, m in enumerate(json.loads(str(d["meta"]))["methods"]):
                out[m] = d[f"m{i}_val_wave"]
    return out


def make_outputs(ctx, run: Run, choice: dict) -> None:
    """Play everything and store it in the format of the round-2 runner, so that its metric report can read it."""
    pooled: dict[str, list] = {}
    for label in places(run)["splits"]:
        for f in folds_of(run, label):
            p = parts(ctx, run, label, f)
            path, sig = unit(run, choice, label, f, p, None if label == UNSEEN else pooled)
            u = load_unit(path, sig)
            if u is None:
                raise SystemExit(f"{path.name} is missing or outdated: run `fit` first")
            if label == UNSEEN:
                for k, v in json.loads(str(u["epochs"])).items():
                    pooled.setdefault(k, []).extend(v)
            specs = saved_spectra(run, ctx, label, f, p)
            specs |= {k.split("|")[1]: (v, u.get("frames|" + k.split("|")[1])) for k, v in u.items() if k.startswith("full|")}
            add_blends(specs, choice)
            final = final_rows(choice)[0][2:]
            waves = render(ctx, p["test"], specs, choice, noise_only=("I1", "B5"), noise_too=(final,))
            if isinstance(run, Rehearsal):                # the round-2 clips of the validation role, under their own names
                waves |= {m: w for m, w in saved_clips(run, f).items()}
            out = places(run)["clips"] / GROUP / f"{label}_fold{f}.npz"
            out.parent.mkdir(parents=True, exist_ok=True)
            arr = {}
            for i, (n, w) in enumerate(waves.items()):
                arr |= {f"m{i}_test_idx": p["test"], f"m{i}_test_wave": w.astype(np.float32)}
            np.savez(out, meta=np.array(json.dumps(dict(fold=f, methods=list(waves)))), **arr)
            print(f"played {label} fold {f}: {', '.join(waves)}", flush=True)


def report(ctx, run: Run, choice: dict) -> None:
    pl, seed = places(run), run.cfg.seed
    out = pl["out"]
    make_outputs(ctx, run, choice)
    sel, (final, sound) = selected_baselines(run.cfg), final_rows(choice)
    n = names(choice)
    order = [sel["B1"], "S-B1", B4, "S-B4", B5, "N-B5", I1, "N-I1", M2, "S-M2", AI1, "S-AI1", f"S-{n['sound']}", sound, f"S-{n['photo']}", final, f"N-{final[2:]}"]
    order = list(dict.fromkeys(order))
    res = run_prior_metrics(ctx, out, pl["clips"], [*GROUPS, "improve_final", GROUP], {s: run.split(s) for s in pl["splits"]},
                            read_shared_pairs(run.cfg.shared_pairs_csv, "vibration"), seed, ours=list(dict.fromkeys([final, sound])), prior=[B4, "S-B4"],
                            b1=sel["B1"], title=f"Round 3, test materials. Final model: {final}", order=order)
    summarise(read_scores(out, pl["splits"]), choice, out, seed, tar=TAR, old=dict(B4=B4, AI1=AI1, M2=M2), res=res)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage not in ("fit", "report"):
        print(__doc__)
        return 2
    cfg, ctx = load_round3()
    if "--rehearse" in sys.argv:
        run, choice = Rehearsal(cfg, False), read_choice(cfg)
    else:
        run, why = Run(cfg, False), guard(cfg.results_dir / "v3" / "test", "round3.json")
        if why:
            print(why)
            return 3
        choice = read_choice(cfg)
    {"fit": fit, "report": report}[stage](ctx, run, choice)
    return 0


if __name__ == "__main__":
    sys.exit(main())
