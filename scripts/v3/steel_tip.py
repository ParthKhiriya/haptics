"""Round 3 on the steel tip: new playback and kernel model on the saved round-2 steel networks (docs/19 §4, "Steel tip").

    uv run --no-sync --with vibromaf==0.0.8 python scripts/v3/steel_tip.py run                # once, ~15 min
    uv run --no-sync --with vibromaf==0.0.8 python scripts/v3/steel_tip.py run --rehearse     # two folds, VALIDATION materials

Nothing is chosen on steel data: model, playback and weights are the ones selected on the finger. Steel sound and
vibration are not coupled at any offset (docs/04), so the networks are the material-level fits of round 2 and no metric
here can judge the timing. Writes results/v3/steel/; the clips stay in cache/outputs/steel/round3/.

Row names: M1, AI1m = steel networks (sound; sound + photo), B4w = Zhan trained on random pairs within a material,
S-x = played with the sound as carrier, N-x = the same exact spectrum played as noise, +K = averaged with the kernel model.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np

from haptics.config import git_hash, load_config
from haptics.data.metadata import distinct_indices, read_shared_pairs
from haptics.data.splits import fold_indices, load_split
from haptics.v2.common import SPLITS, UNSEEN, fmt, md_table, selected_baselines, write_json, write_md
from haptics.v2.prior_report import run_prior_metrics
from haptics.v2.steel import AI1S, B4S, M1S, steel_config, steel_context
from haptics.v2.tables import by_material, mean_of
from haptics.v3.common import code_hash
from haptics.v3.final import check_no_leak, read_choice, render, uncommitted
from haptics.v3.kernel import KernelSpectrum
from haptics.v3.playback import BandExtension, carrier_signal, full_log_psd
from haptics.v3.report import family, read_scores, test_table, without

GROUP = "round3"
OLD = {"M1": ("ours", M1S), "AI1m": ("ours", AI1S), "B4w": ("zhan", B4S)}            # short name -> round-2 group, method
FINAL, SOUND, CONTROL = "S-AI1m+K", "S-M1+K", "N-AI1m+K"
TAR = "C3_S1_M21"                                     # probably mislabelled (docs/19 §2)
SHOW = (("lsd_raw", "raw LSD ↓", 2), ("lsd_shape", "shape LSD ↓", 2), ("lms_rmse_stored", "spectrogram RMSE ↓", 3),
        ("lms_ssim_stored", "spectrogram SSIM ↑", 3), ("env_sd_err", "fluctuation error ↓", 2))
FROZEN = ("src", "configs", "splits", "meta", "results/v3/selection.json")           # must equal the last commit


class Places(NamedTuple):
    out: Path                                         # tables
    clips: Path                                       # generated clips, parent of GROUP
    splits: tuple
    role: str                                         # which saved round-2 outputs are read
    n_folds: int


def places(cfg, rehearse: bool) -> Places:
    if rehearse:
        d = cfg.cache_dir / "v3" / "rehearsal" / "steel"
        return Places(d / "tables", d / "outputs", (UNSEEN,), "val", 2)
    return Places(cfg.results_dir / "v3" / "steel", cfg.cache_dir / "outputs" / "steel", SPLITS, "test", 5)


def steel_split(sc, pl: Places, name: str) -> dict:
    """The steel split. Rehearsal: validation materials of the first folds in place of the test materials."""
    s = load_split(sc.splits_dir / f"{name}.json")
    if pl.role == "val":
        s = {**s, "folds": [{**f, "test_materials": f["val_materials"], "val_materials": []} for f in s["folds"][:pl.n_folds]]}
    return s


def parts(ctx, split: dict, fold: int) -> tuple[np.ndarray, np.ndarray]:
    """(recordings the kernel model may learn from, test recordings), copies removed."""
    idx = fold_indices(ctx.table, split, fold if "folds" in split else None)
    learn = np.concatenate([distinct_indices(ctx.table, idx[r]) for r in ("train", "val") if len(idx[r])])
    return learn, distinct_indices(ctx.table, idx["test"])


def folds_of(split: dict) -> list[int]:
    return [f["fold"] for f in split["folds"]] if "folds" in split else [0]


def load_steel():
    """(config, steel config, context) with the steel sound's AST features, full-band spectra and sound carriers."""
    from haptics.embeddings import ast_embeddings
    cfg = load_config()
    sc = steel_config(cfg)
    ctx, fin = steel_context(cfg, sc, selected_baselines(cfg)["B0"].split("-", 1)[1])
    path = sc.cache_dir / "embeddings" / "audio_ast_mean.npy"
    if not path.exists():
        old = np.load(cfg.cache_dir / "embeddings" / "audio_ast_mean.npy")[:8]                   # same extractor as the finger?
        again = ast_embeddings(fin.data.sound[:8], log=lambda *_: None)["ast_mean"]
        if not np.allclose(old, again, atol=0.02):
            raise RuntimeError(f"the AST features cannot be reproduced (max difference {np.abs(old - again).max():.3f})")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, ast_embeddings(ctx.data.sound, log=lambda *_: None)["ast_mean"].astype(np.float32))
        print(f"wrote {path}", flush=True)
    ctx.features["audio_ast_mean"] = np.load(path)
    ctx.full_db = full_log_psd(ctx.data.accel)
    ctx.carrier = carrier_signal(ctx.data.sound)
    return cfg, sc, ctx


def saved(store: Path, label: str, fold: int, role: str, test: np.ndarray, b1: str, what: str) -> dict[str, np.ndarray]:
    """Round-2 steel outputs of one fold. ``what``: "spec" (84 bins) or "wave"."""
    out = {}
    for short, (group, method) in {"B1": ("baselines", b1), **OLD}.items():
        with np.load(store / group / f"{label}_fold{fold}.npz", allow_pickle=False) as d:
            i = json.loads(str(d["meta"]))["methods"].index(method)
            if not np.array_equal(d[f"m{i}_{role}_idx"], test):
                raise RuntimeError(f"{short}: saved for other recordings")
            out[short] = d[f"m{i}_{role}_{what}"]
    return out


def spectra(ctx, old: dict[str, np.ndarray], learn: np.ndarray, test: np.ndarray) -> dict:
    """{name: (full-band spectrum, None)} of the saved methods, the kernel models and the blends."""
    ext = BandExtension().fit(ctx.full_db, learn)
    out = {k: ext(v) for k, v in old.items()}
    out["K"] = KernelSpectrum().fit(ctx, learn).predict_full(ctx, test)
    out["K-sound"] = KernelSpectrum(use_image=False).fit(ctx, learn).predict_full(ctx, test)
    out["AI1m+K"], out["M1+K"] = (out["AI1m"] + out["K"]) / 2, (out["M1"] + out["K-sound"]) / 2
    return {k: (v, None) for k, v in out.items()}


def make_outputs(ctx, sc, cfg, pl: Places, choice: dict) -> None:
    b1, store = selected_baselines(cfg)["B1"], cfg.cache_dir / "outputs" / "steel"
    for label in pl.splits:
        split = steel_split(sc, pl, label)
        for f in folds_of(split):
            learn, test = parts(ctx, split, f)
            check_no_leak(ctx, learn, test, seen="folds" not in split)
            specs = spectra(ctx, saved(store, label, f, pl.role, test, b1, "spec"), learn, test)
            waves = render(ctx, test, specs, choice, noise_too=("AI1m+K",))
            if pl.role == "val":                      # the report reads the round-2 test clips itself, not the validation clips
                names = {"B1": b1, **{k: m for k, (_, m) in OLD.items()}}
                waves |= {names[k]: w for k, w in saved(store, label, f, "val", test, b1, "wave").items()}
            path = pl.clips / GROUP / f"{label}_fold{f}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            arr = {}
            for i, w in enumerate(waves.values()):
                arr |= {f"m{i}_test_idx": test, f"m{i}_test_wave": w.astype(np.float32)}
            np.savez(path, meta=np.array(json.dumps(dict(fold=f, methods=list(waves)))), **arr)
            print(f"played {label} fold {f}: {len(test)} clips, {len(waves)} methods", flush=True)


def table(rows: list[dict], methods: list[str]) -> list[str]:
    have = {r["method"] for r in rows}
    return md_table(["Method", *(h for _, h, _ in SHOW)],
                    [[m, *(fmt(mean_of(by_material(rows, m, k)), d) for k, _, d in SHOW)] for m in methods if m in have])


def wins(rows: list[dict], a: str, b: str) -> tuple[int, int]:
    x, y = by_material(rows, a, "lsd_raw"), by_material(rows, b, "lsd_raw")
    m = set(x) & set(y)
    return sum(x[k] < y[k] for k in m), len(m)


def summarise(scores: dict[str, list[dict]], res: dict, out: Path, seed: int, b1: str) -> dict:
    """All tests of docs/19 §4, "Steel tip"."""
    b4 = (B4S, "S-B4w")
    order = ["REF-ceiling", b1, "S-B1", B4S, "S-B4w", M1S, "S-M1", AI1S, "S-AI1m", "S-K-sound", "S-K", SOUND, FINAL, CONTROL, "REF-floor"]
    obj = dict(commit=git_hash(), final=FINAL, sound=SOUND, splits={})
    md = ["# Round 3: steel tip", "", "Generated file. Nothing was chosen on steel data. S- = played with the sound as carrier, N- = exact spectrum with",
          f"noise, +K = averaged with the kernel model. Final model: **{FINAL}**; sound only: **{SOUND}**. Steel sound and vibration are not",
          "aligned: spectrogram metrics compare the clips as stored, and the timing cannot be judged.", ""]
    for label, rows in scores.items():
        main = family(rows, [(FINAL, b) for b in b4], "lsd_raw", seed)
        like = family(rows, [(SOUND, b) for b in b4], "lsd_raw", seed)
        no_tar = family(without(rows, TAR), [(FINAL, b) for b in b4], "lsd_raw", seed)
        steps = family(rows, [("S-AI1m", AI1S), (FINAL, "S-AI1m")], "lsd_raw", seed)
        carrier = family(rows, [(FINAL, CONTROL)], "env_sd_err", seed)
        second = [t for m, *_ in SHOW[1:] for t in family(rows, [(a, b) for a in (FINAL, SOUND) for b in b4], m, seed)]
        dist = res[label]["distribution"] or {}
        kid = {m: dist[m]["kid"] for m in order if m in dist}
        count = {f"{a} vs {b}": wins(rows, a, b) for a in (FINAL, SOUND) for b in b4}
        md += [f"## {label} ({len(by_material(rows, FINAL, 'lsd_raw'))} materials)", "", *table(rows, order), "",
               "KID x 1000 (realism of the whole set, lower is better): " + ", ".join(f"{k} {v:.0f}" for k, v in kid.items()), "",
               "**Main question: final model against Zhan, raw LSD**", "", *test_table(main), "",
               "Materials where ours is better: " + "; ".join(f"{k}: {n} of {t}" for k, (n, t) in count.items()), "",
               f"Without {TAR} (probably mislabelled):", "", *test_table(no_tar), "", "**Sound only against Zhan, raw LSD**", "", *test_table(like), "",
               "**What each step adds, raw LSD**", "", *test_table(steps), "", "**Sound carrier against noise, same spectrum**", "", *test_table(carrier), "",
               "**Secondary metrics (Holm within each metric)**", "", *test_table(second), ""]
        obj["splits"][label] = dict(main=main, main_without_tar=no_tar, like_for_like=like, steps=steps, carrier=carrier, secondary=second, kid=kid, wins=count,
                                    means={m: {k: mean_of(by_material(rows, m, k)) for k, *_ in SHOW} for m in order})
    obj["code"] = dict(v3=code_hash("playback.py", "kernel.py", "final.py"), script=hashlib.sha1(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12])
    write_json(out / "steel.json", obj)
    write_md(out / "steel.md", md)
    return obj


def refuse(out: Path) -> str | None:
    """Reason not to run, or None."""
    if (out / "steel.json").exists():
        return f"{out} already holds results: the steel run happens once (docs/19 §4)"
    dirty = uncommitted(FROZEN)
    return "model, playback, splits and metadata must be the committed ones, these files differ:\n  " + "\n  ".join(dirty) if dirty else None


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    if sys.argv[1:2] != ["run"]:
        print(__doc__)
        return 2
    rehearse = "--rehearse" in sys.argv
    pl = places(load_config(), rehearse)
    why = None if rehearse else refuse(pl.out)
    if why:
        print(why)
        return 3
    cfg, sc, ctx = load_steel()
    choice = read_choice(cfg)
    if choice["final"] != "AI1+K":
        raise SystemExit(f"this script plays the choice AI1+K, selection.json says {choice['final']}")
    make_outputs(ctx, sc, cfg, pl, choice)
    b1 = selected_baselines(cfg)["B1"]
    groups = [GROUP] if rehearse else ["baselines", "ours", "zhan", GROUP]
    res = run_prior_metrics(ctx, pl.out, pl.clips, groups, {s: steel_split(sc, pl, s) for s in pl.splits}, read_shared_pairs(sc.shared_pairs_csv, "vibration"),
                            cfg.seed, ours=[FINAL, SOUND], prior=[B4S, "S-B4w"], b1=b1, title=f"Round 3, steel tip. Final model: {FINAL}",
                            order=[b1, "S-B1", B4S, "S-B4w", M1S, "S-M1", AI1S, "S-AI1m", SOUND, FINAL, CONTROL])
    summarise(read_scores(pl.out, pl.splits), res, pl.out, cfg.seed, b1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
