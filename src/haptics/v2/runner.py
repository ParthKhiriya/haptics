"""Fit and score methods fold by fold with the frozen harness, and keep what they generate.

``run_group`` calls the existing ``evaluation.run_split`` once per fold on unmodified methods. Each finished fold is
one file ``<store>/<group>/<split>_fold<k>.npz`` holding every method's waveforms and spectra, its scores and its
training state, so an interrupted run continues at the first missing fold. A file is reused only if its signature
(settings + split) is unchanged.

Seen split: it has no validation set, so the frozen rule applies: epochs / iterations / ridge alpha are the median
over the unseen folds (``fix_from_states``).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import zipfile
from pathlib import Path

import numpy as np

from haptics.data.metadata import distinct_indices
from haptics.data.splits import fold_indices
from haptics.evaluation import run_split

ROLES = ("val", "test")
STATE = ("best_epochs", "chosen_alphas", "best_iters", "betas")


class Recorder:
    """Delegates to a method and remembers the output of each role; the method itself is not touched."""

    def __init__(self, method, queries: dict[str, np.ndarray]):
        self.method, self.name, self.queries, self.out = method, method.name, queries, {}

    def fit(self, ctx, train_idx, val_idx=None):
        self.method.fit(ctx, train_idx, val_idx=val_idx)
        return self

    def predict(self, ctx, idx):
        wave, spec = self.method.predict(ctx, idx)
        role = next(r for r, q in self.queries.items() if np.array_equal(q, idx))
        self.out[role] = (np.asarray(idx), np.asarray(wave, np.float32),
                          None if spec is None else np.asarray(spec, np.float32))
        return wave, spec


def signature(settings: dict, split_part: dict, seed: int) -> str:
    part = {k: v for k, v in split_part.items() if k != "created"}
    blob = json.dumps(dict(s=settings, p=part, seed=seed), sort_keys=True, default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]


def _read_unit(path: Path, sig: str) -> dict | None:
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as d:
            meta = json.loads(str(d["meta"]))
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return None                                             # unreadable: fit this fold again
    return meta if meta["signature"] == sig else None


def _write_unit(path: Path, meta: dict, recorders: list[Recorder]) -> None:
    arrays = {"meta": np.array(json.dumps(meta))}
    for i, r in enumerate(recorders):
        for role, (idx, wave, spec) in r.out.items():
            arrays[f"m{i}_{role}_idx"], arrays[f"m{i}_{role}_wave"] = idx, wave
            if spec is not None:
                arrays[f"m{i}_{role}_spec"] = spec
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".part.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)                                       # a killed run never leaves a half-written fold


def run_group(ctx, split: dict, factory, store: Path, group: str, settings: dict, roles=ROLES, label: str | None = None,
              states: dict | None = None, before_fold=None, save_waves: bool = True, log=print) -> tuple[list[dict], dict[str, dict]]:
    """Returns (rows of the frozen harness, {method: pooled training state}).

    factory()       -> fresh list of methods for one fold (a wrapper may refer to a method listed before it)
    states          -> pooled states of the unseen folds; needed when the split has no validation recordings
    before_fold(k)  -> optional hook called before fold k is fitted (B5: see groups.py)
    label           -> file / row name of the split, when it is a variant of a frozen one
    save_waves      -> False keeps scores and states only (learning curve)
    """
    label = label or split["name"]
    folds = split["folds"] if "folds" in split else [None]
    rows, pooled = [], {}
    settings = {**settings, "roles": list(roles), "states": states}
    for f in folds:
        k = 0 if f is None else f["fold"]
        path = Path(store) / group / f"{label}_fold{k}.npz"
        sig = signature(settings, split if f is None else f, ctx.seed)
        meta = _read_unit(path, sig)
        if meta is None:
            idx = fold_indices(ctx.table, split, None if f is None else k)
            queries = {r: distinct_indices(ctx.table, idx[r]) for r in roles if len(idx[r])}
            methods = factory()
            if len(idx["val"]) == 0:
                fix_from_states(methods, states)
            if before_fold:
                before_fold(k, label)
            recs = [Recorder(m, queries) for m in methods]
            t = time.time()
            # the harness finds a fold by its position in the list, so a single fold is passed as number 0
            one = split if f is None else {**split, "folds": [{**f, "fold": 0}]}
            r = run_split(ctx, recs, one, log=lambda *_: None, roles=roles)
            for x in r:
                x["split"], x["fold"] = label, k
            meta = dict(signature=sig, group=group, split=label, fold=k, methods=[m.name for m in methods],
                        states={m.name: {a: getattr(m, a) for a in STATE if getattr(m, a, None)} for m in methods},
                        seconds=round(time.time() - t, 1), rows=json.loads(json.dumps(r, default=float)))
            _write_unit(path, meta, recs if save_waves else [])
            log(f"  {group} | {label} fold {k}: {len(methods)} methods in {meta['seconds']:.0f} s")
        else:
            log(f"  {group} | {label} fold {k}: already done, reused")
        rows += meta["rows"]
        for name, s in meta["states"].items():
            for a, v in s.items():
                pooled.setdefault(name, {}).setdefault(a, []).extend(v)
    return rows, pooled


def fix_from_states(methods, states: dict | None) -> None:
    """Frozen rule for a split without validation data: medians over the unseen folds (run_*.py ``final``)."""
    for m in methods:
        s = (states or {}).get(m.name, {})
        if s.get("best_epochs"):
            m.fixed_epochs = int(np.median(s["best_epochs"]))
        if s.get("chosen_alphas"):
            m.fixed_alpha = float(np.median(s["chosen_alphas"]))
        if s.get("best_iters"):
            m.fixed_iters = int(np.median(s["best_iters"]))


def load_outputs(store: Path, group: str, label: str, role: str = "test") -> dict[str, dict[str, np.ndarray]]:
    """{method: dict(idx, wave, fold)} over all saved folds of one split."""
    acc: dict[str, dict[str, list]] = {}
    for path in sorted((Path(store) / group).glob(f"{label}_fold*.npz")):
        if path.name.endswith(".part.npz"):
            continue
        with np.load(path, allow_pickle=False) as d:
            meta = json.loads(str(d["meta"]))
            for i, name in enumerate(meta["methods"]):
                if f"m{i}_{role}_idx" not in d:
                    continue
                a = acc.setdefault(name, dict(idx=[], wave=[], fold=[]))
                idx = d[f"m{i}_{role}_idx"]
                a["idx"].append(idx)
                a["wave"].append(d[f"m{i}_{role}_wave"])
                a["fold"].append(np.full(len(idx), meta["fold"]))
    return {m: {k: np.concatenate(v) for k, v in a.items()} for m, a in acc.items()}


def check_against_committed(rows: list[dict], committed: list[dict], method: str, tol_db: float) -> dict:
    """Compare a re-run with the committed per-recording scores (raw LSD, same recordings, all roles)."""
    ref = {(r["fold"], r["role"], r["rec_id"]): r["lsd_raw"] for r in committed if r["method"] == method}
    d = np.array([r["lsd_raw"] - ref[(r["fold"], r["role"], r["rec_id"])] for r in rows
                  if r["method"] == method and (r["fold"], r["role"], r["rec_id"]) in ref])
    n = sum(r["method"] == method for r in rows)
    ok = len(d) == n and n > 0 and abs(d.mean()) <= tol_db
    return dict(method=method, n=n, n_matched=len(d), mean_diff_db=float(d.mean()) if len(d) else float("nan"),
                mean_abs_diff_db=float(np.abs(d).mean()) if len(d) else float("nan"), tolerance_db=tol_db, ok=bool(ok))
