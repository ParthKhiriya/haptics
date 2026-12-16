"""Per-recording metadata table (meta/lmt184_recordings.csv).

One row per recording (920), in cache order. Columns:

=====================  ==========================================================================
rec_id                 file stem, unique (e.g. C1_S1_M1_P1_X1_I1)
material               official key (e.g. C1_S1_M01)
group                  material group used for splitting: materials that share any recording are
                       merged (only brass/bronze, C7_S3_M02+C7_S3_M03), otherwise the material key
cls, subclass          class 1..8, subclass, taken from the material key (folder). The struct fields are
                       wrong for C6_S1_M8_P4_X1_I5 (labelled 'foam glass', class 5; its signals overlap
                       the diabase I4 window, so only the labels are wrong)
instance               1..5 from the file name; instance_field = the (unreliable) struct field
name_en                English material name (majority label of the material's five files)
vib_copy_group         copy-group id of the bare-finger vibration (dedup.py)
vib_is_rep             1 for the representative (lowest index) of its copy group
n_distinct_vib         number of distinct vibration copy groups in the recording's material
snd_copy_group         copy-group id of the bare-finger sound (band-passed, at 3 kHz)
vib_piece              independent vibration piece: connected component of copies and windows that
                       share samples (many instances are 1 s windows cut every 0.5 s from one recording)
snd_piece              the same for the sound (sound windows were cut every 0.34 s)
joint_piece            connected component over both: recordings in different joint pieces share no
                       vibration and no sound samples
align_lag_ms           sound->vibration lag used (rule lag or 43 ms; alignment.py)
align_coh              mean coherence at that lag
align_coupled          1 if coupled (above the 99th percentile of the control)
align_usable_s         seconds of aligned overlap after the shift
=====================  ==========================================================================
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import numpy as np

from haptics.data.alignment import score_alignment
from haptics.data.dedup import copy_groups, shared_sample_pairs, union_find_labels
from haptics.data.lmt184 import LMT184Sliding
from haptics.dsp import highpass_accel, sound_to_accel_rate

SHARED_COLUMNS = ["signal", "rec_a", "rec_b", "corr", "lag_samples"]

COLUMNS = ["rec_id", "material", "group", "cls", "subclass", "instance", "instance_field", "name_en",
           "vib_copy_group", "vib_is_rep", "n_distinct_vib", "snd_copy_group",
           "vib_piece", "snd_piece", "joint_piece",
           "align_lag_ms", "align_coh", "align_coupled", "align_usable_s"]
_INT = {"cls", "subclass", "instance", "instance_field", "vib_copy_group", "vib_is_rep", "n_distinct_vib",
        "snd_copy_group", "vib_piece", "snd_piece", "joint_piece", "align_coupled"}
_FLOAT = {"align_lag_ms", "align_coh", "align_usable_s"}


def material_groups(material: np.ndarray, *copy_labels: np.ndarray) -> np.ndarray:
    """Merge materials that share a copy group in any of `copy_labels`. Returns a group key per recording."""
    mats = sorted(set(material.tolist()))
    idx = {m: i for i, m in enumerate(mats)}
    pairs = []
    for labels in copy_labels:
        for g in np.unique(labels):
            ms = sorted({idx[m] for m in material[labels == g]})
            pairs += [(ms[0], m) for m in ms[1:]]
    lab = union_find_labels(len(mats), pairs)
    key = {}
    for g in np.unique(lab):
        members = [mats[i] for i in np.flatnonzero(lab == g)]
        key[g] = "+".join(members)
    return np.array([key[lab[idx[m]]] for m in material])


def _pieces(n: int, pairs, *copy_labels: np.ndarray) -> np.ndarray:
    edges = [(i, j) for i, j, *_ in pairs]
    for lab in copy_labels:
        for g in np.unique(lab):
            ix = np.flatnonzero(lab == g)
            edges += [(ix[0], k) for k in ix[1:]]
    return union_find_labels(n, edges)


def build_recordings_table(data: LMT184Sliding, seed: int):
    """Returns (table, shared-sample pairs, summary)."""
    snd3k = sound_to_accel_rate(data.sound)
    vib_cg, _ = copy_groups(data.accel)
    snd_cg, _ = copy_groups(snd3k)
    group = material_groups(data.material, vib_cg, snd_cg)

    vib_pairs = shared_sample_pairs(highpass_accel(data.accel), group)
    snd_pairs = shared_sample_pairs(snd3k, group)
    vib_piece = _pieces(len(data), vib_pairs, vib_cg)
    snd_piece = _pieces(len(data), snd_pairs, snd_cg)
    joint_piece = _pieces(len(data), vib_pairs + snd_pairs, vib_cg, snd_cg)
    shared = ([dict(signal="vibration", rec_a=data.rec_id[i], rec_b=data.rec_id[j], corr=r, lag_samples=l)
               for i, j, r, l in vib_pairs] +
              [dict(signal="sound", rec_a=data.rec_id[i], rec_b=data.rec_id[j], corr=r, lag_samples=l)
               for i, j, r, l in snd_pairs])

    is_rep = np.zeros(len(data), dtype=int)
    for g in np.unique(vib_cg):
        is_rep[np.flatnonzero(vib_cg == g)[0]] = 1
    n_distinct = np.array([len(np.unique(vib_cg[data.material == m])) for m in data.material])

    al = score_alignment(data.accel, data.sound, data.instance, group, seed=seed)

    cls = np.array([int(m.split("_")[0][1:]) for m in data.material])
    subclass = np.array([int(m.split("_")[1][1:]) for m in data.material])
    name = {m: Counter(data.name_en[data.material == m].tolist()).most_common(1)[0][0]
            for m in set(data.material.tolist())}
    table = dict(
        rec_id=data.rec_id, material=data.material, group=group, cls=cls, subclass=subclass,
        instance=data.instance, instance_field=data.instance_field,
        name_en=np.array([name[m] for m in data.material]),
        vib_copy_group=vib_cg, vib_is_rep=is_rep, n_distinct_vib=n_distinct, snd_copy_group=snd_cg,
        vib_piece=vib_piece, snd_piece=snd_piece, joint_piece=joint_piece,
        align_lag_ms=al["lag_ms"], align_coh=al["coh"], align_coupled=al["coupled"].astype(int),
        align_usable_s=al["usable_s"],
    )
    merged = sorted({g for g in group.tolist() if "+" in g})
    coupled = al["coupled"]
    summary = {
        "recordings": len(data),
        "struct labels disagreeing with the folder (class/subclass/name)": [
            str(r) for r, c, s, n, m in zip(data.rec_id, data.cls, data.subclass, data.name_en, data.material)
            if c != int(m.split("_")[0][1:]) or s != int(m.split("_")[1][1:]) or n != name[m]],
        "materials": len(set(data.material.tolist())),
        "material groups (for splitting)": len(set(group.tolist())),
        "merged groups (shared recordings)": merged,
        "distinct vibrations (copy groups)": len(np.unique(vib_cg)),
        "distinct sounds (copy groups)": len(np.unique(snd_cg)),
        "min distinct vibrations per material": int(n_distinct.min()),
        "vibration window pairs sharing samples": len(vib_pairs),
        "sound window pairs sharing samples": len(snd_pairs),
        "materials by number of independent vibration pieces": _count_per_material(data.material, vib_piece),
        "materials by number of joint pieces (no shared vib or sound)": _count_per_material(data.material, joint_piece),
        "alignment threshold (99th pct control)": round(al["threshold"], 4),
        "coupled recordings": f"{int(coupled.sum())}/{len(data)} in "
                              f"{len(set(data.material[coupled].tolist()))} materials",
        "coupled per instance I1..I5": [int(coupled[data.instance == i].sum()) for i in range(1, 6)],
        "aligned clip duration (min; windows overlap, so unique signal is less)":
            round(float(al["usable_s"][coupled].sum()) / 60, 1),
    }
    return table, shared, summary


def _count_per_material(material: np.ndarray, labels: np.ndarray) -> dict[int, int]:
    c = Counter(len(set(labels[material == m].tolist())) for m in sorted(set(material.tolist())))
    return dict(sorted(c.items()))


def write_shared_pairs(shared: list[dict], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SHARED_COLUMNS)
        w.writeheader()
        for r in shared:
            w.writerow({**r, "corr": f"{r['corr']:.4f}"})


def read_shared_pairs(path: Path, signal: str) -> set[frozenset]:
    """Set of {rec_a, rec_b} pairs that share samples in `signal` ('vibration' or 'sound')."""
    with open(path, newline="", encoding="utf-8") as f:
        return {frozenset((r["rec_a"], r["rec_b"])) for r in csv.DictReader(f) if r["signal"] == signal}


def distinct_indices(table: dict[str, np.ndarray], idx: np.ndarray | None = None) -> np.ndarray:
    """Of the recordings `idx` (default: all), keep one per (material, vibration copy group): the first.

    These are the recordings that metrics are averaged over, so copies are not counted twice.
    """
    idx = np.arange(len(table["rec_id"])) if idx is None else np.asarray(idx)
    seen, keep = set(), []
    for k in idx:
        key = (table["material"][k], int(table["vib_copy_group"][k]))
        if key not in seen:
            seen.add(key)
            keep.append(int(k))
    return np.array(keep, dtype=int)


def write_recordings_table(table: dict[str, np.ndarray], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(table["rec_id"])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for k in range(n):
            row = []
            for c in COLUMNS:
                v = table[c][k]
                row.append(f"{float(v):.4f}" if c in _FLOAT else (int(v) if c in _INT else str(v)))
            w.writerow(row)


def read_recordings_table(path: Path) -> dict[str, np.ndarray]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for c in COLUMNS:
        vals = [r[c] for r in rows]
        out[c] = (np.array(vals, dtype=int) if c in _INT else
                  np.array(vals, dtype=float) if c in _FLOAT else np.array(vals))
    return out
