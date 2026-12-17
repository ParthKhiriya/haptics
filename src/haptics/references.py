"""Reference points of the metric scale (docs/06 §2, §4).

* **Ceiling**: a test recording vs the other recordings of the same material that share **no
  vibration samples** with it (not a copy, not an overlapping window) (mean LSD). For materials whose
  five windows come from one recording, these are time-disjoint segments of that recording.
* **Floor**: a test recording vs the distinct recordings of *all other material groups* (mean LSD).
  Equivalent to the expected LSD of a randomly chosen wrong material; "no information".

Recordings without any sample-disjoint same-material partner get NaN for the ceiling and are left out
of the ceiling average. Both are computed from real recordings only, so they do not depend on training; per-fold values are
subsets of the same per-recording numbers.
"""
from __future__ import annotations

import numpy as np

from haptics.data.metadata import distinct_indices
from haptics.metrics import lsd


def reference_lsd(log_db: np.ndarray, table: dict[str, np.ndarray], shared_vib: set[frozenset],
                  test_idx: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Ceiling and floor LSD (raw and shape) for each distinct recording in `test_idx` (default: all).

    `shared_vib` holds the {rec_a, rec_b} pairs whose vibrations share samples (metadata.read_shared_pairs).
    """
    pool = distinct_indices(table)
    test = distinct_indices(table, test_idx)
    mat, grp, cg = table["material"], table["group"], table["vib_copy_group"]
    out = {k: np.empty(len(test)) for k in ("ceiling_raw", "ceiling_shape", "floor_raw", "floor_shape")}
    for i, k in enumerate(test):
        rid = table["rec_id"]
        same = np.array([j for j in pool if mat[j] == mat[k] and cg[j] != cg[k]
                         and frozenset((rid[j], rid[k])) not in shared_vib], dtype=int)
        other = pool[grp[pool] != grp[k]]
        if len(same) == 0:      # every other window overlaps this one or is a copy: no ceiling partner
            out["ceiling_raw"][i] = out["ceiling_shape"][i] = np.nan
        else:
            r, s = lsd(log_db[k][None, :], log_db[same])
            out["ceiling_raw"][i], out["ceiling_shape"][i] = r.mean(), s.mean()
        r, s = lsd(log_db[k][None, :], log_db[other])
        out["floor_raw"][i], out["floor_shape"][i] = r.mean(), s.mean()
    out["index"] = test
    return out


def oracle_mean_lsd(log_db: np.ndarray, table: dict[str, np.ndarray], shared_vib: set[frozenset],
                    seed: int, test_idx: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Post-hoc reference for averaging models (docs/06 Day 3 amendment): the exact material mean.

    For each distinct test recording: the mean log-PSD of its sample-disjoint same-material partners (the
    ceiling partners), synthesised as shaped noise with the recording's seed like every spectral method,
    scored with raw / shape LSD. NaN where there is no partner.
    """
    from haptics.metrics import log_psd
    from haptics.synthesis import noise_seed, shaped_noise
    pool = distinct_indices(table)
    test = distinct_indices(table, test_idx)
    mat, cg, rid = table["material"], table["vib_copy_group"], table["rec_id"]
    raw, shape = np.full(len(test), np.nan), np.full(len(test), np.nan)
    for i, k in enumerate(test):
        same = [j for j in pool if mat[j] == mat[k] and cg[j] != cg[k]
                and frozenset((rid[j], rid[k])) not in shared_vib]
        if same:
            wave = shaped_noise(log_db[same].mean(axis=0), [noise_seed(rid[k], seed)])
            r, s = lsd(log_psd(wave)[0], log_db[k])
            raw[i], shape[i] = r, s
    return dict(oracle_raw=raw, oracle_shape=shape, index=test)
