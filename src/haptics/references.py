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
