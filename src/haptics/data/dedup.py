"""Detecting copied recordings.

LMT-184 stores many sliding instances as copies of each other: sign-flipped (I2 = -I1), shifted
overlapping cuts, or exact copies, and two materials (brass and bronze) share recordings (docs/01 §7).
Two recordings count as copies when the maximum absolute normalised cross-correlation over all lags
is >= 0.97. Unrelated recordings typically score 0.1-0.2 (analysis/step1_dataset/near_duplicates_184.py).
Copies are then merged transitively (union-find): if A~B and B~C, all three form one copy group.
"""
from __future__ import annotations

import numpy as np

COPY_NCC_THRESHOLD = 0.97


def max_abs_ncc_matrix(X: np.ndarray) -> np.ndarray:
    """(n, n) matrix of max |normalised cross-correlation| over all lags between the rows of X.

    Rows are mean-removed and scaled to unit norm, so a sign flip or a gain change still scores 1.
    Uses zero-padded FFTs (no circular wrap-around).
    """
    X = np.asarray(X, dtype=np.float64)
    X = X - X.mean(axis=1, keepdims=True)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    n, L = X.shape
    nfft = 1 << int(np.ceil(np.log2(2 * L - 1)))
    F = np.fft.rfft(X, nfft, axis=1)
    M = np.eye(n)
    for a in range(n - 1):
        cc = np.fft.irfft(F[a][None, :] * np.conj(F[a + 1:]), nfft, axis=1)
        M[a, a + 1:] = M[a + 1:, a] = np.abs(cc).max(axis=1)
    return M


def union_find_labels(n: int, pairs) -> np.ndarray:
    """Connected components of the graph with `n` nodes and edges `pairs`.

    Labels are 0..G-1, numbered in order of each component's smallest member.
    """
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in pairs:
        ri, rj = find(int(i)), find(int(j))
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    roots = [find(i) for i in range(n)]
    remap = {r: k for k, r in enumerate(sorted(set(roots)))}
    return np.array([remap[r] for r in roots])


def copy_groups(X: np.ndarray, threshold: float = COPY_NCC_THRESHOLD) -> tuple[np.ndarray, np.ndarray]:
    """Copy-group label for every row of X, and the max-|NCC| matrix used to find them."""
    M = max_abs_ncc_matrix(X)
    i, j = np.nonzero(np.triu(M >= threshold, k=1))
    return union_find_labels(len(X), zip(i, j)), M


# --- Shared samples (partial overlaps) -------------------------------------------------------------
# Found on Day 1 (2026-12-16): many LMT-184 "instances" are 1 s windows cut from one longer recording
# with a 0.5 s hop (often sign-flipped), so two windows can share half of their samples. Max-NCC over
# the whole window cannot detect this reliably (unrelated narrowband signals reach 0.79), but the
# overlapping *segment* of two windows that share samples correlates at |r| = 1.

SHARED_CORR_THRESHOLD = 0.95
MIN_OVERLAP = 300          # samples (0.1 s at 3 kHz)


def _segment_corr(a: np.ndarray, b: np.ndarray, lag: int) -> float:
    """Correlation of the overlapping parts when b is delayed by `lag` samples relative to a."""
    n = min(len(a), len(b))
    x, y = (a[lag:n], b[: n - lag]) if lag >= 0 else (a[: n + lag], b[-lag:n])
    if len(x) < MIN_OVERLAP:
        return 0.0
    x = x - x.mean()
    y = y - y.mean()
    return float(x @ y / (np.sqrt((x @ x) * (y @ y)) + 1e-12))


def shared_samples(a: np.ndarray, b: np.ndarray, extra_lags=(0, 1500, -1500)) -> tuple[float, int]:
    """Largest |segment correlation| between a and b over candidate lags, and that lag.

    Candidates: the lag of the cross-correlation peak plus `extra_lags` (same position, ±0.5 s).
    Signals should be high-passed first so that slow drifts do not inflate correlations.
    """
    n = len(a) + len(b) - 1
    nfft = 1 << int(np.ceil(np.log2(n)))
    cc = np.fft.irfft(np.fft.rfft(a - a.mean(), nfft) * np.conj(np.fft.rfft(b - b.mean(), nfft)), nfft)
    k = int(np.argmax(np.abs(cc)))
    peak = k if k < nfft // 2 else k - nfft
    best, best_lag = 0.0, 0
    for lag in {peak, *extra_lags}:
        r = _segment_corr(a, b, lag)
        if abs(r) > abs(best):
            best, best_lag = r, lag
    return best, best_lag


def shared_sample_pairs(X: np.ndarray, block: np.ndarray,
                        threshold: float = SHARED_CORR_THRESHOLD) -> list[tuple[int, int, float, int]]:
    """All pairs (i, j, corr, lag) within the same `block` (e.g. material group) that share samples."""
    out = []
    for g in np.unique(block):
        idx = np.flatnonzero(block == g)
        for p, i in enumerate(idx):
            for j in idx[p + 1:]:
                r, lag = shared_samples(X[i], X[j])
                if abs(r) >= threshold:
                    out.append((int(i), int(j), r, lag))
    return out
