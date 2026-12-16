"""Frozen objective metrics (docs/05 D14, docs/06 §4-5). Do not change these definitions.

Every metric compares a generated vibration with a real one, both as **waveforms at 3 kHz** (what is
played on the actuator), in the band 20-1000 Hz.

Power spectral density: Welch, Hann window of 256 samples (85 ms), 50 % overlap, mean removed,
density scaling -> about 84 bins between 20 and 1000 Hz (11.7 Hz apart).

* ``lsd_raw``    log-spectral distance (dB) = sqrt(mean_f (10 log10 P_gen - 10 log10 P_ref)^2). PRIMARY.
* ``lsd_shape``  the same after removing the mean dB offset (spectral shape only; level ignored).
* ``rms_err_db``        |level difference| in 20-1000 Hz (dB).
* ``ra_err_db``         |energy difference| in the RA band 5-50 Hz (dB). Noisy: only 4 bins (11.7-46.9 Hz).
* ``pc_err_db``         |energy difference| in the PC band 40-1000 Hz (dB).
* ``centroid_err_hz``   |spectral-centroid difference| in 20-1000 Hz (Hz).
Signed versions (generated minus real) are returned with the suffix ``_signed`` for bias analysis.

``closed_gap`` maps a value onto the scale floor (wrong material) = 0 -> ceiling (other real recording
of the same material) = 1. ``material_retrieval_ranks`` ranks the true material among candidates.
"""
from __future__ import annotations

import numpy as np
import scipy.signal as ss

FS = 3000
BAND = (20.0, 1000.0)
RA_BAND = (5.0, 50.0)
PC_BAND = (40.0, 1000.0)
NPERSEG = 256
NOVERLAP = 128
WINDOW = "hann"
EPS = 1e-20


def welch_psd(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """PSD of one signal (T,) or a batch (n, T). Returns (f, P) with P of shape (..., n_freq)."""
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean(axis=-1, keepdims=True)
    return ss.welch(x, fs=FS, window=WINDOW, nperseg=NPERSEG, noverlap=NOVERLAP, axis=-1)


def _mask(f: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    return (f >= band[0]) & (f <= band[1])


def log_psd(x: np.ndarray) -> np.ndarray:
    """10 log10 PSD restricted to 20-1000 Hz, shape (..., ~84)."""
    f, P = welch_psd(x)
    return 10.0 * np.log10(P[..., _mask(f, BAND)] + EPS)


def lsd(a_db: np.ndarray, b_db: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(raw, shape) log-spectral distances between dB spectra; broadcasts over leading axes."""
    d = np.asarray(a_db) - np.asarray(b_db)
    raw = np.sqrt(np.mean(d ** 2, axis=-1))
    shape = np.sqrt(np.mean((d - d.mean(axis=-1, keepdims=True)) ** 2, axis=-1))
    return raw, shape


def band_energy_db(f: np.ndarray, P: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    df = f[1] - f[0]
    return 10.0 * np.log10(P[..., _mask(f, band)].sum(axis=-1) * df + EPS)


def spectral_centroid(f: np.ndarray, P: np.ndarray, band: tuple[float, float] = BAND) -> np.ndarray:
    m = _mask(f, band)
    return (P[..., m] * f[m]).sum(axis=-1) / (P[..., m].sum(axis=-1) + EPS)


def evaluate(generated: np.ndarray, reference: np.ndarray) -> dict[str, np.ndarray]:
    """All frozen metrics for paired waveforms (T,) or batches (n, T) at 3 kHz."""
    fg, Pg = welch_psd(generated)
    fr, Pr = welch_psd(reference)
    mb = _mask(fg, BAND)
    raw, shape = lsd(10 * np.log10(Pg[..., mb] + EPS), 10 * np.log10(Pr[..., mb] + EPS))
    out = dict(lsd_raw=raw, lsd_shape=shape)
    signed = dict(
        rms_err_db=band_energy_db(fg, Pg, BAND) - band_energy_db(fr, Pr, BAND),
        ra_err_db=band_energy_db(fg, Pg, RA_BAND) - band_energy_db(fr, Pr, RA_BAND),
        pc_err_db=band_energy_db(fg, Pg, PC_BAND) - band_energy_db(fr, Pr, PC_BAND),
        centroid_err_hz=spectral_centroid(fg, Pg) - spectral_centroid(fr, Pr),
    )
    for k, v in signed.items():
        out[k] = np.abs(v)
        out[k + "_signed"] = v
    return out


def closed_gap(value, floor, ceiling):
    """(floor - value) / (floor - ceiling): 0 = as bad as a wrong material, 1 = as good as a real recording."""
    return (np.asarray(floor) - np.asarray(value)) / (np.asarray(floor) - np.asarray(ceiling))


def material_retrieval_ranks(gen_db: np.ndarray, gen_material: np.ndarray,
                             ref_db: np.ndarray, ref_material: np.ndarray) -> np.ndarray:
    """1-based rank of each generated clip's true material among the candidate materials.

    Distance to a material = raw LSD between the generated dB spectrum and the mean dB spectrum of that
    material's reference recordings. Candidates = all materials in ``ref_material`` (the test fold).
    """
    mats = np.array(sorted(set(ref_material.tolist())))
    centroids = np.stack([ref_db[ref_material == m].mean(axis=0) for m in mats])
    dist, _ = lsd(gen_db[:, None, :], centroids[None, :, :])
    order = np.argsort(dist, axis=1, kind="stable")
    ranks = np.empty(len(gen_db), dtype=int)
    for i, m in enumerate(gen_material):
        ranks[i] = int(np.flatnonzero(mats[order[i]] == m)[0]) + 1
    return ranks
