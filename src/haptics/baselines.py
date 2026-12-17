"""Simple baselines B0, B1, B2 (docs/06 §3, docs/05 D13).

Every method has the same interface, which our models will also follow:

    method.fit(ctx, train_idx)          train_idx = distinct training recordings (indices into the cache)
    wave, spec = method.predict(ctx, query_idx)
        wave: (n, 3000) generated vibration at 3 kHz (what is played and scored)
        spec: (n, 84) predicted log-PSD on the metric grid, or None for methods that output a waveform

* **B0, rule-based conversion** of the contact sound (Sound2Hap §4.2; no learning):
  - ``freqshift``: Okazaki et al.'s frequency shifting as implemented in Sound2Hap §4.2.2: sound + one-
    and two-octave down-shifted copies (librosa pitch shift), 10 Hz high-pass, Butterworth band-pass
    at 250 Hz with Q = 1 (154.5-404.5 Hz, order 4);
  - ``carrier``: HapticGen-style envelope on a carrier (Sound2Hap §4.2.4), re-implemented from that
    description: 10 ms RMS of the sound drives the amplitude and a +-50 Hz frequency modulation of a
    200 Hz sine.
  Sound2Hap normalises every output to a fixed RMS. A fixed RMS has no physical unit here, so instead
  one global gain (dB) is fitted on the training recordings: the median level difference between the
  real vibration and the converted sound in 20-1000 Hz. Level differences between sounds are kept.
* **B1, global mean:** the mean log-PSD of the training materials (per-material mean first, so every
  material counts once), played as shaped noise (synthesis.py). Ignores the input.
* **B2, retrieval:** the nearest training recording in an embedding space (cosine similarity after
  z-scoring each embedding with training statistics); output = **its real vibration**. Embeddings are
  plain arrays (n_recordings, d) in ``ctx.features``, so hand-crafted and pretrained ones plug in the
  same way. Several embeddings are concatenated after z-scoring and L2 normalisation (B2-AI).
  With ``material_level=True`` (image retrieval) the nearest training *material* is found and its
  medoid recording (closest to the material's mean log-PSD) is returned.
* **B3, neighbour level** (added 2026-12-16, docs/06 Day 2b amendment): the k most similar training
  recordings in the same embedding space as B2, averaged, played as shaped noise.
  - ``level`` mode: the B1 spectral *shape* (global mean minus its mean dB) plus the mean dB level of
    the k neighbours. Motivated by the finding that level carries most of the material information.
  - ``spectrum`` mode: the mean log-PSD of the k neighbours (plain k-NN regression).
  It is the simple, non-deep competitor for our model: a model that does not beat it adds little.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import librosa
import numpy as np
import scipy.signal as ss

from haptics.data.lmt184 import FS_ACCEL, FS_SOUND, LMT184Sliding
from haptics.dsp import butter_sos
from haptics.metrics import BAND, lsd, welch_psd, band_energy_db
from haptics.synthesis import noise_seed, shaped_noise


@dataclass
class Context:
    """Everything a method may read. Signals and features are indexed like the cache / metadata table."""
    data: LMT184Sliding
    table: dict[str, np.ndarray]
    accel_db: np.ndarray                       # (920, 84) real log-PSD on the metric grid
    seed: int
    features: dict[str, np.ndarray] = field(default_factory=dict)   # name -> (920, d)
    converted: dict[str, np.ndarray] = field(default_factory=dict)  # B0 name -> (920, 3000), unscaled
    crops: dict[str, np.ndarray] = field(default_factory=dict)      # image model -> (184, 350, d) per-crop embeddings
    crop_row: np.ndarray | None = None                              # (920,) row of each recording's material in crops

    def seeds(self, idx: np.ndarray) -> list[int]:
        return [noise_seed(r, self.seed) for r in self.table["rec_id"][idx]]


def band_level_db(x: np.ndarray) -> np.ndarray:
    """Energy in 20-1000 Hz (dB) of waveforms at 3 kHz, the same quantity as metrics.rms_err_db."""
    f, P = welch_psd(x)
    return band_energy_db(f, P, BAND)


# ---------------------------------------------------------------- B0: rule-based conversion

FS_BANDPASS_Q = 1.0
FS_CENTRE = 250.0


def _q_band(fc: float, q: float) -> tuple[float, float]:
    """Edges of a band-pass with centre fc (geometric) and bandwidth fc / q."""
    a = np.sqrt(1.0 + 1.0 / (4.0 * q * q))
    return fc * (a - 1.0 / (2.0 * q)), fc * (a + 1.0 / (2.0 * q))


def frequency_shift(sound: np.ndarray) -> np.ndarray:
    """Sound2Hap §4.2.2 frequency shifting of one 44.1 kHz clip -> 3 kHz waveform (arbitrary scale)."""
    y = np.asarray(sound, dtype=np.float64)
    x = (y + librosa.effects.pitch_shift(y, sr=FS_SOUND, n_steps=-12)
         + librosa.effects.pitch_shift(y, sr=FS_SOUND, n_steps=-24))
    # single-pass (causal) filters, as described; filtfilt would square the magnitude response
    x = ss.sosfilt(butter_sos(4, 10.0, "highpass", FS_SOUND), x)
    x = ss.sosfilt(butter_sos(4, _q_band(FS_CENTRE, FS_BANDPASS_Q), "bandpass", FS_SOUND), x)
    return ss.resample_poly(x, 10, 147)          # 44.1 kHz -> 3 kHz; content is below 1 kHz


def carrier_envelope(sound: np.ndarray, fc: float = 200.0, df: float = 50.0, win_s: float = 0.010) -> np.ndarray:
    """Sound2Hap §4.2.4 (HapticGen-style): RMS envelope -> amplitude and +-df FM of an fc sine, at 3 kHz."""
    y = np.asarray(sound, dtype=np.float64)
    w = int(round(win_s * FS_SOUND))
    nfr = len(y) // w
    rms = np.sqrt(np.mean(y[: nfr * w].reshape(nfr, w) ** 2, axis=1))
    r = rms / (rms.max() + 1e-20)
    n = int(round(len(y) * FS_ACCEL / FS_SOUND))
    t = np.arange(n) / FS_ACCEL
    tc = (np.arange(nfr) + 0.5) * win_s
    amp = np.interp(t, tc, rms)
    freq = fc + df * (2.0 * np.interp(t, tc, r) - 1.0)
    return amp * np.sin(2.0 * np.pi * np.cumsum(freq) / FS_ACCEL)


CONVERTERS = {"freqshift": frequency_shift, "carrier": carrier_envelope}


class RuleBased:
    """B0. `ctx.converted[name]` holds the converted (unscaled) waveform of every recording."""

    def __init__(self, converter: str):
        self.converter = converter
        self.name = f"B0-{converter}"
        self.gain_db = None

    def fit(self, ctx: Context, train_idx: np.ndarray, val_idx: np.ndarray | None = None) -> "RuleBased":
        conv = ctx.converted[self.converter]
        diff = band_level_db(ctx.data.accel[train_idx]) - band_level_db(conv[train_idx])
        self.gain_db = float(np.median(diff))
        return self

    def predict(self, ctx: Context, query_idx: np.ndarray):
        return ctx.converted[self.converter][query_idx] * 10.0 ** (self.gain_db / 20.0), None


# ---------------------------------------------------------------- B1: global mean

def material_mean_spectra(ctx: Context, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(materials, mean log-PSD per material) over the recordings `idx`."""
    mat = ctx.table["material"][idx]
    mats = np.array(sorted(set(mat.tolist())))
    return mats, np.stack([ctx.accel_db[idx[mat == m]].mean(axis=0) for m in mats])


class GlobalMean:
    """B1: training-set mean spectrum (each training material weighted once), as shaped noise."""
    name = "B1-global-mean"

    def fit(self, ctx: Context, train_idx: np.ndarray, val_idx: np.ndarray | None = None) -> "GlobalMean":
        self.spec = material_mean_spectra(ctx, train_idx)[1].mean(axis=0)
        return self

    def predict(self, ctx: Context, query_idx: np.ndarray):
        spec = np.repeat(self.spec[None], len(query_idx), axis=0)
        return shaped_noise(spec, ctx.seeds(query_idx)), spec


# ---------------------------------------------------------------- B2: retrieval

class Retrieval:
    """B2: nearest training recording (or material) by cosine similarity of z-scored embeddings."""

    def __init__(self, name: str, features: tuple[str, ...], material_level: bool = False):
        self.name = name
        self.features = tuple(features)
        self.material_level = material_level

    def _embed(self, ctx: Context, idx: np.ndarray) -> np.ndarray:
        blocks = []
        for k, (mu, sd) in zip(self.features, self.stats):
            z = (ctx.features[k][idx] - mu) / sd
            blocks.append(z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12))
        return np.concatenate(blocks, axis=1) / np.sqrt(len(blocks))

    def fit(self, ctx: Context, train_idx: np.ndarray, val_idx: np.ndarray | None = None) -> "Retrieval":
        self.stats = []
        for k in self.features:
            x = ctx.features[k][train_idx]
            self.stats.append((x.mean(axis=0), x.std(axis=0) + 1e-8))
        if self.material_level:
            mat = ctx.table["material"][train_idx]
            mats = sorted(set(mat.tolist()))
            self.db_index, emb = [], []
            for m in mats:
                rec = train_idx[mat == m]
                centre = ctx.accel_db[rec].mean(axis=0)
                self.db_index.append(rec[np.argmin(lsd(ctx.accel_db[rec], centre[None])[0])])  # medoid
                emb.append(self._embed(ctx, rec).mean(axis=0))
            self.db_index = np.array(self.db_index)
            emb = np.stack(emb)
            self.db_emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
        else:
            self.db_index = np.asarray(train_idx)
            self.db_emb = self._embed(ctx, self.db_index)
        return self

    def neighbours(self, ctx: Context, query_idx: np.ndarray) -> np.ndarray:
        """Index (into the cache) of the retrieved recording for each query."""
        sim = self._embed(ctx, query_idx) @ self.db_emb.T
        return self.db_index[np.argmax(sim, axis=1)]

    def predict(self, ctx: Context, query_idx: np.ndarray):
        nb = self.neighbours(ctx, query_idx)
        return ctx.data.accel[nb].astype(np.float64), None


# ---------------------------------------------------------------- B3: neighbour level

class NeighbourLevel(Retrieval):
    """B3: average of the k nearest training recordings ('level': global shape + their mean level;
    'spectrum': their mean log-PSD), synthesised as shaped noise."""

    def __init__(self, name: str, features: tuple[str, ...], k: int, mode: str = "level"):
        super().__init__(name, features)
        if mode not in ("level", "spectrum"):
            raise ValueError(mode)
        self.k, self.mode = int(k), mode

    def fit(self, ctx: Context, train_idx: np.ndarray, val_idx: np.ndarray | None = None) -> "NeighbourLevel":
        super().fit(ctx, train_idx)
        g = material_mean_spectra(ctx, np.asarray(train_idx))[1].mean(axis=0)
        self.shape = g - g.mean()
        return self

    def neighbour_set(self, ctx: Context, query_idx: np.ndarray) -> np.ndarray:
        """(n, k) indices of the k most similar training recordings, most similar first."""
        sim = self._embed(ctx, query_idx) @ self.db_emb.T
        return self.db_index[np.argsort(-sim, axis=1, kind="stable")[:, : self.k]]

    def predict(self, ctx: Context, query_idx: np.ndarray):
        nb_db = ctx.accel_db[self.neighbour_set(ctx, query_idx)]          # (n, k, 84)
        if self.mode == "level":
            spec = self.shape[None, :] + nb_db.mean(axis=(1, 2))[:, None]
        else:
            spec = nb_db.mean(axis=1)
        return shaped_noise(spec, ctx.seeds(query_idx)), spec
