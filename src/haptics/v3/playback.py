"""Sound-driven playback (docs/19 W1): the contact sound, filtered so that its spectrum is the predicted one.

Until round 2 a predicted spectrum was played as random noise (synthesis.shaped_noise). That loses everything the sound
says about *when* something happens. Here the sound is the carrier and the prediction is the filter (source-filter model):

1. ``carrier_signal``: the 44.1 kHz sound, high-passed at 8 Hz and resampled to 3 kHz.
2. ``play``: in a short-time spectrum (85 ms window, 10 ms hop) the carrier's own average spectrum is replaced by the
   predicted one. Its fluctuation around that average is kept to ``texture`` (0.6 = 60 %, in dB); the phase is the
   sound's. A few Griffin-Lim steps make the changed short-time spectrum consistent again.
   Optionally a share of the time course comes from the network's own frame-wise prediction (``net_share``).
3. ``match_spectrum``: a fixed filter makes the Welch spectrum of the result equal to the prediction. Shaped noise only
   meets it on average and misses it by about 1 dB in a single clip.

The output runs on the **sound's** clock, as in live use, where sound and vibration are simultaneous. The cutting offset of
the database is only used when the clips are compared (v2/prior_metrics.py).

Spectra here cover all 129 Welch bins (0-1500 Hz). Our older models predict the 84 bins of the metric (20-1000 Hz);
``BandExtension`` adds the others from training vibrations. They matter for Zhan's spectrogram metric only; the playback
chain of the actuator cuts them off.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, istft, resample_poly, sosfiltfilt, stft
from sklearn.linear_model import Ridge

from haptics.data.lmt184 import FS_SOUND
from haptics.metrics import BAND, FS, NPERSEG, welch_psd

HOP = 30                                             # 10 ms
FULL_FREQS = np.fft.rfftfreq(NPERSEG, 1.0 / FS)      # 129 bins, 0-1500 Hz
IN_BAND = (FULL_FREQS >= BAND[0]) & (FULL_FREQS <= BAND[1])        # the 84 bins of the metric
TEXTURE = 0.6                                        # fixed in the pilot, docs/19 §4
N_GL, N_MATCH = 16, 8
_STFT = dict(fs=FS, nperseg=NPERSEG, noverlap=NPERSEG - HOP)
_EPS = 1e-20


def full_log_psd(x: np.ndarray) -> np.ndarray:
    """10 log10 of the Welch PSD on all 129 bins; its IN_BAND part equals metrics.log_psd."""
    return 10.0 * np.log10(welch_psd(x)[1] + _EPS)


def carrier_signal(sound_44k: np.ndarray) -> np.ndarray:
    """(..., 44100) sound -> (..., 3000) carrier at 3 kHz, 8-1500 Hz."""
    x = sosfiltfilt(butter(2, 8.0, "highpass", fs=FS_SOUND, output="sos"), np.asarray(sound_44k, dtype=np.float64), axis=-1)
    return resample_poly(x, 10, 147, axis=-1)


def match_spectrum(x: np.ndarray, target_db: np.ndarray, n_iter: int = N_MATCH) -> np.ndarray:
    """Filter x (one clip) until its Welch spectrum is ``target_db`` (129 bins, dB). The timing is not changed."""
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    f = np.fft.rfftfreq(len(x), 1.0 / FS)
    for _ in range(n_iter):
        step = np.clip(target_db - full_log_psd(x), -60.0, 60.0)
        step[0] = step[1]                            # Welch removes the mean: the 0 Hz bin cannot be set
        gain = 10.0 ** (np.interp(f, FULL_FREQS, step) / 20.0)
        gain[0] = 0.0                                # no DC
        x = np.fft.irfft(np.fft.rfft(x) * gain, len(x))
    return x


def play_noise(target_db: np.ndarray, seed: int, n: int = FS) -> np.ndarray:
    """Noise with exactly the target spectrum: for methods that do not hear the sound."""
    return match_spectrum(np.random.default_rng(seed).standard_normal(n), target_db)


def _deviation(power: np.ndarray) -> np.ndarray:
    """dB of each time-frequency cell relative to the mean power of its frequency."""
    return 10.0 * np.log10(power + _EPS) - 10.0 * np.log10(power.mean(axis=1, keepdims=True) + _EPS)


def play(target_db: np.ndarray, carrier: np.ndarray, seed: int, frames_db: np.ndarray | None = None,
         net_share: float = 0.0, texture: float = TEXTURE, n_gl: int = N_GL) -> np.ndarray:
    """One clip at 3 kHz with the spectrum ``target_db`` (129 bins) and the time course of ``carrier`` (3000 samples).

    Time course in dB = (1 - net_share) * s + net_share * network, where s is the sound's fluctuation; without a network
    s is scaled by ``texture``. Mixing replaces ``texture``: 0.3 sound + 0.7 network (docs/19 W3).
    A silent carrier falls back to noise (``seed``).
    """
    carrier = np.asarray(carrier, dtype=np.float64)
    if not np.std(carrier) > 1e-9:
        carrier = np.random.default_rng(seed).standard_normal(len(carrier))
    carrier = carrier / np.std(carrier)
    _, _, Z = stft(carrier, **_STFT)
    dev = _deviation(np.abs(Z) ** 2)
    if net_share > 0.0:
        if frames_db is None:
            raise ValueError("net_share > 0 needs the network's frames")
        net = _deviation(10.0 ** (np.asarray(frames_db, dtype=np.float64) / 10.0))
        net = net[:, np.minimum(np.arange(Z.shape[1]), net.shape[1] - 1)]
        dev = (1.0 - net_share) * dev + net_share * net
    else:
        dev = texture * dev
    mag = 10.0 ** ((np.asarray(target_db, dtype=np.float64)[:, None] + dev) / 20.0)
    X = mag * np.exp(1j * np.angle(Z))
    for _ in range(n_gl):
        x = istft(X, **_STFT)[1][:len(carrier)]
        X = mag * np.exp(1j * np.angle(stft(x, **_STFT)[2]))
    return match_spectrum(istft(X, **_STFT)[1][:len(carrier)], target_db)


class BandExtension:
    """84 predicted bins (20-1000 Hz) -> all 129 bins, by ridge regression on real training vibrations."""

    def __init__(self, alpha: float = 100.0):
        self.model = Ridge(alpha=alpha)

    def fit(self, full_db: np.ndarray, train_idx: np.ndarray) -> "BandExtension":
        d = full_db[np.asarray(train_idx)]
        self.model.fit(d[:, IN_BAND], d[:, ~IN_BAND])
        return self

    def __call__(self, spec_db: np.ndarray) -> np.ndarray:
        spec_db = np.asarray(spec_db, dtype=np.float64)
        out = np.empty((len(spec_db), len(FULL_FREQS)))
        out[:, IN_BAND], out[:, ~IN_BAND] = spec_db, self.model.predict(spec_db)
        return out
