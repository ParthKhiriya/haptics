"""Hand-crafted input features (no pretrained weights).

Audio (docs/05 D9): the 44.1 kHz contact sound is resampled to **16 kHz** (the microphone is specified to
7.5 kHz, ToH 2020 p. 407-408), then a log-mel spectrogram with **64 bands, 25 ms window, 10 ms hop**.
This is the input of our audio model. For retrieval (B2-A, hand-crafted variant) one clip is summarised
by the mean and the standard deviation of each mel band over time (128 numbers).
"""
from __future__ import annotations

import librosa
import numpy as np
import scipy.signal as ss

from haptics.data.lmt184 import FS_SOUND

FS_AUDIO = 16000
N_MELS = 64
WIN = 400        # 25 ms at 16 kHz
HOP = 160        # 10 ms
FMIN, FMAX = 20.0, 8000.0


def resample_sound(s: np.ndarray) -> np.ndarray:
    """44.1 kHz -> 16 kHz (polyphase, 160/441)."""
    return ss.resample_poly(np.asarray(s, dtype=np.float64), 160, 441, axis=-1)


def log_mel(s16: np.ndarray) -> np.ndarray:
    """Log-mel spectrogram (dB) of a 16 kHz signal: (..., 64, frames)."""
    m = librosa.feature.melspectrogram(y=np.asarray(s16, dtype=np.float32), sr=FS_AUDIO, n_fft=WIN,
                                       hop_length=HOP, win_length=WIN, window="hann", n_mels=N_MELS,
                                       fmin=FMIN, fmax=FMAX, power=2.0, center=True)
    return 10.0 * np.log10(m + 1e-12)


def log_mel_stats(sound_44k: np.ndarray) -> np.ndarray:
    """Clip-level summary (n, 128): per-band mean and SD over time of the log-mel spectrogram."""
    lm = log_mel(resample_sound(sound_44k))
    return np.concatenate([lm.mean(axis=-1), lm.std(axis=-1)], axis=-1)


assert FS_SOUND == 44100, "resample_sound assumes 44.1 kHz input"
