"""B4: re-implementation of Zhan et al., IEEE TIM 73:2500414, 2024 (Residual U-Net, LMS -> LMS).

Faithful parts and adaptations are listed in docs/09_b4_zhan.md. In short:
* sound LMS (44.1 kHz) -> vibration LMS (3 kHz), both 128 mel bands x 100 frames/s (10 ms hop);
* Table I network: 7x7 conv 64, two stride-2 3x3 convs (128, 256), 9 residual blocks (256), two
  stride-2 transposed convs (128, 64), 7x7 conv to 1 channel with tanh; InstanceNorm + ReLU;
  global residual F(y) = y + H(y) (Eq. 2);
* L2 loss on [-1, 1]-scaled LMS; Adam lr 2e-4, betas (0.5, 0.999), batch 5, Xavier init; 50 epochs with
  linear decay after 25; trained on aligned 0.6 s crops of the coupled recordings;
* waveform by inverse mel (NNLS) + Griffin-Lim (32 iterations), as in the paper.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import librosa
import numpy as np
import torch
from torch import nn

from haptics.baselines import Context
from haptics.data.lmt184 import FS_ACCEL, FS_SOUND
from haptics.metrics import BAND, FS, NPERSEG
from haptics.models.audio_methods import fit_seed

N_MELS = 128
HOP_S = 0.010
SND = dict(sr=FS_SOUND, n_fft=2048, hop_length=441, fmin=0.0, fmax=FS_SOUND / 2)
VIB = dict(sr=FS_ACCEL, n_fft=256, hop_length=30, fmin=0.0, fmax=FS_ACCEL / 2)
AMIN = 1e-20
CROP = 60                 # training crop, frames (0.6 s); divisible by 4 for the two stride-2 stages
TEST_FRAMES = 100         # 1 s


def _lms(y: np.ndarray, p: dict) -> np.ndarray:
    m = librosa.feature.melspectrogram(y=np.asarray(y, dtype=np.float64), sr=p["sr"], n_fft=p["n_fft"],
                                       hop_length=p["hop_length"], n_mels=N_MELS, fmin=p["fmin"],
                                       fmax=p["fmax"], power=2.0, center=True)
    return 10.0 * np.log10(np.maximum(m, AMIN))


def sound_lms(sound: np.ndarray) -> np.ndarray:
    """(n, 128, 101) dB log-mel of 1 s sounds at 44.1 kHz (10 ms hop)."""
    return np.stack([_lms(s, SND) for s in np.atleast_2d(sound)]).astype(np.float32)


def vibration_lms(accel: np.ndarray) -> np.ndarray:
    """(n, 128, 101) dB log-mel of 1 s vibrations at 3 kHz (10 ms hop)."""
    return np.stack([_lms(a, VIB) for a in np.atleast_2d(accel)]).astype(np.float32)


def lms_to_stft_power(lms_db: np.ndarray) -> np.ndarray:
    """Vibration LMS (128, T) dB -> linear STFT power (129, T) by non-negative least squares."""
    mag = librosa.feature.inverse.mel_to_stft(10.0 ** (lms_db / 10.0), sr=VIB["sr"], n_fft=VIB["n_fft"],
                                              power=2.0, fmin=VIB["fmin"], fmax=VIB["fmax"])
    return mag ** 2


def lms_to_waveform(lms_db: np.ndarray, seed: int, n: int = FS) -> np.ndarray:
    """Inverse mel + Griffin-Lim (32 iterations, librosa default), as in the paper.

    A 3000-sample signal has 1 + n // hop = 101 STFT frames; the network outputs 100 (a multiple of 4), so the
    last frame is repeated."""
    need = 1 + n // VIB["hop_length"]
    if lms_db.shape[1] < need:
        lms_db = np.pad(lms_db, ((0, 0), (0, need - lms_db.shape[1])), mode="edge")
    mag = np.sqrt(lms_to_stft_power(lms_db))
    return librosa.griffinlim(mag, n_iter=32, hop_length=VIB["hop_length"], n_fft=VIB["n_fft"], length=n,
                              random_state=int(seed) % (2 ** 32))


def lms_to_log_psd(lms_db: np.ndarray) -> np.ndarray:
    """Clip PSD (metric grid, dB) implied by a vibration LMS, without phase reconstruction (diagnostic).

    Mean STFT power over frames -> one-sided PSD density 2 |X|^2 / (fs * sum(w^2)) (Hann, as Welch). The
    256-point STFT has the same frequency bins as the metric's 256-point Welch estimate.
    """
    p = lms_to_stft_power(lms_db).mean(axis=1)
    w = np.hanning(VIB["n_fft"] + 1)[:-1]                      # periodic Hann, as librosa uses
    psd = 2.0 * p / (FS * np.sum(w ** 2))
    f = np.fft.rfftfreq(NPERSEG, 1.0 / FS)
    return 10.0 * np.log10(psd[(f >= BAND[0]) & (f <= BAND[1])] + 1e-20)


# ------------------------------------------------------------------ network (Table I)

class ResidualBlock(nn.Module):
    """Two conv layers then another conv layer (Zhan §III-A), InstanceNorm, skip connection."""

    def __init__(self, c: int):
        super().__init__()
        def conv(act=True):
            layers = [nn.ReflectionPad2d(1), nn.Conv2d(c, c, 3), nn.InstanceNorm2d(c)]
            return layers + ([nn.ReLU(inplace=True)] if act else [])
        self.body = nn.Sequential(*conv(), *conv(), *conv(act=False))

    def forward(self, x):
        return x + self.body(x)


class ZhanResUNet(nn.Module):
    def __init__(self, n_res: int = 9):
        super().__init__()
        layers = [nn.ReflectionPad2d(3), nn.Conv2d(1, 64, 7), nn.InstanceNorm2d(64), nn.ReLU(inplace=True)]
        for cin, cout in ((64, 128), (128, 256)):
            layers += [nn.Conv2d(cin, cout, 3, stride=2, padding=1), nn.InstanceNorm2d(cout), nn.ReLU(inplace=True)]
        layers += [ResidualBlock(256) for _ in range(n_res)]
        for cin, cout in ((256, 128), (128, 64)):
            layers += [nn.ConvTranspose2d(cin, cout, 3, stride=2, padding=1, output_padding=1),
                       nn.InstanceNorm2d(cout), nn.ReLU(inplace=True)]
        layers += [nn.ReflectionPad2d(3), nn.Conv2d(64, 1, 7), nn.Tanh()]
        self.h = nn.Sequential(*layers)
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.xavier_uniform_(m.weight)      # "Xavier standard initializer" (TF glorot_uniform)
                nn.init.zeros_(m.bias)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """y: (B, 1, 128, T) scaled sound LMS -> F(y) = y + H(y), scaled vibration LMS."""
        return y + self.h(y)


# ------------------------------------------------------------------ method

class ZhanB4:
    name = "B4-zhan"
    sound_key, vib_key = "zhan_sound_lms", "zhan_vib_lms"     # ctx.features, (n, 128, 101) dB

    def __init__(self, epochs: int = 50, decay_start: int = 25, batch: int = 5, crops_per_pair: int = 5,
                 lr: float = 2e-4, freq_mask: int = 12, p_mask: float = 8 / 9, device: str | None = None):
        self.epochs, self.decay_start, self.batch, self.crops = epochs, decay_start, batch, crops_per_pair
        self.lr, self.freq_mask, self.p_mask = lr, freq_mask, p_mask
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.losses: list[float] = []

    # scaling to [-1, 1] with dataset-level constants (docs/09 §2)
    @staticmethod
    def _range(x: np.ndarray) -> tuple[float, float]:
        lo, hi = np.percentile(x, [0.5, 99.5])
        return float(lo), float(hi)

    @staticmethod
    def _scale(x, r):
        return np.clip(2.0 * (x - r[0]) / (r[1] - r[0]) - 1.0, -1.0, 1.0)

    @staticmethod
    def _unscale(z, r):
        return (np.asarray(z) + 1.0) / 2.0 * (r[1] - r[0]) + r[0]

    def _pairs(self, ctx: Context, train_idx: np.ndarray):
        """Aligned (sound, vibration) frame blocks of the coupled training recordings."""
        tab = ctx.table
        idx = np.asarray(train_idx)[tab["align_coupled"][train_idx].astype(bool)]
        S, V = ctx.features[self.sound_key], ctx.features[self.vib_key]
        pairs = []
        for k in idx:
            s = int(round(float(tab["align_lag_ms"][k]) / (1000 * HOP_S)))  # vib frame f <-> sound frame f + s
            n = S.shape[-1]
            f0, f1 = max(0, -s), min(n, n - s)
            if f1 - f0 >= CROP:
                pairs.append((S[k][:, f0 + s:f1 + s], V[k][:, f0:f1]))
        return pairs

    def fit(self, ctx: Context, train_idx: np.ndarray, val_idx: np.ndarray | None = None) -> "ZhanB4":
        seed = fit_seed(train_idx, ctx.seed)
        torch.manual_seed(seed)
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
        rng = np.random.default_rng(seed)
        pairs = self._pairs(ctx, train_idx)
        self.rs = self._range(np.concatenate([p[0].ravel() for p in pairs]))
        self.rv = self._range(np.concatenate([p[1].ravel() for p in pairs]))
        pairs = [(self._scale(s, self.rs).astype(np.float32), self._scale(v, self.rv).astype(np.float32))
                 for s, v in pairs]
        net = ZhanResUNet().to(self.device)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr, betas=(0.5, 0.999))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda e: 1.0 if e < self.decay_start else max(0.0, (self.epochs - e) / (self.epochs - self.decay_start)))
        self.losses = []
        for epoch in range(self.epochs):
            net.train()
            order = rng.permutation(np.repeat(np.arange(len(pairs)), self.crops))
            tot = 0.0
            for b in range(0, len(order), self.batch):
                xs, ys = [], []
                for i in order[b:b + self.batch]:
                    s, v = pairs[i]
                    o = rng.integers(0, s.shape[1] - CROP + 1)
                    x = s[:, o:o + CROP].copy()
                    if rng.random() < self.p_mask:                      # frequency masking of the audio
                        w = rng.integers(1, self.freq_mask + 1)
                        f = rng.integers(0, N_MELS - w + 1)
                        x[f:f + w] = -1.0
                    xs.append(x)
                    ys.append(v[:, o:o + CROP])
                x = torch.as_tensor(np.stack(xs)[:, None], device=self.device)
                y = torch.as_tensor(np.stack(ys)[:, None], device=self.device)
                loss = ((net(x) - y) ** 2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                tot += loss.item() * len(xs)
            sched.step()
            self.losses.append(tot / len(order))
        self.net = net.eval()
        return self

    @torch.no_grad()
    def predict_lms(self, ctx: Context, idx: np.ndarray, batch: int = 32) -> np.ndarray:
        """Predicted vibration LMS (n, 128, 100) in dB from the full 1 s sounds."""
        S = self._scale(ctx.features[self.sound_key][idx][:, :, :TEST_FRAMES], self.rs).astype(np.float32)
        out = []
        for i in range(0, len(S), batch):
            x = torch.as_tensor(S[i:i + batch, None], device=self.device)
            out.append(self.net(x)[:, 0].clamp(-1.0, 1.0).cpu().numpy())
        return self._unscale(np.concatenate(out), self.rv)

    def predict(self, ctx: Context, idx: np.ndarray):
        lms = self.predict_lms(ctx, np.asarray(idx))
        wave = np.stack([lms_to_waveform(m, s) for m, s in zip(lms, ctx.seeds(idx))])
        spec = np.stack([lms_to_log_psd(m) for m in lms])          # diagnostic only (no Griffin-Lim)
        return wave, spec
