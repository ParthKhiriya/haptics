"""Our audio models as methods with the baseline interface (fit / predict, baselines.py).

Variants (docs/05 D6 ablation, docs/08):

* ``RidgeAudio`` (M0): ridge regression from the 128 log-mel statistics to the 84-bin log-PSD. The
  simplest learned model (docs/05 D13's "B3" MLP idea, made linear).
* ``AudioCNN`` with ``target="material"`` (M1, D6 A clip-level weak pairs): every distinct training
  sound is paired with every distinct vibration of its material. With an L2 loss this is *exactly*
  equivalent to regressing on the material's mean log-PSD (sum_j |f - v_j|^2 = n |f - mean v|^2 + const),
  which is what is implemented (lower variance, same minimiser).
* ``AudioCNN`` with ``target="paired"`` (D6 B, aligned pairs): only *coupled* recordings
  (meta ``align_coupled``); the target is the recording's own vibration after undoing the per-instance
  lag (meta ``align_lag_ms``; vibration time t <-> sound time t + lag).
  - ``n_seg=1`` (M2): one spectrum for the whole overlap (clip-level, but paired);
  - ``n_seg=3`` (M3): three consecutive segments (~210-320 ms each), so the model is supervised on how
    the vibration changes during the stroke. Short-segment log-spectra are biased low (log of an average
    of few periodograms); the mean bias, measured on the training targets, is removed.

Training (all CNN variants): AdamW, L2 loss in dB over the 84 bins (= squared raw LSD), every material
weighted equally (as in the evaluation), SpecAugment-style frequency / time masking. **No gain
augmentation**: the sound level carries information about the vibration level.
Early stopping on the validation materials' raw LSD (frozen aggregation, spectrum before synthesis).
With ``n_ensemble > 1`` several networks are trained per fold with different seeds (each stopping on its
own) and their frame outputs are averaged in dB; this reduces the large seed-to-seed variance of small
networks trained on ~125 materials.
Without validation data (seen split) a fixed epoch count is used: the median best epoch of the unseen
folds (``fixed_epochs``), set by the run script. The ridge alpha is chosen the same way.

At test time every variant pools all frames of the full 1 s sound into one spectrum, which is played as
shaped noise (synthesis.py), exactly like B1 and B3.
"""
from __future__ import annotations

import copy
import os
import zlib
from dataclasses import asdict, dataclass

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")    # deterministic cuBLAS

import numpy as np
import torch
from sklearn.linear_model import Ridge

from haptics.baselines import Context, material_mean_spectra
from haptics.metrics import FS, log_psd, lsd
from haptics.models.audio_net import AudioNet, pool_db
from haptics.stats import per_material_mean
from haptics.synthesis import shaped_noise

HOP_S = 0.010          # log-mel hop (features.py)
N_FRAMES = 101         # 1 s at 16 kHz, centre=True


# ------------------------------------------------------------------ shared helpers

def segments(lag_ms: float, n_seg: int, n_frames: int = N_FRAMES) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Split the sound/vibration overlap into n_seg equal parts.

    Returns the vibration sample ranges [(a, b)] and the matching sound-frame masks (n_seg, n_frames).
    Vibration time t matches sound time t + lag; the overlap is t in [max(0, -lag), min(1, 1 - lag)).
    """
    lag = lag_ms / 1000.0
    v0, v1 = max(0.0, -lag), min(1.0, 1.0 - lag)
    edges = np.linspace(v0, v1, n_seg + 1)
    t = np.arange(n_frames) * HOP_S
    ranges = [(int(round(a * FS)), int(round(b * FS))) for a, b in zip(edges[:-1], edges[1:])]
    masks = np.stack([(t >= a + lag) & (t < b + lag) for a, b in zip(edges[:-1], edges[1:])])
    return ranges, masks


def distinct_sounds(table: dict, idx: np.ndarray) -> np.ndarray:
    """One recording per (material, sound copy group), keeping the order of `idx`."""
    seen, out = set(), []
    for k in idx:
        key = (table["material"][k], int(table["snd_copy_group"][k]))
        if key not in seen:
            seen.add(key)
            out.append(k)
    return np.array(out, dtype=int)


def material_weights(materials: np.ndarray) -> np.ndarray:
    """Weights that give every material the same total weight (mean weight 1)."""
    _, inv, counts = np.unique(materials, return_inverse=True, return_counts=True)
    w = 1.0 / counts[inv]
    return w / w.mean()


def material_targets(ctx: Context, train_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(sample indices = distinct training sounds, material-mean log-PSD targets (N, 84), weights)."""
    mats, spec = material_mean_spectra(ctx, train_idx)
    row = {m: i for i, m in enumerate(mats)}
    idx = distinct_sounds(ctx.table, train_idx)
    y = spec[[row[m] for m in ctx.table["material"][idx]]]
    return idx, y, material_weights(ctx.table["material"][idx])


def spectral_score(ctx: Context, pred_db: np.ndarray, idx: np.ndarray) -> float:
    """Validation criterion: raw LSD of predicted spectra vs the real recordings, per-material mean, mean."""
    raw, _ = lsd(pred_db, ctx.accel_db[idx])
    return float(np.nanmean(per_material_mean(raw, ctx.table["material"][idx])[1]))


def fit_seed(train_idx: np.ndarray, seed: int) -> int:
    """Deterministic seed per training set (i.e. per fold), independent of call order."""
    return (zlib.crc32(np.sort(np.asarray(train_idx, dtype=np.int64)).tobytes()) + int(seed)) % (2 ** 31)


# ------------------------------------------------------------------ M0: ridge regression

class RidgeAudio:
    ALPHAS = np.logspace(-1, 4, 11)

    def __init__(self, name: str = "M0-ridge-logmel", feature: str = "audio_logmel", alphas: np.ndarray | None = None):
        self.name, self.feature = name, feature
        self.alphas = self.ALPHAS if alphas is None else np.asarray(alphas, float)
        self.chosen_alphas: list[float] = []
        self.fixed_alpha: float | None = None

    def _z(self, ctx, idx):
        return (ctx.features[self.feature][idx] - self.mu) / self.sd

    def fit(self, ctx: Context, train_idx: np.ndarray, val_idx: np.ndarray | None = None) -> "RidgeAudio":
        idx, y, w = material_targets(ctx, train_idx)
        x = ctx.features[self.feature][idx]
        self.mu, self.sd = x.mean(axis=0), x.std(axis=0) + 1e-8
        z = self._z(ctx, idx)
        if val_idx is not None and len(val_idx):
            scores = []
            for a in self.alphas:
                m = Ridge(alpha=a).fit(z, y, sample_weight=w)
                scores.append(spectral_score(ctx, m.predict(self._z(ctx, val_idx)), val_idx))
            alpha = float(self.alphas[int(np.argmin(scores))])
            self.chosen_alphas.append(alpha)
        else:
            if self.fixed_alpha is None:
                raise RuntimeError(f"{self.name}: no validation data and no fixed_alpha")
            alpha = self.fixed_alpha
        self.model = Ridge(alpha=alpha).fit(z, y, sample_weight=w)
        return self

    def predict_spectrum(self, ctx: Context, idx: np.ndarray) -> np.ndarray:
        return self.model.predict(self._z(ctx, idx))

    def predict(self, ctx: Context, idx: np.ndarray):
        spec = self.predict_spectrum(ctx, idx)
        return shaped_noise(spec, ctx.seeds(idx)), spec


# ------------------------------------------------------------------ M1-M3: CNN

@dataclass
class CNNConfig:
    target: str = "material"        # "material" (D6 A) or "paired" (D6 B)
    n_seg: int = 1
    width: int = 16
    dropout: float = 0.3
    lr: float = 2e-3
    weight_decay: float = 1e-2
    batch: int = 64
    max_epochs: int = 300
    patience: int = 30
    freq_mask: int = 6              # max masked mel bands
    time_mask: int = 10             # max masked frames
    n_ensemble: int = 1             # networks per fold (different seeds), outputs averaged in dB
    global_level: bool = False      # post hoc P3/P4 (docs/13): whole-clip dB offset; off for the frozen M2


class AudioCNN:
    feature = "spec_logmel"         # ctx.features key: (n_recordings, 64, 101) log-mel spectrograms

    def __init__(self, name: str, cfg: CNNConfig, device: str | None = None):
        if cfg.target not in ("material", "paired"):
            raise ValueError(cfg.target)
        self.name, self.cfg = name, cfg
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.best_epochs: list[int] = []
        self.val_scores: list[float] = []
        self.fixed_epochs: int | None = None

    # -- data
    def training_set(self, ctx: Context, train_idx: np.ndarray):
        """(sample indices, targets (N, S, 84), sound-frame masks (N, S, T), weights (N,))."""
        tab = ctx.table
        if self.cfg.target == "material":
            idx, y, w = material_targets(ctx, train_idx)
            return idx, y[:, None, :], np.ones((len(idx), 1, N_FRAMES), bool), w
        idx = np.asarray(train_idx)[tab["align_coupled"][train_idx].astype(bool)]
        ys, ms, bias = [], [], []
        for k in idx:
            ranges, m = segments(float(tab["align_lag_ms"][k]), self.cfg.n_seg)
            seg = np.stack([log_psd(ctx.data.accel[k][a:b]) for a, b in ranges])
            ys.append(seg)
            ms.append(m)
            if self.cfg.n_seg > 1:
                whole = log_psd(ctx.data.accel[k][ranges[0][0]:ranges[-1][1]])
                bias.append(seg.mean(axis=0) - whole)
        y = np.stack(ys)
        if bias:
            y = y - np.mean(bias, axis=0)          # short-segment log bias (negative) removed
        return idx, y, np.stack(ms), material_weights(tab["material"][idx])

    def _tensor(self, x, dtype=torch.float32):
        return torch.as_tensor(np.asarray(x), dtype=dtype, device=self.device)

    def _norm(self, ctx, idx):
        return self._tensor((ctx.features[self.feature][idx] - self.mu) / self.sd)

    def _augment(self, x: torch.Tensor) -> torch.Tensor:
        B, F, T = x.shape
        out = x
        for size, axis, n in ((self.cfg.freq_mask, 1, F), (self.cfg.time_mask, 2, T)):
            if size <= 0:
                continue
            w = torch.randint(0, size + 1, (B, 1), device=x.device)
            s = (torch.rand(B, 1, device=x.device) * (n - w + 1)).long()
            pos = torch.arange(n, device=x.device)[None]
            m = (pos >= s) & (pos < s + w)
            out = out.masked_fill(m[:, :, None] if axis == 1 else m[:, None, :], 0.0)
        return out

    # -- training
    def fit(self, ctx: Context, train_idx: np.ndarray, val_idx: np.ndarray | None = None) -> "AudioCNN":
        """Train cfg.n_ensemble networks (seeds seed, seed + 1, ...); each stops early on its own."""
        seed = fit_seed(train_idx, ctx.seed)
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
        idx, y, masks, w = self.training_set(ctx, train_idx)
        x_all = ctx.features[self.feature]
        self.mu = x_all[idx].mean(axis=(0, 2))[:, None]
        self.sd = x_all[idx].std(axis=(0, 2))[:, None] + 1e-6
        prior = material_mean_spectra(ctx, np.asarray(train_idx))[1].mean(axis=0)
        use_val = val_idx is not None and len(val_idx) > 0
        if not use_val and self.fixed_epochs is None:
            raise RuntimeError(f"{self.name}: no validation data and no fixed_epochs")
        data = (self._norm(ctx, idx), self._tensor(y), self._tensor(masks, torch.bool), self._tensor(w))
        self._prepare(ctx, np.asarray(train_idx), idx)
        self.nets, self.curves = [], []
        for i in range(self.cfg.n_ensemble):
            net, epoch, score, curve = self._train_one(ctx, data, prior, val_idx if use_val else None, seed + i)
            self.nets.append(net)
            self.curves.append(curve)
            if use_val:
                self.best_epochs.append(epoch)
                self.val_scores.append(score)
        return self

    def _train_one(self, ctx, data, prior, val_idx, seed):
        cfg = self.cfg
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        X, Y, M, W = data
        net = self._make_net(torch.tensor(prior, dtype=torch.float32)).to(self.device)
        opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        n_epochs = cfg.max_epochs if val_idx is not None else self.fixed_epochs
        best_score, best_state, best_epoch, curve = np.inf, None, n_epochs, []
        for epoch in range(1, n_epochs + 1):
            net.train()
            perm = rng.permutation(len(X))
            for b in range(0, len(perm), cfg.batch):
                pj = perm[b:b + cfg.batch]
                j = torch.as_tensor(pj, device=self.device)
                pred = pool_db(self._net_out(net, self._augment(X[j]), self._samples[pj], rng), M[j])  # (B, S, 84)
                per_sample = ((pred - Y[j]) ** 2).mean(dim=(1, 2))
                loss = (per_sample * W[j]).sum() / W[j].sum()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if val_idx is not None:
                score = spectral_score(ctx, self._spectrum(ctx, val_idx, [net]), val_idx)
                curve.append(score)
                if score < best_score - 1e-4:
                    best_score, best_state, best_epoch = score, copy.deepcopy(net.state_dict()), epoch
                elif epoch - best_epoch >= cfg.patience:
                    break
        if best_state is not None:
            net.load_state_dict(best_state)
        return net.eval(), best_epoch, best_score, curve

    # -- hooks (overridden by the image models, models/image_methods.py)
    def _prepare(self, ctx: Context, train_idx: np.ndarray, samples: np.ndarray) -> None:
        """Called once per fit, before the networks are trained; `samples` = training recordings."""
        self._samples = samples

    def _make_net(self, prior: torch.Tensor) -> torch.nn.Module:
        return AudioNet(width=self.cfg.width, dropout=self.cfg.dropout, prior_db=prior,
                        global_level=self.cfg.global_level)

    def _net_out(self, net, x: torch.Tensor, rec_idx: np.ndarray, rng: np.random.Generator | None) -> torch.Tensor:
        """Frame-wise output (B, 84, T) for log-mel input x of recordings rec_idx; rng is None at inference."""
        return net(x)

    # -- inference
    @torch.no_grad()
    def _frames(self, ctx: Context, idx: np.ndarray, nets, batch: int = 256) -> np.ndarray:
        """Frame-wise predicted log-PSD (n, 84, T), averaged in dB over `nets`."""
        out = []
        for i in range(0, len(idx), batch):
            x = self._norm(ctx, idx[i:i + batch])
            acc = 0.0
            for net in nets:
                was_training = net.training
                net.eval()
                acc = acc + self._net_out(net, x, idx[i:i + batch], None)
                net.train(was_training)
            out.append((acc / len(nets)).cpu().numpy())
        return np.concatenate(out)

    @torch.no_grad()
    def _spectrum(self, ctx: Context, idx: np.ndarray, nets) -> np.ndarray:
        frames = torch.as_tensor(self._frames(ctx, np.asarray(idx), nets))
        full = torch.ones(len(idx), 1, frames.shape[-1], dtype=torch.bool)
        return pool_db(frames, full)[:, 0].numpy().astype(np.float64)

    def predict_frames(self, ctx: Context, idx: np.ndarray) -> np.ndarray:
        return self._frames(ctx, np.asarray(idx), self.nets)

    def predict_spectrum(self, ctx: Context, idx: np.ndarray) -> np.ndarray:
        return self._spectrum(ctx, idx, self.nets)

    def predict(self, ctx: Context, idx: np.ndarray):
        spec = self.predict_spectrum(ctx, idx)
        return shaped_noise(spec, ctx.seeds(idx)), spec

    def config(self) -> dict:
        return dict(name=self.name, **asdict(self.cfg))
