"""AI2 (docs/19 W3): one network, two outputs: the spectrum of the clip and the spectrum of every 10 ms frame.

Same small CNN and the same additive photo branch as AI1 (models/audio_net.py, models/image_methods.py). Two changes:

* the output covers 0-1500 Hz (129 bins), and every frame is compared with the real vibration at that moment (on the
  recordings whose sound-vibration offset is known). AI1 was only supervised on averages over ~0.3 s;
* the clip spectrum is the power mean of the frames plus a learned offset per frequency. Frames are trained with an L2
  loss in dB, so they approach the mean *dB* value, which for a noise-like signal lies about 2.5 dB below the dB value of
  the mean power. The offset takes care of that and starts at the value measured on the training recordings, so an
  untrained network still outputs B1.

Loss per recording: clip term (84 metric bins) + 0.5 x frame term (129 bins), materials weighted equally.
Options (docs/19 W3): ``clip_loss="lsd"`` uses the metric itself instead of its square; ``speed`` adds copies with sound and
vibration sped up and slowed down together.

Honest validation: ``fit`` accepts several stopping sets. The network is trained once and one checkpoint is kept per
set, so that set 1 can be scored with the checkpoint that was stopped on set 2, and the other way round.
"""
from __future__ import annotations

import copy

import librosa
import numpy as np
import torch
from scipy.signal import resample
from torch import nn

from haptics.features import log_mel, resample_sound
from haptics.metrics import FS, NPERSEG
from haptics.models.audio_methods import HOP_S, N_FRAMES, CNNConfig, fit_seed, material_weights
from haptics.models.audio_net import AudioNet, pool_db
from haptics.models.image_methods import ImageBranch, ImageCNN, ImageConfig
from haptics.v3.playback import HOP, IN_BAND, full_log_psd

N_OUT = NPERSEG // 2 + 1
EDGE = 2                     # frames left out at both ends of the overlap
LAMBDA_FRAME = 0.5
LSD_SCALE = 8.0              # d(x^2)/dx at x = 4 dB, a typical error: keeps the balance with the frame term
SPEEDS = (0.87, 1.15)
WIN_POWER = float(np.sum(np.hanning(NPERSEG + 1)[:-1] ** 2))


def frame_log_psd(x: np.ndarray) -> np.ndarray:
    """(129, 1 + n // 30) dB: one-sided PSD of every 10 ms frame, on the same scale as the Welch spectrum."""
    x = np.asarray(x, dtype=np.float64)
    S = librosa.stft(x - x.mean(), n_fft=NPERSEG, hop_length=HOP, window="hann", center=True)
    return 10.0 * np.log10(2.0 * np.abs(S) ** 2 / (FS * WIN_POWER) + 1e-16)


def on_sound_clock(frames: np.ndarray, lag_s: float, n_sound: int = N_FRAMES) -> tuple[np.ndarray, np.ndarray]:
    """Vibration frames moved to the sound's clock (vibration time t <-> sound time t + lag): (129, n_sound), mask."""
    s, n = int(round(lag_s / HOP_S)), frames.shape[1]
    a, b = max(0, -s) + EDGE, min(n, n_sound - s) - EDGE
    y, m = np.zeros((frames.shape[0], n_sound), np.float32), np.zeros(n_sound, bool)
    if b > a:
        y[:, a + s:b + s], m[a + s:b + s] = frames[:, a:b], True
    return y, m


class TwoOutputNet(nn.Module):
    def __init__(self, frame_prior: torch.Tensor, offset: torch.Tensor, width: int, dropout: float, img_dim: int | None,
                 proj: int):
        super().__init__()
        self.audio = AudioNet(n_out=N_OUT, width=width, dropout=dropout, prior_db=frame_prior)
        self.image = None if img_dim is None else ImageBranch(img_dim, proj, dropout, n_out=N_OUT)
        self.offset = nn.Parameter(offset.clone())

    def forward(self, x: torch.Tensor, z: torch.Tensor | None) -> torch.Tensor:
        out = self.audio(x)
        return out if self.image is None else out + self.image(z)[:, :, None]

    def clip(self, frames: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """(B, 129, T) frames, (B, T) mask -> (B, 129) clip spectrum in dB."""
        return pool_db(frames, mask[:, None])[:, 0] + self.offset


class TwoOutputCNN(ImageCNN):
    """fit / predict_full / predict_frames. ``use_image=False`` is the sound-only version (A2)."""

    def __init__(self, name: str, cfg: CNNConfig, icfg: ImageConfig, use_image: bool = True, clip_loss: str = "l2",
                 speed: bool = False, device: str | None = None):
        if clip_loss not in ("l2", "lsd"):
            raise ValueError(clip_loss)
        super().__init__(name, cfg, icfg, device)
        self.use_image, self.clip_loss, self.speed = use_image, clip_loss, speed

    def config(self) -> dict:
        return dict(super().config(), use_image=self.use_image, clip_loss=self.clip_loss, speed=self.speed,
                    lambda_frame=LAMBDA_FRAME, lsd_scale=LSD_SCALE, speeds=SPEEDS, edge=EDGE)

    # -- data
    def _targets(self, ctx, idx: np.ndarray, rate: float = 1.0):
        """(log-mel input, frame targets, frame masks, clip targets) of recordings idx, all played ``rate`` times as fast."""
        ys, ms, cs = [], [], []
        for k in idx:
            a = np.asarray(ctx.data.accel[k], np.float64)
            a = a if rate == 1.0 else resample(a, int(round(len(a) / rate)))
            y, m = on_sound_clock(frame_log_psd(a), float(ctx.table["align_lag_ms"][k]) / 1000.0 / rate)
            m &= np.arange(N_FRAMES) * HOP_S < 1.0 / rate - EDGE * HOP_S          # the slowed / sped-up sound may end earlier
            ys.append(y), ms.append(m), cs.append(full_log_psd(a))
        if rate == 1.0:
            x = ctx.features[self.feature][idx]
        else:
            s = resample_sound(ctx.data.sound[idx])
            n = s.shape[1]
            s = resample(s, int(round(n / rate)), axis=1)
            s = s[:, :n] if s.shape[1] >= n else np.pad(s, ((0, 0), (0, n - s.shape[1])), mode="wrap")
            x = log_mel(s).astype(np.float32)
        return x, np.stack(ys), np.stack(ms), np.stack(cs)

    def _net_inputs(self, rec_idx: np.ndarray, rng):
        """One random photo crop per sample in training, the mean crop embedding of the material otherwise."""
        if not self.use_image:
            return None
        rows = torch.as_tensor(self._crop_row[np.asarray(rec_idx)], device=self.device)
        if rng is None:
            return self._mean_emb[rows]
        pick = torch.as_tensor(rng.integers(0, self._crops.shape[1], len(rows)), device=self.device)
        return self._crops[rows, pick].float()

    # -- training
    def fit(self, ctx, train_idx: np.ndarray, *stop_sets: np.ndarray) -> "TwoOutputCNN":
        """Train ``n_ensemble`` networks; ``nets[j]`` holds the checkpoints stopped on stop_sets[j]. Without a stopping set
        the networks train for ``fixed_epochs`` (seen split)."""
        train_idx = np.asarray(train_idx)
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
        seed = fit_seed(train_idx, ctx.seed)
        idx = train_idx[ctx.table["align_coupled"][train_idx].astype(bool)]
        parts = [self._targets(ctx, idx, r) for r in (1.0, *(SPEEDS if self.speed else ()))]
        parts = [(idx, *p) for p in parts]
        keep = [p[3].any(axis=1) for p in parts]
        src, x, y, m, c = (np.concatenate([p[i][k] for p, k in zip(parts, keep)]) for i in range(5))
        base = ctx.features[self.feature][idx]
        self.mu, self.sd = base.mean(axis=(0, 2))[:, None], base.std(axis=(0, 2))[:, None] + 1e-6
        mat = ctx.table["material"]
        first = parts[0]
        frame_prior = np.average(np.stack([f[:, k].mean(axis=1) for f, k in zip(first[2][keep[0]], first[3][keep[0]])]),
                                 axis=0, weights=material_weights(mat[idx[keep[0]]]))
        clip_prior = np.average(ctx.full_db[train_idx], axis=0, weights=material_weights(mat[train_idx]))
        if self.use_image:
            self._prepare(ctx, train_idx, idx)
        data = dict(src=src, x=self._tensor((x - self.mu) / self.sd), y=self._tensor(y), m=self._tensor(m, torch.bool),
                    c=self._tensor(c), w=self._tensor(material_weights(mat[src])))
        prior = (torch.tensor(frame_prior, dtype=torch.float32), torch.tensor(clip_prior - frame_prior, dtype=torch.float32))
        stops = [self._stop_data(ctx, np.asarray(s)) for s in stop_sets]
        if not stops and self.fixed_epochs is None:
            raise RuntimeError(f"{self.name}: no stopping set and no fixed_epochs")
        self.nets, self.best_epochs = [[] for _ in range(max(1, len(stops)))], []
        for i in range(self.cfg.n_ensemble):
            for j, (net, epoch) in enumerate(self._train_one(data, prior, stops, seed + i)):
                self.nets[j].append(net)
                self.best_epochs.append(epoch)
        return self

    def _stop_data(self, ctx, idx: np.ndarray) -> dict:
        _, y, m, _ = self._targets(ctx, idx)
        m &= ctx.table["align_coupled"][idx].astype(bool)[:, None]
        mats, inv = np.unique(ctx.table["material"][idx], return_inverse=True)
        return dict(idx=idx, x=self._norm(ctx, idx), y=self._tensor(y), m=self._tensor(m, torch.bool),
                    c=self._tensor(ctx.full_db[idx]), inv=torch.as_tensor(inv, device=self.device), n=len(mats))

    @torch.no_grad()
    def _stop_score(self, net, s: dict) -> float:
        """Raw LSD of the clip spectrum (mean over materials) + 0.5 x frame error (dB)."""
        band = torch.as_tensor(IN_BAND, device=self.device)
        o = net(s["x"], self._net_inputs(s["idx"], None))
        d = net.clip(o, torch.ones_like(s["m"])) - s["c"]
        lsd = torch.sqrt((d[:, band] ** 2).mean(dim=1))
        one = torch.ones_like(lsd)
        z = torch.zeros(s["n"], device=self.device)
        raw = (z.index_add(0, s["inv"], lsd) / z.index_add(0, s["inv"], one)).mean()
        ok = s["m"].any(dim=1)
        e = (((o - s["y"]) ** 2).mean(dim=1) * s["m"]).sum(dim=1)[ok] / s["m"].sum(dim=1)[ok]
        return float(raw + 0.5 * torch.sqrt(e.mean()))

    def _loss(self, net, frames, y, m, c, w) -> torch.Tensor:
        band = torch.as_tensor(IN_BAND, device=self.device)
        frame = (((frames - y) ** 2).mean(dim=1) * m).sum(dim=1) / m.sum(dim=1)
        clip = ((net.clip(frames, m) - c)[:, band] ** 2).mean(dim=1)
        if self.clip_loss == "lsd":
            clip = LSD_SCALE * torch.sqrt(clip + 1e-3)
        return ((clip + LAMBDA_FRAME * frame) * w).sum() / w.sum()

    def _train_one(self, data: dict, prior, stops: list[dict], seed: int):
        cfg = self.cfg
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = TwoOutputNet(*prior, cfg.width, cfg.dropout, self._crops.shape[-1] if self.use_image else None,
                           self.icfg.proj).to(self.device)
        decay = [p for n, p in net.named_parameters() if n != "offset"]
        opt = torch.optim.AdamW([dict(params=decay), dict(params=[net.offset], weight_decay=0.0)], lr=cfg.lr,
                                weight_decay=cfg.weight_decay)
        best = [dict(score=np.inf, epoch=0, state=None) for _ in stops]
        for epoch in range(1, (cfg.max_epochs if stops else self.fixed_epochs) + 1):
            net.train()
            perm = rng.permutation(len(data["x"]))
            for b in range(0, len(perm), cfg.batch):
                pj = perm[b:b + cfg.batch]
                j = torch.as_tensor(pj, device=self.device)
                frames = net(self._augment(data["x"][j]), self._net_inputs(data["src"][pj], rng))
                loss = self._loss(net, frames, data["y"][j], data["m"][j], data["c"][j], data["w"][j])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            net.eval()
            for s, k in zip(stops, best):
                if epoch - k["epoch"] > cfg.patience:                     # this checkpoint is final
                    continue
                score = self._stop_score(net, s)
                if score < k["score"] - 1e-4:
                    k.update(score=score, epoch=epoch, state=copy.deepcopy(net.state_dict()))
            if stops and all(epoch - k["epoch"] >= cfg.patience for k in best):
                break
        if not stops:
            return [(net.eval(), epoch)]
        out = []
        for k in best:
            n = copy.deepcopy(net)
            n.load_state_dict(k["state"])
            out.append((n.eval(), k["epoch"]))
        return out

    # -- inference
    @torch.no_grad()
    def predict_both(self, ctx, idx: np.ndarray, stop: int = 0, batch: int = 256) -> tuple[np.ndarray, np.ndarray]:
        """(clip spectra (n, 129), frames (n, 129, 101)) in dB, averaged over the networks stopped on set ``stop``."""
        idx, clips, frames = np.asarray(idx), [], []
        for i in range(0, len(idx), batch):
            q = idx[i:i + batch]
            x, z = self._norm(ctx, q), self._net_inputs(q, None)
            o = [n(x, z) for n in self.nets[stop]]
            full = torch.ones(len(q), N_FRAMES, dtype=torch.bool, device=self.device)
            clips.append(torch.stack([n.clip(f, full) for n, f in zip(self.nets[stop], o)]).mean(dim=0).cpu().numpy())
            frames.append(torch.stack(o).mean(dim=0).cpu().numpy())
        return np.concatenate(clips).astype(np.float64), np.concatenate(frames)

    def predict_full(self, ctx, idx, stop: int = 0) -> np.ndarray:
        return self.predict_both(ctx, idx, stop)[0]

    def predict(self, ctx, idx):
        raise NotImplementedError("use predict_both and v3.playback.play")

