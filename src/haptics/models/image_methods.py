"""Image-only and audio + image models (Day 5; docs/05 D10-D12, docs/10).

The image input is a **frozen** pretrained embedding (D10; ``embeddings.py``) of the material's
close-up photo crops (TexTUM_Adjusted_64400, 350 crops per material). The crop-to-recording mapping is
not verified, so images are used per material.

* Training: every step draws one random crop of the sample's material (augmentation, D10).
* Inference: the mean embedding over the material's 350 crops (D10), or, with
  ``eval_crops="mean_output"``, the mean of the image branch's output over all crops.
* Embeddings are z-scored with statistics of the training materials' crops.

Models (all share the CNN trainer of ``audio_methods.AudioCNN``: same loss, material weighting, early
stopping, 5-network ensembles and frozen hyperparameters, so the modality ablation differs only in the
input):

* ``I0`` ridge (``RidgeAudio`` on the material-mean image embedding): the linear image model.
* ``ImageCNN`` with ``use_audio=False`` (I1, image only): image branch -> 84-bin spectrum, trained on the
  material mean spectrum (the image is constant within a material, so paired targets carry nothing more).
* ``ImageCNN`` with ``use_audio=True`` (AI1, audio + image): M2 (paired, 3 segments) plus an image branch.
  **Late fusion at the output head** (D12 A): the head is linear, so a linear layer on the concatenation
  [audio frame features; image features] equals ``audio_head(h_a(t)) + image_head(h_i)``. The audio path is
  therefore exactly M2's network (same initialisation for the same seed), and the image adds a
  material-level spectral correction in dB. **Modality dropout**: during training the image term is
  removed for a fraction ``p_drop_image`` of samples, so the model cannot ignore the audio.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from haptics.baselines import Context
from haptics.models.audio_methods import AudioCNN, CNNConfig
from haptics.models.audio_net import AudioNet


@dataclass
class ImageConfig:
    encoder: str = "dinov2s"             # "dinov2s" (768-d) or "resnet50" (2048-d), frozen
    proj: int = 64                       # width of the image branch
    p_drop_image: float = 0.0            # modality dropout (audio + image only)
    eval_crops: str = "mean_embedding"   # "mean_embedding" (D10) or "mean_output"
    use_audio: bool = True               # False: image-only model


class ImageBranch(nn.Module):
    """Frozen embedding (z-scored) -> Linear, GELU, dropout -> linear 84-bin spectral term (dB)."""

    def __init__(self, img_dim: int, proj: int, dropout: float, n_out: int = 84, bias: torch.Tensor | None = None):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(img_dim, proj), nn.GELU(), nn.Dropout(dropout))
        self.head = nn.Linear(proj, n_out, bias=bias is not None)
        nn.init.normal_(self.head.weight, std=1e-3)
        if bias is not None:
            with torch.no_grad():
                self.head.bias.copy_(bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(z))                               # (B, 84)


class FusionNet(nn.Module):
    """M2's AudioNet + an image branch added at the (linear) output head."""

    def __init__(self, img_dim: int, proj: int, width: int, dropout: float, prior_db: torch.Tensor,
                 global_level: bool = False):
        super().__init__()
        # built first: same init as M2 (global_level, post hoc docs/13, off for the frozen AI1)
        self.audio = AudioNet(width=width, dropout=dropout, prior_db=prior_db, global_level=global_level)
        self.image = ImageBranch(img_dim, proj, dropout)

    def forward(self, x: torch.Tensor, z: torch.Tensor | None, keep: torch.Tensor | None = None) -> torch.Tensor:
        out = self.audio(x)
        if z is None:
            return out
        term = self.image(z)
        if keep is not None:
            term = term * keep[:, None]
        return out + term[:, :, None]


class ImageNet(nn.Module):
    """Image only: the image branch with the training mean spectrum as bias (an untrained net outputs B1)."""

    def __init__(self, img_dim: int, proj: int, dropout: float, prior_db: torch.Tensor):
        super().__init__()
        self.image = ImageBranch(img_dim, proj, dropout, bias=prior_db)

    def forward(self, x: torch.Tensor, z: torch.Tensor | None, keep: torch.Tensor | None = None) -> torch.Tensor:
        return self.image(z)[:, :, None].expand(-1, -1, x.shape[-1])


class ImageCNN(AudioCNN):
    def __init__(self, name: str, cfg: CNNConfig, icfg: ImageConfig, device: str | None = None):
        if not icfg.use_audio and cfg.target != "material":
            raise ValueError("the image-only model is trained on material targets")
        if icfg.eval_crops not in ("mean_embedding", "mean_output"):
            raise ValueError(icfg.eval_crops)
        super().__init__(name, cfg, device)
        self.icfg = icfg

    # -- image inputs
    def _prepare(self, ctx: Context, train_idx: np.ndarray, samples: np.ndarray) -> None:
        super()._prepare(ctx, train_idx, samples)
        if ctx.crop_row is None:
            raise RuntimeError("load_context(..., images=True) is required")
        crops = ctx.crops[self.icfg.encoder]
        rows = np.unique(ctx.crop_row[train_idx])
        c = crops[rows].astype(np.float32).reshape(-1, crops.shape[-1])
        self.img_mu, self.img_sd = c.mean(axis=0), c.std(axis=0) + 1e-6
        z = (crops.astype(np.float32) - self.img_mu) / self.img_sd
        self._crops = torch.as_tensor(z, dtype=torch.float16, device=self.device)   # (184, 350, d), z-scored
        self._mean_emb = torch.as_tensor(z.mean(axis=1), device=self.device)        # (184, d) material means
        self._crop_row = ctx.crop_row

    def _make_net(self, prior: torch.Tensor) -> nn.Module:
        d = self._crops.shape[-1]
        if self.icfg.use_audio:
            return FusionNet(d, self.icfg.proj, self.cfg.width, self.cfg.dropout, prior, self.cfg.global_level)
        return ImageNet(d, self.icfg.proj, self.cfg.dropout, prior)

    def _net_out(self, net, x, rec_idx, rng):
        rows = torch.as_tensor(self._crop_row[np.asarray(rec_idx)], device=self.device)
        if rng is not None:                                          # training: one random crop per sample
            pick = torch.as_tensor(rng.integers(0, self._crops.shape[1], len(rows)), device=self.device)
            keep = None
            if self.icfg.use_audio and self.icfg.p_drop_image > 0:
                keep = torch.as_tensor(rng.random(len(rows)) >= self.icfg.p_drop_image,
                                       dtype=x.dtype, device=self.device)
            return net(x, self._crops[rows, pick].float(), keep)
        if self.icfg.eval_crops == "mean_embedding":
            return net(x, self._mean_emb[rows])
        # mean of the image term over all crops of the material; it enters the output additively
        # (FusionNet) or is the whole output (ImageNet), so this equals averaging the outputs in dB.
        term = torch.stack([net.image(self._crops[rows, c].float()) for c in range(self._crops.shape[1])]).mean(dim=0)
        base = net.audio(x) if self.icfg.use_audio else 0.0
        return base + term[:, :, None].expand(-1, -1, x.shape[-1])

    def config(self) -> dict:
        return dict(name=self.name, **asdict(self.cfg), image=asdict(self.icfg))
