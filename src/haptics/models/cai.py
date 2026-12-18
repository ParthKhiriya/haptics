"""B5: re-implementation of Cai, Zhu, Ban, Narumi, IEEE RA-L 2021 (visual -> tactile residue-fusion GAN).

Reference: the authors' MIT-licensed TensorFlow code (github.com/shaoyuca/Visual-Tactile-Data-Generation,
CM_V2T.py, read 2026-12-17) and the paper (arXiv 2107.05468). Faithful parts and adaptations are listed
in docs/11_b5_cai.md. In short:

* grayscale texture image -> log-magnitude STFT of the vibration, both as square single-channel images,
  tanh output in [-1, 1];
* generator = their ``ResnetGenerator``: 7x7 stem, 4 stride-2 4x4 convs (64-512), a conditioning feature
  map up-sampled by a transposed conv (512) and concatenated at the bottleneck ("residue fusion"),
  9 residual blocks at 1024 channels, 4 transposed convs with U-Net skips, 7x7 conv, tanh; InstanceNorm,
  Glorot-normal init, reflection padding;
* discriminator = their conditional PatchGAN with per-pixel LayerNorm, including their returned layer
  list (layer 1 twice, layer 2 not at all), used for feature matching;
* losses: WGAN-GP critic (gp weight 10, one critic step per generator step), generator
  -D(fake) + 10 VGG19 perceptual (block2_conv1/2, block5_conv1/2 on [0, 1] input) + 100 feature matching;
  Adam 2e-4, betas (0.9, 0.999), batch 8;
* image augmentation as theirs: flips (p 0.2 each), random contrast in [0, 1], brightness +-0.1 (0-255 scale).

Adaptations (docs/11): 128 x 128 instead of 256 x 256 (n_fft 256 Hamming, hop 23 at 3 kHz; 1 s clips);
the 9-material DenseNet classifier feature is replaced by a frozen DINOv2-S patch-token map of the same
(augmented) image, pooled to the same 1/32 resolution; weak pairing within material over our unseen-material
folds; a fixed iteration budget with the checkpoint chosen on validation materials; Griffin-Lim for the
waveform (absent from their code); at test, the spectrogram power is averaged over 8 crops of the material.
"""
from __future__ import annotations

import copy
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import librosa
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from haptics.baselines import Context
from haptics.metrics import BAND, FS, NPERSEG, lsd
from haptics.models.audio_methods import fit_seed
from haptics.stats import per_material_mean

SIZE = 128                     # image and spectrogram side (theirs: 256)
N_FFT, HOP = 256, 23           # Hamming STFT at 3 kHz: 128 bins (0-1488 Hz) x 131 frames per 1 s
N_FRAMES = 1 + FS // HOP       # 131 (center=True)
EPS = 1e-8
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# ------------------------------------------------------------------ representation

def vibration_logstft(accel: np.ndarray) -> np.ndarray:
    """(n, 128, 131) natural-log STFT magnitude (Hamming 256, hop 23); the Nyquist bin is dropped."""
    out = []
    for a in np.atleast_2d(accel):
        X = librosa.stft(np.asarray(a, np.float64), n_fft=N_FFT, hop_length=HOP, window="hamming", center=True)
        out.append(np.log(np.abs(X[:SIZE]) + EPS))
    return np.stack(out).astype(np.float32)


def _full_mag(logmag: np.ndarray) -> np.ndarray:
    """(128, T) log magnitude -> (129, 131) linear magnitude: Nyquist bin and missing frames by edge copy."""
    m = np.exp(np.asarray(logmag, np.float64))
    m = np.pad(m, ((0, 1), (0, max(0, N_FRAMES - m.shape[1]))), mode="edge")
    return m[:, :N_FRAMES]


def logstft_to_waveform(logmag: np.ndarray, seed: int, n: int = FS) -> np.ndarray:
    """Griffin-Lim, 32 iterations (librosa default; as for B4)."""
    return librosa.griffinlim(_full_mag(logmag), n_iter=32, hop_length=HOP, n_fft=N_FFT, window="hamming",
                              length=n, random_state=int(seed) % (2 ** 32))


def logstft_to_log_psd(logmag: np.ndarray) -> np.ndarray:
    """Clip PSD on the metric grid (dB) implied by the magnitudes, without phase reconstruction (diagnostic).

    Mean power over frames -> one-sided density 2 |X|^2 / (fs sum w^2) (Hamming). A 256-point STFT has the
    same bins as the metric's 256-point Welch estimate."""
    p = (_full_mag(logmag) ** 2).mean(axis=1)
    w = librosa.filters.get_window("hamming", N_FFT, fftbins=True)
    psd = 2.0 * p / (FS * np.sum(w ** 2))
    f = np.fft.rfftfreq(NPERSEG, 1.0 / FS)
    return 10.0 * np.log10(psd[(f >= BAND[0]) & (f <= BAND[1])] + 1e-20)


def gray_crops(dataset_root, materials: list[str], workers: int = 8) -> np.ndarray:
    """(n_materials, 350, 128, 128) uint8 grayscale crops, in the order of embeddings.material_crops (the same
    order as the cached crop embeddings). Their images are 256 px grayscale; ours are resized (Lanczos)."""
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image
    from haptics.embeddings import material_crops

    def load(f):
        return np.asarray(Image.open(f).convert("L").resize((SIZE, SIZE), Image.Resampling.LANCZOS), np.uint8)

    with ThreadPoolExecutor(workers) as ex:
        return np.stack([np.stack(list(ex.map(load, material_crops(dataset_root, m)))) for m in materials])


# ------------------------------------------------------------------ networks (CM_V2T.py)

class ChannelLayerNorm(nn.Module):
    """Keras LayerNormalization() on NHWC: normalise over channels at every pixel (epsilon 1e-3)."""

    def __init__(self, c: int):
        super().__init__()
        self.ln = nn.LayerNorm(c, eps=1e-3)

    def forward(self, x):
        return self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


def _in(c: int) -> nn.Module:
    return nn.InstanceNorm2d(c, eps=1e-3, affine=True)          # tfa InstanceNormalization defaults


class _Res(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.body = nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(c, c, 3, bias=False), _in(c), nn.ReLU(),
                                  nn.ReflectionPad2d(1), nn.Conv2d(c, c, 3, bias=False), _in(c))

    def forward(self, x):
        return x + self.body(x)


def _glorot(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.xavier_normal_(m.weight)                    # tf glorot_normal (untruncated here)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


class CaiGenerator(nn.Module):
    def __init__(self, cond_ch: int = 384, dim: int = 32, n_down: int = 4, n_blocks: int = 9):
        super().__init__()
        self.stem = nn.Sequential(nn.ReflectionPad2d(3), nn.Conv2d(1, dim, 7, bias=False), nn.ReLU())
        chans, c = [], dim
        self.down = nn.ModuleList()
        for _ in range(n_down):
            d = min(c * 2, dim * 16)
            self.down.append(nn.Sequential(nn.Conv2d(c, d, 4, 2, 1, bias=False), _in(d), nn.ReLU()))
            chans.append(d)
            c = d
        self.label = nn.Sequential(nn.ConvTranspose2d(cond_ch, 512, 4, 2, 1, bias=False), _in(512), nn.ReLU())
        c = c + 512                                             # 1024: "residue fusion" width
        self.res = nn.Sequential(*[_Res(c) for _ in range(n_blocks)])
        self.up = nn.ModuleList()
        d = chans[-1]
        for i in range(n_down):
            d //= 2
            self.up.append(nn.Sequential(nn.ConvTranspose2d(c, d, 4, 2, 1, bias=False), _in(d), nn.ReLU()))
            c = d + (chans[n_down - 2 - i] if i < n_down - 1 else 0)   # skips x3, x2, x1
        self.out = nn.Sequential(nn.ReflectionPad2d(3), nn.Conv2d(c, 1, 7), nn.Tanh())
        _glorot(self)

    def forward(self, img: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """img (B, 1, S, S) in [-1, 1]; cond (B, C, S/32, S/32) feature map -> (B, 1, S, S) in [-1, 1]."""
        h = self.stem(img)
        skips = []
        for layer in self.down:
            h = layer(h)
            skips.append(h)
        h = self.res(torch.cat([h, self.label(cond)], dim=1))
        for i, layer in enumerate(self.up):
            h = layer(h)
            if i < len(self.up) - 1:
                h = torch.cat([skips[-2 - i], h], dim=1)
        return self.out(h)


class CaiDiscriminator(nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__()
        lrelu = lambda: nn.LeakyReLU(0.2)
        self.l0 = nn.Sequential(nn.Conv2d(2, dim, 4, 2, 1), lrelu())
        self.l1 = nn.Sequential(nn.Conv2d(dim, 2 * dim, 4, 2, 1, bias=False), ChannelLayerNorm(2 * dim), lrelu())
        self.l2 = nn.Sequential(nn.Conv2d(2 * dim, 4 * dim, 4, 2, 1, bias=False), ChannelLayerNorm(4 * dim), lrelu())
        self.l3 = nn.Sequential(nn.ZeroPad2d((1, 2, 1, 2)), nn.Conv2d(4 * dim, 8 * dim, 4, bias=False),   # TF 'same', k=4, s=1
                                ChannelLayerNorm(8 * dim), lrelu())
        self.l4 = nn.Sequential(nn.ZeroPad2d(1), nn.Conv2d(8 * dim, 512, 4, bias=False), ChannelLayerNorm(512), lrelu())
        self.l5 = nn.Sequential(nn.ZeroPad2d(1), nn.Conv2d(512, 1, 4))
        _glorot(self)

    def forward(self, img: torch.Tensor, spec: torch.Tensor) -> list[torch.Tensor]:
        h0 = self.l0(torch.cat([img, spec], dim=1))
        h1 = self.l1(h0)
        h2 = self.l2(h1)
        h3 = self.l3(h2)
        h4 = self.l4(h3)
        h5 = self.l5(h4)
        return [h0, h1, h1, h3, h4, h5]                          # their output list, verbatim (h2 unused)


class VGGFeatures(nn.Module):
    """Frozen VGG19 (ImageNet) outputs of block2_conv1/2 and block5_conv1/2 after ReLU (Keras layers 4, 5,
    17, 18); input = spectrogram * 0.5 + 0.5 copied to 3 channels, without ImageNet normalisation (as theirs)."""
    TAPS = (6, 8, 29, 31)

    def __init__(self):
        super().__init__()
        import torchvision
        feats = torchvision.models.vgg19(weights=torchvision.models.VGG19_Weights.IMAGENET1K_V1).features
        self.f = feats[:self.TAPS[-1] + 1].eval().requires_grad_(False)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        h, out = (x * 0.5 + 0.5).expand(-1, 3, -1, -1), []
        for i, layer in enumerate(self.f):
            h = layer(h)
            if i in self.TAPS:
                out.append(h)
        return out


class DinoCondition(nn.Module):
    """Frozen DINOv2-S patch tokens of the (augmented) grayscale image: 112 px -> 8 x 8 tokens -> 2 x 2 average
    pool -> (384, 4, 4), i.e. the same 1/32 resolution as their DenseNet-121 feature (8 x 8 at 256 px)."""

    def __init__(self):
        super().__init__()
        from transformers import AutoModel
        from haptics.embeddings import DINO_ID
        self.m = AutoModel.from_pretrained(DINO_ID, use_safetensors=True).eval().requires_grad_(False)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    @torch.no_grad()
    def forward(self, img: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(img * 0.5 + 0.5, size=(112, 112), mode="bilinear", antialias=True, align_corners=False)
        x = (x.expand(-1, 3, -1, -1) - self.mean) / self.std
        tok = self.m(pixel_values=x).last_hidden_state[:, 1:]            # (B, 64, 384)
        B, N, C = tok.shape
        g = int(round(N ** 0.5))
        return F.avg_pool2d(tok.transpose(1, 2).reshape(B, C, g, g), 2)


# ------------------------------------------------------------------ method

class CaiB5:
    name = "B5-cai"
    vib_key = "cai_vib_logstft"          # ctx.features: (920, 128, 131) log magnitude
    img_key = "cai_gray128"              # ctx.features: (184, 350, 128, 128) uint8, rows = ctx.crop_row

    def __init__(self, iters: int = 12000, val_every: int = 1000, batch: int = 8, lr: float = 2e-4,
                 gp: float = 10.0, w_vgg: float = 10.0, w_fm: float = 100.0, test_crops: int = 8,
                 device: str | None = None):
        self.iters, self.val_every, self.batch, self.lr = iters, val_every, batch, lr
        self.gp, self.w_vgg, self.w_fm, self.test_crops = gp, w_vgg, w_fm, test_crops
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.fixed_iters: int | None = None
        self.best_iters: list[int] = []
        self.history: list[dict] = []
        self._frozen = None

    # -- shared frozen networks (loaded once)
    def frozen(self):
        if self._frozen is None:
            self._frozen = (DinoCondition().to(self.device), VGGFeatures().to(self.device))
        return self._frozen

    # -- scaling to [-1, 1] with training-set constants (as B4, docs/09 §2)
    @staticmethod
    def _scale(x, r):
        return np.clip(2.0 * (x - r[0]) / (r[1] - r[0]) - 1.0, -1.0, 1.0)

    @staticmethod
    def _unscale(z, r):
        return (np.asarray(z) + 1.0) / 2.0 * (r[1] - r[0]) + r[0]

    # -- data
    def _images(self, ctx: Context, rows: np.ndarray, crops: np.ndarray) -> torch.Tensor:
        x = np.asarray(ctx.features[self.img_key][rows, crops], dtype=np.float32)    # (B, S, S) 0-255
        return torch.as_tensor(x[:, None], device=self.device)

    def _augment(self, x: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
        """Their `load`: flips, random contrast in [0, 1], brightness +-0.1 (0-255 scale), then /127.5 - 1."""
        B = x.shape[0]
        lr_flip = torch.as_tensor(rng.random(B) > 0.8, device=x.device)
        ud_flip = torch.as_tensor(rng.random(B) < 0.2, device=x.device)
        x = torch.where(lr_flip[:, None, None, None], x.flip(-1), x)
        x = torch.where(ud_flip[:, None, None, None], x.flip(-2), x)
        c = torch.as_tensor(rng.uniform(0.0, 1.0, B), dtype=x.dtype, device=x.device)[:, None, None, None]
        m = x.mean(dim=(2, 3), keepdim=True)
        x = (x - m) * c + m
        x = x + torch.as_tensor(rng.uniform(-0.1, 0.1, B), dtype=x.dtype, device=x.device)[:, None, None, None]
        return x / 127.5 - 1.0

    def _batch(self, ctx, rng):
        """Weak pairing within material (theirs): material uniformly, then one of its training vibrations
        (random 128-frame crop) and one of its 350 photo crops."""
        mats = rng.integers(0, len(self._mats), self.batch)
        vib = np.array([rng.choice(self._by_mat[m]) for m in mats])
        o = rng.integers(0, N_FRAMES - SIZE + 1, self.batch)
        spec = np.stack([self._V[v][:, s:s + SIZE] for v, s in zip(vib, o)])
        rows = self._mats[mats]
        img = self._augment(self._images(ctx, rows, rng.integers(0, self._n_crops, self.batch)), rng)
        return img, torch.as_tensor(spec[:, None], device=self.device)

    # -- training
    def fit(self, ctx: Context, train_idx: np.ndarray, val_idx: np.ndarray | None = None) -> "CaiB5":
        from haptics.data.metadata import distinct_indices
        seed = fit_seed(train_idx, ctx.seed)
        torch.manual_seed(seed)
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
        rng = np.random.default_rng(seed)
        use_val = val_idx is not None and len(val_idx) > 0
        if not use_val and self.fixed_iters is None:
            raise RuntimeError(f"{self.name}: no validation data and no fixed_iters")
        n_iter = self.iters if use_val else self.fixed_iters

        train_idx = np.asarray(train_idx)
        vib_idx = distinct_indices(ctx.table, train_idx)                   # one per distinct vibration
        V = ctx.features[self.vib_key]
        self.rv = tuple(float(q) for q in np.percentile(V[vib_idx], [0.5, 99.5]))
        self._V = {int(k): self._scale(V[k], self.rv).astype(np.float32) for k in vib_idx}
        self._mats = np.unique(ctx.crop_row[vib_idx])
        self._by_mat = {i: vib_idx[ctx.crop_row[vib_idx] == r] for i, r in enumerate(self._mats)}
        self._n_crops = ctx.features[self.img_key].shape[1]

        dino, vgg = self.frozen()
        G, D = CaiGenerator().to(self.device), CaiDiscriminator().to(self.device)
        opt_g = torch.optim.Adam(G.parameters(), lr=self.lr)          # Keras defaults: betas (0.9, 0.999)
        opt_d = torch.optim.Adam(D.parameters(), lr=self.lr)
        best, best_state, best_iter = np.inf, None, n_iter
        self.history = []
        log = dict(d=0.0, gp=0.0, g=0.0, vgg=0.0, fm=0.0)
        for it in range(1, n_iter + 1):
            G.train(), D.train()
            img, real = self._batch(ctx, rng)
            cond = dino(img)
            # critic step (D first, as theirs)
            with torch.no_grad():
                fake = G(img, cond)
            d_real, d_fake = D(img, real)[5], D(img, fake)[5]
            a = torch.rand(real.shape[0], 1, 1, 1, device=self.device)
            inter = (a * real + (1 - a) * fake).requires_grad_(True)
            grad, = torch.autograd.grad(D(img, inter)[5].sum(), inter, create_graph=True)
            gp = self.gp * ((grad.flatten(1).norm(dim=1) - 1.0) ** 2).mean()
            d_loss = 0.5 * (-d_real.mean() + d_fake.mean()) + gp
            opt_d.zero_grad(set_to_none=True)
            d_loss.backward()
            opt_d.step()
            # generator step
            fake = G(img, cond)
            df = D(img, fake)
            with torch.no_grad():
                dr = D(img, real)
                vr = vgg(real)
            g_gan = -df[5].mean()
            fm = sum((f - r).abs().mean() for f, r in zip(df, dr))
            vl = sum(((f - r) ** 2).mean() for f, r in zip(vgg(fake), vr))
            g_loss = g_gan + self.w_vgg * vl + self.w_fm * fm
            opt_g.zero_grad(set_to_none=True)
            g_loss.backward()
            opt_g.step()
            for k, v in (("d", d_loss), ("gp", gp), ("g", g_gan), ("vgg", vl), ("fm", fm)):
                log[k] += float(v)
            if it % self.val_every == 0 or it == n_iter:
                rec = {"iter": it, **{k: round(v / self.val_every, 4) for k, v in log.items()}}
                log = dict.fromkeys(log, 0.0)
                if use_val:
                    self.G = G
                    pred = np.stack([logstft_to_log_psd(m) for m in self.predict_logstft(ctx, val_idx)])
                    raw, _ = lsd(pred, ctx.accel_db[val_idx])
                    score = float(np.nanmean(per_material_mean(raw, ctx.table["material"][val_idx])[1]))
                    rec["val_lsd_raw_spec"] = round(score, 4)
                    if score < best:
                        best, best_iter = score, it
                        best_state = copy.deepcopy({k: v.detach().cpu() for k, v in G.state_dict().items()})
                self.history.append(rec)
        if best_state is not None:
            G.load_state_dict(best_state)
            self.best_iters.append(best_iter)
        self.G = G.eval()
        del D, opt_d, opt_g
        torch.cuda.empty_cache()
        return self

    # -- inference
    def _test_crops(self, ctx: Context, idx: np.ndarray) -> np.ndarray:
        """Deterministic crop choice per recording (from its noise seed), the same for every run."""
        return np.stack([np.random.default_rng(s).choice(self._n_crops, self.test_crops, replace=False)
                         for s in ctx.seeds(idx)])

    @torch.no_grad()
    def predict_logstft(self, ctx: Context, idx: np.ndarray, batch: int = 32) -> np.ndarray:
        """(n, 128, 128) log magnitude: power averaged over `test_crops` photo crops of the material."""
        dino, _ = self.frozen()
        was = self.G.training
        self.G.eval()
        idx = np.asarray(idx)
        crops = self._test_crops(ctx, idx)
        rows = np.repeat(ctx.crop_row[idx], self.test_crops)
        flat = crops.ravel()
        out = []
        for i in range(0, len(rows), batch):
            img = self._images(ctx, rows[i:i + batch], flat[i:i + batch]) / 127.5 - 1.0
            out.append(self.G(img, dino(img))[:, 0].clamp(-1, 1).cpu().numpy())
        self.G.train(was)
        logmag = self._unscale(np.concatenate(out), self.rv).reshape(len(idx), self.test_crops, SIZE, SIZE)
        power = np.exp(2.0 * logmag).mean(axis=1)
        return 0.5 * np.log(power)

    def predict(self, ctx: Context, idx: np.ndarray):
        lm = self.predict_logstft(ctx, np.asarray(idx))
        wave = np.stack([logstft_to_waveform(m, s) for m, s in zip(lm, ctx.seeds(idx))])
        spec = np.stack([logstft_to_log_psd(m) for m in lm])     # diagnostic only (no Griffin-Lim)
        return wave, spec
