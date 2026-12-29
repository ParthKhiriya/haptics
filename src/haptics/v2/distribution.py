"""FID and KID between generated and real spectrogram images (Cai et al. 2021 report FID; docs/17 §2).

Images: the vibration LMS on one common [0, 1] scale, three equal channels, 299 x 299, Inception-v3 features (2048-d).
We use torchvision's ImageNet weights, not the original TensorFlow ones, so the numbers are comparable *within our
table only*, not with the 48.4 of the paper.

FID is biased for small samples (we have about 840 clips for 2048 dimensions). KID is unbiased and is reported next to
it with a 95 % confidence interval from a jackknife over groups of materials (a bootstrap would repeat clips, which
biases a kernel estimate).
"""
from __future__ import annotations

import numpy as np
import torch

from haptics.models.zhan import vibration_lms
from haptics.v2.prior_metrics import centred


def inception(device=None):
    """Callable (n, 128, T) images in [0, 1] -> (n, 2048) features. Weights are downloaded once (about 100 MB)."""
    import torchvision
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    net = torchvision.models.inception_v3(weights=torchvision.models.Inception_V3_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity()
    net = net.to(dev).eval()
    mean, std = (torch.tensor(v, device=dev).view(1, 3, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
    # the pretrained torchvision network re-normalises ImageNet-normalised input itself (transform_input=True)

    @torch.no_grad()
    def features(img: np.ndarray, batch: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(img), batch):
            x = torch.as_tensor(img[i:i + batch], dtype=torch.float32, device=dev)[:, None]
            x = torch.nn.functional.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False).expand(-1, 3, -1, -1)
            out.append(net((x - mean) / std).cpu().numpy())
        return np.concatenate(out).astype(np.float64)
    return features


def images(wave: np.ndarray, lms_range: tuple[float, float]) -> np.ndarray:
    m = vibration_lms(centred(wave))
    return np.clip((m - lms_range[0]) / (lms_range[1] - lms_range[0]), 0.0, 1.0)


def fid(x: np.ndarray, y: np.ndarray) -> float:
    """|mu_x - mu_y|^2 + tr(Sx) + tr(Sy) - 2 tr((Sx Sy)^(1/2)). The last trace equals the sum of singular values of
    Xc Yc^T / sqrt((n-1)(m-1)), which stays exact when there are fewer clips than dimensions."""
    xc, yc = x - x.mean(0), y - y.mean(0)
    xc, yc = xc / np.sqrt(len(x) - 1), yc / np.sqrt(len(y) - 1)
    cross = np.linalg.svd(xc @ yc.T, compute_uv=False).sum()
    return float(((x.mean(0) - y.mean(0)) ** 2).sum() + (xc ** 2).sum() + (yc ** 2).sum() - 2 * cross)


def _poly(a, b):
    return (a @ b.T / a.shape[1] + 1.0) ** 3


def _mmd2(kxx, kyy, kxy) -> float:
    n, m = len(kxx), len(kyy)
    return float((kxx.sum() - np.trace(kxx)) / (n * (n - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * kxy.mean())


def kid(x: np.ndarray, y: np.ndarray, gx: np.ndarray, gy: np.ndarray, blocks: int = 20) -> dict[str, float]:
    """Unbiased squared MMD (cubic kernel) x 1000, with a jackknife CI over ``blocks`` groups of materials."""
    kxx, kyy, kxy = _poly(x, x), _poly(y, y), _poly(x, y)
    full = _mmd2(kxx, kyy, kxy)
    mats = np.unique(np.concatenate([gx, gy]))
    blocks = min(blocks, len(mats))
    part = np.random.default_rng(0).permutation(len(mats)) % blocks
    est = []
    for b in range(blocks):
        drop = mats[part == b]
        i, j = np.flatnonzero(~np.isin(gx, drop)), np.flatnonzero(~np.isin(gy, drop))
        if len(i) > 1 and len(j) > 1:
            est.append(_mmd2(kxx[np.ix_(i, i)], kyy[np.ix_(j, j)], kxy[np.ix_(i, j)]))
    est = np.array(est)
    se = np.sqrt((len(est) - 1) / len(est) * ((est - est.mean()) ** 2).sum()) if len(est) > 1 else np.nan
    return dict(kid=1000 * full, lo=1000 * (full - 1.96 * se), hi=1000 * (full + 1.96 * se))
