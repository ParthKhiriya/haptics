"""Frozen pretrained embeddings for retrieval (B2) and, later, the image branch of our model (D10).

All models are used frozen, in eval mode, with their published preprocessing. Weights are downloaded
once into the user's Hugging Face / torch caches (not the repo).

Audio, one vector per recording (the bare-finger contact sound, 44.1 kHz -> 16 kHz):
* ``ast_pool``: AST fine-tuned on AudioSet (Gong et al., Interspeech 2021;
  MIT/ast-finetuned-audioset-10-10-0.4593). AST pads every clip to 10.24 s; ``pooler_output`` (mean of
  the CLS and distillation tokens, 768-d) therefore also sees ~9 s of padding.
* ``ast_mean``: mean of the last-layer patch tokens that lie entirely inside the real 1 s of audio
  (12 frequency x 9 time patches), 768-d. Same forward pass.

Image, one vector per **material** (mean over all 350 crops: 5 instances x 70, TexTUM_Adjusted_64400).
The crop-to-instance mapping is not verified, so images are only used at material level. With
``per_crop=True`` the individual crop embeddings are returned too, (n_materials, 350, d) in file-name
order; our image models sample a random crop per training step as augmentation (docs/05 D10):
* ``dinov2s``: DINOv2 ViT-S/14 (Oquab et al., TMLR 2024; facebook/dinov2-small), CLS token concatenated
  with the mean patch token, as in DINOv2's linear evaluation (768-d). Resize 256, centre crop 224.
* ``resnet50``: torchvision ResNet-50, ImageNet IMAGENET1K_V2 weights, global-average-pooled features
  (2048-d). Resize 232, centre crop 224 (the weights' published transform).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from haptics.features import FS_AUDIO, resample_sound

AST_ID = "MIT/ast-finetuned-audioset-10-10-0.4593"
DINO_ID = "facebook/dinov2-small"
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
IMAGE_SUBDIR = Path("TexTUM___64400_DB_Paper") / "TexTUM_Adjusted_64400"


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------ audio

def ast_real_token_mask(n_frames: int, f_dim: int, t_dim: int, patch: int = 16, stride: int = 10) -> np.ndarray:
    """Boolean mask over the f_dim * t_dim patch tokens whose time span lies inside the first n_frames."""
    n_t = max(1, (n_frames - patch) // stride + 1)
    t_ok = np.arange(t_dim) < n_t
    return np.tile(t_ok, f_dim)                 # token index = f * t_dim + t (ASTPatchEmbeddings)


@torch.no_grad()
def ast_embeddings(sound_44k: np.ndarray, batch: int = 8, log=print) -> dict[str, np.ndarray]:
    from transformers import ASTFeatureExtractor, ASTModel
    fe = ASTFeatureExtractor.from_pretrained(AST_ID)
    model = ASTModel.from_pretrained(AST_ID, use_safetensors=True).to(device()).eval()
    f_dim, t_dim = model.embeddings.get_shape(model.config)
    s16 = resample_sound(sound_44k).astype(np.float32)
    n_frames = 1 + (s16.shape[1] - 400) // 160                      # kaldi fbank frames (25 ms / 10 ms, snip_edges)
    mask = torch.from_numpy(ast_real_token_mask(n_frames, f_dim, t_dim)).to(device())
    pool, mean = [], []
    for i in range(0, len(s16), batch):
        x = fe(list(s16[i:i + batch]), sampling_rate=FS_AUDIO, return_tensors="pt")["input_values"].to(device())
        out = model(input_values=x)
        pool.append(out.pooler_output.float().cpu())
        tokens = out.last_hidden_state[:, 2:, :]                      # drop CLS and distillation tokens
        mean.append(tokens[:, mask, :].mean(dim=1).float().cpu())
        if i % (batch * 20) == 0:
            log(f"    AST {i}/{len(s16)}")
    return {"ast_pool": torch.cat(pool).numpy(), "ast_mean": torch.cat(mean).numpy()}


# ------------------------------------------------------------------ image

def material_crops(dataset_root: Path, material: str) -> list[Path]:
    files = sorted((Path(dataset_root) / IMAGE_SUBDIR / material).glob("*.jpg"))
    if not files:
        raise FileNotFoundError(f"no image crops for {material}")
    return files


class _Crops(Dataset):
    """Decodes each crop once and returns it with both models' preprocessing."""

    def __init__(self, files: list[Path]):
        self.files = files
        norm = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
        self.tf = {"dinov2s": T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
                                         T.CenterCrop(224), *norm]),
                   "resnet50": T.Compose([T.Resize(232, interpolation=T.InterpolationMode.BILINEAR),
                                          T.CenterCrop(224), *norm])}

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        im = Image.open(self.files[i]).convert("RGB")
        return {k: tf(im) for k, tf in self.tf.items()}


@torch.no_grad()
def image_embeddings(dataset_root: Path, materials: list[str], batch: int = 64, workers: int = 4,
                     per_crop: bool = False, log=print) -> dict[str, np.ndarray]:
    """Per-material mean embedding (len(materials), d) for each image model (+ ``<model>_crops``)."""
    import torchvision
    from transformers import AutoModel
    dev = device()
    dino = AutoModel.from_pretrained(DINO_ID, use_safetensors=True).to(dev).eval()
    resnet = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
    resnet.fc = torch.nn.Identity()
    resnet = resnet.to(dev).eval()

    files, owner = [], []
    for k, m in enumerate(materials):
        f = material_crops(dataset_root, m)
        files += f
        owner += [k] * len(f)
    owner = np.array(owner)
    feats = {"dinov2s": [], "resnet50": []}
    loader = DataLoader(_Crops(files), batch_size=batch, num_workers=workers, pin_memory=True)
    for b, x in enumerate(loader):
        h = dino(pixel_values=x["dinov2s"].to(dev, non_blocking=True)).last_hidden_state
        feats["dinov2s"].append(torch.cat([h[:, 0], h[:, 1:].mean(dim=1)], dim=1).float().cpu())
        feats["resnet50"].append(resnet(x["resnet50"].to(dev, non_blocking=True)).float().cpu())
        if b % 100 == 0:
            log(f"    images {b * batch}/{len(files)}")
    out = {}
    for k, v in feats.items():
        v = torch.cat(v).numpy()
        out[k] = np.stack([v[owner == i].mean(axis=0) for i in range(len(materials))])
        if per_crop:
            counts = np.bincount(owner, minlength=len(materials))
            if len(set(counts.tolist())) != 1:
                raise ValueError(f"unequal crop counts {set(counts.tolist())}")
            out[f"{k}_crops"] = np.stack([v[owner == i] for i in range(len(materials))])
    out["n_crops"] = np.bincount(owner, minlength=len(materials))
    return out
