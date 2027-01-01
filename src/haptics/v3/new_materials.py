"""The 15 untouched materials for the final exam (docs/19 W5).

``LMT_FinalDatabase`` holds 38 materials beyond the official 184. 16 of them have complete finger sliding data; one of these
("polyaramids", C3_S1_M20) is the same recording as the official "Tar" (C3_S1_M21) and is left out. No model, setting or
decision of this project has used the other 15.

Photos: the official crops (TexTUM_Adjusted_64400) exist only for the 184. Their rule was recovered by locating them in the
12 MP photos (2027-01-01): from ``displayImage``, 7 x 5 crops of 500 x 500 px, first corner at (200, 200), step 350 px; each crop
converted to YCbCr as MATLAB does (rgb2ycbcr), its brightness Y stretched from the 1st-99th percentile to 0-255 (imadjust), and
converted back; each crop stored once as it is and once turned by 90 degrees. Pixel error against the official JPEGs on five
materials: 4-6 of 255. ``check_crops`` compares the features of re-cut crops with those of the official ones.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch
from PIL import Image
from torchvision import transforms as T

from haptics.data.lmt184 import N_ACCEL, N_SOUND, LMT184Sliding, official_materials, parse_recording_name, recording_files
from haptics.embeddings import DINO_ID, IMAGENET_MEAN, IMAGENET_STD, device

SAME_AS_OFFICIAL = {"C3_S1_M20": "C3_S1_M21"}         # extra material -> official material with the same recordings
CROP, FIRST, STEP, N_COLS, N_ROWS = 500, 200, 350, 7, 5
LOW, HIGH = 1.0, 99.0
_YCC = np.array([[65.481, 128.553, 24.966], [-37.797, -74.203, 112.0], [112.0, -93.786, -18.214]]) / 255.0
_YCC0 = np.array([16.0, 128.0, 128.0])


def new_material_files(root: Path) -> dict[str, list[Path]]:
    """{key: five raw files} of the complete, independent materials outside the official 184."""
    official, out = set(official_materials(root)), {}
    for d in sorted((Path(root) / "LMT_FinalDatabase" / "CBM_FinalDatabase").glob("C*/S*/M*")):
        c, s, m = (int(x[1:]) for x in d.parts[-3:])
        key = f"C{c}_S{s}_M{m:02d}"
        if key in official or key in SAME_AS_OFFICIAL:
            continue
        files = recording_files(root, key)
        r = sio.loadmat(files[0], squeeze_me=True, struct_as_record=False, variable_names=["finalMaterialRecording"])["finalMaterialRecording"]
        if np.size(getattr(r, "accelDFT", [])) and np.size(getattr(r, "sound", [])):
            out[key] = files
    return out


def display_photo(path: Path) -> np.ndarray | None:
    """The normal photo of a recording, or None (some of the new materials have fewer than five)."""
    im = getattr(sio.loadmat(path, squeeze_me=True, struct_as_record=False)["finalMaterialRecording"], "displayImage", None)
    need = (FIRST + STEP * (N_ROWS - 1) + CROP, FIRST + STEP * (N_COLS - 1) + CROP)
    return im if im is not None and np.ndim(im) == 3 and im.shape[0] >= need[0] and im.shape[1] >= need[1] else None


def stretch_brightness(rgb: np.ndarray) -> np.ndarray:
    """Brightness to full range, colour differences unchanged (see above). uint8 in, uint8 out."""
    q = rgb.astype(np.float64) @ _YCC.T + _YCC0
    lo, hi = np.percentile(q[..., 0], (LOW, HIGH))
    q[..., 0] = np.clip((q[..., 0] - lo) / max(hi - lo, 1e-6), 0.0, 1.0) * 255.0
    return np.clip((q - _YCC0) @ np.linalg.inv(_YCC).T, 0, 255).round().astype(np.uint8)


def cut_crops(photo: np.ndarray) -> list[Image.Image]:
    """The 70 crops of one photo in the database's order (crop, turned crop, next crop, ...), JPEG-coded like the originals."""
    out = []
    for r in range(N_ROWS):
        for c in range(N_COLS):
            y, x = FIRST + STEP * r, FIRST + STEP * c
            a = stretch_brightness(photo[y:y + CROP, x:x + CROP])
            for v in (a, np.rot90(a)):
                b = io.BytesIO()
                Image.fromarray(np.ascontiguousarray(v)).save(b, "JPEG", quality=75)
                out.append(Image.open(b).convert("RGB"))
    return out


@torch.no_grad()
def dino_features(images: list[Image.Image], batch: int = 35) -> np.ndarray:
    """(n, 768) DINOv2-S features with the preprocessing of embeddings.py."""
    from transformers import AutoModel
    if not hasattr(dino_features, "net"):
        dino_features.net = AutoModel.from_pretrained(DINO_ID, use_safetensors=True).to(device()).eval()
    tf = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224), T.ToTensor(),
                    T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    out = []
    for i in range(0, len(images), batch):
        h = dino_features.net(pixel_values=torch.stack([tf(im) for im in images[i:i + batch]]).to(device())).last_hidden_state
        out.append(torch.cat([h[:, 0], h[:, 1:].mean(dim=1)], dim=1).float().cpu())
    return torch.cat(out).numpy()


def material_features(files: list[Path]) -> np.ndarray:
    """(350, 768) crop features of one material. With fewer than five photos, every photo keeps an equal share of the 350."""
    photos = [im for im in map(display_photo, files) if im is not None]
    if not photos:
        raise ValueError(f"no usable photo for {files[0].stem}")
    f = np.concatenate([dino_features(cut_crops(im)) for im in photos])
    return f[np.arange(350) * len(f) // 350]


def check_crops(root: Path, keys: list[str], official: np.ndarray, materials: list[str]) -> list[dict]:
    """For official materials: is the mean feature of the re-cut crops closest to the material's own official feature?
    official: (184, 350, 768) crop features. Distances are in units of the spread between materials."""
    ref = official.astype(np.float32).mean(axis=1)
    sd = ref.std(axis=0) + 1e-6
    out = []
    for k in keys:
        f = material_features(recording_files(root, k)).mean(axis=0)
        d = np.sqrt((((ref - f) / sd) ** 2).mean(axis=1))
        i = materials.index(k)
        out.append(dict(material=k, own=float(d[i]), nearest_other=float(np.delete(d, i).min()), typical_other=float(np.median(np.delete(d, i))),
                        rank=int((d < d[i]).sum()) + 1))
    return out


def read_signals(files: dict[str, list[Path]]) -> LMT184Sliding:
    """Finger and steel sliding signals. Labels come from the folder: some of these files lack the label fields."""
    rows = []
    for key, fs in files.items():
        c, s, _ = (int(x[1:]) for x in key.split("_"))
        for p in fs:
            r = sio.loadmat(p, squeeze_me=True, struct_as_record=False)["finalMaterialRecording"]
            i = parse_recording_name(p.stem)["I"]
            row = dict(rec_id=p.stem, material=key, cls=c, subclass=s, instance=i, instance_field=int(getattr(r, "instance", i)),
                       name_en=str(getattr(r, "materialNameEnglish", key)))
            for name, field, n in (("accel", "accelDFT", N_ACCEL), ("sound", "sound", N_SOUND),
                                   ("accel_steel", "accelDFTSteelTooltip", N_ACCEL), ("sound_steel", "soundSteelTooltip", N_SOUND)):
                row[name] = np.asarray(getattr(r, field), dtype=np.float32)
                if row[name].shape != (n,):
                    raise RuntimeError(f"{p.stem}: unexpected {field} length {row[name].shape}")
            rows.append(row)
    return LMT184Sliding(**{k: np.array([r[k] for r in rows]) for k in LMT184Sliding.__dataclass_fields__})
