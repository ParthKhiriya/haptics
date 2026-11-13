import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


def get_image_transforms(image_size: int = 224, is_train: bool = True) -> Callable:
    """
    Returns standard ImageNet-normalized transforms for surface texture images.
    During training, uses texture-preserving spatial augmentations (flips, slight crop).
    """
    if is_train:
        return transforms.Compose(
            [
                transforms.Resize((image_size + 32, image_size + 32)),
                transforms.RandomCrop((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.08, contrast=0.08),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )
    else:
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )


class ImageToHapticDataset(Dataset):
    """
    PyTorch Dataset yielding multimodal (Image + Audio -> Haptic) samples:
      - image: FloatTensor [3, 224, 224]
      - waveform: FloatTensor [1, haptic_length] (target tactile signal)
      - audio: FloatTensor [1, audio_length] (driving acoustic signal)
      - peak_amplitude: FloatTensor [1]
      - material_id: str
      - material_idx: int
    """

    def __init__(
        self,
        manifest_path: Union[str, Path],
        split: str = "train",
        image_size: int = 224,
        audio_length: int = 16000,
        tactile_length: int = 4800,
        is_train: Optional[bool] = None,
    ):
        self.manifest_path = Path(manifest_path)
        if not self.manifest_path.exists():
            raise FileNotFoundError(
                f"Manifest not found at {self.manifest_path}. "
                f"Run `uv run python scripts/run_image_preprocessing.py` first."
            )

        with open(self.manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        all_records: List[Dict] = data["records"]
        self.records = [r for r in all_records if r.get("split") == split]
        if not self.records and split != "train":
            self.records = all_records

        self.split = split
        self.audio_length = audio_length
        self.tactile_length = tactile_length
        self.is_train = (split == "train") if is_train is None else is_train
        self.transform = get_image_transforms(image_size=image_size, is_train=self.is_train)

        # Unique material mapping
        unique_mats = sorted({r["material_id"] for r in all_records})
        self.mat_to_idx = {m: i for i, m in enumerate(unique_mats)}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Union[torch.Tensor, str, int]]:
        rec = self.records[idx]

        # 1. Load RGB Texture Image
        with Image.open(rec["image_path"]) as img:
            img_rgb = img.convert("RGB")
            image_tensor = self.transform(img_rgb)  # [3, 224, 224]

        # 2. Load Tactile Target Waveform
        tactile_np = np.load(rec["waveform_path"]).flatten().astype(np.float32)
        if len(tactile_np) > self.tactile_length:
            tactile_np = tactile_np[: self.tactile_length]
        elif len(tactile_np) < self.tactile_length:
            tactile_np = np.pad(tactile_np, (0, self.tactile_length - len(tactile_np)))

        # 3. Load Audio Signal if present
        if "audio_path" in rec and rec["audio_path"] and Path(rec["audio_path"]).exists():
            audio_np = np.load(rec["audio_path"]).flatten().astype(np.float32)
            if len(audio_np) > self.audio_length:
                audio_np = audio_np[: self.audio_length]
            elif len(audio_np) < self.audio_length:
                audio_np = np.pad(audio_np, (0, self.audio_length - len(audio_np)))
            # Per-window normalization
            audio_np = audio_np - np.mean(audio_np)
            peak_a = np.max(np.abs(audio_np)) + 1e-8
            audio_np = audio_np / peak_a
        else:
            audio_np = np.zeros(self.audio_length, dtype=np.float32)

        # 4. JND-safe Co-augmentation during training
        if self.is_train:
            if np.random.rand() < 0.5:
                audio_np = -audio_np
                tactile_np = -tactile_np
            scale = np.random.uniform(0.95, 1.05)
            tactile_np = np.clip(tactile_np * scale, -5.0, 5.0)

        tactile_tensor = torch.from_numpy(tactile_np).float().unsqueeze(0)  # [1, tactile_length]
        audio_tensor = torch.from_numpy(audio_np).float().unsqueeze(0)      # [1, audio_length]
        peak_tensor = torch.tensor([float(rec.get("peak_amplitude", 1.0))], dtype=torch.float32)
        mat_idx = self.mat_to_idx[rec["material_id"]]

        return {
            "image": image_tensor,
            "waveform": tactile_tensor,
            "tactile": tactile_tensor,
            "audio": audio_tensor,
            "peak_amplitude": peak_tensor,
            "material_id": rec["material_id"],
            "material_idx": mat_idx,
        }


def create_image_haptic_dataloaders(
    manifest_path: Union[str, Path] = "dataset_184/processed_image_haptic/manifest.json",
    batch_size: int = 16,
    num_workers: int = 0,
    image_size: int = 224,
    audio_length: int = 16000,
    tactile_length: int = 4800,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Creates train, val, and test DataLoaders for Image (+ Audio) to Haptic training.
    """
    train_ds = ImageToHapticDataset(
        manifest_path, split="train", image_size=image_size,
        audio_length=audio_length, tactile_length=tactile_length
    )
    val_ds = ImageToHapticDataset(
        manifest_path, split="val", image_size=image_size,
        audio_length=audio_length, tactile_length=tactile_length
    )
    test_ds = ImageToHapticDataset(
        manifest_path, split="test", image_size=image_size,
        audio_length=audio_length, tactile_length=tactile_length
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=len(train_ds) >= batch_size,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, val_loader, test_loader
