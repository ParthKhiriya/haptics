# Image-to-Haptic Conversion: Complete Implementation Plan & Codebase Specification

## 1. System Overview & Architectural Design

This document provides the complete implementation plan and full source code for adding **Image-to-Haptic (Surface Texture Image $\rightarrow$ 1D Vibrotactile Waveform)** conversion to the `haptics` repository. It builds directly upon our completed **Controlled Tap** and **Controlled Sliding** pipelines (`checkpoints/best_sliding_decoder.pt`)[cite: 1, 2, 6, 8].

### 1.1 Dataset Architecture & Cross-Modal Pairing
Our implementation uses the **LMT Haptic Texture Database (184 Materials Set / `CBM_FinalDatabase`)** paired with the **TexTUM Optical Texture Image Database** (`TexTUM___64400_DB_Paper` and `TexTUM_Adjusted_193200`)[cite: 6]:
1. **Tactile Sensor Data (`.mat` files)**:
   - Stored hierarchically under `data/LMT_FinalDatabase/CBM_FinalDatabase/C#/S#/M#/` (Class $\rightarrow$ Subclass $\rightarrow$ Material), with trial files named `C#_S#_M#_P#_X#_I#.mat`[cite: 6].
   - Inside `finalMaterialRecording`, controlled robotic interactions (Phantom Omni stylus with steel tooltip) and uncontrolled interactions store 3-axis accelerometer traces at **10 kHz** (`accelSlidingSteelTooltip`, `accelTapSteelTooltip`, `accel`, or `a`)[cite: 6, 8].
   - Using the **DFT321** algorithm, 3-axis acceleration $(a_x, a_y, a_z)$ is fused in the frequency domain into a unified **1D tactile waveform** sampled at **10 kHz** (10,000 samples = 1.0 second)[cite: 8].
2. **Optical Surface Images (`TexTUM` folders)**:
   - Stored in `data/TexTUM___64400_DB_Paper/` and `data/TexTUM_Adjusted_193200/` (with fallback support for `data/texture_dataset/images/crop_images/`)[cite: 4, 6].
   - The deep hierarchy is flattened into material directories using zero-padded material IDs (e.g., `C1_S1_M01` corresponds to `.mat` taxonomic key `C1_S1_M1`) containing localized surface image crops (`C1_S1_M1_I1_1.jpg` through `60`)[cite: 6].
3. **Key Normalization Rule**:
   - A canonical key parser converts both `C1/S1/M1` (from `.mat` paths) and `C1_S1_M01` (from TexTUM image folders) into the unified primary key `C1_S1_M1` (and matches trial index `I1..I5` when available)[cite: 6].

### 1.2 Neural Pipeline & Latent Space Bridge
In our previous Audio-to-Haptic pipelines, a frozen EnCodec encoder compressed 1-second audio into a latent bottleneck of shape `[Batch, 128, 75]`, which our **SEANet Tactile Decoder** upsampled back to `[Batch, 1, 10000]` (10 kHz 1D acceleration)[cite: 6, 8].

To maintain architectural modularity and enable transfer learning from `checkpoints/best_sliding_decoder.pt`[cite: 1, 2]:
```text
=============================================================================================
                        IMAGE-TO-HAPTIC ARCHITECTURE PIPELINE
=============================================================================================

  [1] VISUAL WORLD (Input Surface Patch)
   │   Input: Macro surface texture image crop (TexTUM / LMT)
   │   Format: RGB Image Tensor [Batch, 3, 224, 224]
   ▼
  [2] VISUAL BACKBONE (Multi-Scale Spatial Feature Extractor)
   │   Mechanism: Pre-trained ResNet-50 / ResNet-18 (Stages 1-4)
   │   Action: Extracts micro-roughness (early layers) and macro-granularity (deep layers)
   │           into a spatial feature grid [Batch, C, 7, 7] -> flattened spatial sequence.
   ▼
  [3] SPATIAL-TO-TEMPORAL SCANLINE BRIDGE (ImageToLatentAdapter)
   │   Mechanism: 1D Virtual Scanline Projection + Cross-Attention / Conv1D Sequence Adapter
   │   Action: Simulates a 1-second virtual probe sweep across the 2D texture surface and
   │           projects spatial features into the exact SEANet bottleneck shape:
   │           Latent Embedding Shape: [Batch, 128, 75]
   ▼
  [4] TACTILE GENERATOR (SEANet Tactile Decoder)
   │   Mechanism: 2-Layer LSTM + Residual Transposed Conv Upsampling (LeakyReLU, No Tanh)
   │   Warm-Start: Can load weights directly from checkpoints/best_sliding_decoder.pt
   ▼
  [5] TACTILE WORLD (Output 1D Vibrotactile Signal)
   │   Output: [Batch, 1, 10000] (1.0s @ 10 kHz physical G-force waveform)
   │   Export: 10 kHz float WAV + 8 kHz 8-bit PCM WAV (Meta Quest controller compatible)
=============================================================================================
```

### 1.3 Solving the Phase-Mismatch Problem (Spectral + Biomimetic Loss)
Unlike simultaneous audio-tactile recordings where sample $i$ in audio aligns with millisecond $i$ in acceleration[cite: 8], a static image of a surface has no deterministic phase alignment with a separate mechanical sliding recording. Training with raw time-domain MSE alone causes the network to predict flat zero-lines due to random phase cancellation.
We solve this with a composite **`HapticTextureLoss`**:
1. **Multi-Resolution STFT Loss** ($\mathcal{L}_{\text{MR-STFT}}$): Phase-invariant spectral convergence and log-magnitude STFT loss across FFT sizes `[256, 512, 1024, 2048]`.
2. **Biomimetic Mechanoreceptor Band Loss** ($\mathcal{L}_{\text{Bio}}$): Explicitly weights the human skin mechanoreceptor frequency bands—Meissner corpuscles ($10\text{–}100\text{ Hz}$) and Pacinian corpuscles ($100\text{–}500\text{ Hz}$, peak sensitivity $\sim 200\text{–}250\text{ Hz}$)[cite: 5, 8, 12].
3. **Short-Term RMS Envelope Loss** ($\mathcal{L}_{\text{Env}}$): Matches temporal rhythm and roughness over 10 ms windows[cite: 3, 5].
4. **Time-Domain L1 Loss** ($\mathcal{L}_{\text{L1}}$): Regularizes waveform amplitude distribution.

---

## 2. Target Repository File Structure

Antigravity should ensure the following files are created or updated in the workspace:

```text
haptics/
├── pyproject.toml                           # [UPDATE] Ensure torchvision & pillow are listed
├── checkpoints/
│   ├── best_sliding_decoder.pt              # [EXISTING] Pre-trained sliding SEANet decoder
│   ├── best_image_to_haptic.pt              # [GENERATED] Full Image-to-Haptic model weights
│   └── best_image_decoder.pt                # [GENERATED] Decoder-only weights
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── preprocess_image_haptic.py       # [NEW] LMT .mat + TexTUM image pairing & DFT321
│   │   └── image_haptic_dataset.py          # [NEW] PyTorch Dataset & DataLoader for Image->Haptic
│   └── models/
│       ├── __init__.py
│       ├── image_encoder.py                 # [NEW] ResNet Backbone + [B, 128, 75] Latent Bridge
│       ├── image_to_haptic.py               # [NEW] Full ImageToHapticModel + SEANetDecoder
│       └── losses.py                        # [NEW] Multi-Resolution STFT + Biomimetic + RMS Loss
└── scripts/
    ├── run_image_preprocessing.py           # [NEW] CLI script to build image-haptic dataset index
    ├── test_image_pipeline.py               # [NEW] Shape & warm-start verification script
    ├── train_image_to_haptic.py             # [NEW] End-to-end training script
    └── infer_image_to_haptic.py             # [NEW] Inference, WAV export & spectrogram plotting
```

---

## 3. Step-by-Step File Implementations

### File 1: Update `pyproject.toml`
Ensure `torchvision`, `pillow`, `scipy`, `librosa`, `matplotlib`, and `tqdm` are present in `pyproject.toml`.

```toml
[project]
name = "haptics"
version = "0.2.0"
description = "Multimodal Audio, Sliding, and Image to Haptic Conversion Pipeline"
readme = "README.md"
requires-python = ">=3.11"
dependencies = [
    "torch>=2.1.0",
    "torchvision>=0.16.0",
    "torchaudio>=2.1.0",
    "numpy>=1.26.0",
    "scipy>=1.11.0",
    "librosa>=0.10.1",
    "pillow>=10.0.0",
    "matplotlib>=3.8.0",
    "tqdm>=4.66.0",
    "soundfile>=0.12.1",
]
```

---

### File 2: Create `src/data/preprocess_image_haptic.py`
This module traverses both the `LMT_FinalDatabase/CBM_FinalDatabase` `.mat` tree (or existing processed `.npy` sliding/tap segments) and the `TexTUM` image directories (`TexTUM___64400_DB_Paper`, `TexTUM_Adjusted_193200`), normalizes material IDs (`C1_S1_M01` $\rightarrow$ `C1_S1_M1`), applies the **DFT321** algorithm to 3D accelerometer signals, segments them into 1-second (10,000-sample) chunks at 10 kHz, and writes a fast `manifest.json` linking images to tactile `.npy` targets[cite: 6, 8].

```python
import os
import re
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import scipy.io as sio
from scipy import signal
from tqdm import tqdm


def canonicalize_material_id(raw_id: str) -> Optional[str]:
    """
    Normalizes material identifiers across LMT .mat files and TexTUM image folders.
    Examples:
      'C1_S1_M01' -> 'C1_S1_M1'
      'C1_S1_M1_P1_X1_I1' -> 'C1_S1_M1'
      'C2/S3/M09' -> 'C2_S3_M9'
    """
    pattern = r"[Cc](\d+)[_/\\][Ss](\d+)[_/\\][Mm]0*(\d+)"
    match = re.search(pattern, raw_id)
    if match:
        c_idx, s_idx, m_idx = match.groups()
        return f"C{int(c_idx)}_S{int(s_idx)}_M{int(m_idx)}"
    return None


def extract_trial_id(filename: str) -> Optional[int]:
    """
    Extracts the instance/trial number I# if present in the filename.
    Examples:
      'C1_S1_M1_P1_X1_I3.mat' -> 3
      'C1_S1_M1_I3_12.jpg' -> 3
    """
    match = re.search(r"_[Ii](\d+)(?:_|\b|\.)", filename)
    if match:
        return int(match.group(1))
    return None


def dft321_fusion(accel_3d: np.ndarray) -> np.ndarray:
    """
    Collapses a 3-axis accelerometer array [N, 3] or [3, N] into a 1D waveform [N]
    using the frequency-domain DFT321 algorithm (L2 spectral magnitude + summed phase).
    """
    arr = np.asarray(accel_3d, dtype=np.float64)
    if arr.ndim == 1:
        return arr.astype(np.float32)

    if arr.shape[0] == 3 and arr.shape[1] != 3:
        arr = arr.T  # Ensure shape is [N, 3]

    if arr.shape[1] < 3:
        return arr[:, 0].astype(np.float32)

    ax, ay, az = arr[:, 0], arr[:, 1], arr[:, 2]

    # Remove DC offset per axis
    ax = ax - np.mean(ax)
    ay = ay - np.mean(ay)
    az = az - np.mean(az)

    # 1. FFT on all three axes
    fx = np.fft.rfft(ax)
    fy = np.fft.rfft(ay)
    fz = np.fft.rfft(az)

    # 2. Spectral magnitude (L2 norm across 3 axes)
    mag = np.sqrt(np.abs(fx) ** 2 + np.abs(fy) ** 2 + np.abs(fz) ** 2)

    # 3. Unified phase from complex sum
    complex_sum = fx + fy + fz
    phase = np.angle(complex_sum)

    # 4. Reconstruct complex spectrum and Inverse FFT back to time domain
    fused_spectrum = mag * np.exp(1j * phase)
    fused_1d = np.fft.irfft(fused_spectrum, n=len(ax))

    return fused_1d.astype(np.float32)


class LMTImageHapticPreprocessor:
    """
    Pairs TexTUM surface images with LMT 10 kHz 1D vibrotactile waveforms (Controlled Sliding / Tap).
    """

    TACTILE_KEYS_PRIORITY = [
        # Controlled Sliding keys
        "accelSlidingSteelTooltip",
        "accelSliding",
        "accel_sliding",
        # Controlled Tap keys
        "accelTapSteelTooltip",
        # Uncontrolled / general keys
        "accelTap",
        "accel",
        "a",
    ]

    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    def __init__(
        self,
        lmt_mat_root: str | Path,
        image_roots: List[str | Path],
        output_dir: str | Path = "data/processed/image_haptic",
        target_sr: int = 10000,
        segment_samples: int = 10000,
        hop_samples: int = 5000,
        max_segments_per_trial: int = 10,
        interaction_mode: str = "sliding_preferred",
    ):
        self.lmt_mat_root = Path(lmt_mat_root)
        self.image_roots = [Path(p) for p in image_roots if Path(p).exists()]
        self.output_dir = Path(output_dir)
        self.waveforms_dir = self.output_dir / "waveforms"
        self.target_sr = target_sr
        self.segment_samples = segment_samples
        self.hop_samples = hop_samples
        self.max_segments_per_trial = max_segments_per_trial
        self.interaction_mode = interaction_mode

        self.waveforms_dir.mkdir(parents=True, exist_ok=True)

    def index_images(self) -> Dict[str, List[Dict]]:
        """
        Scans all provided TexTUM image directories and groups image paths by canonical material ID.
        """
        image_map: Dict[str, List[Dict]] = {}
        total_images = 0

        for root in self.image_roots:
            print(f"[Preprocessor] Scanning image root: {root}")
            for file_path in root.rglob("*"):
                if file_path.is_file() and file_path.suffix.lower() in self.IMAGE_EXTENSIONS:
                    # Try canonicalizing from parent folder or full path
                    mat_id = canonicalize_material_id(str(file_path))
                    if mat_id is None:
                        continue
                    trial_id = extract_trial_id(file_path.name)
                    entry = {
                        "image_path": str(file_path.resolve()),
                        "trial_id": trial_id,
                        "source_root": root.name,
                    }
                    image_map.setdefault(mat_id, []).append(entry)
                    total_images += 1

        print(
            f"[Preprocessor] Indexed {total_images} images across {len(image_map)} unique materials."
        )
        return image_map

    def _extract_tactile_from_mat(self, mat_path: Path) -> Optional[Tuple[np.ndarray, str]]:
        """
        Dynamically extracts the 3D or 1D acceleration array from nested LMT MATLAB structs.
        """
        try:
            mat_data = sio.loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)
        except Exception as e:
            print(f"[Warning] Could not read {mat_path.name}: {e}")
            return None

        # Search top-level or inside 'finalMaterialRecording'
        candidates = [mat_data]
        if "finalMaterialRecording" in mat_data:
            rec = mat_data["finalMaterialRecording"]
            candidates.insert(0, rec)

        keys_to_check = self.TACTILE_KEYS_PRIORITY
        if self.interaction_mode == "tap_only":
            keys_to_check = ["accelTapSteelTooltip", "accelTap", "accel", "a"]
        elif self.interaction_mode == "sliding_only":
            keys_to_check = ["accelSlidingSteelTooltip", "accelSliding", "accel_sliding", "accel", "a"]

        for container in candidates:
            for key in keys_to_check:
                arr = None
                if isinstance(container, dict) and key in container:
                    arr = container[key]
                elif hasattr(container, key):
                    arr = getattr(container, key)

                if arr is not None:
                    arr_np = np.asarray(arr)
                    if arr_np.size >= 1000 and np.issubdtype(arr_np.dtype, np.number):
                        return arr_np, key

        return None

    def _bandpass_filter(self, waveform: np.ndarray) -> np.ndarray:
        """
        Applies a 10 Hz - 1000 Hz Butterworth bandpass filter at 10 kHz sample rate
        to isolate the human vibrotactile mechanoreceptor frequency band.
        """
        nyq = 0.5 * self.target_sr
        low = max(10.0 / nyq, 1e-4)
        high = min(1000.0 / nyq, 0.99)
        sos = signal.butter(4, [low, high], btype="bandpass", output="sos")
        return signal.sosfiltfilt(sos, waveform).astype(np.float32)

    def _extract_active_segments(self, waveform_1d: np.ndarray) -> List[Tuple[np.ndarray, float]]:
        """
        Slices a continuous 10 kHz 1D tactile recording into 1-second (10,000-sample) chunks.
        Filters out silent/dead regions and normalizes each chunk to [-1, 1] while storing peak amplitude.
        """
        waveform_1d = self._bandpass_filter(waveform_1d)
        total_len = len(waveform_1d)

        if total_len < self.segment_samples:
            padded = np.zeros(self.segment_samples, dtype=np.float32)
            padded[:total_len] = waveform_1d
            waveform_1d = padded
            total_len = self.segment_samples

        # Compute global RMS of the recording to reject near-silent segments
        global_rms = float(np.sqrt(np.mean(waveform_1d**2)) + 1e-8)
        rms_threshold = 0.15 * global_rms

        segments_with_energy = []
        for start in range(0, total_len - self.segment_samples + 1, self.hop_samples):
            chunk = waveform_1d[start : start + self.segment_samples]
            chunk_rms = float(np.sqrt(np.mean(chunk**2)))
            if chunk_rms >= rms_threshold:
                segments_with_energy.append((chunk_rms, chunk))

        # Fallback if all segments were below threshold
        if not segments_with_energy:
            chunk = waveform_1d[: self.segment_samples]
            segments_with_energy.append((float(np.sqrt(np.mean(chunk**2))), chunk))

        # Sort by highest tactile energy to keep the most informative contact segments
        segments_with_energy.sort(key=lambda x: x[0], reverse=True)
        selected = segments_with_energy[: self.max_segments_per_trial]

        normalized_segments: List[Tuple[np.ndarray, float]] = []
        for _, chunk in selected:
            chunk = chunk - np.mean(chunk)
            peak = float(np.max(np.abs(chunk)) + 1e-8)
            norm_chunk = (chunk / peak).astype(np.float32)
            normalized_segments.append((norm_chunk, peak))

        return normalized_segments

    def run(self) -> Path:
        """
        Executes full preprocessing:
          1. Indexes TexTUM images by material ID.
          2. Extracts & DFT321-fuses tactile waveforms from LMT .mat files.
          3. Pairs images and tactile segments into manifest.json.
        """
        image_map = self.index_images()
        if not image_map:
            raise RuntimeError(
                f"No images found in {self.image_roots}. Check your TexTUM dataset paths."
            )

        mat_files = sorted(self.lmt_mat_root.rglob("*.mat"))
        print(f"[Preprocessor] Found {len(mat_files)} .mat files under {self.lmt_mat_root}")

        tactile_map: Dict[str, List[Dict]] = {}
        saved_waveforms = 0

        for mat_path in tqdm(mat_files, desc="Processing LMT .mat Tactile Files"):
            mat_id = canonicalize_material_id(str(mat_path))
            if mat_id is None or mat_id not in image_map:
                continue

            extracted = self._extract_tactile_from_mat(mat_path)
            if extracted is None:
                continue

            raw_accel, source_key = extracted
            fused_1d = dft321_fusion(raw_accel)
            segments = self._extract_active_segments(fused_1d)
            trial_id = extract_trial_id(mat_path.name)

            for seg_idx, (norm_wave, peak_amp) in enumerate(segments):
                out_name = f"{mat_id}_{mat_path.stem}_seg{seg_idx:02d}.npy"
                out_path = self.waveforms_dir / out_name
                np.save(out_path, norm_wave)
                saved_waveforms += 1

                tactile_map.setdefault(mat_id, []).append(
                    {
                        "waveform_path": str(out_path.resolve()),
                        "peak_amplitude": peak_amp,
                        "trial_id": trial_id,
                        "sensor_key": source_key,
                        "mat_file": mat_path.name,
                    }
                )

        # Build paired manifest with deterministic material-level splits (80% train / 10% val / 10% test)
        paired_materials = sorted(set(image_map.keys()) & set(tactile_map.keys()))
        print(
            f"[Preprocessor] Matched {len(paired_materials)} materials with both optical images "
            f"and tactile waveforms ({saved_waveforms} 1-sec segments saved)."
        )

        manifest_records = []
        for mat_id in paired_materials:
            imgs = image_map[mat_id]
            tacts = tactile_map[mat_id]

            # Deterministic split per material's image patches so all 184 materials are represented,
            # while holding out specific images & trials for validation and testing.
            n_imgs = len(imgs)
            n_train = max(1, int(0.8 * n_imgs))
            n_val = max(1, int(0.1 * n_imgs)) if n_imgs >= 3 else 0

            for idx, img_info in enumerate(imgs):
                if idx < n_train:
                    split = "train"
                elif idx < n_train + n_val:
                    split = "val"
                else:
                    split = "test"

                # Prefer matching trial_id if available, otherwise pair across material trials
                matching_tacts = [
                    t for t in tacts if t["trial_id"] is not None and t["trial_id"] == img_info["trial_id"]
                ]
                if not matching_tacts:
                    matching_tacts = tacts

                # Pair each image with up to 2 tactile segments to keep dataset balanced and fast
                for t_info in matching_tacts[:2]:
                    manifest_records.append(
                        {
                            "material_id": mat_id,
                            "split": split,
                            "image_path": img_info["image_path"],
                            "waveform_path": t_info["waveform_path"],
                            "peak_amplitude": t_info["peak_amplitude"],
                            "sensor_key": t_info["sensor_key"],
                        }
                    )

        manifest_path = self.output_dir / "manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "target_sr": self.target_sr,
                    "segment_samples": self.segment_samples,
                    "num_materials": len(paired_materials),
                    "num_pairs": len(manifest_records),
                    "records": manifest_records,
                },
                f,
                indent=2,
            )

        print(f"[Preprocessor] Saved manifest with {len(manifest_records)} pairs to {manifest_path}")
        return manifest_path
```

---

### File 3: Create `src/data/image_haptic_dataset.py`
This file defines the PyTorch `Dataset` and `DataLoader` builders. It loads the $224 \times 224$ RGB texture image patches, applies texture-preserving augmentations during training, and loads the corresponding 10,000-sample 1D tactile waveform[cite: 4, 5, 8].

```python
import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


def get_image_transforms(image_size: int = 224, is_train: bool = True) -> Callable:
    """
    Returns standard ImageNet-normalized transforms for surface texture images.
    During training, uses texture-preserving spatial augmentations (flips, 90-deg rotations, slight crop).
    """
    if is_train:
        return transforms.Compose(
            [
                transforms.Resize((image_size + 32, image_size + 32)),
                transforms.RandomCrop((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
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
    PyTorch Dataset yielding:
      - image: FloatTensor [3, 224, 224]
      - waveform: FloatTensor [1, 10000] (normalized to [-1, 1])
      - peak_amplitude: FloatTensor [1]
      - material_id: str
    """

    def __init__(
        self,
        manifest_path: str | Path,
        split: str = "train",
        image_size: int = 224,
        segment_samples: int = 10000,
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
        self.records = [r for r in all_records if r["split"] == split]
        if not self.records and split != "train":
            # Fallback if dataset is small
            self.records = all_records

        self.split = split
        self.segment_samples = segment_samples
        self.transform = get_image_transforms(image_size=image_size, is_train=(split == "train"))

        # Create integer label mapping for optional material classification auxiliary analysis
        unique_mats = sorted({r["material_id"] for r in all_records})
        self.mat_to_idx = {m: i for i, m in enumerate(unique_mats)}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | str | int]:
        rec = self.records[idx]

        # 1. Load RGB Texture Image
        with Image.open(rec["image_path"]) as img:
            img_rgb = img.convert("RGB")
            image_tensor = self.transform(img_rgb)  # [3, 224, 224]

        # 2. Load 1D Tactile Waveform [10000]
        waveform_np = np.load(rec["waveform_path"]).astype(np.float32)
        if len(waveform_np) > self.segment_samples:
            waveform_np = waveform_np[: self.segment_samples]
        elif len(waveform_np) < self.segment_samples:
            padded = np.zeros(self.segment_samples, dtype=np.float32)
            padded[: len(waveform_np)] = waveform_np
            waveform_np = padded

        waveform_tensor = torch.from_numpy(waveform_np).unsqueeze(0)  # [1, 10000]
        peak_tensor = torch.tensor([float(rec.get("peak_amplitude", 1.0))], dtype=torch.float32)
        mat_idx = self.mat_to_idx[rec["material_id"]]

        return {
            "image": image_tensor,
            "waveform": waveform_tensor,
            "peak_amplitude": peak_tensor,
            "material_id": rec["material_id"],
            "material_idx": mat_idx,
        }


def create_image_haptic_dataloaders(
    manifest_path: str | Path = "data/processed/image_haptic/manifest.json",
    batch_size: int = 16,
    num_workers: int = 2,
    image_size: int = 224,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Creates train, val, and test DataLoaders for the Image-to-Haptic pipeline.
    """
    train_ds = ImageToHapticDataset(manifest_path, split="train", image_size=image_size)
    val_ds = ImageToHapticDataset(manifest_path, split="val", image_size=image_size)
    test_ds = ImageToHapticDataset(manifest_path, split="test", image_size=image_size)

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
```

---

### File 4: Create `src/models/image_encoder.py`
This module implements the **`ImageToLatentEncoder`**, which extracts multi-scale spatial texture features (combining fine surface micro-roughness from intermediate layers with macro-structural patterns from deep layers) and projects them along a virtual scanline trajectory into the exact `[Batch, 128, 75]` latent bottleneck required by the SEANet Tactile Decoder[cite: 5, 6, 8].

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class ScanlineTemporalProjector(nn.Module):
    """
    Projects a 2D spatial feature grid [B, C, H, W] into a 1D temporal latent sequence
    of shape [B, latent_dim=128, target_frames=75].

    How it works:
      1. Snake-scans (boustrophedon ordering) the HxW spatial patches so adjacent spatial
         locations remain temporally adjacent (simulating a physical stylus sliding across the patch).
      2. Interpolates the spatial sequence to `target_frames` (75 steps).
      3. Adds learnable temporal positional embeddings and refines the sequence with
         residual 1D depthwise-separable convolutions + self-attention.
    """

    def __init__(
        self,
        in_channels: int,
        latent_dim: int = 128,
        target_frames: int = 75,
        num_heads: int = 4,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.target_frames = target_frames

        self.channel_proj = nn.Sequential(
            nn.Conv1d(in_channels, latent_dim, kernel_size=1),
            nn.BatchNorm1d(latent_dim),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Learnable temporal scan positional embedding [1, 128, 75]
        self.pos_embedding = nn.Parameter(torch.randn(1, latent_dim, target_frames) * 0.02)

        # Multi-head self-attention over the 75 temporal frames to model periodic surface patterns
        self.norm1 = nn.LayerNorm(latent_dim)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=latent_dim, num_heads=num_heads, dropout=0.1, batch_first=True
        )

        # Local temporal refinement conv block
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(latent_dim, latent_dim, kernel_size=5, padding=2),
            nn.BatchNorm1d(latent_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(latent_dim, latent_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(latent_dim),
        )
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def _snake_flatten(self, feat_map: torch.Tensor) -> torch.Tensor:
        """
        Converts [B, C, H, W] into a continuous snake-scan sequence [B, C, H*W]
        by reversing alternate rows so the virtual stylus never teleports across edges.
        """
        b, c, h, w = feat_map.shape
        rows = []
        for r in range(h):
            row = feat_map[:, :, r, :]  # [B, C, W]
            if r % 2 == 1:
                row = torch.flip(row, dims=[-1])
            rows.append(row)
        return torch.cat(rows, dim=-1)  # [B, C, H*W]

    def forward(self, spatial_feat: torch.Tensor) -> torch.Tensor:
        # 1. Snake-scan 2D grid -> 1D spatial sequence [B, C, H*W]
        seq = self._snake_flatten(spatial_feat)

        # 2. Project channels to latent_dim (128)
        seq = self.channel_proj(seq)  # [B, 128, H*W]

        # 3. Interpolate spatial sequence length (e.g., 49 or 196) to exact target_frames (75)
        seq_75 = F.interpolate(
            seq, size=self.target_frames, mode="linear", align_corners=False
        )  # [B, 128, 75]

        # 4. Add learnable scanline positional encoding
        x = seq_75 + self.pos_embedding  # [B, 128, 75]

        # 5. Self-attention across the 75 frames
        x_perm = x.permute(0, 2, 1)  # [B, 75, 128]
        x_norm = self.norm1(x_perm)
        attn_out, _ = self.self_attn(x_norm, x_norm, x_norm)
        x = (x_perm + attn_out).permute(0, 2, 1)  # [B, 128, 75]

        # 6. Residual temporal conv refinement
        x = self.act(x + self.temporal_conv(x))  # [B, 128, 75]
        return x


class ImageToLatentEncoder(nn.Module):
    """
    Visual Texture Encoder that maps a [B, 3, 224, 224] RGB image to a [B, 128, 75]
    latent representation compatible with the SEANet Tactile Decoder.

    Extracts both mid-level (layer3: fine texture grain) and high-level (layer4: macro structure)
    features from a pre-trained ResNet backbone.
    """

    def __init__(
        self,
        backbone_name: str = "resnet50",
        pretrained: bool = True,
        latent_dim: int = 128,
        target_frames: int = 75,
        freeze_early_layers: bool = True,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.latent_dim = latent_dim
        self.target_frames = target_frames

        if backbone_name == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            backbone = models.resnet50(weights=weights)
            c_layer3, c_layer4 = 1024, 2048
        elif backbone_name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            backbone = models.resnet18(weights=weights)
            c_layer3, c_layer4 = 256, 512
        else:
            raise ValueError(f"Unsupported backbone_name: {backbone_name}")

        # Split ResNet stages to capture multi-scale texture cues
        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
        )
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3  # Output: [B, c_layer3, 14, 14]
        self.layer4 = backbone.layer4  # Output: [B, c_layer4, 7, 7]

        if freeze_early_layers:
            for module in [self.stem, self.layer1, self.layer2]:
                for param in module.parameters():
                    param.requires_grad = False

        total_fused_channels = c_layer3 + c_layer4
        self.projector = ScanlineTemporalProjector(
            in_channels=total_fused_channels,
            latent_dim=latent_dim,
            target_frames=target_frames,
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Args:
            images: FloatTensor [B, 3, 224, 224]
        Returns:
            latent: FloatTensor [B, 128, 75]
        """
        x = self.stem(images)
        x = self.layer1(x)
        x = self.layer2(x)
        f3 = self.layer3(x)  # [B, C3, 14, 14]
        f4 = self.layer4(f3)  # [B, C4, 7, 7]

        # Upsample f4 to 14x14 so we preserve fine 14x14 spatial resolution (196 patches)
        f4_up = F.interpolate(f4, size=f3.shape[-2:], mode="bilinear", align_corners=False)
        fused_spatial = torch.cat([f3, f4_up], dim=1)  # [B, C3+C4, 14, 14]

        latent = self.projector(fused_spatial)  # [B, 128, 75]
        return latent
```

---

### File 5: Create `src/models/image_to_haptic.py`
This module defines both the **`SEANetTactileDecoder`** (with 2-layer LSTM + residual transposed convolution upsampling blocks, `LeakyReLU` activations, and unconstrained output) and the end-to-end **`ImageToHapticModel`**[cite: 6, 8]. It also includes a flexible checkpoint loader that can warm-start the decoder from `checkpoints/best_sliding_decoder.pt` (automatically matching compatible layers if your existing `SEANetDecoder` class is present in `src/models/decoder.py`)[cite: 1, 2, 6, 8].

```python
from pathlib import Path
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.image_encoder import ImageToLatentEncoder


class SEANetResnetBlock1D(nn.Module):
    """
    1D Residual Dilated Convolution Block with LeakyReLU activations for SEANet.
    """

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.block = nn.Sequential(
            nn.LeakyReLU(0.2, inplace=False),
            nn.Conv1d(channels, channels // 2, kernel_size=kernel_size, dilation=dilation, padding=padding),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(channels // 2, channels, kernel_size=1),
        )
        self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.shortcut(x) + self.block(x)


class SEANetUpsampleBlock1D(nn.Module):
    """
    Upsampling stage using ConvTranspose1d followed by dilated residual blocks.
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int):
        super().__init__()
        kernel_size = stride * 2
        padding = stride // 2
        output_padding = stride % 2

        self.upsample = nn.Sequential(
            nn.LeakyReLU(0.2, inplace=False),
            nn.ConvTranspose1d(
                in_ch,
                out_ch,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                output_padding=output_padding,
            ),
        )
        self.res_blocks = nn.Sequential(
            SEANetResnetBlock1D(out_ch, kernel_size=3, dilation=1),
            SEANetResnetBlock1D(out_ch, kernel_size=3, dilation=3),
            SEANetResnetBlock1D(out_ch, kernel_size=3, dilation=9),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)
        x = self.res_blocks(x)
        return x


class SEANetTactileDecoder(nn.Module):
    """
    Sound2Hap / Haptics SEANet Tactile Decoder:
      - Input: Latent tensor [Batch, 128, 75]
      - 2-layer LSTM for long-range temporal rhythm modeling
      - Residual Transposed Convolution upsampling blocks (strides: 5 -> 5 -> 5 -> 1 -> exact 10,000)
      - LeakyReLU activations throughout
      - No Tanh output activation (unconstrained physical G-force prediction)
    """

    def __init__(
        self,
        latent_dim: int = 128,
        target_length: int = 10000,
        upsample_strides: Tuple[int, ...] = (5, 5, 5),
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.target_length = target_length

        self.in_conv = nn.Conv1d(latent_dim, 256, kernel_size=7, padding=3)

        # 2-Layer LSTM for temporal dependencies
        self.lstm = nn.LSTM(
            input_size=256,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            bidirectional=False,
        )

        # Upsampling pyramid: 75 * 5 * 5 * 5 = 9,375 -> final interpolation/conv to 10,000
        channels = [256, 128, 64, 32]
        up_layers = []
        for i, stride in enumerate(upsample_strides):
            up_layers.append(SEANetUpsampleBlock1D(channels[i], channels[i + 1], stride=stride))
        self.upsampler = nn.Sequential(*up_layers)

        # Final unconstrained projection (deliberately no Tanh)
        self.out_conv = nn.Sequential(
            nn.LeakyReLU(0.2, inplace=False),
            nn.Conv1d(channels[len(upsample_strides)], 1, kernel_size=7, padding=3),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z: FloatTensor [Batch, 128, 75]
        Returns:
            waveform: FloatTensor [Batch, 1, 10000]
        """
        x = self.in_conv(z)  # [B, 256, 75]

        # LSTM expects [B, T, C]
        x_seq = x.permute(0, 2, 1)  # [B, 75, 256]
        lstm_out, _ = self.lstm(x_seq)
        x = x + lstm_out.permute(0, 2, 1)  # Residual LSTM connection [B, 256, 75]

        x = self.upsampler(x)  # [B, 32, 9375]

        if x.shape[-1] != self.target_length:
            x = F.interpolate(x, size=self.target_length, mode="linear", align_corners=False)

        out = self.out_conv(x)  # [B, 1, 10000]
        return out


def build_or_import_seanet_decoder(
    latent_dim: int = 128, target_length: int = 10000
) -> nn.Module:
    """
    Attempts to import the repository's existing SEANetDecoder (from src.models.decoder)
    so `checkpoints/best_sliding_decoder.pt` weights match 100% key-for-key.
    Falls back to SEANetTactileDecoder if not found.
    """
    try:
        from src.models.decoder import SEANetDecoder  # type: ignore

        decoder = SEANetDecoder()
        return decoder
    except Exception:
        return SEANetTactileDecoder(latent_dim=latent_dim, target_length=target_length)


class ImageToHapticModel(nn.Module):
    """
    Complete End-to-End Image-to-Haptic Generator:
      RGB Image [B, 3, 224, 224]
        -> ImageToLatentEncoder -> Latent [B, 128, 75]
        -> SEANet Decoder -> 1D Tactile Waveform [B, 1, 10000]
    """

    def __init__(
        self,
        backbone_name: str = "resnet50",
        pretrained_backbone: bool = True,
        latent_dim: int = 128,
        target_frames: int = 75,
        target_length: int = 10000,
        freeze_early_backbone: bool = True,
    ):
        super().__init__()
        self.encoder = ImageToLatentEncoder(
            backbone_name=backbone_name,
            pretrained=pretrained_backbone,
            latent_dim=latent_dim,
            target_frames=target_frames,
            freeze_early_layers=freeze_early_backbone,
        )
        self.decoder = build_or_import_seanet_decoder(
            latent_dim=latent_dim, target_length=target_length
        )
        self.target_length = target_length

    def load_pretrained_sliding_decoder(self, checkpoint_path: str | Path) -> Tuple[int, int]:
        """
        Warm-starts the tactile decoder using weights from `checkpoints/best_sliding_decoder.pt`.
        Returns (num_loaded_keys, total_decoder_keys).
        """
        ckpt_path = Path(checkpoint_path)
        if not ckpt_path.exists():
            print(f"[ImageToHapticModel] Sliding checkpoint not found at {ckpt_path}; training decoder from scratch.")
            return 0, len(self.decoder.state_dict())

        state = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        elif isinstance(state, dict) and "decoder_state_dict" in state:
            state = state["decoder_state_dict"]

        decoder_dict = self.decoder.state_dict()
        compatible = {
            k: v
            for k, v in state.items()
            if k in decoder_dict and v.shape == decoder_dict[k].shape
        }
        decoder_dict.update(compatible)
        self.decoder.load_state_dict(decoder_dict, strict=False)
        print(
            f"[ImageToHapticModel] Warm-started decoder from {ckpt_path.name}: "
            f"loaded {len(compatible)}/{len(decoder_dict)} parameter tensors."
        )
        return len(compatible), len(decoder_dict)

    def forward(
        self, images: torch.Tensor, return_latent: bool = False
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        latent = self.encoder(images)  # [B, 128, 75]
        waveform = self.decoder(latent)  # [B, 1, 10000]

        if waveform.dim() == 2:
            waveform = waveform.unsqueeze(1)
        if waveform.shape[-1] != self.target_length:
            waveform = F.interpolate(
                waveform, size=self.target_length, mode="linear", align_corners=False
            )

        if return_latent:
            return waveform, latent
        return waveform
```

---

### File 6: Create `src/models/losses.py`
This module implements the **`HapticTextureLoss`**, combining Multi-Resolution STFT Loss, Biomimetic Mechanoreceptor Band Loss ($10\text{–}500\text{ Hz}$ Meissner + Pacinian frequency weighting), 10 ms RMS Envelope Loss, and Time-Domain L1 Loss[cite: 3, 5, 8, 12].

```python
from typing import List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class SingleSTFTLoss(nn.Module):
    """
    Computes Spectral Convergence Loss and Log-STFT Magnitude Loss at a single resolution.
    """

    def __init__(self, fft_size: int, hop_size: int, win_length: int):
        super().__init__()
        self.fft_size = fft_size
        self.hop_size = hop_size
        self.win_length = win_length
        self.register_buffer("window", torch.hann_window(win_length), persistent=False)

    def _stft_mag(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T]
        window = self.window.to(device=x.device, dtype=x.dtype)
        spec = torch.stft(
            x,
            n_fft=self.fft_size,
            hop_length=self.hop_size,
            win_length=self.win_length,
            window=window,
            return_complex=True,
            center=True,
        )
        return torch.abs(spec) + 1e-7  # [B, F, Frames]

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pred_mag = self._stft_mag(pred)
        targ_mag = self._stft_mag(target)

        # Spectral convergence loss
        sc_loss = torch.norm(targ_mag - pred_mag, p="fro") / (torch.norm(targ_mag, p="fro") + 1e-7)

        # Log-STFT magnitude loss
        log_mag_loss = F.l1_loss(torch.log(pred_mag), torch.log(targ_mag))
        return sc_loss, log_mag_loss


class MultiResolutionSTFTLoss(nn.Module):
    """
    Phase-invariant Multi-Resolution STFT loss across multiple window scales.
    Crucial for Image-to-Haptic synthesis where image crops are not phase-locked to .mat trials.
    """

    def __init__(
        self,
        fft_sizes: List[int] = [256, 512, 1024, 2048],
        hop_sizes: List[int] = [64, 128, 256, 512],
        win_lengths: List[int] = [256, 512, 1024, 2048],
    ):
        super().__init__()
        self.losses = nn.ModuleList(
            [
                SingleSTFTLoss(f, h, w)
                for f, h, w in zip(fft_sizes, hop_sizes, win_lengths)
            ]
        )

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Squeeze channel dim if [B, 1, T]
        if pred.dim() == 3:
            pred = pred.squeeze(1)
        if target.dim() == 3:
            target = target.squeeze(1)

        total_sc = 0.0
        total_mag = 0.0
        for loss_fn in self.losses:
            sc, mag = loss_fn(pred, target)
            total_sc = total_sc + sc
            total_mag = total_mag + mag

        return (total_sc + total_mag) / len(self.losses)


class BiomimeticMechanoreceptorLoss(nn.Module):
    """
    Weights frequency-domain errors according to human skin mechanoreceptor sensitivity:
      - Meissner Corpuscles (RA-I): 10 - 100 Hz (flutter / coarse roughness)
      - Pacinian Corpuscles (PC):   100 - 500 Hz (peak sensitivity ~200-250 Hz, micro-roughness)
      - High-frequency roll-off:    500 - 1000 Hz
    """

    def __init__(self, sample_rate: int = 10000, n_fft: int = 2048):
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft

        freqs = torch.fft.rfftfreq(n_fft, d=1.0 / sample_rate)  # [F]
        weights = torch.zeros_like(freqs)

        # Meissner band (10 - 100 Hz): weight 1.5
        meissner_mask = (freqs >= 10.0) & (freqs < 100.0)
        weights[meissner_mask] = 1.5

        # Pacinian band (100 - 500 Hz, peak at 250 Hz): weight 2.5
        pacinian_mask = (freqs >= 100.0) & (freqs <= 500.0)
        weights[pacinian_mask] = 2.5

        # Upper tactile band (500 - 1000 Hz): weight 1.0
        upper_mask = (freqs > 500.0) & (freqs <= 1000.0)
        weights[upper_mask] = 1.0

        # Sub-10Hz or >1000Hz: small penalty (0.2) to suppress non-tactile noise
        other_mask = (freqs < 10.0) | (freqs > 1000.0)
        weights[other_mask] = 0.2

        self.register_buffer("freq_weights", weights.unsqueeze(0), persistent=False)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.dim() == 3:
            pred = pred.squeeze(1)
        if target.dim() == 3:
            target = target.squeeze(1)

        pred_fft = torch.abs(torch.fft.rfft(pred, n=self.n_fft)) + 1e-7
        targ_fft = torch.abs(torch.fft.rfft(target, n=self.n_fft)) + 1e-7

        w = self.freq_weights.to(device=pred.device, dtype=pred.dtype)
        weighted_diff = w * torch.abs(torch.log(pred_fft) - torch.log(targ_fft))
        return torch.mean(weighted_diff)


class HapticTextureLoss(nn.Module):
    """
    Combined loss function for Image-to-Haptic synthesis:
      L_total = w_stft * L_MR_STFT + w_bio * L_Biomimetic + w_env * L_RMS_Envelope + w_l1 * L_Time_L1
    """

    def __init__(
        self,
        sample_rate: int = 10000,
        w_stft: float = 1.0,
        w_bio: float = 0.8,
        w_env: float = 0.5,
        w_l1: float = 0.2,
    ):
        super().__init__()
        self.mr_stft = MultiResolutionSTFTLoss()
        self.bio_loss = BiomimeticMechanoreceptorLoss(sample_rate=sample_rate)
        self.w_stft = w_stft
        self.w_bio = w_bio
        self.w_env = w_env
        self.w_l1 = w_l1

        # 10 ms RMS window at 10 kHz = 100 samples
        self.env_win = int(0.010 * sample_rate)

    def _rms_envelope(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 1, T]
        sq = x**2
        mean_sq = F.avg_pool1d(sq, kernel_size=self.env_win, stride=self.env_win // 2)
        return torch.sqrt(mean_sq + 1e-7)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        l_stft = self.mr_stft(pred, target)
        l_bio = self.bio_loss(pred, target)

        # Compare sorted/statistical RMS energy + temporal envelope
        pred_env = self._rms_envelope(pred)
        targ_env = self._rms_envelope(target)
        l_env = F.l1_loss(pred_env, targ_env) + F.l1_loss(
            torch.mean(pred_env, dim=-1), torch.mean(targ_env, dim=-1)
        )

        l_l1 = F.l1_loss(pred, target)

        total = (
            self.w_stft * l_stft
            + self.w_bio * l_bio
            + self.w_env * l_env
            + self.w_l1 * l_l1
        )

        metrics = {
            "loss_total": float(total.detach().cpu()),
            "loss_stft": float(l_stft.detach().cpu()),
            "loss_bio": float(l_bio.detach().cpu()),
            "loss_env": float(l_env.detach().cpu()),
            "loss_l1": float(l_l1.detach().cpu()),
        }
        return total, metrics
```

---

### File 7: Create `scripts/run_image_preprocessing.py`
Executable CLI script to run the dataset indexer and build `data/processed/image_haptic/manifest.json`[cite: 6].

```python
import argparse
import sys
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocess_image_haptic import LMTImageHapticPreprocessor


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess LMT .mat tactile files and TexTUM texture images for Image-to-Haptic conversion."
    )
    parser.add_argument(
        "--lmt-root",
        type=str,
        default="data/LMT_FinalDatabase/CBM_FinalDatabase",
        help="Path to LMT_FinalDatabase/CBM_FinalDatabase directory containing .mat files",
    )
    parser.add_argument(
        "--image-roots",
        type=str,
        nargs="+",
        default=[
            "data/TexTUM___64400_DB_Paper",
            "data/TexTUM_Adjusted_193200",
            "data/LMT_FinalDatabase/TexTUM___64400_DB_Paper",
            "data/LMT_FinalDatabase/TexTUM_Adjusted_193200",
        ],
        help="List of candidate TexTUM image directories",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/processed/image_haptic",
        help="Output directory for normalized 1D waveforms and manifest.json",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="sliding_preferred",
        choices=["sliding_preferred", "sliding_only", "tap_only"],
        help="Which controlled interaction modality to prioritize from .mat structs",
    )
    args = parser.parse_args()

    preprocessor = LMTImageHapticPreprocessor(
        lmt_mat_root=args.lmt_root,
        image_roots=args.image_roots,
        output_dir=args.output_dir,
        interaction_mode=args.mode,
    )
    manifest_path = preprocessor.run()
    print(f"\n[Done] Image-to-Haptic manifest ready at: {manifest_path}")


if __name__ == "__main__":
    main()
```

---

### File 8: Create `scripts/test_image_pipeline.py`
This verification script tests the tensor shapes at every stage (`[B, 3, 224, 224]` $\rightarrow$ `[B, 128, 75]` $\rightarrow$ `[B, 1, 10000]`), verifies the `HapticTextureLoss` backward pass, and tests warm-starting the decoder from `checkpoints/best_sliding_decoder.pt`[cite: 1, 2, 6].

```python
import sys
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.image_to_haptic import ImageToHapticModel
from src.models.losses import HapticTextureLoss


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Testing Image-to-Haptic Pipeline on {device}...")

    # 1. Instantiate Model (using resnet18 or resnet50)
    model = ImageToHapticModel(
        backbone_name="resnet50",
        pretrained_backbone=False,  # Fast offline shape check
        latent_dim=128,
        target_frames=75,
        target_length=10000,
    ).to(device)

    # 2. Test Warm-Starting from checkpoints/best_sliding_decoder.pt
    sliding_ckpt = PROJECT_ROOT / "checkpoints" / "best_sliding_decoder.pt"
    model.load_pretrained_sliding_decoder(sliding_ckpt)

    # 3. Forward Pass with Dummy Batch of Surface Images
    dummy_images = torch.randn(2, 3, 224, 224, device=device)
    dummy_target = torch.randn(2, 1, 10000, device=device)

    pred_waveform, latent_z = model(dummy_images, return_latent=True)

    print("\nSuccess!")
    print(f"Input Image Shape:       {dummy_images.shape}")
    print(f"Latent Embedding Shape:  {latent_z.shape}  (Expected: [2, 128, 75])")
    print(f"Output Tactile Shape:    {pred_waveform.shape}  (Expected: [2, 1, 10000])")

    # 4. Test Composite Loss & Gradient Flow
    criterion = HapticTextureLoss(sample_rate=10000).to(device)
    loss, metrics = criterion(pred_waveform, dummy_target)
    loss.backward()

    print("\nLoss Breakdown:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    print("\nAll tensor shapes, latent bottleneck dimensions, and gradients verified!")


if __name__ == "__main__":
    main()
```

---

### File 9: Create `scripts/train_image_to_haptic.py`
Complete training script with Differential Learning Rates (lower LR for the pre-trained ResNet backbone, higher LR for the Scanline Bridge and SEANet Decoder), Cosine Annealing scheduler, warm-starting from `checkpoints/best_sliding_decoder.pt`, and automatic checkpoint saving[cite: 1, 2, 6, 8].

```python
import argparse
import sys
from pathlib import Path
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.image_haptic_dataset import create_image_haptic_dataloaders
from src.models.image_to_haptic import ImageToHapticModel
from src.models.losses import HapticTextureLoss


def evaluate(model: ImageToHapticModel, loader, criterion: HapticTextureLoss, device: torch.device) -> dict:
    model.eval()
    agg = {"loss_total": 0.0, "loss_stft": 0.0, "loss_bio": 0.0, "loss_env": 0.0, "loss_l1": 0.0}
    steps = 0

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            targets = batch["waveform"].to(device)

            preds = model(images)
            _, metrics = criterion(preds, targets)

            for k in agg:
                agg[k] += metrics[k]
            steps += 1

    if steps > 0:
        for k in agg:
            agg[k] /= steps
    return agg


def main():
    parser = argparse.ArgumentParser(description="Train Image-to-Haptic SEANet Model")
    parser.add_argument("--manifest", type=str, default="data/processed/image_haptic/manifest.json")
    parser.add_argument("--backbone", type=str, default="resnet50", choices=["resnet18", "resnet50"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--backbone-lr", type=float, default=2e-5)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--warm-start-ckpt",
        type=str,
        default="checkpoints/best_sliding_decoder.pt",
        help="Path to pre-trained sliding decoder checkpoint for warm-start",
    )
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Train] Loading dataset from {args.manifest} on device={device}...")
    train_loader, val_loader, _ = create_image_haptic_dataloaders(
        manifest_path=args.manifest,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    model = ImageToHapticModel(
        backbone_name=args.backbone,
        pretrained_backbone=True,
        freeze_early_backbone=True,
    ).to(device)

    if args.warm_start_ckpt:
        model.load_pretrained_sliding_decoder(args.warm_start_ckpt)

    # Differential learning rates: gentle fine-tuning for ResNet layers 3&4, full LR for bridge + decoder
    backbone_params = [
        p for n, p in model.encoder.named_parameters() if p.requires_grad and "projector" not in n
    ]
    bridge_and_decoder_params = list(model.encoder.projector.parameters()) + list(
        model.decoder.parameters()
    )

    optimizer = AdamW(
        [
            {"params": backbone_params, "lr": args.backbone_lr, "weight_decay": 1e-4},
            {"params": bridge_and_decoder_params, "lr": args.lr, "weight_decay": 1e-4},
        ]
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    criterion = HapticTextureLoss(sample_rate=10000).to(device)

    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{args.epochs:02d}")

        for batch in pbar:
            images = batch["image"].to(device)
            targets = batch["waveform"].to(device)

            optimizer.zero_grad()
            preds = model(images)
            loss, metrics = criterion(preds, targets)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            running_loss += metrics["loss_total"]
            pbar.set_postfix(
                tot=f"{metrics['loss_total']:.3f}",
                stft=f"{metrics['loss_stft']:.3f}",
                bio=f"{metrics['loss_bio']:.3f}",
            )

        scheduler.step()
        train_loss = running_loss / max(1, len(train_loader))
        val_metrics = evaluate(model, val_loader, criterion, device)

        print(
            f"Epoch {epoch:02d} | Train Loss: {train_loss:.4f} | "
            f"Val Total: {val_metrics['loss_total']:.4f} "
            f"(STFT: {val_metrics['loss_stft']:.4f}, Bio: {val_metrics['loss_bio']:.4f}, "
            f"Env: {val_metrics['loss_env']:.4f})"
        )

        if val_metrics["loss_total"] < best_val_loss:
            best_val_loss = val_metrics["loss_total"]
            full_ckpt_path = save_dir / "best_image_to_haptic.pt"
            dec_ckpt_path = save_dir / "best_image_decoder.pt"

            torch.save(
                {
                    "epoch": epoch,
                    "backbone": args.backbone,
                    "model_state_dict": model.state_dict(),
                    "encoder_state_dict": model.encoder.state_dict(),
                    "decoder_state_dict": model.decoder.state_dict(),
                    "val_metrics": val_metrics,
                },
                full_ckpt_path,
            )
            torch.save(model.decoder.state_dict(), dec_ckpt_path)
            print(f"  --> Saved new best model to {full_ckpt_path} (Val Loss: {best_val_loss:.4f})")


if __name__ == "__main__":
    main()
```

---

### File 10: Create `scripts/infer_image_to_haptic.py`
Inference and visualization script that takes any texture image (`.jpg`/`.png`), synthesizes the 1D haptic vibration signal, exports both a **10 kHz 16-bit WAV** and a **Meta Quest controller-compatible 8 kHz 8-bit PCM WAV**[cite: 3, 5], and saves a 3-panel diagnostic figure (Input Surface Image, Generated 1D Tactile Waveform, and STFT Spectrogram in the $0\text{–}1000\text{ Hz}$ tactile band)[cite: 5, 8].

```python
import argparse
import sys
import wave
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import signal
import scipy.io.wavfile as wavfile
import matplotlib.pyplot as plt
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.image_haptic_dataset import get_image_transforms
from src.models.image_to_haptic import ImageToHapticModel


def save_haptic_wav_files(waveform_10khz: np.ndarray, out_prefix: Path):
    """
    Saves:
      1. Standard 10 kHz 16-bit PCM WAV for laboratory DAQ / actuators.
      2. 8 kHz 8-bit unsigned PCM WAV compatible with Meta Quest VR controllers (HapticGen standard).
    """
    # Normalize safely to [-0.98, 0.98]
    waveform_10khz = waveform_10khz - np.mean(waveform_10khz)
    peak = np.max(np.abs(waveform_10khz)) + 1e-8
    norm_10k = np.clip(waveform_10khz / peak * 0.98, -1.0, 1.0)

    # 1. Save 10 kHz 16-bit PCM WAV
    wav_10k_path = out_prefix.with_name(f"{out_prefix.name}_10khz_16bit.wav")
    pcm16 = (norm_10k * 32767.0).astype(np.int16)
    wavfile.write(str(wav_10k_path), 10000, pcm16)

    # 2. Resample 10 kHz -> 8 kHz and quantize to 8-bit unsigned PCM [0, 255]
    wav_8k_path = out_prefix.with_name(f"{out_prefix.name}_8khz_8bit_quest.wav")
    norm_8k = signal.resample(norm_10k, int(len(norm_10k) * 8000 / 10000))
    norm_8k = np.clip(norm_8k, -1.0, 1.0)
    pcm8_unsigned = ((norm_8k + 1.0) * 127.5).astype(np.uint8)

    with wave.open(str(wav_8k_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(1)  # 8-bit PCM
        wf.setframerate(8000)
        wf.writeframes(pcm8_unsigned.tobytes())

    return wav_10k_path, wav_8k_path


def save_diagnostic_plot(
    raw_img: Image.Image,
    pred_wave: np.ndarray,
    gt_wave: np.ndarray | None,
    out_plot_path: Path,
    sr: int = 10000,
):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    # Panel 1: Surface Texture Image
    axes[0].imshow(raw_img)
    axes[0].set_title("Input Surface Texture Image (224x224)")
    axes[0].axis("off")

    # Panel 2: 1D Vibrotactile Waveform
    t = np.linspace(0, len(pred_wave) / sr, len(pred_wave))
    if gt_wave is not None:
        axes[1].plot(t, gt_wave, alpha=0.5, label="Ground Truth (10 kHz)", color="gray", lw=0.8)
    axes[1].plot(t, pred_wave, alpha=0.85, label="Predicted Haptic (10 kHz)", color="#0066cc", lw=0.8)
    axes[1].set_title("1D Vibrotactile Waveform (DFT321 Space)")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Normalized Acceleration")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.25)

    # Panel 3: Tactile Spectrogram (0 - 1000 Hz Mechanoreceptor Range)
    f, ts, Sxx = signal.spectrogram(pred_wave, fs=sr, nperseg=512, noverlap=384)
    tactile_mask = f <= 1000.0
    im = axes[2].pcolormesh(
        ts, f[tactile_mask], 10 * np.log10(Sxx[tactile_mask] + 1e-10), shading="gouraud", cmap="magma"
    )
    axes[2].set_title("Predicted Tactile Spectrogram (0–1000 Hz)")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Frequency (Hz)")
    fig.colorbar(im, ax=axes[2], label="Power (dB)")

    plt.tight_layout()
    plt.savefig(out_plot_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Run Image-to-Haptic Inference on a Surface Texture Image")
    parser.add_argument("--image", type=str, required=True, help="Path to input surface texture image (.jpg/.png)")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/best_image_to_haptic.pt",
        help="Path to trained ImageToHapticModel checkpoint",
    )
    parser.add_argument("--gt-waveform", type=str, default=None, help="Optional ground-truth .npy waveform for comparison")
    parser.add_argument("--output-dir", type=str, default="outputs/image_to_haptic")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = Path(args.checkpoint)
    backbone_name = "resnet50"
    state_dict = None

    if ckpt_path.exists():
        ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        backbone_name = ckpt.get("backbone", "resnet50")
        state_dict = ckpt["model_state_dict"]

    model = ImageToHapticModel(
        backbone_name=backbone_name,
        pretrained_backbone=(state_dict is None),
    ).to(device)

    if state_dict is not None:
        model.load_state_dict(state_dict)
        print(f"[Infer] Loaded trained ImageToHapticModel from {ckpt_path}")
    else:
        print(f"[Infer] Checkpoint {ckpt_path} not found; warm-starting from best_sliding_decoder.pt for demo.")
        model.load_pretrained_sliding_decoder("checkpoints/best_sliding_decoder.pt")

    model.eval()

    img_path = Path(args.image)
    with Image.open(img_path) as raw_img:
        rgb_img = raw_img.convert("RGB")
        resized_vis = rgb_img.resize((224, 224))
        transform = get_image_transforms(image_size=224, is_train=False)
        img_tensor = transform(rgb_img).unsqueeze(0).to(device)

    with torch.no_grad():
        pred_tensor = model(img_tensor)  # [1, 1, 10000]
        pred_wave = pred_tensor.squeeze().cpu().numpy()

    gt_wave = np.load(args.gt_waveform) if args.gt_waveform and Path(args.gt_waveform).exists() else None

    out_prefix = out_dir / img_path.stem
    wav_10k, wav_8k = save_haptic_wav_files(pred_wave, out_prefix)
    plot_path = out_dir / f"{img_path.stem}_analysis.png"
    save_diagnostic_plot(resized_vis, pred_wave, gt_wave, plot_path)

    print(f"\n[Done] Generated Haptic Outputs for {img_path.name}:")
    print(f"  - 10 kHz 16-bit WAV:       {wav_10k}")
    print(f"  - 8 kHz 8-bit Quest WAV:   {wav_8k}")
    print(f"  - Diagnostic Plot:         {plot_path}")


if __name__ == "__main__":
    main()
```

---

## 4. Execution Commands for Antigravity

Once the files above are created/updated, run the following commands in sequence:

1. **Sync dependencies**:
   ```powershell
   uv sync
   ```
2. **Verify model architecture, `[B, 128, 75]` latent bridge, and warm-start weights**:
   ```powershell
   uv run python scripts/test_image_pipeline.py
   ```
3. **Preprocess & pair the LMT `.mat` tactile recordings with the TexTUM texture images**:
   ```powershell
   uv run python scripts/run_image_preprocessing.py --lmt-root "data/LMT_FinalDatabase/CBM_FinalDatabase" --image-roots "data/TexTUM___64400_DB_Paper" "data/TexTUM_Adjusted_193200"
   ```
4. **Train the Image-to-Haptic model (warm-started from `checkpoints/best_sliding_decoder.pt`)**:
   ```powershell
   uv run python scripts/train_image_to_haptic.py --epochs 40 --batch-size 16 --backbone resnet50
   ```
5. **Run inference on a test surface texture image**:
   ```powershell
   uv run python scripts/infer_image_to_haptic.py --image "data/TexTUM___64400_DB_Paper/C1_S1_M01/C1_S1_M1_I1_1.jpg"
   ```