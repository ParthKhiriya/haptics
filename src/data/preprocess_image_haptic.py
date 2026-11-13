import os
import re
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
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
      'C1_S1_M10_P3_X1_I2_sliding_audio.npy' -> 2
    """
    match = re.search(r"_[Ii](\d+)(?:_|\b|\.)", filename)
    if match:
        return int(match.group(1))
    return None


def dft321_fusion(accel_3d: np.ndarray) -> np.ndarray:
    """
    Collapses a 3-axis accelerometer array [N, 3] or [3, N] into a 1D waveform [N]
    using the frequency-domain DFT321 algorithm (L2 spectral magnitude + summed phase).
    If already 1D [N, 1] or [N], returns 1D array.
    """
    arr = np.asarray(accel_3d, dtype=np.float64).squeeze()
    if arr.ndim == 1:
        return arr.astype(np.float32)

    if arr.shape[0] == 3 and arr.shape[1] != 3:
        arr = arr.T  # Ensure shape is [N, 3]

    if arr.ndim < 2 or arr.shape[1] < 3:
        return arr[:, 0].astype(np.float32) if arr.ndim == 2 else arr.astype(np.float32)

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
    Pairs TexTUM surface images with LMT 1D vibrotactile waveforms and audio signals
    (Controlled Sliding / Tap interaction modalities).
    """

    # Real field names in LMT CBM_FinalDatabase .mat files
    TACTILE_KEYS_PRIORITY = [
        "accelDFT",
        "accelDFTSteelTooltip",
        "accelTap",
        "accelTapSteelTooltip",
        "accelSlidingSteelTooltip",
        "accelSliding",
        "accel",
        "a",
    ]

    AUDIO_KEYS_PRIORITY = [
        "sound",
        "soundSteelTooltip",
        "soundTap",
        "soundTapSteelTooltip",
        "soundSliding",
    ]

    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    def __init__(
        self,
        lmt_mat_root: Optional[Union[str, Path]] = None,
        image_roots: Optional[List[Union[str, Path]]] = None,
        processed_sliding_dir: Optional[Union[str, Path]] = None,
        output_dir: Union[str, Path] = "dataset_184/processed_image_haptic",
        target_sr: int = 16000,
        audio_samples: int = 16000,
        tactile_samples: int = 4800,
        interaction_mode: str = "sliding_preferred",
    ):
        self.lmt_mat_root = Path(lmt_mat_root) if lmt_mat_root else None
        
        # Resolve existing image roots
        candidates = image_roots or [
            "dataset_184/TexTUM___64400_DB_Paper/TexTUM_Adjusted_64400",
            "dataset_184/TexTUM_Adjusted_193200/TexTUM_Adjusted_193200",
            "data/TexTUM___64400_DB_Paper",
            "data/TexTUM_Adjusted_193200",
        ]
        self.image_roots = [Path(p) for p in candidates if Path(p).exists()]
        
        # Check for preprocessed sliding directory
        slide_cand = processed_sliding_dir or "dataset_184/processed_sliding"
        self.processed_sliding_dir = Path(slide_cand) if Path(slide_cand).exists() else None

        self.output_dir = Path(output_dir)
        self.waveforms_dir = self.output_dir / "waveforms"
        self.target_sr = target_sr
        self.audio_samples = audio_samples
        self.tactile_samples = tactile_samples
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

    def _extract_struct_array(self, mat: dict, keys: list) -> Optional[Tuple[np.ndarray, str]]:
        """Searches for signal arrays inside the .mat dictionary or finalMaterialRecording struct."""
        candidates = [mat]
        if "finalMaterialRecording" in mat:
            rec = mat["finalMaterialRecording"]
            if isinstance(rec, np.ndarray) and rec.dtype.names is not None:
                rec_item = rec[0, 0] if rec.ndim == 2 else rec.item()
                candidates.insert(0, rec_item)
            elif isinstance(rec, dict):
                candidates.insert(0, rec)

        for container in candidates:
            for key in keys:
                arr = None
                if isinstance(container, dict) and key in container:
                    arr = container[key]
                elif hasattr(container, key):
                    arr = getattr(container, key)
                elif hasattr(container, "dtype") and container.dtype.names and key in container.dtype.names:
                    arr = container[key]

                if arr is not None:
                    arr_np = np.asarray(arr, dtype=np.float64).squeeze()
                    if arr_np.size >= 500 and np.issubdtype(arr_np.dtype, np.number):
                        return arr_np, key
        return None

    def _pair_from_processed_sliding(
        self, image_map: Dict[str, List[Dict]]
    ) -> List[Dict]:
        """
        Pairs preprocessed sliding signals (from dataset_184/processed_sliding)
        with TexTUM images. This ensures 100% compatibility with checkpoints/best_sliding_decoder.pt.
        """
        assert self.processed_sliding_dir is not None
        audio_files = sorted(self.processed_sliding_dir.glob("*_sliding_audio.npy"))
        print(f"[Preprocessor] Pairing with {len(audio_files)} preprocessed sliding files...")

        paired_records = []
        for aud_path in audio_files:
            stem = aud_path.name.replace("_sliding_audio.npy", "")
            tac_path = self.processed_sliding_dir / f"{stem}_sliding_tactile.npy"
            if not tac_path.exists():
                tac_path = self.processed_sliding_dir / f"{stem}_sliding_haptic.npy"
            if not tac_path.exists():
                continue

            mat_id = canonicalize_material_id(stem)
            if mat_id is None or mat_id not in image_map:
                continue

            trial_id = extract_trial_id(stem)
            matching_images = [
                img for img in image_map[mat_id]
                if trial_id is not None and img["trial_id"] == trial_id
            ]
            if not matching_images:
                matching_images = image_map[mat_id]

            # Sample 2-4 representative image frames per trial to balance dataset size
            sample_step = max(1, len(matching_images) // 3)
            sampled_images = matching_images[::sample_step][:3]

            for img_info in sampled_images:
                paired_records.append({
                    "material_id": mat_id,
                    "trial_id": trial_id,
                    "stem": stem,
                    "image_path": img_info["image_path"],
                    "audio_path": str(aud_path.resolve()),
                    "waveform_path": str(tac_path.resolve()),
                    "peak_amplitude": 1.0,
                    "source": "processed_sliding",
                })

        return paired_records

    def run(self) -> Path:
        """
        Executes full preprocessing:
          1. Indexes TexTUM images by material ID.
          2. Pairs images with tactile and audio files.
          3. Splits into train (80%), val (10%), test (10%) stratified across materials.
          4. Saves manifest.json.
        """
        image_map = self.index_images()
        if not image_map:
            raise RuntimeError(
                f"No images found in {self.image_roots}. Check TexTUM dataset paths."
            )

        paired_records: List[Dict] = []

        # Option A: Pair directly with preprocessed sliding directory if available
        if self.processed_sliding_dir is not None:
            paired_records = self._pair_from_processed_sliding(image_map)

        # Option B: Extract from raw .mat files if no processed sliding or incomplete
        if not paired_records and self.lmt_mat_root and self.lmt_mat_root.exists():
            print(f"[Preprocessor] Extracting directly from raw .mat in {self.lmt_mat_root}...")
            mat_files = sorted(self.lmt_mat_root.rglob("*.mat"))
            for mat_path in tqdm(mat_files, desc="Processing LMT .mat files"):
                if mat_path.name.startswith("tmp"):
                    continue
                mat_id = canonicalize_material_id(str(mat_path))
                if mat_id is None or mat_id not in image_map:
                    continue

                try:
                    mat_data = sio.loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)
                except Exception:
                    continue

                extracted_h = self._extract_struct_array(mat_data, self.TACTILE_KEYS_PRIORITY)
                extracted_a = self._extract_struct_array(mat_data, self.AUDIO_KEYS_PRIORITY)
                if extracted_h is None:
                    continue

                raw_haptic, h_key = extracted_h
                fused_haptic = dft321_fusion(raw_haptic)
                # Resample 10kHz -> 16kHz
                haptic_16k = signal.resample_poly(fused_haptic, up=8, down=5)
                if len(haptic_16k) > self.tactile_samples:
                    haptic_16k = haptic_16k[: self.tactile_samples]
                elif len(haptic_16k) < self.tactile_samples:
                    haptic_16k = np.pad(haptic_16k, (0, self.tactile_samples - len(haptic_16k)))

                # Audio processing if available
                audio_16k = np.zeros(self.audio_samples, dtype=np.float32)
                if extracted_a is not None:
                    raw_audio, _ = extracted_a
                    audio_16k = signal.resample_poly(raw_audio, up=160, down=441)
                    if len(audio_16k) > self.audio_samples:
                        audio_16k = audio_16k[: self.audio_samples]
                    elif len(audio_16k) < self.audio_samples:
                        audio_16k = np.pad(audio_16k, (0, self.audio_samples - len(audio_16k)))

                out_h_path = self.waveforms_dir / f"{mat_path.stem}_tactile.npy"
                out_a_path = self.waveforms_dir / f"{mat_path.stem}_audio.npy"
                np.save(out_h_path, haptic_16k.astype(np.float32))
                np.save(out_a_path, audio_16k.astype(np.float32))

                trial_id = extract_trial_id(mat_path.name)
                matching_images = [img for img in image_map[mat_id] if img["trial_id"] == trial_id]
                if not matching_images:
                    matching_images = image_map[mat_id]

                for img_info in matching_images[:2]:
                    paired_records.append({
                        "material_id": mat_id,
                        "trial_id": trial_id,
                        "stem": mat_path.stem,
                        "image_path": img_info["image_path"],
                        "audio_path": str(out_a_path.resolve()),
                        "waveform_path": str(out_h_path.resolve()),
                        "peak_amplitude": float(np.max(np.abs(haptic_16k)) + 1e-8),
                        "source": "raw_mat",
                    })

        if not paired_records:
            raise RuntimeError("Failed to pair any images with tactile/audio waveforms.")

        # Assign deterministic material-level split so all materials are in train/val/test
        unique_mats = sorted({r["material_id"] for r in paired_records})
        print(f"[Preprocessor] Total matched materials: {len(unique_mats)}, Total pairs: {len(paired_records)}")

        # Split 80% train / 10% val / 10% test
        for mat in unique_mats:
            mat_records = [r for r in paired_records if r["material_id"] == mat]
            n_tot = len(mat_records)
            n_train = max(1, int(0.8 * n_tot))
            n_val = max(1, int(0.1 * n_tot)) if n_tot >= 3 else (1 if n_tot >= 2 else 0)

            for idx, rec in enumerate(mat_records):
                if idx < n_train:
                    rec["split"] = "train"
                elif idx < n_train + n_val:
                    rec["split"] = "val"
                else:
                    rec["split"] = "test"

        manifest_path = self.output_dir / "manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "target_sr": self.target_sr,
                    "audio_samples": self.audio_samples,
                    "tactile_samples": self.tactile_samples,
                    "num_materials": len(unique_mats),
                    "num_pairs": len(paired_records),
                    "records": paired_records,
                },
                f,
                indent=2,
            )

        print(f"[Preprocessor] Saved manifest with {len(paired_records)} pairs to {manifest_path}")
        return manifest_path
