import argparse
import sys
import os
import wave
from pathlib import Path
from typing import Optional

# Set safe matplotlib cache dir if needed
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent.parent / ".matplotlib_cache"))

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


def save_haptic_wav_files(waveform: np.ndarray, out_prefix: Path, sample_rate: int = 16000):
    """
    Saves:
      1. Standard 16-bit PCM WAV for actuators / laboratory DAQ.
      2. 8 kHz 8-bit unsigned PCM WAV compatible with Meta Quest VR controllers.
    """
    waveform = waveform - np.mean(waveform)
    peak = np.max(np.abs(waveform)) + 1e-8
    norm_wave = np.clip(waveform / peak * 0.98, -1.0, 1.0)

    # 1. Standard 16-bit PCM WAV at native sample rate
    wav_path = out_prefix.with_name(f"{out_prefix.name}_{sample_rate}hz_16bit.wav")
    pcm16 = (norm_wave * 32767.0).astype(np.int16)
    wavfile.write(str(wav_path), sample_rate, pcm16)

    # 2. Resample to 8 kHz and quantize to 8-bit unsigned PCM [0, 255]
    wav_8k_path = out_prefix.with_name(f"{out_prefix.name}_8khz_8bit_quest.wav")
    target_len_8k = int(len(norm_wave) * 8000 / sample_rate)
    norm_8k = signal.resample(norm_wave, target_len_8k)
    norm_8k = np.clip(norm_8k, -1.0, 1.0)
    pcm8_unsigned = ((norm_8k + 1.0) * 127.5).astype(np.uint8)

    with wave.open(str(wav_8k_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(1)  # 8-bit PCM
        wf.setframerate(8000)
        wf.writeframes(pcm8_unsigned.tobytes())

    return wav_path, wav_8k_path


def save_diagnostic_plot(
    raw_img: Image.Image,
    pred_wave: np.ndarray,
    gt_wave: Optional[np.ndarray],
    out_plot_path: Path,
    sr: int = 16000,
):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    # Panel 1: Surface Texture Image
    axes[0].imshow(raw_img)
    axes[0].set_title("Input Surface Texture Image (224x224)")
    axes[0].axis("off")

    # Panel 2: 1D Vibrotactile Waveform
    t = np.linspace(0, len(pred_wave) / sr, len(pred_wave))
    if gt_wave is not None:
        t_gt = np.linspace(0, len(gt_wave) / sr, len(gt_wave))
        axes[1].plot(t_gt, gt_wave, alpha=0.5, label="Ground Truth", color="gray", lw=0.8)
    axes[1].plot(t, pred_wave, alpha=0.85, label="Predicted Haptic", color="#0066cc", lw=0.8)
    axes[1].set_title(f"1D Vibrotactile Waveform ({sr} Hz)")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Normalized Acceleration")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.25)

    # Panel 3: Tactile Spectrogram (0 - 800 Hz Mechanoreceptor Range)
    f, ts, Sxx = signal.spectrogram(pred_wave, fs=sr, nperseg=min(512, len(pred_wave) // 4), noverlap=256)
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
    parser = argparse.ArgumentParser(description="Run Image (+ Audio) to Haptic Inference")
    parser.add_argument("--image", type=str, required=True, help="Path to input surface texture image (.jpg/.png)")
    parser.add_argument("--audio", type=str, default=None, help="Optional driving audio signal (.npy or .wav)")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/best_image_to_haptic.pt",
        help="Path to trained ImageToHapticModel checkpoint",
    )
    parser.add_argument("--gt-waveform", type=str, default=None, help="Optional ground-truth .npy waveform for comparison")
    parser.add_argument("--output-dir", type=str, default="outputs/image_to_haptic")
    parser.add_argument("--sr", type=int, default=16000, help="Output sample rate (default 16000)")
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
        target_length=4800,
        use_audio_encoder=True,
    ).to(device)

    if state_dict is not None:
        model.load_state_dict(state_dict)
        print(f"[Infer] Loaded trained ImageToHapticModel from {ckpt_path}")
    else:
        print(f"[Infer] Checkpoint {ckpt_path} not found; warm-starting decoder from best_sliding_decoder.pt.")
        sliding_ckpt = PROJECT_ROOT / "checkpoints" / "best_sliding_decoder.pt"
        if sliding_ckpt.exists():
            model.load_pretrained_sliding_decoder(sliding_ckpt)

    model.eval()

    img_path = Path(args.image)
    with Image.open(img_path) as raw_img:
        rgb_img = raw_img.convert("RGB")
        resized_vis = rgb_img.resize((224, 224))
        transform = get_image_transforms(image_size=224, is_train=False)
        img_tensor = transform(rgb_img).unsqueeze(0).to(device)

    audio_tensor = None
    if args.audio and Path(args.audio).exists():
        if args.audio.endswith(".npy"):
            a_data = np.load(args.audio).flatten().astype(np.float32)
        else:
            _, a_data = wavfile.read(args.audio)
            a_data = a_data.astype(np.float32)
            if a_data.ndim > 1:
                a_data = a_data.mean(axis=-1)
        a_data = a_data - np.mean(a_data)
        peak_a = np.max(np.abs(a_data)) + 1e-8
        a_data = a_data / peak_a
        if len(a_data) < 16000:
            a_data = np.pad(a_data, (0, 16000 - len(a_data)))
        elif len(a_data) > 16000:
            a_data = a_data[:16000]
        audio_tensor = torch.from_numpy(a_data).unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():
        pred_tensor = model(images=img_tensor, audio=audio_tensor)
        pred_wave = pred_tensor.squeeze().cpu().numpy()

    gt_wave = np.load(args.gt_waveform).flatten() if args.gt_waveform and Path(args.gt_waveform).exists() else None

    out_prefix = out_dir / img_path.stem
    wav_std, wav_8k = save_haptic_wav_files(pred_wave, out_prefix, sample_rate=args.sr)
    plot_path = out_dir / f"{img_path.stem}_analysis.png"
    save_diagnostic_plot(resized_vis, pred_wave, gt_wave, plot_path, sr=args.sr)

    print(f"\n[Done] Generated Haptic Outputs for {img_path.name}:")
    print(f"  - 16-bit WAV:              {wav_std}")
    print(f"  - 8 kHz 8-bit Quest WAV:   {wav_8k}")
    print(f"  - Diagnostic Plot:         {plot_path}")


if __name__ == "__main__":
    main()
