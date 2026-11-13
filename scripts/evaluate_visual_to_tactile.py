import sys
import json
import argparse
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from scipy import signal
import matplotlib.pyplot as plt
from tqdm import tqdm

# Inject project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.image_to_haptic import ImageToHapticModel
from src.data.image_haptic_dataset import get_image_transforms
from src.evaluation.metrics import (
    compute_all_metrics,
    compute_rms_envelope,
)

CLASS_MAP = {
    "C1": "Wood",
    "C2": "Biodegradable/Fabric",
    "C3": "Polymers/Rubber",
    "C4": "Ceramics",
    "C5": "Glasses",
    "C6": "Stones",
    "C7": "Metals",
    "C8": "Composites",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Image (+ Audio) to Haptic Model & Compare with Controlled-Sliding")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(PROJECT_ROOT / "checkpoints" / "best_image_to_haptic.pt"),
        help="Path to trained ImageToHapticModel checkpoint",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default=str(PROJECT_ROOT / "dataset_184" / "processed_image_haptic" / "manifest.json"),
        help="Path to dataset manifest.json",
    )
    parser.add_argument(
        "--sliding-report",
        type=str,
        default=str(PROJECT_ROOT / "evaluation_results_sliding" / "evaluation_report.json"),
        help="Path to baseline controlled-sliding evaluation_report.json for comparison",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_ROOT / "evaluation_results_visual"),
        help="Directory to save evaluation reports and diagnostic plots",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["test", "val", "all"],
        help="Which dataset split to evaluate (default: test)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="multimodal",
        choices=["multimodal", "image_only"],
        help="Evaluation modality: 'multimodal' (Audio + Image) or 'image_only' (Image only)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum samples to evaluate (optional)",
    )
    parser.add_argument(
        "--num-plot-samples",
        type=int,
        default=6,
        help="Number of qualitative waveform samples to plot in diagnostic figure",
    )
    return parser.parse_args()


def load_sliding_baseline_report(report_path: Path):
    if not report_path.exists():
        return None
    try:
        with open(report_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def generate_comparison_table(multimodal_summary: dict, sliding_summary: dict = None) -> str:
    """Generates an ASCII comparison table between Controlled Sliding and Multimodal Visual+Audio."""
    metrics_to_show = [
        ("Spectral Convergence (lower=better)", "spectral_convergence"),
        ("Log Spectral Distance (dB, lower=better)", "log_spectral_distance"),
        ("Tactile Band LSD (dB, lower=better)", "lsd_tactile_band"),
        ("PSD Cosine Similarity (higher=better)", "psd_cosine_similarity"),
        ("Spectral Centroid Delta (Hz, lower=better)", "spectral_centroid_delta_hz"),
        ("Envelope Corr win=64 (higher=better)", "env_corr_64"),
        ("Envelope Corr win=256 (higher=better)", "env_corr_256"),
        ("Envelope Corr win=1024 (higher=better)", "env_corr_1024"),
        ("RMS Ratio (ideal=1.0)", "rms_ratio"),
        ("Peak Amplitude Ratio (ideal=1.0)", "peak_amplitude_ratio"),
        ("RMSE (lower=better)", "rmse"),
        ("Perceptual SPQI-Lite (lower=better)", "spqi_lite"),
    ]

    lines = []
    lines.append("=" * 86)
    lines.append(f"{'Metric':<42} | {'Controlled-Sliding':<18} | {'Multimodal (Ours)':<18}")
    lines.append("-" * 86)

    for label, key in metrics_to_show:
        ours_val = multimodal_summary.get(key, {}).get("mean", None)
        ours_str = f"{ours_val:.4f}" if ours_val is not None else "N/A"

        slide_val = None
        if sliding_summary and "summary" in sliding_summary:
            slide_val = sliding_summary["summary"].get(key, {}).get("mean", None)
        slide_str = f"{slide_val:.4f}" if slide_val is not None else "N/A"

        lines.append(f"{label:<42} | {slide_str:<18} | {ours_str:<18}")

    lines.append("=" * 86)
    return "\n".join(lines)


def evaluate():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"Error: Checkpoint not found at {ckpt_path}")
        print("Please train the model first by running scripts/train_image_to_haptic.py")
        return

    # 1. Load Checkpoint
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    backbone_name = checkpoint.get("backbone", "resnet18")
    model_state = checkpoint["model_state_dict"]
    print(f"[Eval] Loaded checkpoint from {ckpt_path.name} (Epoch {checkpoint.get('epoch', '?')})")

    # 2. Build Model
    model = ImageToHapticModel(
        backbone_name=backbone_name,
        pretrained_backbone=False,
        target_length=4800,
        use_audio_encoder=(args.mode == "multimodal"),
    ).to(device)
    model.load_state_dict(model_state, strict=True)
    model.eval()

    # 3. Load Manifest & Filter Split
    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        print(f"Error: Manifest not found at {manifest_path}")
        return

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest_data = json.load(f)

    all_records = manifest_data["records"]
    if args.split == "all":
        records = all_records
    else:
        records = [r for r in all_records if r.get("split") == args.split]
        if not records:
            print(f"[Warning] No samples marked with split='{args.split}'; falling back to all samples.")
            records = all_records

    if args.max_samples:
        records = records[: args.max_samples]

    print(f"[Eval] Evaluating {len(records)} samples (Mode: {args.mode.upper()}, Split: {args.split.upper()}) on {device}...")

    img_transform = get_image_transforms(image_size=224, is_train=False)

    all_results = []
    class_results = {c: [] for c in CLASS_MAP.keys()}
    sample_plots_data = []

    all_psd_gt = []
    all_psd_pred = []
    sample_freqs = None

    sr = 16000

    # 4. Evaluation Loop
    with torch.no_grad():
        for idx, rec in enumerate(tqdm(records, desc=f"Evaluating [{args.mode}]")):
            mat_id = rec["material_id"]
            class_code = mat_id.split("_")[0] if "_" in mat_id else "Other"

            # Load image
            with Image.open(rec["image_path"]) as img:
                img_rgb = img.convert("RGB")
                img_tensor = img_transform(img_rgb).unsqueeze(0).to(device)

            # Load target tactile waveform
            gt_wave = np.load(rec["waveform_path"]).flatten().astype(np.float32)
            if len(gt_wave) > 4800:
                gt_wave = gt_wave[:4800]
            elif len(gt_wave) < 4800:
                gt_wave = np.pad(gt_wave, (0, 4800 - len(gt_wave)))

            # Load audio if multimodal
            audio_tensor = None
            if args.mode == "multimodal" and "audio_path" in rec and rec["audio_path"] and Path(rec["audio_path"]).exists():
                a_data = np.load(rec["audio_path"]).flatten().astype(np.float32)
                a_data = a_data - np.mean(a_data)
                peak_a = np.max(np.abs(a_data)) + 1e-8
                a_data = a_data / peak_a
                if len(a_data) > 16000:
                    a_data = a_data[:16000]
                elif len(a_data) < 16000:
                    a_data = np.pad(a_data, (0, 16000 - len(a_data)))
                audio_tensor = torch.from_numpy(a_data).unsqueeze(0).unsqueeze(0).to(device)

            # Forward pass
            pred_tensor = model(images=img_tensor, audio=audio_tensor)
            pred_wave = pred_tensor.squeeze().cpu().numpy()

            # Compute complete metric suite
            metrics = compute_all_metrics(
                pred=pred_wave,
                gt=gt_wave,
                sr=sr,
                tactile_low=30.0,
                tactile_high=800.0,
            )

            metrics["material_id"] = mat_id
            metrics["class"] = class_code
            metrics["image_path"] = rec["image_path"]

            all_results.append(metrics)
            if class_code in class_results:
                class_results[class_code].append(metrics)

            # Compute Welch PSD for aggregate curve plotting
            nperseg = min(512, len(gt_wave))
            f_welch, p_gt = signal.welch(gt_wave, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
            _, p_pred = signal.welch(pred_wave, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)

            if sample_freqs is None:
                sample_freqs = f_welch
            all_psd_gt.append(p_gt)
            all_psd_pred.append(p_pred)

            if idx < args.num_plot_samples:
                sample_plots_data.append({
                    "mat_id": mat_id,
                    "gt": gt_wave,
                    "pred": pred_wave,
                    "image": img_rgb.resize((224, 224)),
                    "sc": metrics["spectral_convergence"],
                    "lsd": metrics["lsd_tactile_band"],
                })

    # 5. Aggregate Statistical Metrics
    summary = {}
    keys_to_summarize = [
        "pearson_correlation", "rmse", "snr_db", "peak_amplitude_ratio", "rms_ratio",
        "env_corr_64", "env_corr_256", "env_corr_1024",
        "log_spectral_distance", "lsd_tactile_band", "tactile_band_energy_ratio",
        "spectral_convergence", "spectral_centroid_delta_hz", "spectral_flatness_delta",
        "psd_cosine_similarity", "frequency_weighted_mse", "spqi_lite",
    ]

    for k in keys_to_summarize:
        vals = [r[k] for r in all_results if k in r and not np.isnan(r[k])]
        if vals:
            summary[k] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "median": float(np.median(vals)),
            }

    # Per-Class Summary
    per_class_summary = {}
    for c_code, c_name in CLASS_MAP.items():
        c_samples = class_results[c_code]
        if not c_samples:
            continue
        c_stats = {"count": len(c_samples)}
        for k in keys_to_summarize:
            vals = [s[k] for s in c_samples if k in s and not np.isnan(s[k])]
            if vals:
                c_stats[k] = float(np.mean(vals))
        per_class_summary[f"{c_code} ({c_name})"] = c_stats

    # 6. Load Controlled-Sliding Baseline for Comparison
    sliding_report = load_sliding_baseline_report(Path(args.sliding_report))

    # Print ASCII Comparison Table to stdout
    print("\n" + "=" * 86)
    print("                     EVALUATION & COMPARISON REPORT")
    print("=" * 86)
    table_str = generate_comparison_table(summary, sliding_report)
    print(table_str)

    # 7. Save JSON Report
    report = {
        "checkpoint": ckpt_path.name,
        "mode": args.mode,
        "split": args.split,
        "num_samples_evaluated": len(all_results),
        "working_sr": sr,
        "haptic_length": 4800,
        "summary": summary,
        "per_class_summary": per_class_summary,
        "baseline_comparison": {
            "controlled_sliding_available": (sliding_report is not None),
            "controlled_sliding_checkpoint": sliding_report.get("checkpoint", None) if sliding_report else None,
        },
    }

    report_path = out_dir / "evaluation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[Done] Full evaluation report saved to: {report_path}")

    # 8. Generate Diagnostic Plots
    _generate_evaluation_figures(
        out_dir=out_dir,
        sample_plots_data=sample_plots_data,
        sample_freqs=sample_freqs,
        all_psd_gt=all_psd_gt,
        all_psd_pred=all_psd_pred,
        all_results=all_results,
        sr=sr,
    )


def _generate_evaluation_figures(
    out_dir: Path,
    sample_plots_data: list,
    sample_freqs: np.ndarray,
    all_psd_gt: list,
    all_psd_pred: list,
    all_results: list,
    sr: int = 16000,
):
    """Generates comprehensive diagnostic publication-ready figures."""
    # Plot 1: Qualitative Waveform & Spectrogram Gallery
    n_plots = len(sample_plots_data)
    if n_plots > 0:
        fig, axes = plt.subplots(n_plots, 3, figsize=(16, 3.2 * n_plots))
        if n_plots == 1:
            axes = np.expand_dims(axes, 0)

        for i, s in enumerate(sample_plots_data):
            # Column 1: Surface Image
            axes[i, 0].imshow(s["image"])
            axes[i, 0].set_title(f"Material: {s['mat_id']}")
            axes[i, 0].axis("off")

            # Column 2: Waveform Overlay
            t = np.linspace(0, len(s["pred"]) / sr, len(s["pred"]))
            axes[i, 1].plot(t, s["gt"], color="gray", alpha=0.55, lw=0.8, label="Ground Truth")
            axes[i, 1].plot(t, s["pred"], color="#0066cc", alpha=0.85, lw=0.8, label="Predicted (Ours)")
            axes[i, 1].set_title(f"Waveform (SC: {s['sc']:.3f}, LSD: {s['lsd']:.2f} dB)")
            axes[i, 1].set_xlabel("Time (s)")
            axes[i, 1].set_ylabel("Norm. Accel")
            axes[i, 1].legend(loc="upper right", fontsize=8)
            axes[i, 1].grid(True, alpha=0.25)

            # Column 3: Tactile Spectrogram
            f, ts, Sxx = signal.spectrogram(s["pred"], fs=sr, nperseg=256, noverlap=192)
            mask = f <= 1000.0
            im = axes[i, 2].pcolormesh(
                ts, f[mask], 10 * np.log10(Sxx[mask] + 1e-10), shading="gouraud", cmap="magma"
            )
            axes[i, 2].set_title("Predicted Spectrogram (0–1000 Hz)")
            axes[i, 2].set_xlabel("Time (s)")
            axes[i, 2].set_ylabel("Freq (Hz)")

        plt.tight_layout()
        plot_path = out_dir / "evaluation_qualitative_samples.png"
        plt.savefig(plot_path, dpi=150)
        plt.close(fig)
        print(f"[Done] Saved qualitative gallery to: {plot_path}")

    # Plot 2: Aggregate Power Spectral Density (PSD)
    if all_psd_gt and sample_freqs is not None:
        mean_psd_gt = np.mean(all_psd_gt, axis=0)
        mean_psd_pred = np.mean(all_psd_pred, axis=0)
        std_psd_gt = np.std(all_psd_gt, axis=0)
        std_psd_pred = np.std(all_psd_pred, axis=0)

        fig, ax = plt.subplots(figsize=(9, 5))
        mask_tac = sample_freqs <= 1000.0
        f_sub = sample_freqs[mask_tac]

        # Convert to dB
        gt_db = 10 * np.log10(mean_psd_gt[mask_tac] + 1e-10)
        pred_db = 10 * np.log10(mean_psd_pred[mask_tac] + 1e-10)

        ax.plot(f_sub, gt_db, color="#333333", lw=2.0, label="Ground Truth (Sliding)")
        ax.plot(f_sub, pred_db, color="#0066cc", lw=2.0, linestyle="--", label="Multimodal (Image + Audio)")

        # Highlight human mechanoreceptor frequency regions
        ax.axvspan(10, 100, color="orange", alpha=0.10, label="Meissner Band (10–100 Hz)")
        ax.axvspan(100, 500, color="green", alpha=0.10, label="Pacinian Band (100–500 Hz)")

        ax.set_title("Aggregate Tactile Power Spectral Density (PSD)", fontsize=13)
        ax.set_xlabel("Frequency (Hz)", fontsize=11)
        ax.set_ylabel("Power Spectral Density (dB)", fontsize=11)
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.3)

        psd_path = out_dir / "evaluation_aggregate_psd.png"
        plt.tight_layout()
        plt.savefig(psd_path, dpi=150)
        plt.close(fig)
        print(f"[Done] Saved aggregate PSD plot to: {psd_path}")


if __name__ == "__main__":
    evaluate()
