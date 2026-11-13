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
        description="Preprocess LMT .mat tactile files and TexTUM texture images for Image (+ Audio) to Haptic conversion."
    )
    parser.add_argument(
        "--lmt-root",
        type=str,
        default="dataset_184/LMT_FinalDatabase/CBM_FinalDatabase",
        help="Path to LMT_FinalDatabase/CBM_FinalDatabase directory containing .mat files",
    )
    parser.add_argument(
        "--image-roots",
        type=str,
        nargs="+",
        default=[
            "dataset_184/TexTUM___64400_DB_Paper/TexTUM_Adjusted_64400",
            "dataset_184/TexTUM_Adjusted_193200/TexTUM_Adjusted_193200",
            "data/TexTUM___64400_DB_Paper",
            "data/TexTUM_Adjusted_193200",
        ],
        help="List of candidate TexTUM image directories",
    )
    parser.add_argument(
        "--processed-sliding-dir",
        type=str,
        default="dataset_184/processed_sliding",
        help="Path to pre-existing processed sliding audio/tactile directory if available",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="dataset_184/processed_image_haptic",
        help="Output directory for paired manifest.json and waveforms",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="sliding_preferred",
        choices=["sliding_preferred", "sliding_only", "tap_only"],
        help="Which controlled interaction modality to prioritize",
    )
    args = parser.parse_args()

    # Fallback paths if default does not exist
    lmt_root = Path(args.lmt_root)
    if not lmt_root.exists():
        fallback = PROJECT_ROOT / "data" / "LMT_FinalDatabase" / "CBM_FinalDatabase"
        if fallback.exists():
            lmt_root = fallback

    preprocessor = LMTImageHapticPreprocessor(
        lmt_mat_root=lmt_root,
        image_roots=args.image_roots,
        processed_sliding_dir=args.processed_sliding_dir,
        output_dir=args.output_dir,
        interaction_mode=args.mode,
    )
    manifest_path = preprocessor.run()
    print(f"\n[Done] Image (+ Audio) to Haptic manifest ready at: {manifest_path}")


if __name__ == "__main__":
    main()
