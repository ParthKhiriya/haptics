# Audio and image → vibrotactile texture synthesis (LMT-184)

B.Tech Project, IIT Jodhpur (supervisor: Dr. Amit Bharadwaj).

**Question:** given the contact sound (and a photo) of a surface the model has never seen, can we
generate a vibrotactile texture signal that people judge as similar to the real recording, and
better than rule-based conversion and retrieval? And how much does the image add to the sound?

**Status:** implementation in progress on branch `spectral-pipeline`. No results yet.

## Repository layout

| Path | Contents |
|---|---|
| `docs/` | Study notes and the frozen project plan (start with `05_project_decisions.md` and `06_baselines_and_targets.md`) |
| `analysis/` | Reproducible dataset analyses behind the docs (Step 1: dataset; Step 2: sound–vibration alignment, reference bounds) |
| `src/haptics/` | The new pipeline (in progress) |
| `CLAUDE.md` | Project context and working rules |

## Data

The LMT Haptic Texture Database (TU Munich; Strese, Steinbach et al.) is **not** included. Download it
from TUM and place it in `dataset_184/` (and optionally `dataset_108/`); both folders are git-ignored.
See `docs/01_dataset_guide.md` for the expected structure.

## Setup

Python 3.11, managed with [uv](https://docs.astral.sh/uv/); PyTorch from the CUDA 12.1 wheel index.

```
uv sync
uv run pytest
```

## Earlier work

The previous waveform-based pipeline (Sound2Hap port, EnCodec decoders) remains on the branches
`main`, `controlled-tap`, `controlled-sliding` and `visual-to-tactile`. Its reported results were never
verified, and it is not used here (reasons: `docs/04_alignment_split_supervision.md` §3).
