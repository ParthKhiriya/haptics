# 08 — Our audio model (Day 3)

*2026-12-16. Short version. Code: `src/haptics/models/`, run: `scripts/run_audio_models.py`.*

## 1. The idea in one paragraph

The sound of the finger sliding over a surface goes in; the **vibration spectrum** (84 numbers: dB in
20–1000 Hz) comes out; it is played as noise shaped by that spectrum (D8), exactly like B1 and B3.
The network looks at the sound's log-mel spectrogram and predicts a spectrum for **every 10 ms of
sound**. Averaging these (in power) gives the clip's spectrum.

## 2. The network (`models/audio_net.py`)

| Part | What it does |
|---|---|
| Input | log-mel, 16 kHz, 64 bands, 25 ms window, 10 ms hop → 64 × 101 per clip |
| Normalisation | per mel band, with **training-set** mean/SD (not per clip: loudness is information) |
| 4 × 2-D conv blocks | 3×3 conv, BatchNorm, GELU, pool ×2 **along frequency only** (time is kept) |
| 2 × 1-D conv over time | dilated, dropout; receptive field ≈ ±70 ms |
| Head | 1×1 conv → 84 dB values per frame; its bias starts at the training mean spectrum (= B1) |
| Pooling | power mean over frames: 10·log10(mean 10^(dB/10)), what a Welch estimate measures |

## 3. Variants (the D6 ablation)

All use the same network; only the target changes.

| ID | Target | Pairs | Question |
|---|---|---|---|
| M0 | material mean spectrum, **ridge regression** on log-mel statistics | weak (material) | is a linear model enough? |
| M1 | material mean spectrum | weak (D6 A) | clip-level, no alignment needed |
| M1b | the recording's own vibration, whole overlap | aligned (769 coupled clips) | does the *own* stroke help? |
| M2 | the recording's own vibration, **3 segments** of ≈ 0.2–0.3 s | aligned (D6 B) | does time-resolved supervision help? |

- M1's target: pairing each sound with every vibration of its material and using an L2 loss is
  mathematically the same as regressing on the material mean, so the mean is used directly.
- M1b / M2 undo the per-instance lag (vibration time t ↔ sound time t + lag; `meta/` columns `align_*`).
- Short segments give log-spectra that are biased low (≈ 0.6 dB); this bias is measured on the training
  targets and removed.

## 4. Training

- Loss: mean squared dB error over the 84 bins (= squared raw LSD); **every material weighted equally**.
- AdamW; SpecAugment-style frequency and time masking. **No loudness augmentation.**
- Early stopping on the validation materials (15 % of the training materials, per fold).
- Seen split (no validation set): fixed epochs = median best epoch of the unseen folds.
- Deterministic: one seed per fold, derived from the training set.

## 5. Rules fixed before the test folds were scored

- All tuning used **validation folds only** (`run_audio_models.py tune`; every trial logged in
  `results/audio_models/tuning_log.jsonl`).
- Main model = the variant with the lowest mean validation raw LSD (D6 rule, extended to M0–M2).
- S1: main model vs B0, B1, B2-A and **B3** (4.95 dB), paired Wilcoxon over materials, Holm.

## 6. Results (test folds, unseen materials, 184 materials; `results/audio_models/summary.md`)

Config frozen before test scoring: width 32, 5-network seed ensemble per fold (`configs/audio_model.yaml`).

| Method | LSD raw (dB) | LSD shape (dB) | Level error (dB) |
|---|---|---|---|
| B1 global mean | 6.82 | 3.03 | 6.20 |
| B2-A retrieval | 6.06 | 3.53 | 4.94 |
| B3 k-NN average (the bar) | 4.95 | 2.94 | 4.13 |
| M0 ridge | 4.59 | 2.75 | 3.46 |
| M1 CNN, clip, material mean | 4.42 | 2.87 | 3.32 |
| M1b CNN, clip, own pair | 4.45 | 2.81 | 3.43 |
| **M2 CNN, 3 segments, own pair (main model)** | **4.34** | **2.73** | **3.30** |
| *Reference: exact material mean (oracle)* | *3.72* | *2.45* | |
| *Reference: ceiling (other real recording)* | *3.99* | *2.60* | |

**S1 (pre-planned, Holm over four):** M2 beats B0, B1, B2-A and **B3** (4.34 vs 4.95 dB, p_holm = 1e-8,
rank-biserial r = −0.49). B4 (Zhan) is still to come (Day 4). **S2:** met (≤ 6.11 dB).

**What it means:**
- The model clearly beats every baseline, including B3, on both raw and shape LSD (shape: 2.73 vs 2.94,
  p = 1e-11).
- **Do not read the 93 % closed gap as "as good as real".** The ceiling compares two single recordings,
  each with random detail; a smooth average avoids half of that. Even the exact material mean (3.72 dB)
  beats the ceiling (3.99). The fair scale for an averaging model is **B1 → oracle mean: M2 closes 80 %**
  (B3: 60 %, ridge: 72 %). What is left is mainly the level: the error in predicting how strong a new
  material vibrates.
- **D6 ablation: no significant difference.** Segments vs clip 4.34 vs 4.42 (p_holm = 0.18); own pair vs
  material mean 4.45 vs 4.42 (p = 0.79). Time-resolved supervision is chosen by the rule (best on
  validation) but its advantage is not significant. Honest summary: *alignment is not needed for this
  result*.
- **Deep vs linear:** CNN vs ridge 4.34 vs 4.59 (p = 0.006, r = −0.23; exploratory, not in the planned
  family). The CNN helps, but most of the gain over B3 is already reached by a linear model on log-mel
  statistics.
- **Validation was optimistic:** M2 4.00 on validation vs 4.34 on test (early stopping uses validation).
  The ridge model, with no early stopping, shows no gap (4.58 vs 4.59).
- Level bias −0.65 dB (predictions slightly too weak on average); 5 folds' SD 0.30 dB.
- Seen split (53 materials): M2 3.68 dB (above the ceiling, for the reason above).
