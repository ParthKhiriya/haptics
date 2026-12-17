# 10 — Image and audio + image models (Day 5)

*2026-12-17. Short version. Code: `src/haptics/models/image_methods.py`, run: `scripts/run_image_models.py`,
config: `configs/image_model.yaml`.*

## 1. Question

Supervisor's ablation (docs/05 D4): how much does a **photo of the surface** add to the **sound**, for
materials the model has never seen? Frozen test **S3** (docs/06): audio + image vs audio only, mean
difference in raw LSD over materials, 95 % bootstrap CI; "the image helps" only if the whole CI is below 0.

## 2. Design (follows the frozen D10–D12)

| Item | Choice | Why |
|---|---|---|
| Image input | frozen pretrained embedding of the material's close-up crops (DINOv2-S or ResNet-50, chosen on validation) | ≈ 125 training materials per fold: far too few to train an image network |
| Augmentation | one random crop (of 350) per training step | 350 views per material instead of 1 |
| Inference | mean embedding over the 350 crops (D10); "mean output over crops" tried on validation | — |
| Image unit | per **material** | the crop ↔ recording mapping is not verified |
| Trainer | M2's frozen trainer (loss, material weighting, early stopping, 5-net ensemble) | same budget for every modality → fair ablation |
| I0 (image, linear) | ridge: material-mean embedding → spectrum | linear reference |
| I1 (image only) | image branch (Linear → GELU → dropout → linear head, bias = mean spectrum) | the image is constant within a material, so the target is the material mean spectrum |
| AI1 (audio + image) | **M2 + image branch added at M2's linear output head** | = late concatenation (D12 A); the audio path is exactly M2 (same init), so S3 measures only what the image adds |
| Modality dropout | the image term is removed for a fraction of training samples | stops the net from ignoring the audio and memorising materials from their photo |

Key risk: the image is one vector per material, so with ≈ 125 training materials the image branch can
memorise "which material is this" instead of learning surface → vibration. Crop sampling, a small branch,
dropout and early stopping on unseen validation materials guard against that.

## 3. Tuning (validation folds only; every trial in `results/image_models/tuning_log.jsonl`)

Validation references (raw LSD): B1 6.74, B2-I 7.29 (ResNet) / 7.62 (DINOv2), B2-A 5.74, B3 4.84, M2 4.00.

| Trial | val raw LSD | Decision |
|---|---|---|
| D10 encoder pilot, I1: DINOv2-S vs ResNet-50 | **5.50** vs 5.76 (I0 ridge: 5.68 vs 6.18) | **DINOv2-S** |
| I1 branch width 16 / 64 / 256 | **5.47** / 5.50 / 5.48 | 16 (differences are noise) |
| I1 inference: mean embedding vs mean output over crops | 5.47 vs 5.51 | mean embedding (D10) |
| I0 ridge alpha grid | audio grid's edge (1e4) was chosen → widened to 1e2–1e7: 5.68 | — |
| AI1 modality dropout 0 / 0.3 / 0.6 (width 64) | **3.92** / 3.99 / 3.97 | 0 |
| AI1 width 16 (dropout 0.3) | 4.00 | 64 |
| Check: M2 re-run after the code changes | 3.996 (logged Day 3: 4.00) | refactor changes nothing |

- Config frozen 2026-12-17 (`configs/image_model.yaml`) before any test fold was scored.
- The best audio + image trial is 0.08 dB better than M2 on validation. Validation is optimistic (early
  stopping, and here also the choice among 4 trials), so the test result decides.

- Many I1 networks stop after 1–7 epochs: the image branch overfits fast (it can memorise ≈ 125 materials).
- Even so, **image only (5.47) is better than the global mean (6.74) and audio retrieval (5.74)** on
  validation: the photo carries real information about the vibration of an unseen material.

## 4. Results (final run 2026-12-17; `results/image_models/summary.md`)

Unseen materials, test, raw LSD in dB (mean over 184 materials):

| Input | Retrieval (B2) | Ours |
|---|---|---|
| none (B1 global mean) | 6.82 | — |
| image only | 7.91 (B2-I) | **5.71** (I1); ridge I0 5.83 |
| audio only | 6.06 (B2-A) | **4.34** (M2); B4 Zhan 4.43 |
| audio + image | 6.32 (B2-AI) | **4.21** (AI1) |

**S3 (frozen test): AI1 − M2 = −0.125 dB, 95 % CI [−0.247, −0.005] → by the frozen rule, the image helps.**
But the gain is small and fragile; report it with these facts:
- the upper end of the CI (−0.005 dB) almost touches 0;
- paired Wilcoxon (exploratory): p_holm = 0.13, not significant. AI1 is better on exactly 92 of 184 materials;
- per fold: −0.39, −0.26, −0.15, +0.06, +0.12 dB (two folds worse);
- spectral shape gets slightly **worse**: +0.055 dB, CI [+0.013, +0.101];
- the gain is in **level** (level error 3.30 → 3.12 dB), and it comes from a few materials where M2 failed badly:
  tar 20.0 → 16.2, iroko 8.9 → 5.5, rosewood 10.6 → 7.7, float glass 10.8 → 8.8 dB.
  On materials M2 already gets right, the image tends to hurt slightly (crockery 3.5 → 6.6, boar leather 4.1 → 6.0).

**Plain reading:** the photo works as a check on the level when the sound misleads, which fixes some large
failures. It does not improve the typical material. The mean improves; the median material does not.

Other results (exploratory, Holm over five):
- Image only beats the global mean (5.71 vs 6.82, p = 3e-7) and image retrieval (vs 7.91, p = 1e-15).
  The photo carries vibration information that generalises to new materials; retrieval of the nearest
  photo does not.
- AI1 vs B4 (Zhan): 4.21 vs 4.43, p_holm = 0.029. Not a like-for-like comparison: AI1 also sees the photo.

Seen split (53 materials, held-out piece): AI1 3.49, M2 3.68, B4 3.89, image retrieval 3.96, I1 5.19.
S3 there: −0.19 dB, CI [−0.39, −0.001]; shape also improves (−0.13). There, image retrieval is strong (3.96 vs 7.91
unseen) because the photo identifies the material.

## 5. B5 (Cai et al. 2021) — what the public code needs (read 2026-12-17, not downloaded)

Repo `shaoyuca/Visual-Tactile-Data-Generation`, MIT licence. Findings from the code:
- TensorFlow 2.1 / tf-addons 0.12 (2020-era pins); not our PyTorch stack.
- Generator: pix2pixHD-style ResNet U-Net, 256 × 256 grayscale image → 256 × 256 "spectrogram"; WGAN-GP + feature
  matching + VGG19 perceptual loss; Adam 2e-4, batch 8, 400 epochs.
- **Conditioned on a DenseNet-121 classifier of the 9 training materials** (8 × 8 × 1024 feature, frozen
  pretrained head). This assumes seen classes; it has no meaning for unseen materials.
- **Spectrogram parameters (n_fft, hop, sample rate) and waveform reconstruction are not in the code**;
  the data come pre-made from a Google Drive link.

So B5 cannot be "re-run" as is on our protocol. Options are in the Day 5 report to Parth.
