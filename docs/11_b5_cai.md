# 11 — B5: re-implementation of Cai et al. 2021 (Day 5)

*2026-12-17, results 2026-12-18. Short version. Code: `src/haptics/models/cai.py`, run: `scripts/run_b5_cai.py`.*

Paper: Cai, Zhu, Ban, Narumi, "Visual-Tactile Cross-Modal Data Generation using Residue-Fusion GAN with
Feature-Matching and Perceptual Losses", *IEEE RA-L* 2021 (arXiv 2107.05468).
Reference code: the authors' TensorFlow script `CM_V2T.py` (MIT licence, github.com/shaoyuca/Visual-Tactile-Data-Generation),
read line by line on 2026-12-17. We wrote our own PyTorch version and copied none of their code.

**Why re-implement instead of re-run:** their code conditions on a classifier of their 9 training materials
(meaningless for unseen materials), leaves out the spectrogram settings and the waveform step (the data come pre-made),
and runs on TensorFlow 2.1.

## 1. Kept exactly as in their code

| Item | Theirs (CM_V2T.py) | Ours |
|---|---|---|
| Task | grayscale texture image → log-magnitude vibration spectrogram (square, 1 channel), tanh | same |
| Generator | 7×7 stem (32) → 4 × [4×4 stride 2] 64/128/256/512 → condition map up-sampled (transposed conv 512) and concatenated → **9 residual blocks at 1024 channels** ("residue fusion") → 4 transposed convs 256/128/64/32 with U-Net skips → 7×7 conv, tanh | same (≈ 170 M parameters) |
| Norm / init / padding | InstanceNorm (affine, ε 1e-3), Glorot-normal, reflection padding | same |
| Discriminator | conditional PatchGAN (image ⊕ spectrogram): 64 (no norm) → 128 → 256 (stride 2) → 512 (stride 1) → 512 → 1; per-pixel LayerNorm; LeakyReLU 0.2 | same, including their returned list (layer 1 twice, layer 2 not at all) |
| Critic loss | WGAN: 0.5 (−D(real) + D(fake)) + 10 · gradient penalty; one critic step per generator step, critic first | same |
| Generator loss | −D(fake) + 10 · VGG19 perceptual + 100 · feature matching (L1 over the 6 critic outputs) | same |
| VGG19 layers | block2_conv1/2, block5_conv1/2; input = x·0.5 + 0.5, no ImageNet normalisation | same (torchvision weights) |
| Optimiser | Adam 2e-4, betas (0.9, 0.999), batch 8 | same |
| Image augmentation | flips (p 0.2 each), random contrast factor in [0, 1], brightness ±0.1 (0–255 scale) | same (training only) |
| Pairing | images and vibrations not recorded together → random pairs within each material ("weak pairing") | same |
| Spectrogram | log magnitude (natural log, as their `np.exp` for display), Hamming window | same |

## 2. What had to change, and why

| Item | Theirs | Ours | Why |
|---|---|---|---|
| **Condition** | DenseNet-121 trained to classify their 9 materials; its 8 × 8 × 1024 feature map (1/32 of 256 px) | frozen **DINOv2-S patch tokens** of the same augmented image (112 px → 8 × 8 tokens → pooled 4 × 4 × 384 = 1/32 of 128 px) | a 9-class (or our-training-material) classifier has no meaning for an unseen material; a generic pretrained feature map does the same job. It must be a *map*: InstanceNorm would erase a spatially constant vector. The strongest frozen encoder we have (chosen on validation, docs/10), so this favours B5 |
| Size | 256 × 256 (STFT 512 / hop 128 at 10 kHz, 3.24 s crops) | **128 × 128** (STFT 256 / hop 23 at 3 kHz: 128 bins 0–1488 Hz × 128 frames ≈ 0.98 s) | our clips are 1 s at 3 kHz; 256 px would need ~10 h GPU per run on our 6 GB laptop GPU |
| Value scaling | not in the code (data pre-made) | training-set 0.5–99.5 percentile → [−1, 1] | as B4 (docs/09) |
| Waveform | none in their code | Griffin-Lim, 32 iterations (Hamming, hop 23) | as B4. Round trip of a real vibration: **0.53 dB** raw LSD |
| Training length | 400 epochs × 1,800 batches (720 k iterations) | fixed budget (§3), checkpoint chosen on validation materials every 1,000 iterations | GPU time; choosing the checkpoint on validation favours B5 |
| Test-time input | one image (randomly augmented, also at test: a bug) | no augmentation; spectrogram **power averaged over 8 crops** of the material (fixed per recording) | averaging favours B5 under a spectral metric |
| Data pipeline | shuffle buffer 410 for 14,400 class-sorted pairs (batches mostly from one material) | properly random batches (material uniform, then vibration, then crop) | pipeline bug, not part of the method |
| Split | 8:1:1 within 9 seen materials | our unseen-material folds (+ seen split) | the point of re-running it |

## 3. Training budget

- Speed: ≈ 0.40 s per iteration (batch 8) on the RTX 4050 → their 720 k iterations would take ~80 h per run.
- Fold-0 check (validation only, 2026-12-17, `results/b5_cai/check.json`), validation raw LSD (spectrum, before Griffin-Lim):

  | Iteration | 1k | 2k | 3k | 4k | 5k | 6k |
  |---|---|---|---|---|---|---|
  | val raw LSD (dB) | 6.76 | **6.07** | 6.51 | 6.53 | 6.31 | 6.50 |

- Training losses keep falling (feature matching 0.48 → 0.38), but validation does not improve after 2,000 iterations:
  the GAN fits the training materials and does not transfer to new ones. The critic is unstable in the first 1,000
  iterations (gradient penalty ≈ 13), then settles.
- Fold-0 validation with the best checkpoint: **raw 6.05, shape 3.22, level bias −0.16 dB**. For comparison on the
  same fold: B1 global mean 6.46, B3 4.46, M2 4.17. That is barely better than the global mean, and optimistic,
  because the checkpoint was chosen on these same validation materials.
- **Budget fixed 2026-12-18 (Parth): 6,000 iterations**, validation every 1,000 (best at 2,000 on fold 0; more
  training does not help). The seen split has no validation set: it trains for the median best iteration of the
  five unseen folds.

## 4. Results (final run 2026-12-18)

Files: `results/b5_cai/` (`summary.json` with the training history, per-recording CSVs, `final_log.txt`),
`results/main_table.md`. Unseen = the 5 test folds (184 materials); LSD in dB, mean over materials, lower is better.

**Training**
- Best iteration per fold: 2k, 4k, 6k, 2k, 4k. Validation curves are flat and noisy (5.8–7.3 dB, no trend):
  the training losses fall, but validation does not improve after the first 1–2k iterations.
- Seen split: 4,000 iterations (the median). About 40–90 min per fit; total ≈ 5 h.

**Unseen materials (test)**

| Method | raw | shape | level err | level bias |
|---|---|---|---|---|
| B1 global mean | 6.82 | 3.03 | 6.20 | −0.92 |
| **B5 Cai (re-impl.)** | **6.13** (median 5.49) | 3.07 | 5.57 | **−2.40** |
| Ours, image only (I1) | 5.71 | 3.01 | 4.96 | −0.77 |
| Ours, audio + image (AI1) | 4.21 | 2.79 | 3.12 | −0.58 |

- Griffin-Lim costs nothing here: 6.13 from the waveform vs 6.14 from the spectrum.
- B5 beats the global mean on raw LSD (p = 0.002, exploratory) but **not on shape** (3.07 vs 3.03, p = 0.13).
  It learns a little about level and nothing transferable about spectral shape. It is also biased 2.4 dB too quiet.
- **Our image-only model beats B5:** 5.71 vs 6.13, p = 0.002 (exploratory); shape is not significantly different.
  It trains ≈ 14 k parameters per net on top of a frozen DINOv2-S, against B5's 170 M.

**Fusion vs prior work (docs/06 §3, Holm over the two)**
- AI1 vs B4 (Zhan, audio): 4.21 vs 4.43, **p_holm = 0.015**; shape 2.79 vs 2.92, p_holm = 1.4e-4.
- AI1 vs B5 (Cai, image): 4.21 vs 6.13, **p_holm = 1e-19**; shape p_holm = 4.6e-10.
- So audio + image beats the best single-modality prior work on both metrics.

**Seen split (test, 53 materials, descriptive):** B5 4.93 (shape 3.00) vs I1 5.19, image retrieval B2-I 3.96, AI1 3.49.
On materials it has seen, B5 does better than our image model, but it is still worse than simple retrieval.
It memorises; it does not generalise.

**Caveats a reviewer may raise**
- 6k iterations vs their 720k, and 128 px vs 256 px. Answer: validation stops improving after 1–2k iterations
  while the training loss keeps falling, so longer training fits the training materials better, not new ones.
- The condition is DINOv2 patch tokens instead of their 9-class DenseNet; the class version cannot work on unseen materials.
- Every change that we could choose was chosen in B5's favour (best checkpoint on validation, 8-crop averaging, our best encoder).
