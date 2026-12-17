# 09 — B4: re-implementation of Zhan et al. 2024 (Day 4)

*2026-12-17. Short version. Code: `src/haptics/models/zhan.py`, run: `scripts/run_b4_zhan.py`.*

Paper: Zhan, Sun, Wang, Nai, "Method for Audio-to-Tactile Cross-Modality Generation Based on Residual
U-Net", *IEEE Trans. Instrum. Meas.* 73:2500414, 2024. No public code; re-implemented from the text and
Tables I–II (read from the rendered page, not from a summary).

## 1. What is kept exactly as in the paper

| Item | Paper | Ours |
|---|---|---|
| Input / output | log-amplitude mel spectrogram (LMS) of sound → LMS of vibration, same size | same |
| Network (Table I) | 7×7 conv 64 → 2 × [3×3 stride 2, 128 / 256] → **9 residual blocks** (3×3, 256) → 2 × [3×3 transposed stride 2, 128 / 64] → 7×7 conv 1, tanh | same |
| Normalisation layers | InstanceNorm + ReLU | same |
| Residual block | "two convolutional layers … followed by another convolutional layer", skip connection | 3 convs (IN, ReLU) + skip |
| Global residual (Eq. 2) | F(y) = y + H(y) | same |
| Data scaling | LMS mapped to [−1, 1] | same, with **dataset-level** constants (see §2) |
| Loss | L2 on the LMS | same |
| Optimiser (Table II) | Adam, lr 2e-4, β = (0.5, 0.999), batch 5, Xavier init | same |
| Schedule | 50 epochs, linear decay to 0 after epoch 25; no early stopping | same |
| Augmentation | random crops of each aligned pair + frequency masking of the audio | same idea (§2) |
| Waveform | inverse mel + phase reconstruction (Griffin-Lim) | `librosa` mel_to_stft (NNLS) + Griffin-Lim, 32 iterations |
| Alignment | each sound–vibration pair aligned (CCA on MFCCs) | our per-instance lag (docs/04); only **coupled** recordings (769) |

## 2. What had to change, and why

| Item | Paper | Ours | Why |
|---|---|---|---|
| Clip length | 3 s crops of 7 s recordings | 0.6 s random crops of the ≈ 0.64–0.96 s aligned overlap; test on the full 1 s | our recordings are 1 s |
| Sample rates | sound 44.1 kHz, vibration 10 kHz | sound 44.1 kHz, vibration 3 kHz | the dataset |
| LMS size | 256 × 256 | **128 mel × 100 frames/s** for both (10 ms hop: sound n_fft 2048 / hop 441, vibration n_fft 256 / hop 30) | 256 mel bands do not fit a 3 kHz, 256-point STFT; 128 is the most that inverts cleanly |
| Scaling constants | "signals mapped to [−1, 1]" (unclear if per signal) | one dB range per modality from the training set (0.5th–99.5th percentile) | per-signal scaling would delete the vibration level, which is most of the material information; this is the reading most favourable to B4 |
| Weight decay λ (Eq. 3) | not given | 0 | unknown value |
| Adam β1 | text 0.9, Table II 0.5 | 0.5 | Table II is the hyperparameter table; also the CycleGAN default the network comes from |
| Split | random 8:1:1 over crops (leaks) | our unseen-material folds | the point of re-running it |

Round trip of a **real** vibration through our LMS + Griffin-Lim: 0.91 dB LSD (0.06 dB from the mel step).
Our own shaped-noise synthesis costs 1.07 dB, so B4 is not handicapped by its representation.
A diagnostic column also scores B4's predicted spectrum *without* Griffin-Lim.

## 3. Results (final run, 2026-12-17)

Unseen materials (5 folds, 184 materials, test), raw LSD in dB; `results/b4_zhan/`, `results/s1_audio.md`.

| Method | LSD raw mean (median) | LSD shape | level err / bias | closed gap ceiling / oracle |
|---|---|---|---|---|
| B3 k-NN spectrum | 4.95 (4.53) | 2.94 | 4.13 / — | 82 % / 60 % |
| **B4 Zhan** | **4.43 (3.93)** | 2.92 | 3.30 / −1.45 | 92 % / 77 % |
| **M2 ours** | **4.34 (4.09)** | **2.73** | 3.30 / −0.65 | 93 % / 80 % |

- B4 without Griffin-Lim (spectrum only): 4.31. Phase reconstruction costs B4 only ≈ 0.1 dB.
- B4 training: ≈ 20 min per fold on the RTX 4050; loss 0.114 → 0.020; no sign of divergence.
- Seen split (53 materials, held-out piece): B4 3.89, M2 3.68 (M2 better on 33/53, p = 0.24, exploratory).

**M2 vs B4 (S1 comparison, Wilcoxon over 184 materials, Holm over five):**
- raw LSD: 4.34 vs 4.43, **p_holm = 0.074, r = −0.15 → not significant**. M2 is better on 99/184 materials.
- shape LSD: 2.73 vs 2.92, **p_holm = 1.2e-7 → M2 significantly better** (secondary metric).
- B4 has the better median (3.93 vs 4.09). M2 has fewer bad failures, so its mean is lower.
- Size: B4 has 16.7 M parameters; M2 has 0.22 M per net (1.1 M for the 5-net ensemble).

**Plain reading:**
- Our faithful re-run of the strongest published method is about as good as our model on the main metric.
- Both are far better than retrieval (B2) and the neighbour average (B3).
- Both have the same level error (3.30 dB). The level, not the shape, is what both still get wrong.
- M2 wins clearly on spectral shape, with ~15× fewer parameters.
- B4 is biased low (−1.45 dB): it predicts weaker vibration than the real one.

## 4. Ideas to improve M2 later (buffer days only, all post hoc)

Decided 2026-12-17: finish Days 5–7 first. Any of these is selected on validation, labelled post hoc,
reported next to the frozen M2, and must be done **before** the experiment stimuli are generated.
- Average the M2 and B4 spectra (both miss the level in the same way, but their errors may differ).
- A level-focused loss term (both models' level error is 3.30 dB, the largest remaining part).
- Longer audio context (M2's receptive field is about ±70 ms).
