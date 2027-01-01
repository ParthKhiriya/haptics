# Round 3: final exam on 15 untouched materials

Generated file. Trained on the 184, scored once on 71 recordings of 15 new materials. Final model: **S-AI1+K**.

| Method | raw LSD ↓ | shape LSD ↓ | spectrogram RMSE ↓ | spectrogram SSIM ↑ | correlation over time ↑ | fluctuation error ↓ |
|---|---|---|---|---|---|---|
| REF-ceiling | 3.55 | 2.82 | 0.293 | 0.561 | 0.00 | 0.88 |
| S-B1 | 6.43 | 2.87 | 0.293 | 0.244 | 0.57 | 0.63 |
| B4-zhan | 4.45 | 2.91 | 0.258 | 0.461 | 0.47 | 0.54 |
| S-B4 | 4.31 | 2.79 | 0.250 | 0.467 | 0.58 | 0.60 |
| N-M2 | 3.72 | 2.44 | 0.293 | 0.425 | 0.03 | 1.12 |
| S-M2 | 3.72 | 2.43 | 0.240 | 0.509 | 0.58 | 0.60 |
| N-AI1 | 3.83 | 2.51 | 0.290 | 0.397 | 0.02 | 1.14 |
| S-AI1 | 3.83 | 2.50 | 0.238 | 0.476 | 0.58 | 0.61 |
| S-K-sound | 4.03 | 2.51 | 0.243 | 0.498 | 0.59 | 0.61 |
| S-K | 3.81 | 2.45 | 0.243 | 0.485 | 0.59 | 0.61 |
| S-M2+K | 3.74 | 2.40 | 0.238 | 0.503 | 0.59 | 0.61 |
| S-AI1+K | 3.71 | 2.43 | 0.239 | 0.484 | 0.59 | 0.61 |
| N-AI1+K | 3.71 | 2.43 | 0.290 | 0.395 | 0.03 | 1.14 |

## Final model against Zhan, raw LSD

| Comparison | Metric | materials | first | second | difference [95 % CI] | p (Holm) |
|---|---|---|---|---|---|---|
| S-AI1+K vs B4-zhan | lsd_raw | 15 | 3.714 | 4.451 | -0.738 [-1.335, -0.131] | 0.11 |
| S-AI1+K vs S-B4 | lsd_raw | 15 | 3.714 | 4.310 | -0.596 [-1.187, -0.007] | 0.14 |

## Sound only against Zhan, raw LSD

| Comparison | Metric | materials | first | second | difference [95 % CI] | p (Holm) |
|---|---|---|---|---|---|---|
| S-M2+K vs B4-zhan | lsd_raw | 15 | 3.742 | 4.451 | -0.710 [-1.289, -0.128] | 0.15 |
| S-M2+K vs S-B4 | lsd_raw | 15 | 3.742 | 4.310 | -0.568 [-1.129, -0.007] | 0.15 |

## Secondary (Holm within each metric)

| Comparison | Metric | materials | first | second | difference [95 % CI] | p (Holm) |
|---|---|---|---|---|---|---|
| S-AI1+K vs B4-zhan | lms_rmse | 14 | 0.239 | 0.258 | -0.019 [-0.034, -0.004] | 0.071 |
| S-AI1+K vs S-B4 | lms_rmse | 14 | 0.239 | 0.250 | -0.011 [-0.024, +0.000] | 0.091 |
| S-AI1+K vs B4-zhan | lms_ssim | 14 | 0.484 | 0.461 | +0.022 [-0.023, +0.063] | 0.43 |
| S-AI1+K vs S-B4 | lms_ssim | 14 | 0.484 | 0.467 | +0.017 [-0.025, +0.056] | 0.43 |
| S-AI1+K vs B4-zhan | env_r | 14 | 0.586 | 0.475 | +0.111 [+0.051, +0.180] | 0.0024 |
| S-AI1+K vs S-B4 | env_r | 14 | 0.586 | 0.576 | +0.009 [-0.002, +0.022] | 0.27 |

## Per material, raw LSD

| Material | S-AI1+K | B4-zhan | S-B4 | S-AI1 |
|---|---|---|---|---|
| PS (C3_S1_M04) | 5.25 | 6.39 | 6.27 | 5.19 |
| ABS (C3_S1_M06) | 4.13 | 5.75 | 5.50 | 3.67 |
| PVC U (C3_S1_M07) | 3.65 | 3.19 | 3.15 | 4.25 |
| PVC P (C3_S1_M08) | 4.60 | 4.99 | 4.80 | 4.17 |
| PET (C3_S1_M13) | 3.51 | 2.24 | 2.16 | 4.93 |
| PLA (C3_S1_M14) | 4.58 | 7.33 | 7.21 | 4.80 |
| PF (C3_S2_M01) | 2.50 | 3.15 | 3.01 | 2.47 |
| ETFE (C3_S5_M01) | 3.87 | 5.05 | 4.89 | 3.66 |
| PE/PP (C3_S5_M03) | 5.33 | 7.80 | 7.53 | 5.64 |
| stoneware coarse (C4_S2_M01) | 2.45 | 2.43 | 2.24 | 2.52 |
| stoneware fine (C4_S2_M02) | 3.65 | 3.63 | 3.38 | 3.75 |
| porcellaine (C4_S2_M03) | 4.54 | 3.42 | 3.43 | 4.91 |
| gabbro (C6_S1_M04) | 2.38 | 3.56 | 3.47 | 2.32 |
| rhyolite (C6_S1_M05) | 2.19 | 4.36 | 4.33 | 2.16 |
| rubblestone (C6_S2_M04) | 3.08 | 3.48 | 3.29 | 2.94 |
