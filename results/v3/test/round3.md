# Round 3: test run

Generated file. Post hoc: S1-S3 do not change. S- = played with the sound as carrier, N- = exact spectrum with noise,
+K = averaged with the kernel model. Final model: **S-AI1+K**; sound only: **S-M2+K**.

## Unseen materials (184, 5 folds)

| Method | raw LSD ↓ | shape LSD ↓ | spectrogram RMSE ↓ | spectrogram SSIM ↑ | correlation over time ↑ | fluctuation error ↓ |
|---|---|---|---|---|---|---|
| REF-ceiling | 3.99 | 2.60 | 0.312 | 0.447 | 0.02 | 1.03 |
| S-B1 | 6.75 | 2.86 | 0.324 | 0.219 | 0.56 | 0.87 |
| B4-zhan | 4.44 | 2.90 | 0.265 | 0.514 | 0.47 | 0.76 |
| S-B4 | 4.32 | 2.77 | 0.261 | 0.509 | 0.57 | 0.86 |
| M2-cnn-segments-paired | 4.34 | 2.73 | 0.352 | 0.240 | 0.01 | 1.41 |
| S-M2 | 4.21 | 2.55 | 0.261 | 0.505 | 0.57 | 0.86 |
| AI1-cnn-audio+image | 4.21 | 2.79 | 0.349 | 0.250 | 0.01 | 1.41 |
| S-AI1 | 4.09 | 2.61 | 0.258 | 0.516 | 0.57 | 0.86 |
| S-K-sound | 4.19 | 2.55 | 0.261 | 0.484 | 0.57 | 0.85 |
| S-K | 4.02 | 2.54 | 0.257 | 0.506 | 0.57 | 0.86 |
| S-M2+K | 4.08 | 2.49 | 0.258 | 0.502 | 0.57 | 0.85 |
| S-AI1+K | 3.94 | 2.52 | 0.255 | 0.522 | 0.57 | 0.86 |
| N-AI1+K | 3.94 | 2.52 | 0.301 | 0.444 | 0.01 | 1.37 |

KID x 1000 (realism of the whole set, lower is better): REF-ceiling -0, S-B1 25, B4-zhan 91, S-B4 20, M2-cnn-segments-paired 85, S-M2 23, AI1-cnn-audio+image 84, S-AI1 23, S-K-sound 23, S-K 23, S-M2+K 23, S-AI1+K 23, N-AI1+K 41

## Main question: final model against Zhan, raw LSD

| Comparison | Metric | materials | first | second | difference [95 % CI] | p (Holm) |
|---|---|---|---|---|---|---|
| S-AI1+K vs B4-zhan | lsd_raw | 184 | 3.942 | 4.442 | -0.500 [-0.666, -0.339] | 5.6e-08 |
| S-AI1+K vs S-B4 | lsd_raw | 184 | 3.942 | 4.322 | -0.379 [-0.542, -0.223] | 3.3e-05 |

Without C3_S1_M21 (probably mislabelled):

| Comparison | Metric | materials | first | second | difference [95 % CI] | p (Holm) |
|---|---|---|---|---|---|---|
| S-AI1+K vs B4-zhan | lsd_raw | 183 | 3.874 | 4.351 | -0.477 [-0.635, -0.319] | 9e-08 |
| S-AI1+K vs S-B4 | lsd_raw | 183 | 3.874 | 4.231 | -0.356 [-0.512, -0.202] | 4.9e-05 |

## Like for like: sound only against Zhan, raw LSD

| Comparison | Metric | materials | first | second | difference [95 % CI] | p (Holm) |
|---|---|---|---|---|---|---|
| S-M2+K vs B4-zhan | lsd_raw | 184 | 4.082 | 4.442 | -0.360 [-0.516, -0.204] | 2e-06 |
| S-M2+K vs S-B4 | lsd_raw | 184 | 4.082 | 4.322 | -0.240 [-0.390, -0.089] | 0.00037 |

## What each step adds (raw LSD)

| Comparison | Metric | materials | first | second | difference [95 % CI] | p (Holm) |
|---|---|---|---|---|---|---|
| S-AI1 vs AI1-cnn-audio+image | lsd_raw | 184 | 4.089 | 4.215 | -0.125 [-0.140, -0.112] | 6.1e-28 |
| S-AI1+K vs S-AI1 | lsd_raw | 184 | 3.942 | 4.089 | -0.147 [-0.220, -0.076] | 4.5e-05 |

## Secondary metrics (Holm within each metric)

| Comparison | Metric | materials | first | second | difference [95 % CI] | p (Holm) |
|---|---|---|---|---|---|---|
| S-AI1+K vs B4-zhan | lsd_shape | 184 | 2.516 | 2.901 | -0.384 [-0.453, -0.314] | 1.2e-20 |
| S-AI1+K vs S-B4 | lsd_shape | 184 | 2.516 | 2.770 | -0.253 [-0.320, -0.184] | 8.5e-14 |
| S-M2+K vs B4-zhan | lsd_shape | 184 | 2.490 | 2.901 | -0.411 [-0.479, -0.342] | 3.3e-24 |
| S-M2+K vs S-B4 | lsd_shape | 184 | 2.490 | 2.770 | -0.280 [-0.346, -0.212] | 2e-17 |
| S-AI1+K vs B4-zhan | lms_rmse | 180 | 0.255 | 0.265 | -0.011 [-0.016, -0.006] | 2.5e-05 |
| S-AI1+K vs S-B4 | lms_rmse | 180 | 0.255 | 0.261 | -0.006 [-0.010, -0.002] | 0.0023 |
| S-M2+K vs B4-zhan | lms_rmse | 180 | 0.258 | 0.265 | -0.007 [-0.012, -0.003] | 0.0023 |
| S-M2+K vs S-B4 | lms_rmse | 180 | 0.258 | 0.261 | -0.002 [-0.006, +0.001] | 0.028 |
| S-AI1+K vs B4-zhan | lms_ssim | 180 | 0.522 | 0.514 | +0.008 [-0.027, +0.043] | 1 |
| S-AI1+K vs S-B4 | lms_ssim | 180 | 0.522 | 0.509 | +0.013 [-0.022, +0.049] | 1 |
| S-M2+K vs B4-zhan | lms_ssim | 180 | 0.502 | 0.514 | -0.012 [-0.050, +0.025] | 1 |
| S-M2+K vs S-B4 | lms_ssim | 180 | 0.502 | 0.509 | -0.007 [-0.046, +0.032] | 1 |
| S-AI1+K vs B4-zhan | env_r | 180 | 0.572 | 0.469 | +0.103 [+0.088, +0.118] | 7.2e-23 |
| S-AI1+K vs S-B4 | env_r | 180 | 0.572 | 0.572 | +0.000 [-0.004, +0.004] | 1 |
| S-M2+K vs B4-zhan | env_r | 180 | 0.572 | 0.469 | +0.103 [+0.087, +0.118] | 7.2e-23 |
| S-M2+K vs S-B4 | env_r | 180 | 0.572 | 0.572 | +0.000 [-0.004, +0.004] | 1 |
| S-AI1+K vs B4-zhan | env_sd_err | 184 | 0.856 | 0.759 | +0.097 [+0.047, +0.148] | 1e-05 |
| S-AI1+K vs S-B4 | env_sd_err | 184 | 0.856 | 0.858 | -0.001 [-0.010, +0.007] | 0.71 |
| S-M2+K vs B4-zhan | env_sd_err | 184 | 0.855 | 0.759 | +0.095 [+0.045, +0.146] | 1.1e-05 |
| S-M2+K vs S-B4 | env_sd_err | 184 | 0.855 | 0.858 | -0.003 [-0.011, +0.005] | 0.71 |

## Seen materials (53)

| Method | raw LSD ↓ | shape LSD ↓ | spectrogram RMSE ↓ | spectrogram SSIM ↑ | correlation over time ↑ | fluctuation error ↓ |
|---|---|---|---|---|---|---|
| REF-ceiling | 3.80 | 2.56 | 0.296 | 0.490 | 0.04 | 0.97 |
| S-B1 | 6.32 | 2.82 | 0.312 | 0.409 | 0.49 | 0.90 |
| B4-zhan | 4.17 | 3.14 | 0.251 | 0.586 | 0.44 | 0.76 |
| S-B4 | 4.29 | 3.33 | 0.266 | 0.570 | 0.50 | 0.88 |
| M2-cnn-segments-paired | 3.68 | 2.58 | 0.336 | 0.197 | 0.00 | 1.32 |
| S-M2 | 3.58 | 2.39 | 0.256 | 0.537 | 0.51 | 0.88 |
| AI1-cnn-audio+image | 3.49 | 2.46 | 0.332 | 0.204 | 0.00 | 1.33 |
| S-AI1 | 3.39 | 2.26 | 0.251 | 0.562 | 0.52 | 0.88 |
| S-K-sound | 3.97 | 2.45 | 0.257 | 0.530 | 0.50 | 0.92 |
| S-K | 3.81 | 2.38 | 0.253 | 0.575 | 0.50 | 0.92 |
| S-M2+K | 3.59 | 2.35 | 0.251 | 0.574 | 0.51 | 0.90 |
| S-AI1+K | 3.47 | 2.25 | 0.249 | 0.591 | 0.51 | 0.90 |
| N-AI1+K | 3.47 | 2.25 | 0.289 | 0.483 | 0.01 | 1.30 |

| Comparison | Metric | materials | first | second | difference [95 % CI] | p (Holm) |
|---|---|---|---|---|---|---|
| S-AI1+K vs B4-zhan | lsd_raw | 53 | 3.472 | 4.168 | -0.696 [-1.011, -0.383] | 0.00015 |
| S-AI1+K vs S-B4 | lsd_raw | 53 | 3.472 | 4.287 | -0.815 [-1.121, -0.517] | 3.3e-05 |

