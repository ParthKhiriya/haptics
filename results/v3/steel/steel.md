# Round 3: steel tip

Generated file. Nothing was chosen on steel data. S- = played with the sound as carrier, N- = exact spectrum with
noise, +K = averaged with the kernel model. Final model: **S-AI1m+K**; sound only: **S-M1+K**. Steel sound and vibration are not
aligned: spectrogram metrics compare the clips as stored, and the timing cannot be judged.

## unseen_material_5fold (184 materials)

| Method | raw LSD ↓ | shape LSD ↓ | spectrogram RMSE ↓ | spectrogram SSIM ↑ | fluctuation error ↓ |
|---|---|---|---|---|---|
| REF-ceiling | 3.36 | 2.30 | 0.299 | 0.432 | 0.75 |
| B1-global-mean | 7.80 | 3.93 | 0.459 | -0.030 | 1.48 |
| S-B1 | 7.73 | 3.80 | 0.380 | 0.055 | 0.96 |
| B4-zhan-weak | 6.31 | 3.25 | 0.309 | 0.259 | 1.20 |
| S-B4w | 6.19 | 3.16 | 0.335 | 0.228 | 0.98 |
| M1-steel | 5.95 | 3.31 | 0.419 | 0.106 | 1.40 |
| S-M1 | 5.85 | 3.15 | 0.332 | 0.228 | 0.97 |
| AI1m-steel | 5.52 | 3.06 | 0.415 | 0.126 | 1.40 |
| S-AI1m | 5.41 | 2.89 | 0.322 | 0.252 | 0.96 |
| S-K-sound | 5.82 | 3.11 | 0.332 | 0.200 | 0.98 |
| S-K | 5.57 | 2.93 | 0.326 | 0.211 | 0.98 |
| S-M1+K | 5.60 | 3.04 | 0.326 | 0.221 | 0.98 |
| S-AI1m+K | 5.29 | 2.84 | 0.319 | 0.239 | 0.97 |
| N-AI1m+K | 5.29 | 2.84 | 0.322 | 0.241 | 1.33 |
| REF-floor | 10.84 | 5.27 | 0.484 | 0.043 | 1.06 |

KID x 1000 (realism of the whole set, lower is better): REF-ceiling -0, B1-global-mean 121, S-B1 37, B4-zhan-weak 182, S-B4w 28, M1-steel 108, S-M1 30, AI1m-steel 107, S-AI1m 31, S-K-sound 32, S-K 32, S-M1+K 31, S-AI1m+K 32, N-AI1m+K 39, REF-floor -0

**Main question: final model against Zhan, raw LSD**

| Comparison | Metric | materials | first | second | difference [95 % CI] | p (Holm) |
|---|---|---|---|---|---|---|
| S-AI1m+K vs B4-zhan-weak | lsd_raw | 184 | 5.290 | 6.313 | -1.023 [-1.358, -0.686] | 1.3e-08 |
| S-AI1m+K vs S-B4w | lsd_raw | 184 | 5.290 | 6.194 | -0.904 [-1.232, -0.571] | 1.4e-07 |

Materials where ours is better: S-AI1m+K vs B4-zhan-weak: 126 of 184; S-AI1m+K vs S-B4w: 121 of 184; S-M1+K vs B4-zhan-weak: 116 of 184; S-M1+K vs S-B4w: 111 of 184

Without C3_S1_M21 (probably mislabelled):

| Comparison | Metric | materials | first | second | difference [95 % CI] | p (Holm) |
|---|---|---|---|---|---|---|
| S-AI1m+K vs B4-zhan-weak | lsd_raw | 183 | 5.280 | 6.294 | -1.015 [-1.349, -0.672] | 1.9e-08 |
| S-AI1m+K vs S-B4w | lsd_raw | 183 | 5.280 | 6.176 | -0.896 [-1.228, -0.555] | 2e-07 |

**Sound only against Zhan, raw LSD**

| Comparison | Metric | materials | first | second | difference [95 % CI] | p (Holm) |
|---|---|---|---|---|---|---|
| S-M1+K vs B4-zhan-weak | lsd_raw | 184 | 5.598 | 6.313 | -0.715 [-1.053, -0.376] | 9.9e-05 |
| S-M1+K vs S-B4w | lsd_raw | 184 | 5.598 | 6.194 | -0.596 [-0.931, -0.263] | 0.00089 |

**What each step adds, raw LSD**

| Comparison | Metric | materials | first | second | difference [95 % CI] | p (Holm) |
|---|---|---|---|---|---|---|
| S-AI1m vs AI1m-steel | lsd_raw | 184 | 5.410 | 5.521 | -0.111 [-0.126, -0.096] | 2.4e-23 |
| S-AI1m+K vs S-AI1m | lsd_raw | 184 | 5.290 | 5.410 | -0.120 [-0.273, +0.035] | 0.07 |

**Sound carrier against noise, same spectrum**

| Comparison | Metric | materials | first | second | difference [95 % CI] | p (Holm) |
|---|---|---|---|---|---|---|
| S-AI1m+K vs N-AI1m+K | env_sd_err | 184 | 0.971 | 1.331 | -0.361 [-0.438, -0.285] | 7.4e-17 |

**Secondary metrics (Holm within each metric)**

| Comparison | Metric | materials | first | second | difference [95 % CI] | p (Holm) |
|---|---|---|---|---|---|---|
| S-AI1m+K vs B4-zhan-weak | lsd_shape | 184 | 2.838 | 3.246 | -0.408 [-0.525, -0.292] | 1.8e-10 |
| S-AI1m+K vs S-B4w | lsd_shape | 184 | 2.838 | 3.156 | -0.318 [-0.435, -0.202] | 4.3e-07 |
| S-M1+K vs B4-zhan-weak | lsd_shape | 184 | 3.038 | 3.246 | -0.208 [-0.316, -0.098] | 7.2e-05 |
| S-M1+K vs S-B4w | lsd_shape | 184 | 3.038 | 3.156 | -0.118 [-0.228, -0.009] | 0.024 |
| S-AI1m+K vs B4-zhan-weak | lms_rmse_stored | 184 | 0.319 | 0.309 | +0.010 [+0.001, +0.019] | 0.0015 |
| S-AI1m+K vs S-B4w | lms_rmse_stored | 184 | 0.319 | 0.335 | -0.016 [-0.025, -0.007] | 0.0015 |
| S-M1+K vs B4-zhan-weak | lms_rmse_stored | 184 | 0.326 | 0.309 | +0.017 [+0.008, +0.026] | 1.1e-05 |
| S-M1+K vs S-B4w | lms_rmse_stored | 184 | 0.326 | 0.335 | -0.009 [-0.018, -0.000] | 0.12 |
| S-AI1m+K vs B4-zhan-weak | lms_ssim_stored | 184 | 0.239 | 0.259 | -0.020 [-0.065, +0.025] | 0.92 |
| S-AI1m+K vs S-B4w | lms_ssim_stored | 184 | 0.239 | 0.228 | +0.011 [-0.036, +0.059] | 1 |
| S-M1+K vs B4-zhan-weak | lms_ssim_stored | 184 | 0.221 | 0.259 | -0.038 [-0.086, +0.009] | 0.56 |
| S-M1+K vs S-B4w | lms_ssim_stored | 184 | 0.221 | 0.228 | -0.007 [-0.055, +0.040] | 1 |
| S-AI1m+K vs B4-zhan-weak | env_sd_err | 184 | 0.971 | 1.201 | -0.230 [-0.304, -0.157] | 5.4e-07 |
| S-AI1m+K vs S-B4w | env_sd_err | 184 | 0.971 | 0.976 | -0.005 [-0.023, +0.013] | 1 |
| S-M1+K vs B4-zhan-weak | env_sd_err | 184 | 0.977 | 1.201 | -0.224 [-0.299, -0.149] | 9e-07 |
| S-M1+K vs S-B4w | env_sd_err | 184 | 0.977 | 0.976 | +0.001 [-0.015, +0.017] | 1 |

## seen_material_heldout_piece (20 materials)

| Method | raw LSD ↓ | shape LSD ↓ | spectrogram RMSE ↓ | spectrogram SSIM ↑ | fluctuation error ↓ |
|---|---|---|---|---|---|
| REF-ceiling | 4.22 | 2.67 | 0.297 | 0.439 | 1.06 |
| B1-global-mean | 10.01 | 3.55 | 0.521 | -0.124 | 1.52 |
| S-B1 | 10.05 | 3.40 | 0.446 | 0.137 | 0.92 |
| B4-zhan-weak | 4.62 | 2.88 | 0.273 | 0.451 | 0.94 |
| S-B4w | 4.52 | 2.78 | 0.299 | 0.499 | 0.83 |
| M1-steel | 5.13 | 3.07 | 0.361 | 0.213 | 1.36 |
| S-M1 | 5.05 | 2.90 | 0.309 | 0.383 | 0.81 |
| AI1m-steel | 4.78 | 2.83 | 0.354 | 0.245 | 1.31 |
| S-AI1m | 4.71 | 2.67 | 0.302 | 0.390 | 0.79 |
| S-K-sound | 7.01 | 3.01 | 0.363 | 0.252 | 0.85 |
| S-K | 6.31 | 2.69 | 0.345 | 0.283 | 0.82 |
| S-M1+K | 5.62 | 2.80 | 0.327 | 0.337 | 0.82 |
| S-AI1m+K | 5.25 | 2.58 | 0.317 | 0.367 | 0.79 |
| N-AI1m+K | 5.25 | 2.58 | 0.321 | 0.359 | 1.28 |
| REF-floor | 11.20 | 4.93 | 0.482 | 0.084 | 1.05 |

KID x 1000 (realism of the whole set, lower is better): REF-ceiling -4, B1-global-mean 92, S-B1 37, B4-zhan-weak 216, S-B4w 23, M1-steel 58, S-M1 23, AI1m-steel 60, S-AI1m 21, S-K-sound 26, S-K 25, S-M1+K 22, S-AI1m+K 21, N-AI1m+K 31, REF-floor 7

**Main question: final model against Zhan, raw LSD**

| Comparison | Metric | materials | first | second | difference [95 % CI] | p (Holm) |
|---|---|---|---|---|---|---|
| S-AI1m+K vs B4-zhan-weak | lsd_raw | 20 | 5.247 | 4.622 | +0.625 [+0.028, +1.365] | 0.11 |
| S-AI1m+K vs S-B4w | lsd_raw | 20 | 5.247 | 4.522 | +0.725 [+0.141, +1.453] | 0.072 |

Materials where ours is better: S-AI1m+K vs B4-zhan-weak: 7 of 20; S-AI1m+K vs S-B4w: 6 of 20; S-M1+K vs B4-zhan-weak: 5 of 20; S-M1+K vs S-B4w: 5 of 20

Without C3_S1_M21 (probably mislabelled):

| Comparison | Metric | materials | first | second | difference [95 % CI] | p (Holm) |
|---|---|---|---|---|---|---|
| S-AI1m+K vs B4-zhan-weak | lsd_raw | 20 | 5.247 | 4.622 | +0.625 [+0.028, +1.365] | 0.11 |
| S-AI1m+K vs S-B4w | lsd_raw | 20 | 5.247 | 4.522 | +0.725 [+0.141, +1.453] | 0.072 |

**Sound only against Zhan, raw LSD**

| Comparison | Metric | materials | first | second | difference [95 % CI] | p (Holm) |
|---|---|---|---|---|---|---|
| S-M1+K vs B4-zhan-weak | lsd_raw | 20 | 5.621 | 4.622 | +1.000 [+0.402, +1.676] | 0.0049 |
| S-M1+K vs S-B4w | lsd_raw | 20 | 5.621 | 4.522 | +1.099 [+0.535, +1.737] | 0.002 |

**What each step adds, raw LSD**

| Comparison | Metric | materials | first | second | difference [95 % CI] | p (Holm) |
|---|---|---|---|---|---|---|
| S-AI1m vs AI1m-steel | lsd_raw | 20 | 4.712 | 4.779 | -0.067 [-0.135, +0.004] | 0.17 |
| S-AI1m+K vs S-AI1m | lsd_raw | 20 | 5.247 | 4.712 | +0.535 [+0.049, +1.052] | 0.18 |

**Sound carrier against noise, same spectrum**

| Comparison | Metric | materials | first | second | difference [95 % CI] | p (Holm) |
|---|---|---|---|---|---|---|
| S-AI1m+K vs N-AI1m+K | env_sd_err | 20 | 0.794 | 1.278 | -0.483 [-0.885, -0.083] | 0.017 |

**Secondary metrics (Holm within each metric)**

| Comparison | Metric | materials | first | second | difference [95 % CI] | p (Holm) |
|---|---|---|---|---|---|---|
| S-AI1m+K vs B4-zhan-weak | lsd_shape | 20 | 2.577 | 2.880 | -0.304 [-0.548, -0.045] | 0.054 |
| S-AI1m+K vs S-B4w | lsd_shape | 20 | 2.577 | 2.785 | -0.208 [-0.431, +0.032] | 0.16 |
| S-M1+K vs B4-zhan-weak | lsd_shape | 20 | 2.796 | 2.880 | -0.084 [-0.337, +0.180] | 1 |
| S-M1+K vs S-B4w | lsd_shape | 20 | 2.796 | 2.785 | +0.012 [-0.222, +0.258] | 1 |
| S-AI1m+K vs B4-zhan-weak | lms_rmse_stored | 20 | 0.317 | 0.273 | +0.044 [+0.031, +0.058] | 2.9e-05 |
| S-AI1m+K vs S-B4w | lms_rmse_stored | 20 | 0.317 | 0.299 | +0.018 [+0.006, +0.030] | 0.0083 |
| S-M1+K vs B4-zhan-weak | lms_rmse_stored | 20 | 0.327 | 0.273 | +0.054 [+0.044, +0.065] | 7.6e-06 |
| S-M1+K vs S-B4w | lms_rmse_stored | 20 | 0.327 | 0.299 | +0.028 [+0.014, +0.044] | 0.0026 |
| S-AI1m+K vs B4-zhan-weak | lms_ssim_stored | 20 | 0.367 | 0.451 | -0.084 [-0.191, +0.029] | 0.022 |
| S-AI1m+K vs S-B4w | lms_ssim_stored | 20 | 0.367 | 0.499 | -0.131 [-0.264, -0.029] | 0.022 |
| S-M1+K vs B4-zhan-weak | lms_ssim_stored | 20 | 0.337 | 0.451 | -0.115 [-0.211, -0.018] | 0.022 |
| S-M1+K vs S-B4w | lms_ssim_stored | 20 | 0.337 | 0.499 | -0.162 [-0.269, -0.070] | 0.0057 |
| S-AI1m+K vs B4-zhan-weak | env_sd_err | 20 | 0.794 | 0.943 | -0.148 [-0.448, +0.156] | 1 |
| S-AI1m+K vs S-B4w | env_sd_err | 20 | 0.794 | 0.833 | -0.039 [-0.088, +0.011] | 0.42 |
| S-M1+K vs B4-zhan-weak | env_sd_err | 20 | 0.825 | 0.943 | -0.118 [-0.401, +0.173] | 1 |
| S-M1+K vs S-B4w | env_sd_err | 20 | 0.825 | 0.833 | -0.008 [-0.051, +0.037] | 1 |

