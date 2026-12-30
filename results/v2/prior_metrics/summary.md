# Prior-work metrics, bare finger

Generated file. Mean over materials; ↑ higher is better, ↓ lower is better. Every number that was fixed in advance is shown, whichever method wins. These metrics are secondary: raw LSD stays the primary metric.

Paired metrics undo the sound–vibration cutting offset and use the overlap, on recordings with a known offset.

## unseen_material_5fold

### Zhan 2024 metrics and haptic quality indices

| Method | LSD raw (dB, frozen) ↓ | LMS RMSE ↓ | LMS MAE ↓ | LMS SSIM (global, Zhan) ↑ | LMS SSIM (7x7 window) ↑ | waveform RMSE ↓ | waveform MAE ↓ | waveform SSIM (global, Zhan) ↑ | ST-SIM ↑ | SPQI ↑ | envelope SD error (dB) ↓ | envelope correlation ↑ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| REF-ceiling | 3.99 | 0.312 | 0.243 | 0.447 | 0.079 | 0.154 | 0.117 | 0.287 | 0.058 | 0.018 | 1.03 | 0.021 |
| B0-freqshift | 23.38 | 0.658 | 0.569 | 0.120 | 0.058 | 0.161 | 0.120 | 0.289 | 0.073 | 0.009 | 1.27 | 0.489 |
| B1-global-mean | 6.82 | 0.393 | 0.325 | 0.096 | 0.023 | 0.136 | 0.105 | 0.250 | 0.036 | 0.010 | 1.43 | 0.006 |
| B2-A-logmel | 6.06 | 0.352 | 0.279 | 0.316 | 0.050 | 0.158 | 0.121 | 0.288 | 0.043 | 0.012 | 1.03 | 0.011 |
| B2-I-resnet50 | 7.91 | 0.394 | 0.318 | 0.194 | 0.040 | 0.175 | 0.134 | 0.242 | 0.041 | 0.010 | 1.23 | -0.000 |
| B2-AI-logmel+resnet50 | 6.32 | 0.354 | 0.281 | 0.337 | 0.049 | 0.155 | 0.119 | 0.290 | 0.045 | 0.011 | 1.11 | 0.006 |
| B3-spectrum-logmel-k20 | 4.95 | 0.351 | 0.281 | 0.258 | 0.039 | 0.139 | 0.108 | 0.315 | 0.037 | 0.012 | 1.42 | 0.007 |
| B4-zhan | 4.44 | 0.265 | 0.210 | 0.514 | 0.098 | 0.139 | 0.106 | 0.305 | 0.044 | 0.014 | 0.76 | 0.469 |
| B5-cai | 6.20 | 0.302 | 0.242 | 0.309 | 0.069 | 0.135 | 0.104 | 0.282 | 0.042 | 0.012 | 1.60 | 0.001 |
| M2-cnn-segments-paired | 4.34 | 0.352 | 0.282 | 0.240 | 0.039 | 0.145 | 0.112 | 0.296 | 0.037 | 0.010 | 1.41 | 0.006 |
| I1-cnn-image | 5.71 | 0.370 | 0.301 | 0.207 | 0.031 | 0.139 | 0.107 | 0.277 | 0.036 | 0.010 | 1.42 | 0.006 |
| AI1-cnn-audio+image | 4.21 | 0.349 | 0.279 | 0.250 | 0.040 | 0.145 | 0.112 | 0.297 | 0.037 | 0.010 | 1.41 | 0.006 |
| TV-frames-M2 | 4.38 | 0.341 | 0.271 | 0.314 | 0.047 | 0.143 | 0.108 | 0.304 | 0.042 | 0.012 | 0.85 | 0.334 |
| TV-frames-AI1 | 4.24 | 0.338 | 0.268 | 0.319 | 0.048 | 0.143 | 0.109 | 0.303 | 0.042 | 0.012 | 0.80 | 0.344 |
| REF-floor | 9.32 | 0.433 | 0.353 | 0.103 | 0.029 | 0.166 | 0.125 | 0.230 | 0.041 | 0.011 | 1.39 | -0.008 |

### Cai 2021 metrics

Classifier trained on real recordings; clips of materials without a second independent recording are left out.

| Method | top-1 ↑ | top-5 ↑ | 8 categories, balanced ↑ | FID ↓ | KID x1000 [95 % CI] ↓ |
|---|---|---|---|---|---|
| REF-self | 59.5 % | 84.6 % | 49.0 % | n/a | n/a |
| REF-ceiling | 60.7 % | 85.3 % | 53.0 % | 3.0 | -0.20 [-0.28, -0.12] |
| B0-freqshift | 0.9 % | 4.1 % | 12.6 % | 179.8 | 206.04 [198.12, 213.96] |
| B1-global-mean | 0.6 % | 3.3 % | 12.5 % | 89.8 | 92.23 [85.04, 99.42] |
| B2-A-logmel | 2.0 % | 10.7 % | 34.9 % | 8.9 | 0.65 [-0.06, 1.36] |
| B2-I-resnet50 | 0.0 % | 4.6 % | 40.8 % | 24.8 | 1.92 [0.30, 3.54] |
| B2-AI-logmel+resnet50 | 1.7 % | 11.2 % | 32.8 % | 10.6 | 0.96 [-0.31, 2.23] |
| B3-spectrum-logmel-k20 | 0.7 % | 4.1 % | 12.2 % | 82.9 | 84.89 [78.07, 91.70] |
| B4-zhan | 4.0 % | 9.9 % | 16.7 % | 84.3 | 91.16 [86.50, 95.81] |
| B5-cai | 0.9 % | 3.4 % | 9.2 % | 224.5 | 290.54 [286.21, 294.87] |
| M2-cnn-segments-paired | 1.0 % | 5.9 % | 11.1 % | 82.8 | 84.77 [78.13, 91.41] |
| I1-cnn-image | 0.7 % | 3.8 % | 12.5 % | 87.2 | 89.63 [82.04, 97.21] |
| AI1-cnn-audio+image | 0.7 % | 6.4 % | 14.3 % | 82.5 | 84.45 [77.57, 91.33] |
| TV-frames-M2 | 1.0 % | 7.2 % | 11.6 % | 46.6 | 36.53 [33.02, 40.05] |
| TV-frames-AI1 | 0.6 % | 7.4 % | 13.4 % | 44.7 | 34.80 [32.12, 37.48] |
| REF-floor | 0.3 % | 2.7 % | 14.2 % | 4.0 | -0.22 [-0.36, -0.08] |

### Can each metric judge fidelity on this data?

A useful metric must rank another real recording of the same material (ceiling) above a recording of a wrong material (floor), ideally with the global mean B1 in between (p < 0.05, Wilcoxon over materials).

| Metric | ceiling | B1 | floor | right beats wrong material | full order |
|---|---|---|---|---|---|
| LSD raw (dB, frozen) | 3.989 | 6.822 | 9.322 | yes | yes |
| LMS RMSE | 0.312 | 0.393 | 0.433 | yes | yes |
| LMS MAE | 0.243 | 0.325 | 0.353 | yes | yes |
| LMS SSIM (global, Zhan) | 0.447 | 0.096 | 0.103 | yes | no |
| LMS SSIM (7x7 window) | 0.079 | 0.023 | 0.029 | yes | no |
| waveform RMSE | 0.154 | 0.136 | 0.166 | yes | no |
| waveform MAE | 0.117 | 0.105 | 0.125 | yes | no |
| waveform SSIM (global, Zhan) | 0.287 | 0.250 | 0.230 | yes | yes |
| ST-SIM | 0.058 | 0.036 | 0.041 | yes | no |
| SPQI | 0.018 | 0.010 | 0.011 | yes | no |
| envelope SD error (dB) | 1.031 | 1.429 | 1.392 | yes | no |
| envelope correlation | 0.021 | 0.006 | -0.008 | **no** | no |
| classifier top-1 (material) | 0.607 | 0.006 | 0.003 | yes | no |
| classifier top-5 (material) | 0.853 | 0.033 | 0.027 | yes | yes |

### Ours vs prior work (Wilcoxon over materials, Holm within each metric)

| Metric | Ours | Prior | ours | prior | p (Holm) | better |
|---|---|---|---|---|---|---|
| LSD raw (dB, frozen) | M2-cnn-segments-paired | B4-zhan | 4.339 | 4.442 | 0.058 | n.s. |
| LSD raw (dB, frozen) | M2-cnn-segments-paired | B5-cai | 4.339 | 6.197 | 7.1e-17 | ours |
| LSD raw (dB, frozen) | AI1-cnn-audio+image | B4-zhan | 4.215 | 4.442 | 0.034 | ours |
| LSD raw (dB, frozen) | AI1-cnn-audio+image | B5-cai | 4.215 | 6.197 | 2.3e-20 | ours |
| LMS RMSE | M2-cnn-segments-paired | B4-zhan | 0.352 | 0.265 | 7.9e-30 | prior |
| LMS RMSE | M2-cnn-segments-paired | B5-cai | 0.352 | 0.302 | 9.4e-16 | prior |
| LMS RMSE | AI1-cnn-audio+image | B4-zhan | 0.349 | 0.265 | 1.7e-29 | prior |
| LMS RMSE | AI1-cnn-audio+image | B5-cai | 0.349 | 0.302 | 9.4e-16 | prior |
| LMS MAE | M2-cnn-segments-paired | B4-zhan | 0.282 | 0.210 | 1.7e-29 | prior |
| LMS MAE | M2-cnn-segments-paired | B5-cai | 0.282 | 0.242 | 4.6e-14 | prior |
| LMS MAE | AI1-cnn-audio+image | B4-zhan | 0.279 | 0.210 | 2.6e-29 | prior |
| LMS MAE | AI1-cnn-audio+image | B5-cai | 0.279 | 0.242 | 4.6e-14 | prior |
| LMS SSIM (global, Zhan) | M2-cnn-segments-paired | B4-zhan | 0.240 | 0.514 | 1.2e-20 | prior |
| LMS SSIM (global, Zhan) | M2-cnn-segments-paired | B5-cai | 0.240 | 0.309 | 0.0024 | prior |
| LMS SSIM (global, Zhan) | AI1-cnn-audio+image | B4-zhan | 0.250 | 0.514 | 1.6e-20 | prior |
| LMS SSIM (global, Zhan) | AI1-cnn-audio+image | B5-cai | 0.250 | 0.309 | 0.0024 | prior |
| LMS SSIM (7x7 window) | M2-cnn-segments-paired | B4-zhan | 0.039 | 0.098 | 1.4e-30 | prior |
| LMS SSIM (7x7 window) | M2-cnn-segments-paired | B5-cai | 0.039 | 0.069 | 7.5e-22 | prior |
| LMS SSIM (7x7 window) | AI1-cnn-audio+image | B4-zhan | 0.040 | 0.098 | 1.6e-30 | prior |
| LMS SSIM (7x7 window) | AI1-cnn-audio+image | B5-cai | 0.040 | 0.069 | 6.2e-22 | prior |
| waveform RMSE | M2-cnn-segments-paired | B4-zhan | 0.145 | 0.139 | 0.00018 | prior |
| waveform RMSE | M2-cnn-segments-paired | B5-cai | 0.145 | 0.135 | 0.003 | prior |
| waveform RMSE | AI1-cnn-audio+image | B4-zhan | 0.145 | 0.139 | 0.00037 | prior |
| waveform RMSE | AI1-cnn-audio+image | B5-cai | 0.145 | 0.135 | 0.0021 | prior |
| waveform MAE | M2-cnn-segments-paired | B4-zhan | 0.112 | 0.106 | 2.8e-08 | prior |
| waveform MAE | M2-cnn-segments-paired | B5-cai | 0.112 | 0.104 | 0.0022 | prior |
| waveform MAE | AI1-cnn-audio+image | B4-zhan | 0.112 | 0.106 | 2.8e-08 | prior |
| waveform MAE | AI1-cnn-audio+image | B5-cai | 0.112 | 0.104 | 0.0014 | prior |
| waveform SSIM (global, Zhan) | M2-cnn-segments-paired | B4-zhan | 0.296 | 0.305 | 0.16 | n.s. |
| waveform SSIM (global, Zhan) | M2-cnn-segments-paired | B5-cai | 0.296 | 0.282 | 0.41 | n.s. |
| waveform SSIM (global, Zhan) | AI1-cnn-audio+image | B4-zhan | 0.297 | 0.305 | 0.14 | n.s. |
| waveform SSIM (global, Zhan) | AI1-cnn-audio+image | B5-cai | 0.297 | 0.282 | 0.41 | n.s. |
| ST-SIM | M2-cnn-segments-paired | B4-zhan | 0.037 | 0.044 | 0.19 | n.s. |
| ST-SIM | M2-cnn-segments-paired | B5-cai | 0.037 | 0.042 | 0.27 | n.s. |
| ST-SIM | AI1-cnn-audio+image | B4-zhan | 0.037 | 0.044 | 0.2 | n.s. |
| ST-SIM | AI1-cnn-audio+image | B5-cai | 0.037 | 0.042 | 0.27 | n.s. |
| SPQI | M2-cnn-segments-paired | B4-zhan | 0.010 | 0.014 | 1.8e-23 | prior |
| SPQI | M2-cnn-segments-paired | B5-cai | 0.010 | 0.012 | 0.0012 | prior |
| SPQI | AI1-cnn-audio+image | B4-zhan | 0.010 | 0.014 | 1.8e-23 | prior |
| SPQI | AI1-cnn-audio+image | B5-cai | 0.010 | 0.012 | 8e-05 | prior |
| envelope SD error (dB) | M2-cnn-segments-paired | B4-zhan | 1.415 | 0.759 | 2.9e-23 | prior |
| envelope SD error (dB) | M2-cnn-segments-paired | B5-cai | 1.415 | 1.599 | 4.5e-31 | ours |
| envelope SD error (dB) | AI1-cnn-audio+image | B4-zhan | 1.413 | 0.759 | 2.9e-23 | prior |
| envelope SD error (dB) | AI1-cnn-audio+image | B5-cai | 1.413 | 1.599 | 4.5e-31 | ours |
| envelope correlation | M2-cnn-segments-paired | B4-zhan | 0.006 | 0.469 | 2e-30 | prior |
| envelope correlation | M2-cnn-segments-paired | B5-cai | 0.006 | 0.001 | 1 | n.s. |
| envelope correlation | AI1-cnn-audio+image | B4-zhan | 0.006 | 0.469 | 2e-30 | prior |
| envelope correlation | AI1-cnn-audio+image | B5-cai | 0.006 | 0.001 | 1 | n.s. |
| classifier top-1 (material) | M2-cnn-segments-paired | B4-zhan | 0.010 | 0.040 | 0.16 | n.s. |
| classifier top-1 (material) | M2-cnn-segments-paired | B5-cai | 0.010 | 0.009 | 1 | n.s. |
| classifier top-1 (material) | AI1-cnn-audio+image | B4-zhan | 0.007 | 0.040 | 0.094 | n.s. |
| classifier top-1 (material) | AI1-cnn-audio+image | B5-cai | 0.007 | 0.009 | 1 | n.s. |
| classifier top-5 (material) | M2-cnn-segments-paired | B4-zhan | 0.059 | 0.099 | 0.51 | n.s. |
| classifier top-5 (material) | M2-cnn-segments-paired | B5-cai | 0.059 | 0.034 | 0.21 | n.s. |
| classifier top-5 (material) | AI1-cnn-audio+image | B4-zhan | 0.064 | 0.099 | 0.58 | n.s. |
| classifier top-5 (material) | AI1-cnn-audio+image | B5-cai | 0.064 | 0.034 | 0.13 | n.s. |

## seen_material_heldout_piece

### Zhan 2024 metrics and haptic quality indices

| Method | LSD raw (dB, frozen) ↓ | LMS RMSE ↓ | LMS MAE ↓ | LMS SSIM (global, Zhan) ↑ | LMS SSIM (7x7 window) ↑ | waveform RMSE ↓ | waveform MAE ↓ | waveform SSIM (global, Zhan) ↑ | ST-SIM ↑ | SPQI ↑ | envelope SD error (dB) ↓ | envelope correlation ↑ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| REF-ceiling | 3.80 | 0.296 | 0.231 | 0.490 | 0.085 | 0.093 | 0.070 | 0.375 | 0.063 | 0.021 | 0.97 | 0.037 |
| B0-freqshift | 20.88 | 0.598 | 0.516 | 0.232 | 0.063 | 0.139 | 0.099 | 0.323 | 0.062 | 0.005 | 1.50 | 0.430 |
| B1-global-mean | 6.36 | 0.380 | 0.313 | 0.163 | 0.020 | 0.096 | 0.074 | 0.313 | 0.032 | 0.005 | 1.30 | 0.007 |
| B2-A-logmel | 5.22 | 0.336 | 0.265 | 0.338 | 0.053 | 0.114 | 0.086 | 0.362 | 0.040 | 0.011 | 0.98 | 0.013 |
| B2-I-resnet50 | 3.96 | 0.308 | 0.241 | 0.453 | 0.060 | 0.093 | 0.069 | 0.393 | 0.053 | 0.011 | 1.08 | 0.034 |
| B2-AI-logmel+resnet50 | 4.01 | 0.314 | 0.247 | 0.444 | 0.060 | 0.092 | 0.069 | 0.374 | 0.034 | 0.011 | 0.88 | 0.024 |
| B3-spectrum-logmel-k20 | 4.89 | 0.340 | 0.274 | 0.200 | 0.038 | 0.088 | 0.067 | 0.402 | 0.034 | 0.009 | 1.32 | 0.012 |
| B4-zhan | 4.17 | 0.251 | 0.197 | 0.586 | 0.133 | 0.091 | 0.067 | 0.395 | 0.053 | 0.013 | 0.76 | 0.437 |
| B5-cai | 4.97 | 0.273 | 0.215 | 0.474 | 0.074 | 0.086 | 0.065 | 0.392 | 0.061 | 0.010 | 1.44 | -0.003 |
| M2-cnn-segments-paired | 3.68 | 0.336 | 0.270 | 0.197 | 0.042 | 0.096 | 0.075 | 0.394 | 0.033 | 0.007 | 1.32 | 0.005 |
| I1-cnn-image | 5.19 | 0.346 | 0.279 | 0.282 | 0.033 | 0.092 | 0.070 | 0.369 | 0.032 | 0.006 | 1.30 | 0.008 |
| AI1-cnn-audio+image | 3.49 | 0.332 | 0.266 | 0.204 | 0.043 | 0.092 | 0.071 | 0.396 | 0.033 | 0.008 | 1.33 | 0.005 |
| TV-frames-M2 | 3.68 | 0.317 | 0.249 | 0.326 | 0.054 | 0.095 | 0.070 | 0.395 | 0.044 | 0.010 | 0.86 | 0.335 |
| TV-frames-AI1 | 3.50 | 0.313 | 0.247 | 0.314 | 0.054 | 0.092 | 0.068 | 0.397 | 0.045 | 0.010 | 0.77 | 0.328 |
| REF-floor | 8.78 | 0.414 | 0.336 | 0.160 | 0.032 | 0.132 | 0.100 | 0.284 | 0.043 | 0.008 | 1.38 | -0.003 |

### Cai 2021 metrics

Classifier trained on real recordings; clips of materials without a second independent recording are left out.

| Method | top-1 ↑ | top-5 ↑ | 8 categories, balanced ↑ | FID ↓ | KID x1000 [95 % CI] ↓ |
|---|---|---|---|---|---|
| REF-self | 65.1 % | 86.3 % | 54.8 % | n/a | n/a |
| REF-ceiling | 57.8 % | 88.1 % | 58.6 % | 20.0 | -1.07 [-1.82, -0.33] |
| B0-freqshift | 0.0 % | 1.9 % | 20.8 % | 209.5 | 221.72 [201.50, 241.95] |
| B1-global-mean | 0.0 % | 3.1 % | 16.7 % | 101.3 | 93.87 [79.10, 108.65] |
| B2-A-logmel | 36.1 % | 46.4 % | 34.8 % | 35.9 | 1.39 [-1.13, 3.92] |
| B2-I-resnet50 | 54.7 % | 83.0 % | 66.5 % | 43.1 | 4.12 [1.90, 6.34] |
| B2-AI-logmel+resnet50 | 59.0 % | 82.7 % | 49.9 % | 40.7 | 3.29 [0.01, 6.56] |
| B3-spectrum-logmel-k20 | 0.0 % | 3.5 % | 15.1 % | 98.4 | 90.23 [74.46, 106.00] |
| B4-zhan | 11.6 % | 32.4 % | 22.7 % | 107.7 | 95.78 [85.26, 106.30] |
| B5-cai | 1.9 % | 4.7 % | 14.6 % | 231.1 | 290.95 [274.93, 306.96] |
| M2-cnn-segments-paired | 0.0 % | 6.9 % | 15.5 % | 97.8 | 88.93 [73.04, 104.82] |
| I1-cnn-image | 0.0 % | 2.8 % | 16.7 % | 100.3 | 92.58 [77.41, 107.76] |
| AI1-cnn-audio+image | 1.9 % | 12.6 % | 17.4 % | 99.9 | 92.02 [75.25, 108.78] |
| TV-frames-M2 | 0.0 % | 7.5 % | 11.3 % | 68.4 | 43.05 [33.01, 53.09] |
| TV-frames-AI1 | 0.0 % | 15.4 % | 18.5 % | 64.4 | 39.62 [30.49, 48.76] |
| REF-floor | 0.4 % | 3.8 % | 13.0 % | 33.5 | 1.85 [-3.00, 6.69] |

### Can each metric judge fidelity on this data?

A useful metric must rank another real recording of the same material (ceiling) above a recording of a wrong material (floor), ideally with the global mean B1 in between (p < 0.05, Wilcoxon over materials).

| Metric | ceiling | B1 | floor | right beats wrong material | full order |
|---|---|---|---|---|---|
| LSD raw (dB, frozen) | 3.805 | 6.359 | 8.778 | yes | yes |
| LMS RMSE | 0.296 | 0.380 | 0.414 | yes | yes |
| LMS MAE | 0.231 | 0.313 | 0.336 | yes | yes |
| LMS SSIM (global, Zhan) | 0.490 | 0.163 | 0.160 | yes | no |
| LMS SSIM (7x7 window) | 0.085 | 0.020 | 0.032 | yes | no |
| waveform RMSE | 0.093 | 0.096 | 0.132 | yes | no |
| waveform MAE | 0.070 | 0.074 | 0.100 | yes | no |
| waveform SSIM (global, Zhan) | 0.375 | 0.313 | 0.284 | yes | yes |
| ST-SIM | 0.063 | 0.032 | 0.043 | yes | no |
| SPQI | 0.021 | 0.005 | 0.008 | yes | no |
| envelope SD error (dB) | 0.974 | 1.297 | 1.384 | yes | no |
| envelope correlation | 0.037 | 0.007 | -0.003 | **no** | no |
| classifier top-1 (material) | 0.578 | 0.000 | 0.004 | yes | no |
| classifier top-5 (material) | 0.881 | 0.031 | 0.038 | yes | no |

### Ours vs prior work (Wilcoxon over materials, Holm within each metric)

| Metric | Ours | Prior | ours | prior | p (Holm) | better |
|---|---|---|---|---|---|---|
| LSD raw (dB, frozen) | M2-cnn-segments-paired | B4-zhan | 3.676 | 4.168 | 0.0096 | ours |
| LSD raw (dB, frozen) | M2-cnn-segments-paired | B5-cai | 3.676 | 4.965 | 0.00099 | ours |
| LSD raw (dB, frozen) | AI1-cnn-audio+image | B4-zhan | 3.491 | 4.168 | 0.00093 | ours |
| LSD raw (dB, frozen) | AI1-cnn-audio+image | B5-cai | 3.491 | 4.965 | 0.0001 | ours |
| LMS RMSE | M2-cnn-segments-paired | B4-zhan | 0.336 | 0.251 | 3.6e-12 | prior |
| LMS RMSE | M2-cnn-segments-paired | B5-cai | 0.336 | 0.273 | 4.1e-10 | prior |
| LMS RMSE | AI1-cnn-audio+image | B4-zhan | 0.332 | 0.251 | 6.8e-12 | prior |
| LMS RMSE | AI1-cnn-audio+image | B5-cai | 0.332 | 0.273 | 1.9e-10 | prior |
| LMS MAE | M2-cnn-segments-paired | B4-zhan | 0.270 | 0.197 | 3.6e-12 | prior |
| LMS MAE | M2-cnn-segments-paired | B5-cai | 0.270 | 0.215 | 5.7e-10 | prior |
| LMS MAE | AI1-cnn-audio+image | B4-zhan | 0.266 | 0.197 | 9.5e-12 | prior |
| LMS MAE | AI1-cnn-audio+image | B5-cai | 0.266 | 0.215 | 2.8e-10 | prior |
| LMS SSIM (global, Zhan) | M2-cnn-segments-paired | B4-zhan | 0.197 | 0.586 | 1.5e-09 | prior |
| LMS SSIM (global, Zhan) | M2-cnn-segments-paired | B5-cai | 0.197 | 0.474 | 5.9e-06 | prior |
| LMS SSIM (global, Zhan) | AI1-cnn-audio+image | B4-zhan | 0.204 | 0.586 | 1.4e-09 | prior |
| LMS SSIM (global, Zhan) | AI1-cnn-audio+image | B5-cai | 0.204 | 0.474 | 5.9e-06 | prior |
| LMS SSIM (7x7 window) | M2-cnn-segments-paired | B4-zhan | 0.042 | 0.133 | 3.6e-12 | prior |
| LMS SSIM (7x7 window) | M2-cnn-segments-paired | B5-cai | 0.042 | 0.074 | 6.9e-09 | prior |
| LMS SSIM (7x7 window) | AI1-cnn-audio+image | B4-zhan | 0.043 | 0.133 | 3.6e-12 | prior |
| LMS SSIM (7x7 window) | AI1-cnn-audio+image | B5-cai | 0.043 | 0.074 | 6.9e-09 | prior |
| waveform RMSE | M2-cnn-segments-paired | B4-zhan | 0.096 | 0.091 | 0.4 | n.s. |
| waveform RMSE | M2-cnn-segments-paired | B5-cai | 0.096 | 0.086 | 0.35 | n.s. |
| waveform RMSE | AI1-cnn-audio+image | B4-zhan | 0.092 | 0.091 | 0.58 | n.s. |
| waveform RMSE | AI1-cnn-audio+image | B5-cai | 0.092 | 0.086 | 0.35 | n.s. |
| waveform MAE | M2-cnn-segments-paired | B4-zhan | 0.075 | 0.067 | 0.16 | n.s. |
| waveform MAE | M2-cnn-segments-paired | B5-cai | 0.075 | 0.065 | 0.16 | n.s. |
| waveform MAE | AI1-cnn-audio+image | B4-zhan | 0.071 | 0.067 | 0.16 | n.s. |
| waveform MAE | AI1-cnn-audio+image | B5-cai | 0.071 | 0.065 | 0.16 | n.s. |
| waveform SSIM (global, Zhan) | M2-cnn-segments-paired | B4-zhan | 0.394 | 0.395 | 1 | n.s. |
| waveform SSIM (global, Zhan) | M2-cnn-segments-paired | B5-cai | 0.394 | 0.392 | 1 | n.s. |
| waveform SSIM (global, Zhan) | AI1-cnn-audio+image | B4-zhan | 0.396 | 0.395 | 1 | n.s. |
| waveform SSIM (global, Zhan) | AI1-cnn-audio+image | B5-cai | 0.396 | 0.392 | 1 | n.s. |
| ST-SIM | M2-cnn-segments-paired | B4-zhan | 0.033 | 0.053 | 0.091 | n.s. |
| ST-SIM | M2-cnn-segments-paired | B5-cai | 0.033 | 0.061 | 0.04 | prior |
| ST-SIM | AI1-cnn-audio+image | B4-zhan | 0.033 | 0.053 | 0.091 | n.s. |
| ST-SIM | AI1-cnn-audio+image | B5-cai | 0.033 | 0.061 | 0.04 | prior |
| SPQI | M2-cnn-segments-paired | B4-zhan | 0.007 | 0.013 | 1.8e-12 | prior |
| SPQI | M2-cnn-segments-paired | B5-cai | 0.007 | 0.010 | 0.037 | prior |
| SPQI | AI1-cnn-audio+image | B4-zhan | 0.008 | 0.013 | 2.7e-12 | prior |
| SPQI | AI1-cnn-audio+image | B5-cai | 0.008 | 0.010 | 0.037 | prior |
| envelope SD error (dB) | M2-cnn-segments-paired | B4-zhan | 1.321 | 0.756 | 0.0015 | prior |
| envelope SD error (dB) | M2-cnn-segments-paired | B5-cai | 1.321 | 1.445 | 8.2e-06 | ours |
| envelope SD error (dB) | AI1-cnn-audio+image | B4-zhan | 1.328 | 0.756 | 0.0015 | prior |
| envelope SD error (dB) | AI1-cnn-audio+image | B5-cai | 1.328 | 1.445 | 1.9e-05 | ours |
| envelope correlation | M2-cnn-segments-paired | B4-zhan | 0.005 | 0.437 | 1e-08 | prior |
| envelope correlation | M2-cnn-segments-paired | B5-cai | 0.005 | -0.003 | 1 | n.s. |
| envelope correlation | AI1-cnn-audio+image | B4-zhan | 0.005 | 0.437 | 1e-08 | prior |
| envelope correlation | AI1-cnn-audio+image | B5-cai | 0.005 | -0.003 | 1 | n.s. |
| classifier top-1 (material) | M2-cnn-segments-paired | B4-zhan | 0.000 | 0.116 | 0.031 | prior |
| classifier top-1 (material) | M2-cnn-segments-paired | B5-cai | 0.000 | 0.019 | 1 | n.s. |
| classifier top-1 (material) | AI1-cnn-audio+image | B4-zhan | 0.019 | 0.116 | 0.2 | n.s. |
| classifier top-1 (material) | AI1-cnn-audio+image | B5-cai | 0.019 | 0.019 | 1 | n.s. |
| classifier top-5 (material) | M2-cnn-segments-paired | B4-zhan | 0.069 | 0.324 | 0.0026 | prior |
| classifier top-5 (material) | M2-cnn-segments-paired | B5-cai | 0.069 | 0.047 | 0.62 | n.s. |
| classifier top-5 (material) | AI1-cnn-audio+image | B4-zhan | 0.126 | 0.324 | 0.023 | prior |
| classifier top-5 (material) | AI1-cnn-audio+image | B5-cai | 0.126 | 0.047 | 0.094 | n.s. |

## Seen vs unseen materials, same recordings

unseen − seen on the recordings tested in both splits (Holm within each metric).

| Metric | Method | unseen | seen | difference [95 % CI] | p (Holm) |
|---|---|---|---|---|---|
| LSD raw (dB, frozen) | B0-freqshift | 20.961 | 20.883 | +0.078 [+0.058, +0.100] | 2.8e-07 |
| LSD raw (dB, frozen) | B1-global-mean | 6.512 | 6.359 | +0.153 [+0.071, +0.231] | 0.0035 |
| LSD raw (dB, frozen) | B2-A-logmel | 6.502 | 5.217 | +1.285 [+0.730, +1.936] | 5.8e-05 |
| LSD raw (dB, frozen) | B2-I-resnet50 | 7.831 | 3.958 | +3.872 [+2.617, +5.199] | 1.7e-05 |
| LSD raw (dB, frozen) | B2-AI-logmel+resnet50 | 6.519 | 4.010 | +2.509 [+1.365, +3.686] | 1.7e-05 |
| LSD raw (dB, frozen) | B3-spectrum-logmel-k20 | 5.183 | 4.892 | +0.291 [+0.051, +0.554] | 0.049 |
| LSD raw (dB, frozen) | M2-cnn-segments-paired | 4.307 | 3.676 | +0.631 [+0.281, +1.007] | 0.0043 |
| LSD raw (dB, frozen) | I1-cnn-image | 5.407 | 5.193 | +0.214 [+0.059, +0.364] | 0.016 |
| LSD raw (dB, frozen) | AI1-cnn-audio+image | 4.209 | 3.491 | +0.718 [+0.373, +1.087] | 0.00056 |
| LSD raw (dB, frozen) | B4-zhan | 4.211 | 4.168 | +0.044 [-0.276, +0.370] | 0.6 |
| LSD raw (dB, frozen) | B5-cai | 5.393 | 4.965 | +0.427 [-0.041, +0.917] | 0.31 |
| LSD raw (dB, frozen) | TV-frames-M2 | 4.321 | 3.678 | +0.643 [+0.303, +1.008] | 0.0022 |
| LSD raw (dB, frozen) | TV-frames-AI1 | 4.233 | 3.497 | +0.736 [+0.385, +1.108] | 0.00056 |
| LMS RMSE | B0-freqshift | 0.601 | 0.598 | +0.003 [+0.001, +0.005] | 0.1 |
| LMS RMSE | B1-global-mean | 0.385 | 0.380 | +0.005 [+0.002, +0.007] | 0.0017 |
| LMS RMSE | B2-A-logmel | 0.359 | 0.336 | +0.022 [+0.007, +0.040] | 0.03 |
| LMS RMSE | B2-I-resnet50 | 0.382 | 0.308 | +0.074 [+0.042, +0.113] | 0.00022 |
| LMS RMSE | B2-AI-logmel+resnet50 | 0.338 | 0.314 | +0.025 [+0.003, +0.044] | 0.0019 |
| LMS RMSE | B3-spectrum-logmel-k20 | 0.343 | 0.340 | +0.003 [-0.004, +0.009] | 0.84 |
| LMS RMSE | M2-cnn-segments-paired | 0.339 | 0.336 | +0.002 [-0.009, +0.013] | 0.98 |
| LMS RMSE | I1-cnn-image | 0.353 | 0.346 | +0.007 [+0.004, +0.011] | 0.0019 |
| LMS RMSE | AI1-cnn-audio+image | 0.336 | 0.332 | +0.004 [-0.007, +0.014] | 1 |
| LMS RMSE | B4-zhan | 0.255 | 0.251 | +0.004 [-0.004, +0.011] | 1 |
| LMS RMSE | B5-cai | 0.290 | 0.273 | +0.017 [+0.005, +0.029] | 0.1 |
| LMS RMSE | TV-frames-M2 | 0.325 | 0.317 | +0.008 [+0.002, +0.015] | 0.043 |
| LMS RMSE | TV-frames-AI1 | 0.323 | 0.313 | +0.010 [+0.004, +0.017] | 0.082 |
| LMS MAE | B0-freqshift | 0.519 | 0.516 | +0.002 [+0.001, +0.004] | 0.1 |
| LMS MAE | B1-global-mean | 0.318 | 0.313 | +0.004 [+0.002, +0.006] | 0.0021 |
| LMS MAE | B2-A-logmel | 0.284 | 0.265 | +0.019 [+0.006, +0.034] | 0.0091 |
| LMS MAE | B2-I-resnet50 | 0.308 | 0.241 | +0.067 [+0.037, +0.104] | 0.00018 |
| LMS MAE | B2-AI-logmel+resnet50 | 0.266 | 0.247 | +0.019 [+0.001, +0.035] | 0.0019 |
| LMS MAE | B3-spectrum-logmel-k20 | 0.276 | 0.274 | +0.002 [-0.004, +0.008] | 0.7 |
| LMS MAE | M2-cnn-segments-paired | 0.272 | 0.270 | +0.002 [-0.008, +0.012] | 0.79 |
| LMS MAE | I1-cnn-image | 0.285 | 0.279 | +0.006 [+0.003, +0.010] | 0.0015 |
| LMS MAE | AI1-cnn-audio+image | 0.269 | 0.266 | +0.003 [-0.007, +0.013] | 0.87 |
| LMS MAE | B4-zhan | 0.200 | 0.197 | +0.003 [-0.003, +0.009] | 0.88 |
| LMS MAE | B5-cai | 0.230 | 0.215 | +0.014 [+0.004, +0.026] | 0.12 |
| LMS MAE | TV-frames-M2 | 0.258 | 0.249 | +0.008 [+0.003, +0.014] | 0.0076 |
| LMS MAE | TV-frames-AI1 | 0.257 | 0.247 | +0.010 [+0.004, +0.017] | 0.039 |
| LMS SSIM (global, Zhan) | B0-freqshift | 0.230 | 0.232 | -0.003 [-0.007, +0.001] | 0.57 |
| LMS SSIM (global, Zhan) | B1-global-mean | 0.142 | 0.163 | -0.021 [-0.028, -0.014] | 2.4e-06 |
| LMS SSIM (global, Zhan) | B2-A-logmel | 0.278 | 0.338 | -0.060 [-0.135, +0.004] | 0.73 |
| LMS SSIM (global, Zhan) | B2-I-resnet50 | 0.245 | 0.453 | -0.208 [-0.323, -0.100] | 0.00088 |
| LMS SSIM (global, Zhan) | B2-AI-logmel+resnet50 | 0.371 | 0.444 | -0.073 [-0.146, +0.007] | 0.044 |
| LMS SSIM (global, Zhan) | B3-spectrum-logmel-k20 | 0.194 | 0.200 | -0.006 [-0.048, +0.037] | 1 |
| LMS SSIM (global, Zhan) | M2-cnn-segments-paired | 0.188 | 0.197 | -0.009 [-0.077, +0.044] | 1 |
| LMS SSIM (global, Zhan) | I1-cnn-image | 0.265 | 0.282 | -0.016 [-0.031, -0.003] | 0.2 |
| LMS SSIM (global, Zhan) | AI1-cnn-audio+image | 0.219 | 0.204 | +0.015 [-0.031, +0.059] | 1 |
| LMS SSIM (global, Zhan) | B4-zhan | 0.562 | 0.586 | -0.024 [-0.101, +0.045] | 0.44 |
| LMS SSIM (global, Zhan) | B5-cai | 0.452 | 0.474 | -0.022 [-0.119, +0.081] | 0.96 |
| LMS SSIM (global, Zhan) | TV-frames-M2 | 0.307 | 0.326 | -0.019 [-0.055, +0.011] | 1 |
| LMS SSIM (global, Zhan) | TV-frames-AI1 | 0.311 | 0.314 | -0.003 [-0.037, +0.030] | 1 |
| LMS SSIM (7x7 window) | B0-freqshift | 0.063 | 0.063 | -0.000 [-0.001, +0.000] | 0.4 |
| LMS SSIM (7x7 window) | B1-global-mean | 0.019 | 0.020 | -0.001 [-0.002, -0.001] | 0.00011 |
| LMS SSIM (7x7 window) | B2-A-logmel | 0.042 | 0.053 | -0.011 [-0.019, -0.003] | 0.012 |
| LMS SSIM (7x7 window) | B2-I-resnet50 | 0.037 | 0.060 | -0.024 [-0.032, -0.015] | 1.5e-05 |
| LMS SSIM (7x7 window) | B2-AI-logmel+resnet50 | 0.048 | 0.060 | -0.011 [-0.019, -0.004] | 0.054 |
| LMS SSIM (7x7 window) | B3-spectrum-logmel-k20 | 0.035 | 0.038 | -0.003 [-0.005, -0.000] | 0.095 |
| LMS SSIM (7x7 window) | M2-cnn-segments-paired | 0.038 | 0.042 | -0.004 [-0.008, -0.001] | 0.18 |
| LMS SSIM (7x7 window) | I1-cnn-image | 0.031 | 0.033 | -0.002 [-0.004, -0.001] | 0.054 |
| LMS SSIM (7x7 window) | AI1-cnn-audio+image | 0.039 | 0.043 | -0.004 [-0.008, -0.001] | 0.2 |
| LMS SSIM (7x7 window) | B4-zhan | 0.091 | 0.133 | -0.042 [-0.054, -0.030] | 1e-08 |
| LMS SSIM (7x7 window) | B5-cai | 0.069 | 0.074 | -0.005 [-0.011, +0.001] | 0.26 |
| LMS SSIM (7x7 window) | TV-frames-M2 | 0.047 | 0.054 | -0.007 [-0.010, -0.004] | 0.00019 |
| LMS SSIM (7x7 window) | TV-frames-AI1 | 0.048 | 0.054 | -0.007 [-0.010, -0.004] | 0.0016 |
| waveform RMSE | B0-freqshift | 0.138 | 0.139 | -0.002 [-0.006, +0.004] | 0.28 |
| waveform RMSE | B1-global-mean | 0.097 | 0.096 | +0.000 [-0.003, +0.004] | 0.1 |
| waveform RMSE | B2-A-logmel | 0.113 | 0.114 | -0.001 [-0.009, +0.008] | 1 |
| waveform RMSE | B2-I-resnet50 | 0.126 | 0.093 | +0.033 [+0.013, +0.056] | 0.064 |
| waveform RMSE | B2-AI-logmel+resnet50 | 0.102 | 0.092 | +0.010 [-0.002, +0.026] | 1 |
| waveform RMSE | B3-spectrum-logmel-k20 | 0.086 | 0.088 | -0.002 [-0.006, +0.002] | 1 |
| waveform RMSE | M2-cnn-segments-paired | 0.091 | 0.096 | -0.005 [-0.013, +0.001] | 1 |
| waveform RMSE | I1-cnn-image | 0.094 | 0.092 | +0.002 [-0.001, +0.006] | 1 |
| waveform RMSE | AI1-cnn-audio+image | 0.092 | 0.092 | -0.001 [-0.006, +0.005] | 1 |
| waveform RMSE | B4-zhan | 0.086 | 0.091 | -0.004 [-0.009, +0.000] | 0.22 |
| waveform RMSE | B5-cai | 0.091 | 0.086 | +0.005 [+0.000, +0.010] | 1 |
| waveform RMSE | TV-frames-M2 | 0.090 | 0.095 | -0.006 [-0.012, +0.000] | 1 |
| waveform RMSE | TV-frames-AI1 | 0.091 | 0.092 | -0.001 [-0.006, +0.005] | 1 |
| waveform MAE | B0-freqshift | 0.099 | 0.099 | -0.001 [-0.005, +0.004] | 0.31 |
| waveform MAE | B1-global-mean | 0.074 | 0.074 | +0.000 [-0.002, +0.003] | 0.089 |
| waveform MAE | B2-A-logmel | 0.085 | 0.086 | -0.001 [-0.007, +0.006] | 1 |
| waveform MAE | B2-I-resnet50 | 0.095 | 0.069 | +0.026 [+0.011, +0.043] | 0.045 |
| waveform MAE | B2-AI-logmel+resnet50 | 0.075 | 0.069 | +0.006 [-0.002, +0.017] | 1 |
| waveform MAE | B3-spectrum-logmel-k20 | 0.065 | 0.067 | -0.002 [-0.005, +0.002] | 1 |
| waveform MAE | M2-cnn-segments-paired | 0.070 | 0.075 | -0.005 [-0.011, +0.000] | 1 |
| waveform MAE | I1-cnn-image | 0.072 | 0.070 | +0.002 [-0.001, +0.005] | 1 |
| waveform MAE | AI1-cnn-audio+image | 0.070 | 0.071 | -0.001 [-0.005, +0.004] | 1 |
| waveform MAE | B4-zhan | 0.065 | 0.067 | -0.003 [-0.006, +0.000] | 0.33 |
| waveform MAE | B5-cai | 0.069 | 0.065 | +0.004 [+0.000, +0.007] | 1 |
| waveform MAE | TV-frames-M2 | 0.066 | 0.070 | -0.004 [-0.009, +0.000] | 1 |
| waveform MAE | TV-frames-AI1 | 0.067 | 0.068 | -0.000 [-0.004, +0.004] | 1 |
| waveform SSIM (global, Zhan) | B0-freqshift | 0.331 | 0.323 | +0.007 [-0.007, +0.020] | 0.18 |
| waveform SSIM (global, Zhan) | B1-global-mean | 0.311 | 0.313 | -0.002 [-0.016, +0.011] | 0.089 |
| waveform SSIM (global, Zhan) | B2-A-logmel | 0.352 | 0.362 | -0.010 [-0.053, +0.026] | 1 |
| waveform SSIM (global, Zhan) | B2-I-resnet50 | 0.302 | 0.393 | -0.092 [-0.146, -0.043] | 0.061 |
| waveform SSIM (global, Zhan) | B2-AI-logmel+resnet50 | 0.383 | 0.374 | +0.009 [-0.036, +0.056] | 1 |
| waveform SSIM (global, Zhan) | B3-spectrum-logmel-k20 | 0.405 | 0.402 | +0.003 [-0.015, +0.021] | 1 |
| waveform SSIM (global, Zhan) | M2-cnn-segments-paired | 0.394 | 0.394 | -0.001 [-0.018, +0.016] | 1 |
| waveform SSIM (global, Zhan) | I1-cnn-image | 0.364 | 0.369 | -0.006 [-0.021, +0.009] | 1 |
| waveform SSIM (global, Zhan) | AI1-cnn-audio+image | 0.394 | 0.396 | -0.002 [-0.024, +0.019] | 1 |
| waveform SSIM (global, Zhan) | B4-zhan | 0.408 | 0.395 | +0.014 [-0.012, +0.039] | 1 |
| waveform SSIM (global, Zhan) | B5-cai | 0.376 | 0.392 | -0.016 [-0.037, +0.004] | 1 |
| waveform SSIM (global, Zhan) | TV-frames-M2 | 0.399 | 0.395 | +0.004 [-0.012, +0.020] | 1 |
| waveform SSIM (global, Zhan) | TV-frames-AI1 | 0.396 | 0.397 | -0.002 [-0.022, +0.017] | 1 |
| ST-SIM | B0-freqshift | 0.062 | 0.062 | -0.000 [-0.000, -0.000] | 0.00042 |
| ST-SIM | B1-global-mean | 0.032 | 0.032 | +0.000 [-0.000, +0.000] | 1 |
| ST-SIM | B2-A-logmel | 0.045 | 0.040 | +0.006 [-0.008, +0.020] | 1 |
| ST-SIM | B2-I-resnet50 | 0.045 | 0.053 | -0.008 [-0.031, +0.014] | 1 |
| ST-SIM | B2-AI-logmel+resnet50 | 0.042 | 0.034 | +0.008 [-0.011, +0.027] | 1 |
| ST-SIM | B3-spectrum-logmel-k20 | 0.033 | 0.034 | -0.001 [-0.003, +0.000] | 1 |
| ST-SIM | M2-cnn-segments-paired | 0.032 | 0.033 | -0.001 [-0.002, +0.001] | 1 |
| ST-SIM | I1-cnn-image | 0.032 | 0.032 | -0.000 [-0.001, +0.000] | 1 |
| ST-SIM | AI1-cnn-audio+image | 0.032 | 0.033 | -0.001 [-0.002, -0.000] | 0.35 |
| ST-SIM | B4-zhan | 0.048 | 0.053 | -0.004 [-0.030, +0.023] | 1 |
| ST-SIM | B5-cai | 0.051 | 0.061 | -0.010 [-0.030, +0.009] | 1 |
| ST-SIM | TV-frames-M2 | 0.045 | 0.044 | +0.001 [-0.001, +0.002] | 1 |
| ST-SIM | TV-frames-AI1 | 0.045 | 0.045 | -0.000 [-0.002, +0.001] | 1 |
| SPQI | B0-freqshift | 0.005 | 0.005 | +0.000 [+0.000, +0.000] | 8.8e-08 |
| SPQI | B1-global-mean | 0.005 | 0.005 | -0.000 [-0.000, +0.000] | 0.022 |
| SPQI | B2-A-logmel | 0.011 | 0.011 | +0.000 [-0.002, +0.002] | 1 |
| SPQI | B2-I-resnet50 | 0.007 | 0.011 | -0.004 [-0.006, -0.002] | 0.0049 |
| SPQI | B2-AI-logmel+resnet50 | 0.010 | 0.011 | -0.002 [-0.004, +0.000] | 0.87 |
| SPQI | B3-spectrum-logmel-k20 | 0.009 | 0.009 | +0.000 [-0.000, +0.001] | 1 |
| SPQI | M2-cnn-segments-paired | 0.007 | 0.007 | +0.000 [-0.001, +0.001] | 1 |
| SPQI | I1-cnn-image | 0.006 | 0.006 | -0.001 [-0.001, -0.000] | 0.00019 |
| SPQI | AI1-cnn-audio+image | 0.007 | 0.008 | -0.001 [-0.001, +0.000] | 1 |
| SPQI | B4-zhan | 0.012 | 0.013 | -0.002 [-0.003, -0.000] | 0.3 |
| SPQI | B5-cai | 0.008 | 0.010 | -0.002 [-0.003, -0.000] | 0.16 |
| SPQI | TV-frames-M2 | 0.010 | 0.010 | +0.000 [-0.001, +0.001] | 1 |
| SPQI | TV-frames-AI1 | 0.009 | 0.010 | -0.001 [-0.001, +0.000] | 1 |
| classifier top-1 (material) | B0-freqshift | 0.000 | 0.000 | +0.000 [+0.000, +0.000] | 1 |
| classifier top-1 (material) | B1-global-mean | 0.019 | 0.000 | +0.019 [+0.000, +0.057] | 1 |
| classifier top-1 (material) | B2-A-logmel | 0.065 | 0.361 | -0.296 [-0.432, -0.156] | 0.0052 |
| classifier top-1 (material) | B2-I-resnet50 | 0.000 | 0.605 | -0.605 [-0.744, -0.465] | 4.4e-06 |
| classifier top-1 (material) | B2-AI-logmel+resnet50 | 0.043 | 0.589 | -0.546 [-0.686, -0.410] | 6.6e-06 |
| classifier top-1 (material) | B3-spectrum-logmel-k20 | 0.000 | 0.000 | +0.000 [+0.000, +0.000] | 1 |
| classifier top-1 (material) | M2-cnn-segments-paired | 0.000 | 0.000 | +0.000 [+0.000, +0.000] | 1 |
| classifier top-1 (material) | I1-cnn-image | 0.000 | 0.000 | +0.000 [+0.000, +0.000] | 1 |
| classifier top-1 (material) | AI1-cnn-audio+image | 0.000 | 0.019 | -0.019 [-0.057, +0.000] | 1 |
| classifier top-1 (material) | B4-zhan | 0.044 | 0.116 | -0.072 [-0.153, +0.000] | 0.7 |
| classifier top-1 (material) | B5-cai | 0.000 | 0.019 | -0.019 [-0.057, +0.000] | 1 |
| classifier top-1 (material) | TV-frames-M2 | 0.000 | 0.000 | +0.000 [+0.000, +0.000] | 1 |
| classifier top-1 (material) | TV-frames-AI1 | 0.000 | 0.000 | +0.000 [+0.000, +0.000] | 1 |
| classifier top-5 (material) | B0-freqshift | 0.019 | 0.019 | +0.000 [+0.000, +0.000] | 1 |
| classifier top-5 (material) | B1-global-mean | 0.031 | 0.031 | +0.000 [+0.000, +0.000] | 1 |
| classifier top-5 (material) | B2-A-logmel | 0.116 | 0.464 | -0.349 [-0.480, -0.218] | 0.00048 |
| classifier top-5 (material) | B2-I-resnet50 | 0.047 | 0.860 | -0.814 [-0.930, -0.698] | 4.3e-08 |
| classifier top-5 (material) | B2-AI-logmel+resnet50 | 0.085 | 0.830 | -0.745 [-0.856, -0.622] | 5.6e-08 |
| classifier top-5 (material) | B3-spectrum-logmel-k20 | 0.041 | 0.035 | +0.006 [-0.019, +0.038] | 1 |
| classifier top-5 (material) | M2-cnn-segments-paired | 0.031 | 0.069 | -0.038 [-0.094, +0.000] | 1 |
| classifier top-5 (material) | I1-cnn-image | 0.028 | 0.028 | +0.000 [+0.000, +0.000] | 1 |
| classifier top-5 (material) | AI1-cnn-audio+image | 0.047 | 0.126 | -0.079 [-0.154, -0.019] | 0.38 |
| classifier top-5 (material) | B4-zhan | 0.104 | 0.324 | -0.220 [-0.333, -0.113] | 0.0061 |
| classifier top-5 (material) | B5-cai | 0.042 | 0.047 | -0.005 [-0.061, +0.052] | 1 |
| classifier top-5 (material) | TV-frames-M2 | 0.055 | 0.075 | -0.020 [-0.090, +0.042] | 1 |
| classifier top-5 (material) | TV-frames-AI1 | 0.052 | 0.154 | -0.102 [-0.195, -0.022] | 0.21 |
