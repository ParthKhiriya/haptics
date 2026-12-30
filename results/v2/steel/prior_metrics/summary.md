# Prior-work metrics, steel tooltip

Generated file. Mean over materials; ↑ higher is better, ↓ lower is better. Every number that was fixed in advance is shown, whichever method wins. These metrics are secondary: raw LSD stays the primary metric.

Paired metrics compare the clips as stored: no time alignment exists for these recordings.

## unseen_material_5fold

### Zhan 2024 metrics and haptic quality indices

| Method | LSD raw (dB, frozen) ↓ | LMS RMSE ↓ | LMS MAE ↓ | LMS SSIM (global, Zhan) ↑ | LMS SSIM (7x7 window) ↑ | waveform RMSE ↓ | waveform MAE ↓ | waveform SSIM (global, Zhan) ↑ | ST-SIM ↑ | SPQI ↑ | envelope SD error (dB) ↓ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| REF-ceiling | 3.36 | 0.299 | 0.235 | 0.432 | 0.077 | 0.201 | 0.155 | 0.195 | 0.049 | 0.012 | 0.75 |
| B0-freqshift | 24.57 | 0.762 | 0.646 | 0.041 | 0.027 | 0.222 | 0.171 | 0.156 | 0.029 | 0.005 | 1.27 |
| B1-global-mean | 7.80 | 0.459 | 0.385 | -0.030 | 0.011 | 0.177 | 0.138 | 0.154 | 0.032 | 0.010 | 1.48 |
| B2-A-logmel | 8.21 | 0.414 | 0.337 | 0.138 | 0.043 | 0.215 | 0.165 | 0.155 | 0.038 | 0.011 | 1.01 |
| B2-I-resnet50 | 8.27 | 0.411 | 0.337 | 0.129 | 0.045 | 0.225 | 0.174 | 0.142 | 0.039 | 0.009 | 0.84 |
| B2-AI-logmel+resnet50 | 7.73 | 0.398 | 0.325 | 0.163 | 0.048 | 0.220 | 0.170 | 0.148 | 0.036 | 0.010 | 0.89 |
| B3-spectrum-logmel-k20 | 6.93 | 0.453 | 0.371 | 0.029 | 0.017 | 0.188 | 0.147 | 0.162 | 0.034 | 0.011 | 1.44 |
| B4-zhan-weak | 6.31 | 0.309 | 0.251 | 0.259 | 0.079 | 0.175 | 0.136 | 0.207 | 0.039 | 0.014 | 1.20 |
| M1-steel | 5.95 | 0.419 | 0.337 | 0.106 | 0.028 | 0.188 | 0.147 | 0.185 | 0.035 | 0.011 | 1.40 |
| I1-steel | 6.51 | 0.445 | 0.361 | 0.056 | 0.022 | 0.187 | 0.146 | 0.158 | 0.034 | 0.010 | 1.44 |
| AI1m-steel | 5.52 | 0.415 | 0.330 | 0.126 | 0.030 | 0.188 | 0.147 | 0.183 | 0.035 | 0.011 | 1.40 |
| M1-steel-from-finger-sound | 6.13 | 0.420 | 0.338 | 0.098 | 0.026 | 0.181 | 0.141 | 0.187 | 0.035 | 0.011 | 1.40 |
| REF-floor | 10.84 | 0.484 | 0.401 | 0.043 | 0.027 | 0.223 | 0.171 | 0.135 | 0.035 | 0.010 | 1.06 |

### Cai 2021 metrics

Classifier trained on real recordings; clips of materials without a second independent recording are left out.

| Method | top-1 ↑ | top-5 ↑ | 8 categories, balanced ↑ | FID ↓ | KID x1000 [95 % CI] ↓ |
|---|---|---|---|---|---|
| REF-self | 48.8 % | 76.4 % | 70.6 % | n/a | n/a |
| REF-ceiling | 51.8 % | 78.0 % | 71.3 % | 3.3 | -0.27 [-0.30, -0.25] |
| B0-freqshift | 1.7 % | 4.1 % | 15.9 % | 186.3 | 218.55 [207.97, 229.13] |
| B1-global-mean | 1.4 % | 3.5 % | 15.1 % | 109.8 | 121.38 [112.76, 130.00] |
| B2-A-logmel | 3.0 % | 9.1 % | 29.4 % | 7.9 | 0.08 [-0.32, 0.48] |
| B2-I-resnet50 | 0.0 % | 13.8 % | 49.4 % | 23.9 | 1.68 [0.23, 3.13] |
| B2-AI-logmel+resnet50 | 6.2 % | 13.9 % | 51.8 % | 11.7 | 0.38 [-0.26, 1.02] |
| B3-spectrum-logmel-k20 | 1.1 % | 5.7 % | 16.8 % | 104.1 | 114.61 [105.37, 123.85] |
| B4-zhan-weak | 0.8 % | 6.0 % | 35.9 % | 158.2 | 181.78 [175.36, 188.21] |
| M1-steel | 2.3 % | 7.1 % | 19.1 % | 100.0 | 108.43 [98.62, 118.25] |
| I1-steel | 0.8 % | 3.0 % | 18.6 % | 102.3 | 111.98 [101.77, 122.20] |
| AI1m-steel | 1.1 % | 4.8 % | 20.9 % | 99.0 | 106.62 [95.81, 117.44] |
| M1-steel-from-finger-sound | 0.3 % | 4.5 % | 20.1 % | 100.5 | 109.39 [99.71, 119.07] |
| REF-floor | 0.5 % | 3.2 % | 14.2 % | 4.4 | -0.20 [-0.48, 0.08] |

### Can each metric judge fidelity on this data?

A useful metric must rank another real recording of the same material (ceiling) above a recording of a wrong material (floor), ideally with the global mean B1 in between (p < 0.05, Wilcoxon over materials).

| Metric | ceiling | B1 | floor | right beats wrong material | full order |
|---|---|---|---|---|---|
| LSD raw (dB, frozen) | 3.358 | 7.801 | 10.836 | yes | yes |
| LMS RMSE | 0.299 | 0.459 | 0.484 | yes | yes |
| LMS MAE | 0.235 | 0.385 | 0.401 | yes | yes |
| LMS SSIM (global, Zhan) | 0.432 | -0.030 | 0.043 | yes | no |
| LMS SSIM (7x7 window) | 0.077 | 0.011 | 0.027 | yes | no |
| waveform RMSE | 0.201 | 0.177 | 0.223 | yes | no |
| waveform MAE | 0.155 | 0.138 | 0.171 | yes | no |
| waveform SSIM (global, Zhan) | 0.195 | 0.154 | 0.135 | yes | yes |
| ST-SIM | 0.049 | 0.032 | 0.035 | yes | no |
| SPQI | 0.012 | 0.010 | 0.010 | yes | no |
| envelope SD error (dB) | 0.749 | 1.475 | 1.057 | yes | no |
| classifier top-1 (material) | 0.518 | 0.014 | 0.005 | yes | no |
| classifier top-5 (material) | 0.780 | 0.035 | 0.032 | yes | no |

### Ours vs prior work (Wilcoxon over materials, Holm within each metric)

| Metric | Ours | Prior | ours | prior | p (Holm) | better |
|---|---|---|---|---|---|---|
| LSD raw (dB, frozen) | M1-steel | B4-zhan-weak | 5.953 | 6.313 | 0.043 | ours |
| LSD raw (dB, frozen) | AI1m-steel | B4-zhan-weak | 5.521 | 6.313 | 3.4e-05 | ours |
| LMS RMSE | M1-steel | B4-zhan-weak | 0.419 | 0.309 | 5.8e-27 | prior |
| LMS RMSE | AI1m-steel | B4-zhan-weak | 0.415 | 0.309 | 2.2e-25 | prior |
| LMS MAE | M1-steel | B4-zhan-weak | 0.337 | 0.251 | 4.7e-25 | prior |
| LMS MAE | AI1m-steel | B4-zhan-weak | 0.330 | 0.251 | 4.2e-23 | prior |
| LMS SSIM (global, Zhan) | M1-steel | B4-zhan-weak | 0.106 | 0.259 | 1e-08 | prior |
| LMS SSIM (global, Zhan) | AI1m-steel | B4-zhan-weak | 0.126 | 0.259 | 2e-07 | prior |
| LMS SSIM (7x7 window) | M1-steel | B4-zhan-weak | 0.028 | 0.079 | 7.4e-30 | prior |
| LMS SSIM (7x7 window) | AI1m-steel | B4-zhan-weak | 0.030 | 0.079 | 4e-29 | prior |
| waveform RMSE | M1-steel | B4-zhan-weak | 0.188 | 0.175 | 2.4e-09 | prior |
| waveform RMSE | AI1m-steel | B4-zhan-weak | 0.188 | 0.175 | 8.6e-12 | prior |
| waveform MAE | M1-steel | B4-zhan-weak | 0.147 | 0.136 | 6.9e-10 | prior |
| waveform MAE | AI1m-steel | B4-zhan-weak | 0.147 | 0.136 | 2.1e-12 | prior |
| waveform SSIM (global, Zhan) | M1-steel | B4-zhan-weak | 0.185 | 0.207 | 3.6e-08 | prior |
| waveform SSIM (global, Zhan) | AI1m-steel | B4-zhan-weak | 0.183 | 0.207 | 8.9e-10 | prior |
| ST-SIM | M1-steel | B4-zhan-weak | 0.035 | 0.039 | 0.38 | n.s. |
| ST-SIM | AI1m-steel | B4-zhan-weak | 0.035 | 0.039 | 0.38 | n.s. |
| SPQI | M1-steel | B4-zhan-weak | 0.011 | 0.014 | 5.2e-14 | prior |
| SPQI | AI1m-steel | B4-zhan-weak | 0.011 | 0.014 | 1.5e-13 | prior |
| envelope SD error (dB) | M1-steel | B4-zhan-weak | 1.401 | 1.201 | 3.3e-23 | prior |
| envelope SD error (dB) | AI1m-steel | B4-zhan-weak | 1.400 | 1.201 | 3.5e-19 | prior |
| classifier top-1 (material) | M1-steel | B4-zhan-weak | 0.023 | 0.008 | 1 | n.s. |
| classifier top-1 (material) | AI1m-steel | B4-zhan-weak | 0.011 | 0.008 | 1 | n.s. |
| classifier top-5 (material) | M1-steel | B4-zhan-weak | 0.071 | 0.060 | 1 | n.s. |
| classifier top-5 (material) | AI1m-steel | B4-zhan-weak | 0.048 | 0.060 | 1 | n.s. |

## seen_material_heldout_piece

### Zhan 2024 metrics and haptic quality indices

| Method | LSD raw (dB, frozen) ↓ | LMS RMSE ↓ | LMS MAE ↓ | LMS SSIM (global, Zhan) ↑ | LMS SSIM (7x7 window) ↑ | waveform RMSE ↓ | waveform MAE ↓ | waveform SSIM (global, Zhan) ↑ | ST-SIM ↑ | SPQI ↑ | envelope SD error (dB) ↓ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| REF-ceiling | 4.22 | 0.297 | 0.233 | 0.439 | 0.091 | 0.101 | 0.074 | 0.378 | 0.055 | 0.016 | 1.06 |
| B0-freqshift | 19.47 | 0.598 | 0.507 | 0.226 | 0.053 | 0.220 | 0.171 | 0.238 | 0.033 | 0.001 | 1.38 |
| B1-global-mean | 10.01 | 0.521 | 0.455 | -0.124 | -0.009 | 0.117 | 0.092 | 0.235 | 0.025 | 0.003 | 1.52 |
| B2-A-logmel | 7.94 | 0.393 | 0.320 | 0.213 | 0.053 | 0.142 | 0.107 | 0.295 | 0.058 | 0.006 | 0.94 |
| B2-I-resnet50 | 4.48 | 0.299 | 0.234 | 0.425 | 0.111 | 0.099 | 0.072 | 0.366 | 0.077 | 0.022 | 1.07 |
| B2-AI-logmel+resnet50 | 6.06 | 0.343 | 0.275 | 0.288 | 0.059 | 0.123 | 0.092 | 0.346 | 0.050 | 0.008 | 0.98 |
| B3-spectrum-logmel-k20 | 8.66 | 0.480 | 0.411 | 0.008 | 0.009 | 0.116 | 0.090 | 0.294 | 0.028 | 0.004 | 1.46 |
| B4-zhan-weak | 4.62 | 0.273 | 0.218 | 0.451 | 0.095 | 0.088 | 0.067 | 0.427 | 0.035 | 0.009 | 0.94 |
| M1-steel | 5.13 | 0.361 | 0.292 | 0.213 | 0.043 | 0.094 | 0.073 | 0.399 | 0.029 | 0.007 | 1.36 |
| I1-steel | 6.98 | 0.427 | 0.354 | 0.103 | 0.018 | 0.111 | 0.087 | 0.303 | 0.028 | 0.003 | 1.40 |
| AI1m-steel | 4.78 | 0.354 | 0.285 | 0.245 | 0.043 | 0.096 | 0.074 | 0.390 | 0.027 | 0.006 | 1.31 |
| M1-steel-from-finger-sound | 5.37 | 0.361 | 0.291 | 0.225 | 0.041 | 0.097 | 0.074 | 0.380 | 0.029 | 0.005 | 1.32 |
| REF-floor | 11.20 | 0.482 | 0.402 | 0.084 | 0.022 | 0.149 | 0.113 | 0.237 | 0.038 | 0.005 | 1.05 |

### Cai 2021 metrics

Classifier trained on real recordings; clips of materials without a second independent recording are left out.

| Method | top-1 ↑ | top-5 ↑ | 8 categories, balanced ↑ | FID ↓ | KID x1000 [95 % CI] ↓ |
|---|---|---|---|---|---|
| REF-self | 56.2 % | 82.9 % | 67.7 % | n/a | n/a |
| REF-ceiling | 62.9 % | 78.1 % | 69.8 % | 31.8 | -4.39 [-7.66, -1.11] |
| B0-freqshift | 0.0 % | 5.0 % | 15.0 % | 229.8 | 221.99 [171.95, 272.04] |
| B1-global-mean | 5.0 % | 12.5 % | 24.2 % | 112.4 | 91.52 [66.35, 116.70] |
| B2-A-logmel | 48.8 % | 63.1 % | 46.8 % | 55.6 | -0.60 [-5.02, 3.83] |
| B2-I-resnet50 | 65.0 % | 75.0 % | 68.3 % | 64.6 | 2.45 [-6.20, 11.09] |
| B2-AI-logmel+resnet50 | 70.3 % | 79.7 % | 51.0 % | 61.7 | 2.71 [-7.03, 12.46] |
| B3-spectrum-logmel-k20 | 5.0 % | 12.5 % | 26.7 % | 106.3 | 81.16 [55.30, 107.03] |
| B4-zhan-weak | 22.5 % | 36.2 % | 25.8 % | 204.1 | 215.72 [182.24, 249.20] |
| M1-steel | 10.0 % | 27.5 % | 28.2 % | 95.1 | 58.15 [32.27, 84.02] |
| I1-steel | 5.0 % | 5.0 % | 24.2 % | 103.2 | 74.78 [46.63, 102.94] |
| AI1m-steel | 10.0 % | 25.0 % | 26.2 % | 95.9 | 59.55 [33.84, 85.26] |
| M1-steel-from-finger-sound | 7.5 % | 17.5 % | 31.5 % | 95.7 | 57.44 [29.55, 85.33] |
| REF-floor | 0.0 % | 5.4 % | 23.0 % | 56.4 | 7.10 [-7.66, 21.85] |

### Can each metric judge fidelity on this data?

A useful metric must rank another real recording of the same material (ceiling) above a recording of a wrong material (floor), ideally with the global mean B1 in between (p < 0.05, Wilcoxon over materials).

| Metric | ceiling | B1 | floor | right beats wrong material | full order |
|---|---|---|---|---|---|
| LSD raw (dB, frozen) | 4.222 | 10.009 | 11.204 | yes | yes |
| LMS RMSE | 0.297 | 0.521 | 0.482 | yes | no |
| LMS MAE | 0.233 | 0.455 | 0.402 | yes | no |
| LMS SSIM (global, Zhan) | 0.439 | -0.124 | 0.084 | yes | no |
| LMS SSIM (7x7 window) | 0.091 | -0.009 | 0.022 | yes | no |
| waveform RMSE | 0.101 | 0.117 | 0.149 | yes | yes |
| waveform MAE | 0.074 | 0.092 | 0.113 | yes | yes |
| waveform SSIM (global, Zhan) | 0.378 | 0.235 | 0.237 | yes | no |
| ST-SIM | 0.055 | 0.025 | 0.038 | **no** | no |
| SPQI | 0.016 | 0.003 | 0.005 | yes | no |
| envelope SD error (dB) | 1.058 | 1.519 | 1.051 | **no** | no |
| classifier top-1 (material) | 0.629 | 0.050 | 0.000 | yes | no |
| classifier top-5 (material) | 0.781 | 0.125 | 0.054 | yes | no |

### Ours vs prior work (Wilcoxon over materials, Holm within each metric)

| Metric | Ours | Prior | ours | prior | p (Holm) | better |
|---|---|---|---|---|---|---|
| LSD raw (dB, frozen) | M1-steel | B4-zhan-weak | 5.128 | 4.622 | 0.088 | n.s. |
| LSD raw (dB, frozen) | AI1m-steel | B4-zhan-weak | 4.779 | 4.622 | 0.7 | n.s. |
| LMS RMSE | M1-steel | B4-zhan-weak | 0.361 | 0.273 | 5.3e-05 | prior |
| LMS RMSE | AI1m-steel | B4-zhan-weak | 0.354 | 0.273 | 0.00021 | prior |
| LMS MAE | M1-steel | B4-zhan-weak | 0.292 | 0.218 | 5.3e-05 | prior |
| LMS MAE | AI1m-steel | B4-zhan-weak | 0.285 | 0.218 | 0.00021 | prior |
| LMS SSIM (global, Zhan) | M1-steel | B4-zhan-weak | 0.213 | 0.451 | 0.002 | prior |
| LMS SSIM (global, Zhan) | AI1m-steel | B4-zhan-weak | 0.245 | 0.451 | 0.0083 | prior |
| LMS SSIM (7x7 window) | M1-steel | B4-zhan-weak | 0.043 | 0.095 | 3.8e-06 | prior |
| LMS SSIM (7x7 window) | AI1m-steel | B4-zhan-weak | 0.043 | 0.095 | 9.5e-06 | prior |
| waveform RMSE | M1-steel | B4-zhan-weak | 0.094 | 0.088 | 0.031 | prior |
| waveform RMSE | AI1m-steel | B4-zhan-weak | 0.096 | 0.088 | 0.031 | prior |
| waveform MAE | M1-steel | B4-zhan-weak | 0.073 | 0.067 | 0.015 | prior |
| waveform MAE | AI1m-steel | B4-zhan-weak | 0.074 | 0.067 | 0.017 | prior |
| waveform SSIM (global, Zhan) | M1-steel | B4-zhan-weak | 0.399 | 0.427 | 0.08 | n.s. |
| waveform SSIM (global, Zhan) | AI1m-steel | B4-zhan-weak | 0.390 | 0.427 | 0.097 | n.s. |
| ST-SIM | M1-steel | B4-zhan-weak | 0.029 | 0.035 | 0.92 | n.s. |
| ST-SIM | AI1m-steel | B4-zhan-weak | 0.027 | 0.035 | 0.92 | n.s. |
| SPQI | M1-steel | B4-zhan-weak | 0.007 | 0.009 | 0.014 | prior |
| SPQI | AI1m-steel | B4-zhan-weak | 0.006 | 0.009 | 0.00064 | prior |
| envelope SD error (dB) | M1-steel | B4-zhan-weak | 1.360 | 0.943 | 0.00064 | prior |
| envelope SD error (dB) | AI1m-steel | B4-zhan-weak | 1.310 | 0.943 | 0.0037 | prior |
| classifier top-1 (material) | M1-steel | B4-zhan-weak | 0.100 | 0.225 | 0.67 | n.s. |
| classifier top-1 (material) | AI1m-steel | B4-zhan-weak | 0.100 | 0.225 | 0.67 | n.s. |
| classifier top-5 (material) | M1-steel | B4-zhan-weak | 0.275 | 0.362 | 1 | n.s. |
| classifier top-5 (material) | AI1m-steel | B4-zhan-weak | 0.250 | 0.362 | 1 | n.s. |

## Seen vs unseen materials, same recordings

unseen − seen on the recordings tested in both splits (Holm within each metric).

| Metric | Method | unseen | seen | difference [95 % CI] | p (Holm) |
|---|---|---|---|---|---|
| LSD raw (dB, frozen) | B0-freqshift | 19.501 | 19.473 | +0.028 [-0.028, +0.096] | 0.65 |
| LSD raw (dB, frozen) | B1-global-mean | 10.103 | 10.009 | +0.093 [+0.010, +0.175] | 0.19 |
| LSD raw (dB, frozen) | B2-A-logmel | 10.200 | 7.940 | +2.260 [-0.085, +4.978] | 0.23 |
| LSD raw (dB, frozen) | B2-I-resnet50 | 10.745 | 4.478 | +6.267 [+2.820, +9.947] | 0.011 |
| LSD raw (dB, frozen) | B2-AI-logmel+resnet50 | 9.973 | 6.062 | +3.911 [+0.295, +7.636] | 0.22 |
| LSD raw (dB, frozen) | B3-spectrum-logmel-k20 | 9.293 | 8.663 | +0.630 [+0.196, +1.091] | 0.15 |
| LSD raw (dB, frozen) | M1-steel | 6.974 | 5.128 | +1.847 [+0.981, +2.809] | 0.0015 |
| LSD raw (dB, frozen) | I1-steel | 8.341 | 6.984 | +1.357 [+0.160, +2.504] | 0.082 |
| LSD raw (dB, frozen) | AI1m-steel | 6.452 | 4.779 | +1.673 [+0.655, +2.745] | 0.019 |
| LSD raw (dB, frozen) | M1-steel-from-finger-sound | 7.949 | 5.371 | +2.578 [+1.292, +4.027] | 0.0071 |
| LSD raw (dB, frozen) | B4-zhan-weak | 6.062 | 4.622 | +1.440 [+0.513, +2.293] | 0.014 |
| LMS RMSE | B0-freqshift | 0.597 | 0.598 | -0.001 [-0.003, -0.000] | 0.16 |
| LMS RMSE | B1-global-mean | 0.523 | 0.521 | +0.002 [+0.000, +0.003] | 0.17 |
| LMS RMSE | B2-A-logmel | 0.461 | 0.393 | +0.069 [-0.003, +0.153] | 0.17 |
| LMS RMSE | B2-I-resnet50 | 0.473 | 0.299 | +0.174 [+0.068, +0.292] | 0.0085 |
| LMS RMSE | B2-AI-logmel+resnet50 | 0.462 | 0.343 | +0.119 [+0.022, +0.221] | 0.16 |
| LMS RMSE | B3-spectrum-logmel-k20 | 0.501 | 0.480 | +0.021 [+0.006, +0.038] | 0.16 |
| LMS RMSE | M1-steel | 0.414 | 0.361 | +0.052 [+0.020, +0.085] | 0.045 |
| LMS RMSE | I1-steel | 0.479 | 0.427 | +0.052 [+0.011, +0.089] | 0.013 |
| LMS RMSE | AI1m-steel | 0.406 | 0.354 | +0.052 [+0.022, +0.086] | 0.13 |
| LMS RMSE | M1-steel-from-finger-sound | 0.445 | 0.361 | +0.084 [+0.037, +0.132] | 0.022 |
| LMS RMSE | B4-zhan-weak | 0.325 | 0.273 | +0.052 [+0.025, +0.078] | 0.0043 |
| LMS MAE | B0-freqshift | 0.506 | 0.507 | -0.001 [-0.002, +0.000] | 0.21 |
| LMS MAE | B1-global-mean | 0.457 | 0.455 | +0.002 [+0.000, +0.004] | 0.21 |
| LMS MAE | B2-A-logmel | 0.385 | 0.320 | +0.065 [-0.001, +0.144] | 0.21 |
| LMS MAE | B2-I-resnet50 | 0.395 | 0.234 | +0.161 [+0.062, +0.272] | 0.0071 |
| LMS MAE | B2-AI-logmel+resnet50 | 0.385 | 0.275 | +0.110 [+0.020, +0.205] | 0.15 |
| LMS MAE | B3-spectrum-logmel-k20 | 0.433 | 0.411 | +0.021 [+0.007, +0.038] | 0.15 |
| LMS MAE | M1-steel | 0.345 | 0.292 | +0.053 [+0.022, +0.085] | 0.03 |
| LMS MAE | I1-steel | 0.406 | 0.354 | +0.052 [+0.011, +0.091] | 0.029 |
| LMS MAE | AI1m-steel | 0.335 | 0.285 | +0.050 [+0.020, +0.083] | 0.14 |
| LMS MAE | M1-steel-from-finger-sound | 0.376 | 0.291 | +0.085 [+0.039, +0.134] | 0.021 |
| LMS MAE | B4-zhan-weak | 0.266 | 0.218 | +0.048 [+0.023, +0.072] | 0.0043 |
| LMS SSIM (global, Zhan) | B0-freqshift | 0.237 | 0.226 | +0.010 [+0.000, +0.029] | 0.42 |
| LMS SSIM (global, Zhan) | B1-global-mean | -0.131 | -0.124 | -0.007 [-0.010, -0.004] | 0.0043 |
| LMS SSIM (global, Zhan) | B2-A-logmel | 0.125 | 0.213 | -0.088 [-0.326, +0.156] | 0.42 |
| LMS SSIM (global, Zhan) | B2-I-resnet50 | 0.174 | 0.425 | -0.251 [-0.500, +0.019] | 0.29 |
| LMS SSIM (global, Zhan) | B2-AI-logmel+resnet50 | 0.174 | 0.288 | -0.114 [-0.353, +0.124] | 0.42 |
| LMS SSIM (global, Zhan) | B3-spectrum-logmel-k20 | -0.018 | 0.008 | -0.025 [-0.064, +0.011] | 0.42 |
| LMS SSIM (global, Zhan) | M1-steel | 0.111 | 0.213 | -0.102 [-0.160, -0.045] | 0.075 |
| LMS SSIM (global, Zhan) | I1-steel | 0.029 | 0.103 | -0.074 [-0.182, +0.038] | 0.29 |
| LMS SSIM (global, Zhan) | AI1m-steel | 0.158 | 0.245 | -0.086 [-0.142, -0.036] | 0.05 |
| LMS SSIM (global, Zhan) | M1-steel-from-finger-sound | 0.052 | 0.225 | -0.174 [-0.269, -0.075] | 0.014 |
| LMS SSIM (global, Zhan) | B4-zhan-weak | 0.346 | 0.451 | -0.105 [-0.259, +0.063] | 0.075 |
| LMS SSIM (7x7 window) | B0-freqshift | 0.053 | 0.053 | +0.000 [-0.000, +0.001] | 0.23 |
| LMS SSIM (7x7 window) | B1-global-mean | -0.010 | -0.009 | -0.001 [-0.001, -0.000] | 0.077 |
| LMS SSIM (7x7 window) | B2-A-logmel | 0.028 | 0.053 | -0.025 [-0.042, -0.009] | 0.051 |
| LMS SSIM (7x7 window) | B2-I-resnet50 | 0.025 | 0.111 | -0.086 [-0.163, -0.027] | 0.0059 |
| LMS SSIM (7x7 window) | B2-AI-logmel+resnet50 | 0.033 | 0.059 | -0.026 [-0.051, -0.000] | 0.23 |
| LMS SSIM (7x7 window) | B3-spectrum-logmel-k20 | 0.004 | 0.009 | -0.005 [-0.010, -0.001] | 0.23 |
| LMS SSIM (7x7 window) | M1-steel | 0.026 | 0.043 | -0.017 [-0.026, -0.009] | 0.0097 |
| LMS SSIM (7x7 window) | I1-steel | 0.006 | 0.018 | -0.013 [-0.023, -0.002] | 0.051 |
| LMS SSIM (7x7 window) | AI1m-steel | 0.029 | 0.043 | -0.014 [-0.023, -0.006] | 0.051 |
| LMS SSIM (7x7 window) | M1-steel-from-finger-sound | 0.015 | 0.041 | -0.027 [-0.041, -0.013] | 0.0077 |
| LMS SSIM (7x7 window) | B4-zhan-weak | 0.070 | 0.095 | -0.025 [-0.036, -0.013] | 0.0029 |
| waveform RMSE | B0-freqshift | 0.217 | 0.220 | -0.004 [-0.007, -0.000] | 0.1 |
| waveform RMSE | B1-global-mean | 0.116 | 0.117 | -0.001 [-0.002, +0.001] | 0.86 |
| waveform RMSE | B2-A-logmel | 0.151 | 0.142 | +0.010 [-0.015, +0.039] | 1 |
| waveform RMSE | B2-I-resnet50 | 0.177 | 0.099 | +0.079 [+0.032, +0.133] | 0.11 |
| waveform RMSE | B2-AI-logmel+resnet50 | 0.158 | 0.123 | +0.035 [-0.001, +0.075] | 0.86 |
| waveform RMSE | B3-spectrum-logmel-k20 | 0.119 | 0.116 | +0.004 [-0.002, +0.010] | 1 |
| waveform RMSE | M1-steel | 0.101 | 0.094 | +0.006 [-0.002, +0.014] | 0.86 |
| waveform RMSE | I1-steel | 0.120 | 0.111 | +0.009 [-0.001, +0.018] | 0.36 |
| waveform RMSE | AI1m-steel | 0.104 | 0.096 | +0.008 [-0.000, +0.019] | 0.86 |
| waveform RMSE | M1-steel-from-finger-sound | 0.107 | 0.097 | +0.010 [+0.002, +0.019] | 0.43 |
| waveform RMSE | B4-zhan-weak | 0.091 | 0.088 | +0.003 [-0.002, +0.007] | 1 |
| waveform MAE | B0-freqshift | 0.168 | 0.171 | -0.003 [-0.006, +0.000] | 0.1 |
| waveform MAE | B1-global-mean | 0.091 | 0.092 | -0.001 [-0.002, +0.001] | 0.74 |
| waveform MAE | B2-A-logmel | 0.116 | 0.107 | +0.008 [-0.010, +0.031] | 0.95 |
| waveform MAE | B2-I-resnet50 | 0.135 | 0.072 | +0.062 [+0.025, +0.104] | 0.1 |
| waveform MAE | B2-AI-logmel+resnet50 | 0.119 | 0.092 | +0.028 [+0.000, +0.058] | 0.74 |
| waveform MAE | B3-spectrum-logmel-k20 | 0.093 | 0.090 | +0.003 [-0.002, +0.008] | 0.95 |
| waveform MAE | M1-steel | 0.078 | 0.073 | +0.005 [-0.001, +0.012] | 0.74 |
| waveform MAE | I1-steel | 0.094 | 0.087 | +0.007 [-0.000, +0.015] | 0.33 |
| waveform MAE | AI1m-steel | 0.081 | 0.074 | +0.007 [-0.000, +0.015] | 0.74 |
| waveform MAE | M1-steel-from-finger-sound | 0.083 | 0.074 | +0.009 [+0.002, +0.016] | 0.33 |
| waveform MAE | B4-zhan-weak | 0.070 | 0.067 | +0.003 [-0.001, +0.006] | 0.94 |
| waveform SSIM (global, Zhan) | B0-freqshift | 0.249 | 0.238 | +0.011 [+0.007, +0.016] | 0.00069 |
| waveform SSIM (global, Zhan) | B1-global-mean | 0.236 | 0.235 | +0.001 [-0.004, +0.005] | 1 |
| waveform SSIM (global, Zhan) | B2-A-logmel | 0.273 | 0.295 | -0.022 [-0.103, +0.054] | 1 |
| waveform SSIM (global, Zhan) | B2-I-resnet50 | 0.221 | 0.366 | -0.145 [-0.271, -0.010] | 0.19 |
| waveform SSIM (global, Zhan) | B2-AI-logmel+resnet50 | 0.260 | 0.346 | -0.086 [-0.205, +0.030] | 1 |
| waveform SSIM (global, Zhan) | B3-spectrum-logmel-k20 | 0.282 | 0.294 | -0.012 [-0.033, +0.007] | 1 |
| waveform SSIM (global, Zhan) | M1-steel | 0.353 | 0.399 | -0.045 [-0.082, -0.012] | 0.43 |
| waveform SSIM (global, Zhan) | I1-steel | 0.267 | 0.303 | -0.036 [-0.077, +0.007] | 0.43 |
| waveform SSIM (global, Zhan) | AI1m-steel | 0.349 | 0.390 | -0.041 [-0.078, -0.005] | 0.63 |
| waveform SSIM (global, Zhan) | M1-steel-from-finger-sound | 0.315 | 0.380 | -0.065 [-0.122, -0.013] | 0.14 |
| waveform SSIM (global, Zhan) | B4-zhan-weak | 0.415 | 0.427 | -0.012 [-0.039, +0.012] | 1 |
| ST-SIM | B0-freqshift | 0.033 | 0.033 | -0.000 [-0.000, -0.000] | 0.15 |
| ST-SIM | B1-global-mean | 0.025 | 0.025 | -0.000 [-0.000, +0.000] | 1 |
| ST-SIM | B2-A-logmel | 0.057 | 0.058 | -0.001 [-0.034, +0.030] | 1 |
| ST-SIM | B2-I-resnet50 | 0.025 | 0.077 | -0.052 [-0.103, -0.013] | 0.31 |
| ST-SIM | B2-AI-logmel+resnet50 | 0.053 | 0.050 | +0.002 [-0.022, +0.027] | 1 |
| ST-SIM | B3-spectrum-logmel-k20 | 0.026 | 0.028 | -0.002 [-0.004, +0.000] | 1 |
| ST-SIM | M1-steel | 0.027 | 0.029 | -0.002 [-0.005, +0.000] | 1 |
| ST-SIM | I1-steel | 0.026 | 0.028 | -0.002 [-0.004, -0.000] | 0.74 |
| ST-SIM | AI1m-steel | 0.026 | 0.027 | -0.000 [-0.002, +0.002] | 1 |
| ST-SIM | M1-steel-from-finger-sound | 0.026 | 0.029 | -0.003 [-0.005, -0.001] | 0.16 |
| ST-SIM | B4-zhan-weak | 0.045 | 0.035 | +0.010 [-0.017, +0.037] | 1 |
| SPQI | B0-freqshift | 0.001 | 0.001 | +0.000 [-0.000, +0.000] | 1 |
| SPQI | B1-global-mean | 0.003 | 0.003 | -0.000 [-0.000, +0.000] | 0.046 |
| SPQI | B2-A-logmel | 0.006 | 0.006 | -0.000 [-0.002, +0.002] | 1 |
| SPQI | B2-I-resnet50 | 0.004 | 0.022 | -0.018 [-0.039, -0.003] | 0.049 |
| SPQI | B2-AI-logmel+resnet50 | 0.007 | 0.008 | -0.001 [-0.004, +0.003] | 1 |
| SPQI | B3-spectrum-logmel-k20 | 0.004 | 0.004 | +0.000 [-0.000, +0.001] | 1 |
| SPQI | M1-steel | 0.005 | 0.007 | -0.002 [-0.003, -0.000] | 0.21 |
| SPQI | I1-steel | 0.003 | 0.003 | -0.000 [-0.001, +0.000] | 1 |
| SPQI | AI1m-steel | 0.005 | 0.006 | -0.001 [-0.003, +0.001] | 0.5 |
| SPQI | M1-steel-from-finger-sound | 0.004 | 0.005 | -0.001 [-0.003, +0.000] | 0.049 |
| SPQI | B4-zhan-weak | 0.007 | 0.009 | -0.002 [-0.004, +0.000] | 0.21 |
| classifier top-1 (material) | B0-freqshift | 0.000 | 0.000 | +0.000 [+0.000, +0.000] | 1 |
| classifier top-1 (material) | B1-global-mean | 0.050 | 0.050 | +0.000 [+0.000, +0.000] | 1 |
| classifier top-1 (material) | B2-A-logmel | 0.000 | 0.383 | -0.383 [-0.650, -0.133] | 0.62 |
| classifier top-1 (material) | B2-I-resnet50 | 0.000 | 1.000 | -1.000 [-1.000, -1.000] | 0.043 |
| classifier top-1 (material) | B2-AI-logmel+resnet50 | 0.000 | 0.812 | -0.812 [-1.000, -0.438] | 1 |
| classifier top-1 (material) | B3-spectrum-logmel-k20 | 0.050 | 0.050 | +0.000 [+0.000, +0.000] | 1 |
| classifier top-1 (material) | M1-steel | 0.100 | 0.100 | +0.000 [-0.075, +0.075] | 1 |
| classifier top-1 (material) | I1-steel | 0.050 | 0.050 | +0.000 [+0.000, +0.000] | 1 |
| classifier top-1 (material) | AI1m-steel | 0.050 | 0.100 | -0.050 [-0.150, +0.000] | 1 |
| classifier top-1 (material) | M1-steel-from-finger-sound | 0.000 | 0.075 | -0.075 [-0.200, +0.000] | 1 |
| classifier top-1 (material) | B4-zhan-weak | 0.000 | 0.225 | -0.225 [-0.425, -0.050] | 0.62 |
| classifier top-5 (material) | B0-freqshift | 0.050 | 0.050 | +0.000 [+0.000, +0.000] | 1 |
| classifier top-5 (material) | B1-global-mean | 0.125 | 0.125 | +0.000 [+0.000, +0.000] | 1 |
| classifier top-5 (material) | B2-A-logmel | 0.050 | 0.483 | -0.433 [-0.700, -0.183] | 0.31 |
| classifier top-5 (material) | B2-I-resnet50 | 0.333 | 1.000 | -0.667 [-1.000, -0.333] | 0.31 |
| classifier top-5 (material) | B2-AI-logmel+resnet50 | 0.500 | 0.812 | -0.312 [-1.000, +0.375] | 1 |
| classifier top-5 (material) | B3-spectrum-logmel-k20 | 0.125 | 0.125 | +0.000 [+0.000, +0.000] | 1 |
| classifier top-5 (material) | M1-steel | 0.200 | 0.275 | -0.075 [-0.200, +0.000] | 1 |
| classifier top-5 (material) | I1-steel | 0.075 | 0.050 | +0.025 [+0.000, +0.075] | 1 |
| classifier top-5 (material) | AI1m-steel | 0.100 | 0.250 | -0.150 [-0.300, -0.025] | 1 |
| classifier top-5 (material) | M1-steel-from-finger-sound | 0.100 | 0.175 | -0.075 [-0.275, +0.125] | 1 |
| classifier top-5 (material) | B4-zhan-weak | 0.087 | 0.362 | -0.275 [-0.450, -0.100] | 0.17 |
