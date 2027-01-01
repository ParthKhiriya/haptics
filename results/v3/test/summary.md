# Round 3, test materials. Final model: S-AI1+K

Generated file. Mean over materials; ↑ higher is better, ↓ lower is better. Every number that was fixed in advance is shown, whichever method wins. These metrics are secondary: raw LSD stays the primary metric.

Paired metrics undo the sound–vibration cutting offset and use the overlap, on recordings with a known offset.

## unseen_material_5fold

### Zhan 2024 metrics and haptic quality indices

| Method | LSD raw (dB, frozen) ↓ | LMS RMSE ↓ | LMS MAE ↓ | LMS SSIM (global, Zhan) ↑ | LMS SSIM (7x7 window) ↑ | waveform RMSE ↓ | waveform MAE ↓ | waveform SSIM (global, Zhan) ↑ | ST-SIM ↑ | SPQI ↑ | envelope SD error (dB) ↓ | envelope correlation ↑ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| REF-ceiling | 3.99 | 0.312 | 0.243 | 0.447 | 0.079 | 0.154 | 0.117 | 0.287 | 0.058 | 0.018 | 1.03 | 0.021 |
| B1-global-mean | 6.82 | 0.393 | 0.325 | 0.096 | 0.023 | 0.136 | 0.105 | 0.250 | 0.036 | 0.010 | 1.43 | 0.006 |
| S-B1 | 6.75 | 0.324 | 0.266 | 0.219 | 0.100 | 0.135 | 0.102 | 0.254 | 0.088 | 0.012 | 0.87 | 0.564 |
| B4-zhan | 4.44 | 0.265 | 0.210 | 0.514 | 0.098 | 0.139 | 0.106 | 0.305 | 0.044 | 0.014 | 0.76 | 0.469 |
| S-B4 | 4.32 | 0.261 | 0.206 | 0.509 | 0.184 | 0.140 | 0.105 | 0.307 | 0.089 | 0.015 | 0.86 | 0.572 |
| B5-cai | 6.20 | 0.302 | 0.242 | 0.309 | 0.069 | 0.135 | 0.104 | 0.282 | 0.042 | 0.012 | 1.60 | 0.001 |
| N-B5 | 6.14 | 0.339 | 0.271 | 0.267 | 0.045 | 0.133 | 0.102 | 0.296 | 0.037 | 0.011 | 1.39 | 0.009 |
| I1-cnn-image | 5.71 | 0.370 | 0.301 | 0.207 | 0.031 | 0.139 | 0.107 | 0.277 | 0.036 | 0.010 | 1.42 | 0.006 |
| N-I1 | 5.62 | 0.331 | 0.264 | 0.319 | 0.048 | 0.138 | 0.106 | 0.280 | 0.037 | 0.010 | 1.39 | 0.007 |
| M2-cnn-segments-paired | 4.34 | 0.352 | 0.282 | 0.240 | 0.039 | 0.145 | 0.112 | 0.296 | 0.037 | 0.010 | 1.41 | 0.006 |
| S-M2 | 4.21 | 0.261 | 0.206 | 0.505 | 0.188 | 0.142 | 0.106 | 0.301 | 0.090 | 0.013 | 0.86 | 0.571 |
| AI1-cnn-audio+image | 4.21 | 0.349 | 0.279 | 0.250 | 0.040 | 0.145 | 0.112 | 0.297 | 0.037 | 0.010 | 1.41 | 0.006 |
| S-AI1 | 4.09 | 0.258 | 0.203 | 0.516 | 0.192 | 0.142 | 0.106 | 0.302 | 0.091 | 0.014 | 0.86 | 0.571 |
| S-M2+K | 4.08 | 0.258 | 0.204 | 0.502 | 0.191 | 0.141 | 0.106 | 0.304 | 0.090 | 0.014 | 0.85 | 0.572 |
| S-AI1+K | 3.94 | 0.255 | 0.200 | 0.522 | 0.196 | 0.141 | 0.106 | 0.306 | 0.091 | 0.014 | 0.86 | 0.572 |
| N-AI1+K | 3.94 | 0.301 | 0.237 | 0.444 | 0.059 | 0.143 | 0.111 | 0.304 | 0.039 | 0.010 | 1.37 | 0.009 |
| B0-freqshift | 23.38 | 0.658 | 0.569 | 0.120 | 0.058 | 0.161 | 0.120 | 0.289 | 0.073 | 0.009 | 1.27 | 0.489 |
| B2-A-logmel | 6.06 | 0.352 | 0.279 | 0.316 | 0.050 | 0.158 | 0.121 | 0.288 | 0.043 | 0.012 | 1.03 | 0.011 |
| B2-I-resnet50 | 7.91 | 0.394 | 0.318 | 0.194 | 0.040 | 0.175 | 0.134 | 0.242 | 0.041 | 0.010 | 1.23 | -0.000 |
| B2-AI-logmel+resnet50 | 6.32 | 0.354 | 0.281 | 0.337 | 0.049 | 0.155 | 0.119 | 0.290 | 0.045 | 0.011 | 1.11 | 0.006 |
| B3-spectrum-logmel-k20 | 4.95 | 0.351 | 0.281 | 0.258 | 0.039 | 0.139 | 0.108 | 0.315 | 0.037 | 0.012 | 1.42 | 0.007 |
| TV-frames-M2 | 4.38 | 0.341 | 0.271 | 0.314 | 0.047 | 0.143 | 0.108 | 0.304 | 0.042 | 0.012 | 0.85 | 0.334 |
| TV-frames-AI1 | 4.24 | 0.338 | 0.268 | 0.319 | 0.048 | 0.143 | 0.109 | 0.303 | 0.042 | 0.012 | 0.80 | 0.344 |
| S-K | 4.02 | 0.257 | 0.202 | 0.506 | 0.192 | 0.142 | 0.107 | 0.308 | 0.091 | 0.014 | 0.86 | 0.571 |
| S-K-sound | 4.19 | 0.261 | 0.207 | 0.484 | 0.186 | 0.142 | 0.106 | 0.305 | 0.091 | 0.014 | 0.85 | 0.571 |
| REF-floor | 9.32 | 0.433 | 0.353 | 0.103 | 0.029 | 0.166 | 0.125 | 0.230 | 0.041 | 0.011 | 1.39 | -0.008 |

### Cai 2021 metrics

Classifier trained on real recordings; clips of materials without a second independent recording are left out.

| Method | top-1 ↑ | top-5 ↑ | 8 categories, balanced ↑ | FID ↓ | KID x1000 [95 % CI] ↓ |
|---|---|---|---|---|---|
| REF-self | 57.6 % | 85.0 % | 47.9 % | n/a | n/a |
| REF-ceiling | 58.9 % | 86.0 % | 51.8 % | 3.0 | -0.20 [-0.28, -0.12] |
| B1-global-mean | 0.9 % | 2.8 % | 12.5 % | 89.8 | 92.23 [85.04, 99.42] |
| S-B1 | 1.4 % | 3.6 % | 15.2 % | 36.3 | 24.66 [22.49, 26.84] |
| B4-zhan | 3.7 % | 9.6 % | 14.1 % | 84.3 | 91.16 [86.50, 95.81] |
| S-B4 | 3.7 % | 12.9 % | 20.8 % | 29.9 | 19.94 [17.69, 22.18] |
| B5-cai | 1.0 % | 3.4 % | 7.7 % | 224.5 | 290.54 [286.21, 294.87] |
| N-B5 | 0.5 % | 3.7 % | 22.2 % | 60.9 | 54.23 [47.28, 61.17] |
| I1-cnn-image | 0.7 % | 3.7 % | 13.0 % | 87.2 | 89.63 [82.04, 97.21] |
| N-I1 | 0.6 % | 3.9 % | 22.0 % | 56.7 | 46.99 [40.85, 53.12] |
| M2-cnn-segments-paired | 1.3 % | 4.9 % | 12.1 % | 82.8 | 84.77 [78.13, 91.41] |
| S-M2 | 2.2 % | 9.5 % | 13.4 % | 33.1 | 23.25 [21.21, 25.29] |
| AI1-cnn-audio+image | 0.7 % | 6.6 % | 13.8 % | 82.5 | 84.45 [77.57, 91.33] |
| S-AI1 | 1.8 % | 10.5 % | 26.1 % | 33.0 | 23.25 [21.18, 25.31] |
| S-M2+K | 2.1 % | 9.8 % | 15.9 % | 33.2 | 23.25 [21.17, 25.34] |
| S-AI1+K | 2.4 % | 10.5 % | 20.1 % | 33.1 | 23.24 [21.21, 25.27] |
| N-AI1+K | 1.6 % | 10.3 % | 28.0 % | 51.1 | 41.04 [34.66, 47.42] |
| B0-freqshift | 0.9 % | 3.3 % | 12.5 % | 179.8 | 206.04 [198.12, 213.96] |
| B2-A-logmel | 2.7 % | 9.4 % | 32.5 % | 8.9 | 0.65 [-0.06, 1.36] |
| B2-I-resnet50 | 0.9 % | 5.5 % | 41.6 % | 24.8 | 1.92 [0.30, 3.54] |
| B2-AI-logmel+resnet50 | 2.3 % | 10.5 % | 36.1 % | 10.6 | 0.96 [-0.31, 2.23] |
| B3-spectrum-logmel-k20 | 0.8 % | 3.5 % | 12.5 % | 82.9 | 84.89 [78.07, 91.70] |
| TV-frames-M2 | 1.0 % | 6.0 % | 11.2 % | 46.6 | 36.53 [33.02, 40.05] |
| TV-frames-AI1 | 0.8 % | 6.7 % | 14.9 % | 44.7 | 34.80 [32.12, 37.48] |
| S-K | 1.2 % | 11.6 % | 20.2 % | 32.9 | 23.08 [21.10, 25.06] |
| S-K-sound | 2.9 % | 10.6 % | 16.4 % | 33.1 | 23.22 [21.12, 25.33] |
| REF-floor | 0.2 % | 2.5 % | 14.6 % | 4.0 | -0.22 [-0.36, -0.08] |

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
| classifier top-1 (material) | 0.589 | 0.009 | 0.002 | yes | no |
| classifier top-5 (material) | 0.860 | 0.028 | 0.025 | yes | yes |

### Ours vs prior work (Wilcoxon over materials, Holm within each metric)

| Metric | Ours | Prior | ours | prior | p (Holm) | better |
|---|---|---|---|---|---|---|
| LSD raw (dB, frozen) | S-AI1+K | B4-zhan | 3.942 | 4.442 | 1.1e-07 | ours |
| LSD raw (dB, frozen) | S-AI1+K | S-B4 | 3.942 | 4.322 | 6.5e-05 | ours |
| LSD raw (dB, frozen) | S-M2+K | B4-zhan | 4.082 | 4.442 | 3e-06 | ours |
| LSD raw (dB, frozen) | S-M2+K | S-B4 | 4.082 | 4.322 | 0.00037 | ours |
| LMS RMSE | S-AI1+K | B4-zhan | 0.255 | 0.265 | 2.5e-05 | ours |
| LMS RMSE | S-AI1+K | S-B4 | 0.255 | 0.261 | 0.0024 | ours |
| LMS RMSE | S-M2+K | B4-zhan | 0.258 | 0.265 | 0.0024 | ours |
| LMS RMSE | S-M2+K | S-B4 | 0.258 | 0.261 | 0.029 | ours |
| LMS MAE | S-AI1+K | B4-zhan | 0.200 | 0.210 | 1.5e-05 | ours |
| LMS MAE | S-AI1+K | S-B4 | 0.200 | 0.206 | 0.0012 | ours |
| LMS MAE | S-M2+K | B4-zhan | 0.204 | 0.210 | 0.0018 | ours |
| LMS MAE | S-M2+K | S-B4 | 0.204 | 0.206 | 0.018 | ours |
| LMS SSIM (global, Zhan) | S-AI1+K | B4-zhan | 0.522 | 0.514 | 1 | n.s. |
| LMS SSIM (global, Zhan) | S-AI1+K | S-B4 | 0.522 | 0.509 | 1 | n.s. |
| LMS SSIM (global, Zhan) | S-M2+K | B4-zhan | 0.502 | 0.514 | 1 | n.s. |
| LMS SSIM (global, Zhan) | S-M2+K | S-B4 | 0.502 | 0.509 | 1 | n.s. |
| LMS SSIM (7x7 window) | S-AI1+K | B4-zhan | 0.196 | 0.098 | 2.5e-27 | ours |
| LMS SSIM (7x7 window) | S-AI1+K | S-B4 | 0.196 | 0.184 | 0.00011 | ours |
| LMS SSIM (7x7 window) | S-M2+K | B4-zhan | 0.191 | 0.098 | 1.3e-25 | ours |
| LMS SSIM (7x7 window) | S-M2+K | S-B4 | 0.191 | 0.184 | 0.0048 | ours |
| waveform RMSE | S-AI1+K | B4-zhan | 0.141 | 0.139 | 1 | n.s. |
| waveform RMSE | S-AI1+K | S-B4 | 0.141 | 0.140 | 0.23 | n.s. |
| waveform RMSE | S-M2+K | B4-zhan | 0.141 | 0.139 | 1 | n.s. |
| waveform RMSE | S-M2+K | S-B4 | 0.141 | 0.140 | 0.15 | n.s. |
| waveform MAE | S-AI1+K | B4-zhan | 0.106 | 0.106 | 0.42 | n.s. |
| waveform MAE | S-AI1+K | S-B4 | 0.106 | 0.105 | 0.34 | n.s. |
| waveform MAE | S-M2+K | B4-zhan | 0.106 | 0.106 | 0.41 | n.s. |
| waveform MAE | S-M2+K | S-B4 | 0.106 | 0.105 | 0.31 | n.s. |
| waveform SSIM (global, Zhan) | S-AI1+K | B4-zhan | 0.306 | 0.305 | 1 | n.s. |
| waveform SSIM (global, Zhan) | S-AI1+K | S-B4 | 0.306 | 0.307 | 1 | n.s. |
| waveform SSIM (global, Zhan) | S-M2+K | B4-zhan | 0.304 | 0.305 | 1 | n.s. |
| waveform SSIM (global, Zhan) | S-M2+K | S-B4 | 0.304 | 0.307 | 1 | n.s. |
| ST-SIM | S-AI1+K | B4-zhan | 0.091 | 0.044 | 1.7e-10 | ours |
| ST-SIM | S-AI1+K | S-B4 | 0.091 | 0.089 | 0.34 | n.s. |
| ST-SIM | S-M2+K | B4-zhan | 0.090 | 0.044 | 1.7e-10 | ours |
| ST-SIM | S-M2+K | S-B4 | 0.090 | 0.089 | 0.34 | n.s. |
| SPQI | S-AI1+K | B4-zhan | 0.014 | 0.014 | 0.62 | n.s. |
| SPQI | S-AI1+K | S-B4 | 0.014 | 0.015 | 0.0014 | prior |
| SPQI | S-M2+K | B4-zhan | 0.014 | 0.014 | 0.62 | n.s. |
| SPQI | S-M2+K | S-B4 | 0.014 | 0.015 | 5.1e-05 | prior |
| envelope SD error (dB) | S-AI1+K | B4-zhan | 0.856 | 0.759 | 1e-05 | prior |
| envelope SD error (dB) | S-AI1+K | S-B4 | 0.856 | 0.858 | 0.71 | n.s. |
| envelope SD error (dB) | S-M2+K | B4-zhan | 0.855 | 0.759 | 1.1e-05 | prior |
| envelope SD error (dB) | S-M2+K | S-B4 | 0.855 | 0.858 | 0.71 | n.s. |
| envelope correlation | S-AI1+K | B4-zhan | 0.572 | 0.469 | 7.2e-23 | ours |
| envelope correlation | S-AI1+K | S-B4 | 0.572 | 0.572 | 1 | n.s. |
| envelope correlation | S-M2+K | B4-zhan | 0.572 | 0.469 | 7.2e-23 | ours |
| envelope correlation | S-M2+K | S-B4 | 0.572 | 0.572 | 1 | n.s. |
| classifier top-1 (material) | S-AI1+K | B4-zhan | 0.024 | 0.037 | 0.89 | n.s. |
| classifier top-1 (material) | S-AI1+K | S-B4 | 0.024 | 0.037 | 0.89 | n.s. |
| classifier top-1 (material) | S-M2+K | B4-zhan | 0.021 | 0.037 | 0.89 | n.s. |
| classifier top-1 (material) | S-M2+K | S-B4 | 0.021 | 0.037 | 0.86 | n.s. |
| classifier top-5 (material) | S-AI1+K | B4-zhan | 0.105 | 0.096 | 1 | n.s. |
| classifier top-5 (material) | S-AI1+K | S-B4 | 0.105 | 0.129 | 1 | n.s. |
| classifier top-5 (material) | S-M2+K | B4-zhan | 0.098 | 0.096 | 1 | n.s. |
| classifier top-5 (material) | S-M2+K | S-B4 | 0.098 | 0.129 | 0.63 | n.s. |

## seen_material_heldout_piece

### Zhan 2024 metrics and haptic quality indices

| Method | LSD raw (dB, frozen) ↓ | LMS RMSE ↓ | LMS MAE ↓ | LMS SSIM (global, Zhan) ↑ | LMS SSIM (7x7 window) ↑ | waveform RMSE ↓ | waveform MAE ↓ | waveform SSIM (global, Zhan) ↑ | ST-SIM ↑ | SPQI ↑ | envelope SD error (dB) ↓ | envelope correlation ↑ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| REF-ceiling | 3.80 | 0.296 | 0.231 | 0.490 | 0.085 | 0.093 | 0.070 | 0.375 | 0.063 | 0.021 | 0.97 | 0.037 |
| B1-global-mean | 6.36 | 0.380 | 0.313 | 0.163 | 0.020 | 0.096 | 0.074 | 0.313 | 0.032 | 0.005 | 1.30 | 0.007 |
| S-B1 | 6.32 | 0.312 | 0.252 | 0.409 | 0.092 | 0.095 | 0.070 | 0.330 | 0.085 | 0.008 | 0.90 | 0.495 |
| B4-zhan | 4.17 | 0.251 | 0.197 | 0.586 | 0.133 | 0.091 | 0.067 | 0.395 | 0.053 | 0.013 | 0.76 | 0.437 |
| S-B4 | 4.29 | 0.266 | 0.207 | 0.570 | 0.164 | 0.116 | 0.085 | 0.299 | 0.084 | 0.014 | 0.88 | 0.503 |
| B5-cai | 4.97 | 0.273 | 0.215 | 0.474 | 0.074 | 0.086 | 0.065 | 0.392 | 0.061 | 0.010 | 1.44 | -0.003 |
| N-B5 | 4.90 | 0.312 | 0.246 | 0.388 | 0.049 | 0.083 | 0.062 | 0.413 | 0.031 | 0.009 | 1.29 | 0.011 |
| I1-cnn-image | 5.19 | 0.346 | 0.279 | 0.282 | 0.033 | 0.092 | 0.070 | 0.369 | 0.032 | 0.006 | 1.30 | 0.008 |
| N-I1 | 5.12 | 0.314 | 0.249 | 0.439 | 0.048 | 0.091 | 0.069 | 0.373 | 0.033 | 0.006 | 1.27 | 0.008 |
| M2-cnn-segments-paired | 3.68 | 0.336 | 0.270 | 0.197 | 0.042 | 0.096 | 0.075 | 0.394 | 0.033 | 0.007 | 1.32 | 0.005 |
| S-M2 | 3.58 | 0.256 | 0.200 | 0.537 | 0.168 | 0.093 | 0.068 | 0.413 | 0.087 | 0.011 | 0.88 | 0.512 |
| AI1-cnn-audio+image | 3.49 | 0.332 | 0.266 | 0.204 | 0.043 | 0.092 | 0.071 | 0.396 | 0.033 | 0.008 | 1.33 | 0.005 |
| S-AI1 | 3.39 | 0.251 | 0.196 | 0.562 | 0.172 | 0.090 | 0.066 | 0.415 | 0.088 | 0.012 | 0.88 | 0.515 |
| S-M2+K | 3.59 | 0.251 | 0.197 | 0.574 | 0.168 | 0.088 | 0.064 | 0.422 | 0.086 | 0.012 | 0.90 | 0.506 |
| S-AI1+K | 3.47 | 0.249 | 0.195 | 0.591 | 0.171 | 0.087 | 0.064 | 0.423 | 0.086 | 0.013 | 0.90 | 0.509 |
| N-AI1+K | 3.47 | 0.289 | 0.228 | 0.483 | 0.060 | 0.088 | 0.067 | 0.410 | 0.035 | 0.008 | 1.30 | 0.010 |
| B0-freqshift | 20.88 | 0.598 | 0.516 | 0.232 | 0.063 | 0.139 | 0.099 | 0.323 | 0.062 | 0.005 | 1.50 | 0.430 |
| B2-A-logmel | 5.22 | 0.336 | 0.265 | 0.338 | 0.053 | 0.114 | 0.086 | 0.362 | 0.040 | 0.011 | 0.98 | 0.013 |
| B2-I-resnet50 | 3.96 | 0.308 | 0.241 | 0.453 | 0.060 | 0.093 | 0.069 | 0.393 | 0.053 | 0.011 | 1.08 | 0.034 |
| B2-AI-logmel+resnet50 | 4.01 | 0.314 | 0.247 | 0.444 | 0.060 | 0.092 | 0.069 | 0.374 | 0.034 | 0.011 | 0.88 | 0.024 |
| B3-spectrum-logmel-k20 | 4.89 | 0.340 | 0.274 | 0.200 | 0.038 | 0.088 | 0.067 | 0.402 | 0.034 | 0.009 | 1.32 | 0.012 |
| TV-frames-M2 | 3.68 | 0.317 | 0.249 | 0.326 | 0.054 | 0.095 | 0.070 | 0.395 | 0.044 | 0.010 | 0.86 | 0.335 |
| TV-frames-AI1 | 3.50 | 0.313 | 0.247 | 0.314 | 0.054 | 0.092 | 0.068 | 0.397 | 0.045 | 0.010 | 0.77 | 0.328 |
| S-K | 3.81 | 0.253 | 0.199 | 0.575 | 0.160 | 0.085 | 0.062 | 0.427 | 0.086 | 0.014 | 0.92 | 0.500 |
| S-K-sound | 3.97 | 0.257 | 0.203 | 0.530 | 0.157 | 0.085 | 0.063 | 0.425 | 0.085 | 0.014 | 0.92 | 0.499 |
| REF-floor | 8.78 | 0.414 | 0.336 | 0.160 | 0.032 | 0.132 | 0.100 | 0.284 | 0.043 | 0.008 | 1.38 | -0.003 |

### Cai 2021 metrics

Classifier trained on real recordings; clips of materials without a second independent recording are left out.

| Method | top-1 ↑ | top-5 ↑ | 8 categories, balanced ↑ | FID ↓ | KID x1000 [95 % CI] ↓ |
|---|---|---|---|---|---|
| REF-self | 55.2 % | 88.5 % | 53.0 % | n/a | n/a |
| REF-ceiling | 55.8 % | 88.8 % | 58.7 % | 20.0 | -1.07 [-1.82, -0.33] |
| B1-global-mean | 1.9 % | 3.1 % | 16.7 % | 101.3 | 93.87 [79.10, 108.65] |
| S-B1 | 1.3 % | 3.1 % | 22.9 % | 62.9 | 32.67 [23.00, 42.34] |
| B4-zhan | 11.6 % | 27.5 % | 32.3 % | 107.7 | 95.78 [85.26, 106.30] |
| S-B4 | 5.7 % | 20.4 % | 22.7 % | 67.6 | 31.81 [23.59, 40.02] |
| B5-cai | 1.9 % | 4.7 % | 14.6 % | 231.1 | 290.95 [274.93, 306.96] |
| N-B5 | 3.8 % | 5.8 % | 16.7 % | 78.7 | 61.26 [47.66, 74.85] |
| I1-cnn-image | 1.9 % | 3.5 % | 16.7 % | 100.3 | 92.58 [77.41, 107.76] |
| N-I1 | 1.9 % | 3.3 % | 24.9 % | 75.3 | 54.41 [43.02, 65.79] |
| M2-cnn-segments-paired | 2.8 % | 10.7 % | 16.2 % | 97.8 | 88.93 [73.04, 104.82] |
| S-M2 | 6.3 % | 16.0 % | 45.8 % | 59.2 | 28.55 [19.32, 37.77] |
| AI1-cnn-audio+image | 5.3 % | 19.2 % | 18.4 % | 99.9 | 92.02 [75.25, 108.78] |
| S-AI1 | 7.2 % | 16.4 % | 43.6 % | 59.0 | 28.81 [19.53, 38.10] |
| S-M2+K | 6.0 % | 14.8 % | 39.9 % | 58.9 | 28.46 [18.99, 37.92] |
| S-AI1+K | 9.1 % | 18.9 % | 47.3 % | 58.5 | 28.19 [18.84, 37.53] |
| N-AI1+K | 3.8 % | 21.1 % | 52.1 % | 71.5 | 47.66 [35.41, 59.91] |
| B0-freqshift | 0.0 % | 1.9 % | 20.5 % | 209.5 | 221.72 [201.50, 241.95] |
| B2-A-logmel | 34.0 % | 46.4 % | 39.9 % | 35.9 | 1.39 [-1.13, 3.92] |
| B2-I-resnet50 | 60.4 % | 84.9 % | 69.8 % | 43.1 | 4.12 [1.90, 6.34] |
| B2-AI-logmel+resnet50 | 53.2 % | 83.2 % | 51.8 % | 40.7 | 3.29 [0.01, 6.56] |
| B3-spectrum-logmel-k20 | 0.0 % | 4.1 % | 14.7 % | 98.4 | 90.23 [74.46, 106.00] |
| TV-frames-M2 | 1.9 % | 10.4 % | 12.9 % | 68.4 | 43.05 [33.01, 53.09] |
| TV-frames-AI1 | 0.9 % | 21.2 % | 18.1 % | 64.4 | 39.62 [30.49, 48.76] |
| S-K | 6.4 % | 19.2 % | 53.0 % | 57.5 | 26.73 [17.12, 36.33] |
| S-K-sound | 4.1 % | 14.0 % | 33.5 % | 57.6 | 26.98 [17.61, 36.35] |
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
| classifier top-1 (material) | 0.558 | 0.019 | 0.004 | yes | no |
| classifier top-5 (material) | 0.888 | 0.031 | 0.038 | yes | no |

### Ours vs prior work (Wilcoxon over materials, Holm within each metric)

| Metric | Ours | Prior | ours | prior | p (Holm) | better |
|---|---|---|---|---|---|---|
| LSD raw (dB, frozen) | S-AI1+K | B4-zhan | 3.472 | 4.168 | 0.00037 | ours |
| LSD raw (dB, frozen) | S-AI1+K | S-B4 | 3.472 | 4.287 | 6.6e-05 | ours |
| LSD raw (dB, frozen) | S-M2+K | B4-zhan | 3.591 | 4.168 | 0.00081 | ours |
| LSD raw (dB, frozen) | S-M2+K | S-B4 | 3.591 | 4.287 | 0.00037 | ours |
| LMS RMSE | S-AI1+K | B4-zhan | 0.249 | 0.251 | 1 | n.s. |
| LMS RMSE | S-AI1+K | S-B4 | 0.249 | 0.266 | 1.3e-05 | ours |
| LMS RMSE | S-M2+K | B4-zhan | 0.251 | 0.251 | 1 | n.s. |
| LMS RMSE | S-M2+K | S-B4 | 0.251 | 0.266 | 0.00036 | ours |
| LMS MAE | S-AI1+K | B4-zhan | 0.195 | 0.197 | 0.98 | n.s. |
| LMS MAE | S-AI1+K | S-B4 | 0.195 | 0.207 | 0.00015 | ours |
| LMS MAE | S-M2+K | B4-zhan | 0.197 | 0.197 | 0.98 | n.s. |
| LMS MAE | S-M2+K | S-B4 | 0.197 | 0.207 | 0.0014 | ours |
| LMS SSIM (global, Zhan) | S-AI1+K | B4-zhan | 0.591 | 0.586 | 1 | n.s. |
| LMS SSIM (global, Zhan) | S-AI1+K | S-B4 | 0.591 | 0.570 | 1 | n.s. |
| LMS SSIM (global, Zhan) | S-M2+K | B4-zhan | 0.574 | 0.586 | 1 | n.s. |
| LMS SSIM (global, Zhan) | S-M2+K | S-B4 | 0.574 | 0.570 | 1 | n.s. |
| LMS SSIM (7x7 window) | S-AI1+K | B4-zhan | 0.171 | 0.133 | 0.0093 | ours |
| LMS SSIM (7x7 window) | S-AI1+K | S-B4 | 0.171 | 0.164 | 0.48 | n.s. |
| LMS SSIM (7x7 window) | S-M2+K | B4-zhan | 0.168 | 0.133 | 0.011 | ours |
| LMS SSIM (7x7 window) | S-M2+K | S-B4 | 0.168 | 0.164 | 0.66 | n.s. |
| waveform RMSE | S-AI1+K | B4-zhan | 0.087 | 0.091 | 0.02 | ours |
| waveform RMSE | S-AI1+K | S-B4 | 0.087 | 0.116 | 4.5e-08 | ours |
| waveform RMSE | S-M2+K | B4-zhan | 0.088 | 0.091 | 0.03 | ours |
| waveform RMSE | S-M2+K | S-B4 | 0.088 | 0.116 | 8.8e-08 | ours |
| waveform MAE | S-AI1+K | B4-zhan | 0.064 | 0.067 | 0.00076 | ours |
| waveform MAE | S-AI1+K | S-B4 | 0.064 | 0.085 | 7.8e-09 | ours |
| waveform MAE | S-M2+K | B4-zhan | 0.064 | 0.067 | 0.0038 | ours |
| waveform MAE | S-M2+K | S-B4 | 0.064 | 0.085 | 2e-08 | ours |
| waveform SSIM (global, Zhan) | S-AI1+K | B4-zhan | 0.423 | 0.395 | 0.0079 | ours |
| waveform SSIM (global, Zhan) | S-AI1+K | S-B4 | 0.423 | 0.299 | 1.6e-07 | ours |
| waveform SSIM (global, Zhan) | S-M2+K | B4-zhan | 0.422 | 0.395 | 0.0079 | ours |
| waveform SSIM (global, Zhan) | S-M2+K | S-B4 | 0.422 | 0.299 | 2.9e-07 | ours |
| ST-SIM | S-AI1+K | B4-zhan | 0.086 | 0.053 | 0.1 | n.s. |
| ST-SIM | S-AI1+K | S-B4 | 0.086 | 0.084 | 0.44 | n.s. |
| ST-SIM | S-M2+K | B4-zhan | 0.086 | 0.053 | 0.1 | n.s. |
| ST-SIM | S-M2+K | S-B4 | 0.086 | 0.084 | 0.44 | n.s. |
| SPQI | S-AI1+K | B4-zhan | 0.013 | 0.013 | 0.35 | n.s. |
| SPQI | S-AI1+K | S-B4 | 0.013 | 0.014 | 0.3 | n.s. |
| SPQI | S-M2+K | B4-zhan | 0.012 | 0.013 | 0.3 | n.s. |
| SPQI | S-M2+K | S-B4 | 0.012 | 0.014 | 0.01 | prior |
| envelope SD error (dB) | S-AI1+K | B4-zhan | 0.898 | 0.756 | 1 | n.s. |
| envelope SD error (dB) | S-AI1+K | S-B4 | 0.898 | 0.876 | 1 | n.s. |
| envelope SD error (dB) | S-M2+K | B4-zhan | 0.897 | 0.756 | 1 | n.s. |
| envelope SD error (dB) | S-M2+K | S-B4 | 0.897 | 0.876 | 1 | n.s. |
| envelope correlation | S-AI1+K | B4-zhan | 0.509 | 0.437 | 0.011 | ours |
| envelope correlation | S-AI1+K | S-B4 | 0.509 | 0.503 | 0.24 | n.s. |
| envelope correlation | S-M2+K | B4-zhan | 0.506 | 0.437 | 0.011 | ours |
| envelope correlation | S-M2+K | S-B4 | 0.506 | 0.503 | 0.24 | n.s. |
| classifier top-1 (material) | S-AI1+K | B4-zhan | 0.091 | 0.116 | 1 | n.s. |
| classifier top-1 (material) | S-AI1+K | S-B4 | 0.091 | 0.057 | 1 | n.s. |
| classifier top-1 (material) | S-M2+K | B4-zhan | 0.060 | 0.116 | 1 | n.s. |
| classifier top-1 (material) | S-M2+K | S-B4 | 0.060 | 0.057 | 1 | n.s. |
| classifier top-5 (material) | S-AI1+K | B4-zhan | 0.189 | 0.275 | 0.76 | n.s. |
| classifier top-5 (material) | S-AI1+K | S-B4 | 0.189 | 0.204 | 1 | n.s. |
| classifier top-5 (material) | S-M2+K | B4-zhan | 0.148 | 0.275 | 0.36 | n.s. |
| classifier top-5 (material) | S-M2+K | S-B4 | 0.148 | 0.204 | 1 | n.s. |

## Seen vs unseen materials, same recordings

unseen − seen on the recordings tested in both splits (Holm within each metric).

| Metric | Method | unseen | seen | difference [95 % CI] | p (Holm) |
|---|---|---|---|---|---|
| LSD raw (dB, frozen) | B0-freqshift | 20.961 | 20.883 | +0.078 [+0.058, +0.100] | 5.2e-07 |
| LSD raw (dB, frozen) | B1-global-mean | 6.512 | 6.359 | +0.153 [+0.071, +0.231] | 0.0058 |
| LSD raw (dB, frozen) | B2-A-logmel | 6.502 | 5.217 | +1.285 [+0.730, +1.936] | 0.00011 |
| LSD raw (dB, frozen) | B2-I-resnet50 | 7.831 | 3.958 | +3.872 [+2.617, +5.199] | 3e-05 |
| LSD raw (dB, frozen) | B2-AI-logmel+resnet50 | 6.519 | 4.010 | +2.509 [+1.365, +3.686] | 2.9e-05 |
| LSD raw (dB, frozen) | B3-spectrum-logmel-k20 | 5.183 | 4.892 | +0.291 [+0.051, +0.554] | 0.081 |
| LSD raw (dB, frozen) | M2-cnn-segments-paired | 4.307 | 3.676 | +0.631 [+0.281, +1.007] | 0.0077 |
| LSD raw (dB, frozen) | I1-cnn-image | 5.407 | 5.193 | +0.214 [+0.059, +0.364] | 0.024 |
| LSD raw (dB, frozen) | AI1-cnn-audio+image | 4.209 | 3.491 | +0.718 [+0.373, +1.087] | 0.00099 |
| LSD raw (dB, frozen) | B4-zhan | 4.211 | 4.168 | +0.044 [-0.276, +0.370] | 0.6 |
| LSD raw (dB, frozen) | B5-cai | 5.393 | 4.965 | +0.427 [-0.041, +0.917] | 0.31 |
| LSD raw (dB, frozen) | TV-frames-M2 | 4.321 | 3.678 | +0.643 [+0.303, +1.008] | 0.0038 |
| LSD raw (dB, frozen) | TV-frames-AI1 | 4.233 | 3.497 | +0.736 [+0.385, +1.108] | 0.00099 |
| LSD raw (dB, frozen) | S-B1 | 6.475 | 6.316 | +0.158 [+0.075, +0.236] | 0.0054 |
| LSD raw (dB, frozen) | S-M2 | 4.219 | 3.576 | +0.643 [+0.281, +1.029] | 0.0094 |
| LSD raw (dB, frozen) | S-AI1 | 4.119 | 3.388 | +0.730 [+0.374, +1.109] | 0.0015 |
| LSD raw (dB, frozen) | N-I1 | 5.344 | 5.119 | +0.225 [+0.067, +0.378] | 0.021 |
| LSD raw (dB, frozen) | S-B4 | 4.107 | 4.287 | -0.180 [-0.518, +0.166] | 0.3 |
| LSD raw (dB, frozen) | N-B5 | 5.402 | 4.897 | +0.504 [+0.034, +0.993] | 0.3 |
| LSD raw (dB, frozen) | S-K | 4.229 | 3.805 | +0.423 [+0.264, +0.597] | 0.00023 |
| LSD raw (dB, frozen) | S-K-sound | 4.309 | 3.970 | +0.339 [+0.182, +0.501] | 0.0024 |
| LSD raw (dB, frozen) | S-AI1+K | 4.084 | 3.472 | +0.612 [+0.390, +0.857] | 2.9e-05 |
| LSD raw (dB, frozen) | N-AI1+K | 4.083 | 3.472 | +0.612 [+0.390, +0.857] | 2.9e-05 |
| LSD raw (dB, frozen) | S-M2+K | 4.167 | 3.591 | +0.576 [+0.369, +0.803] | 5.3e-05 |
| LMS RMSE | B0-freqshift | 0.601 | 0.598 | +0.003 [+0.001, +0.005] | 0.12 |
| LMS RMSE | B1-global-mean | 0.385 | 0.380 | +0.005 [+0.002, +0.007] | 0.0029 |
| LMS RMSE | B2-A-logmel | 0.359 | 0.336 | +0.022 [+0.007, +0.040] | 0.043 |
| LMS RMSE | B2-I-resnet50 | 0.382 | 0.308 | +0.074 [+0.042, +0.113] | 0.00037 |
| LMS RMSE | B2-AI-logmel+resnet50 | 0.338 | 0.314 | +0.025 [+0.003, +0.044] | 0.0035 |
| LMS RMSE | B3-spectrum-logmel-k20 | 0.343 | 0.340 | +0.003 [-0.004, +0.009] | 0.84 |
| LMS RMSE | M2-cnn-segments-paired | 0.339 | 0.336 | +0.002 [-0.009, +0.013] | 0.98 |
| LMS RMSE | I1-cnn-image | 0.353 | 0.346 | +0.007 [+0.004, +0.011] | 0.0033 |
| LMS RMSE | AI1-cnn-audio+image | 0.336 | 0.332 | +0.004 [-0.007, +0.014] | 1 |
| LMS RMSE | B4-zhan | 0.255 | 0.251 | +0.004 [-0.004, +0.011] | 1 |
| LMS RMSE | B5-cai | 0.290 | 0.273 | +0.017 [+0.005, +0.029] | 0.12 |
| LMS RMSE | TV-frames-M2 | 0.325 | 0.317 | +0.008 [+0.002, +0.015] | 0.061 |
| LMS RMSE | TV-frames-AI1 | 0.323 | 0.313 | +0.010 [+0.004, +0.017] | 0.094 |
| LMS RMSE | S-B1 | 0.316 | 0.312 | +0.004 [+0.002, +0.006] | 0.01 |
| LMS RMSE | S-M2 | 0.264 | 0.256 | +0.008 [+0.000, +0.014] | 0.077 |
| LMS RMSE | S-AI1 | 0.260 | 0.251 | +0.009 [+0.001, +0.016] | 0.061 |
| LMS RMSE | N-I1 | 0.319 | 0.314 | +0.005 [+0.002, +0.008] | 0.022 |
| LMS RMSE | S-B4 | 0.258 | 0.266 | -0.008 [-0.016, -0.000] | 0.077 |
| LMS RMSE | N-B5 | 0.321 | 0.312 | +0.009 [-0.001, +0.019] | 0.58 |
| LMS RMSE | S-K | 0.262 | 0.253 | +0.008 [+0.005, +0.013] | 0.0014 |
| LMS RMSE | S-K-sound | 0.264 | 0.257 | +0.007 [+0.004, +0.010] | 0.0044 |
| LMS RMSE | S-AI1+K | 0.258 | 0.249 | +0.009 [+0.005, +0.015] | 0.00029 |
| LMS RMSE | N-AI1+K | 0.297 | 0.289 | +0.008 [+0.004, +0.013] | 0.0055 |
| LMS RMSE | S-M2+K | 0.261 | 0.251 | +0.010 [+0.006, +0.014] | 6.5e-05 |
| LMS MAE | B0-freqshift | 0.519 | 0.516 | +0.002 [+0.001, +0.004] | 0.14 |
| LMS MAE | B1-global-mean | 0.318 | 0.313 | +0.004 [+0.002, +0.006] | 0.0039 |
| LMS MAE | B2-A-logmel | 0.284 | 0.265 | +0.019 [+0.006, +0.034] | 0.015 |
| LMS MAE | B2-I-resnet50 | 0.308 | 0.241 | +0.067 [+0.037, +0.104] | 0.0003 |
| LMS MAE | B2-AI-logmel+resnet50 | 0.266 | 0.247 | +0.019 [+0.001, +0.035] | 0.0034 |
| LMS MAE | B3-spectrum-logmel-k20 | 0.276 | 0.274 | +0.002 [-0.004, +0.008] | 0.7 |
| LMS MAE | M2-cnn-segments-paired | 0.272 | 0.270 | +0.002 [-0.008, +0.012] | 0.79 |
| LMS MAE | I1-cnn-image | 0.285 | 0.279 | +0.006 [+0.003, +0.010] | 0.0027 |
| LMS MAE | AI1-cnn-audio+image | 0.269 | 0.266 | +0.003 [-0.007, +0.013] | 0.87 |
| LMS MAE | B4-zhan | 0.200 | 0.197 | +0.003 [-0.003, +0.009] | 0.88 |
| LMS MAE | B5-cai | 0.230 | 0.215 | +0.014 [+0.004, +0.026] | 0.16 |
| LMS MAE | TV-frames-M2 | 0.258 | 0.249 | +0.008 [+0.003, +0.014] | 0.013 |
| LMS MAE | TV-frames-AI1 | 0.257 | 0.247 | +0.010 [+0.004, +0.017] | 0.055 |
| LMS MAE | S-B1 | 0.255 | 0.252 | +0.003 [+0.001, +0.006] | 0.018 |
| LMS MAE | S-M2 | 0.207 | 0.200 | +0.007 [+0.000, +0.012] | 0.066 |
| LMS MAE | S-AI1 | 0.204 | 0.196 | +0.008 [+0.001, +0.014] | 0.042 |
| LMS MAE | N-I1 | 0.253 | 0.249 | +0.004 [+0.002, +0.007] | 0.014 |
| LMS MAE | S-B4 | 0.204 | 0.207 | -0.003 [-0.010, +0.003] | 0.38 |
| LMS MAE | N-B5 | 0.254 | 0.246 | +0.008 [-0.001, +0.017] | 0.59 |
| LMS MAE | S-K | 0.207 | 0.199 | +0.007 [+0.003, +0.011] | 0.0039 |
| LMS MAE | S-K-sound | 0.209 | 0.203 | +0.006 [+0.003, +0.009] | 0.0095 |
| LMS MAE | S-AI1+K | 0.203 | 0.195 | +0.008 [+0.004, +0.013] | 0.00013 |
| LMS MAE | N-AI1+K | 0.234 | 0.228 | +0.006 [+0.002, +0.011] | 0.0095 |
| LMS MAE | S-M2+K | 0.205 | 0.197 | +0.008 [+0.005, +0.012] | 5.1e-05 |
| LMS SSIM (global, Zhan) | B0-freqshift | 0.230 | 0.232 | -0.003 [-0.007, +0.001] | 0.86 |
| LMS SSIM (global, Zhan) | B1-global-mean | 0.142 | 0.163 | -0.021 [-0.028, -0.014] | 4.3e-06 |
| LMS SSIM (global, Zhan) | B2-A-logmel | 0.278 | 0.338 | -0.060 [-0.135, +0.004] | 1 |
| LMS SSIM (global, Zhan) | B2-I-resnet50 | 0.245 | 0.453 | -0.208 [-0.323, -0.100] | 0.0017 |
| LMS SSIM (global, Zhan) | B2-AI-logmel+resnet50 | 0.371 | 0.444 | -0.073 [-0.146, +0.007] | 0.075 |
| LMS SSIM (global, Zhan) | B3-spectrum-logmel-k20 | 0.194 | 0.200 | -0.006 [-0.048, +0.037] | 1 |
| LMS SSIM (global, Zhan) | M2-cnn-segments-paired | 0.188 | 0.197 | -0.009 [-0.077, +0.044] | 1 |
| LMS SSIM (global, Zhan) | I1-cnn-image | 0.265 | 0.282 | -0.016 [-0.031, -0.003] | 0.37 |
| LMS SSIM (global, Zhan) | AI1-cnn-audio+image | 0.219 | 0.204 | +0.015 [-0.031, +0.059] | 1 |
| LMS SSIM (global, Zhan) | B4-zhan | 0.562 | 0.586 | -0.024 [-0.101, +0.045] | 0.76 |
| LMS SSIM (global, Zhan) | B5-cai | 0.452 | 0.474 | -0.022 [-0.119, +0.081] | 1 |
| LMS SSIM (global, Zhan) | TV-frames-M2 | 0.307 | 0.326 | -0.019 [-0.055, +0.011] | 1 |
| LMS SSIM (global, Zhan) | TV-frames-AI1 | 0.311 | 0.314 | -0.003 [-0.037, +0.030] | 1 |
| LMS SSIM (global, Zhan) | S-B1 | 0.387 | 0.409 | -0.022 [-0.036, -0.010] | 0.0034 |
| LMS SSIM (global, Zhan) | S-M2 | 0.530 | 0.537 | -0.008 [-0.053, +0.040] | 0.76 |
| LMS SSIM (global, Zhan) | S-AI1 | 0.544 | 0.562 | -0.017 [-0.102, +0.054] | 0.86 |
| LMS SSIM (global, Zhan) | N-I1 | 0.432 | 0.439 | -0.007 [-0.024, +0.012] | 1 |
| LMS SSIM (global, Zhan) | S-B4 | 0.557 | 0.570 | -0.013 [-0.091, +0.042] | 1 |
| LMS SSIM (global, Zhan) | N-B5 | 0.410 | 0.388 | +0.022 [-0.063, +0.122] | 1 |
| LMS SSIM (global, Zhan) | S-K | 0.528 | 0.575 | -0.048 [-0.100, -0.002] | 0.47 |
| LMS SSIM (global, Zhan) | S-K-sound | 0.516 | 0.530 | -0.013 [-0.040, +0.016] | 0.76 |
| LMS SSIM (global, Zhan) | S-AI1+K | 0.545 | 0.591 | -0.046 [-0.119, +0.003] | 0.039 |
| LMS SSIM (global, Zhan) | N-AI1+K | 0.448 | 0.483 | -0.035 [-0.094, +0.007] | 0.76 |
| LMS SSIM (global, Zhan) | S-M2+K | 0.533 | 0.574 | -0.041 [-0.085, -0.007] | 0.037 |
| LMS SSIM (7x7 window) | B0-freqshift | 0.063 | 0.063 | -0.000 [-0.001, +0.000] | 0.8 |
| LMS SSIM (7x7 window) | B1-global-mean | 0.019 | 0.020 | -0.001 [-0.002, -0.001] | 0.00021 |
| LMS SSIM (7x7 window) | B2-A-logmel | 0.042 | 0.053 | -0.011 [-0.019, -0.003] | 0.021 |
| LMS SSIM (7x7 window) | B2-I-resnet50 | 0.037 | 0.060 | -0.024 [-0.032, -0.015] | 2.9e-05 |
| LMS SSIM (7x7 window) | B2-AI-logmel+resnet50 | 0.048 | 0.060 | -0.011 [-0.019, -0.004] | 0.085 |
| LMS SSIM (7x7 window) | B3-spectrum-logmel-k20 | 0.035 | 0.038 | -0.003 [-0.005, -0.000] | 0.17 |
| LMS SSIM (7x7 window) | M2-cnn-segments-paired | 0.038 | 0.042 | -0.004 [-0.008, -0.001] | 0.31 |
| LMS SSIM (7x7 window) | I1-cnn-image | 0.031 | 0.033 | -0.002 [-0.004, -0.001] | 0.085 |
| LMS SSIM (7x7 window) | AI1-cnn-audio+image | 0.039 | 0.043 | -0.004 [-0.008, -0.001] | 0.41 |
| LMS SSIM (7x7 window) | B4-zhan | 0.091 | 0.133 | -0.042 [-0.054, -0.030] | 1.9e-08 |
| LMS SSIM (7x7 window) | B5-cai | 0.069 | 0.074 | -0.005 [-0.011, +0.001] | 0.53 |
| LMS SSIM (7x7 window) | TV-frames-M2 | 0.047 | 0.054 | -0.007 [-0.010, -0.004] | 0.00037 |
| LMS SSIM (7x7 window) | TV-frames-AI1 | 0.048 | 0.054 | -0.007 [-0.010, -0.004] | 0.0033 |
| LMS SSIM (7x7 window) | S-B1 | 0.089 | 0.092 | -0.003 [-0.006, -0.000] | 0.24 |
| LMS SSIM (7x7 window) | S-M2 | 0.149 | 0.168 | -0.019 [-0.030, -0.009] | 0.012 |
| LMS SSIM (7x7 window) | S-AI1 | 0.154 | 0.172 | -0.018 [-0.029, -0.008] | 0.024 |
| LMS SSIM (7x7 window) | N-I1 | 0.046 | 0.048 | -0.002 [-0.003, +0.000] | 0.41 |
| LMS SSIM (7x7 window) | S-B4 | 0.155 | 0.164 | -0.010 [-0.021, +0.000] | 0.53 |
| LMS SSIM (7x7 window) | N-B5 | 0.046 | 0.049 | -0.002 [-0.007, +0.002] | 0.8 |
| LMS SSIM (7x7 window) | S-K | 0.151 | 0.160 | -0.010 [-0.016, -0.005] | 0.0076 |
| LMS SSIM (7x7 window) | S-K-sound | 0.149 | 0.157 | -0.008 [-0.014, -0.004] | 0.042 |
| LMS SSIM (7x7 window) | S-AI1+K | 0.155 | 0.171 | -0.016 [-0.023, -0.009] | 0.00036 |
| LMS SSIM (7x7 window) | N-AI1+K | 0.055 | 0.060 | -0.005 [-0.007, -0.003] | 0.0033 |
| LMS SSIM (7x7 window) | S-M2+K | 0.152 | 0.168 | -0.016 [-0.022, -0.010] | 0.0001 |
| waveform RMSE | B0-freqshift | 0.138 | 0.139 | -0.002 [-0.006, +0.004] | 0.52 |
| waveform RMSE | B1-global-mean | 0.097 | 0.096 | +0.000 [-0.003, +0.004] | 0.18 |
| waveform RMSE | B2-A-logmel | 0.113 | 0.114 | -0.001 [-0.009, +0.008] | 1 |
| waveform RMSE | B2-I-resnet50 | 0.126 | 0.093 | +0.033 [+0.013, +0.056] | 0.11 |
| waveform RMSE | B2-AI-logmel+resnet50 | 0.102 | 0.092 | +0.010 [-0.002, +0.026] | 1 |
| waveform RMSE | B3-spectrum-logmel-k20 | 0.086 | 0.088 | -0.002 [-0.006, +0.002] | 1 |
| waveform RMSE | M2-cnn-segments-paired | 0.091 | 0.096 | -0.005 [-0.013, +0.001] | 1 |
| waveform RMSE | I1-cnn-image | 0.094 | 0.092 | +0.002 [-0.001, +0.006] | 1 |
| waveform RMSE | AI1-cnn-audio+image | 0.092 | 0.092 | -0.001 [-0.006, +0.005] | 1 |
| waveform RMSE | B4-zhan | 0.086 | 0.091 | -0.004 [-0.009, +0.000] | 0.41 |
| waveform RMSE | B5-cai | 0.091 | 0.086 | +0.005 [+0.000, +0.010] | 1 |
| waveform RMSE | TV-frames-M2 | 0.090 | 0.095 | -0.006 [-0.012, +0.000] | 1 |
| waveform RMSE | TV-frames-AI1 | 0.091 | 0.092 | -0.001 [-0.006, +0.005] | 1 |
| waveform RMSE | S-B1 | 0.095 | 0.095 | +0.000 [-0.003, +0.004] | 0.18 |
| waveform RMSE | S-M2 | 0.088 | 0.093 | -0.004 [-0.010, +0.001] | 1 |
| waveform RMSE | S-AI1 | 0.090 | 0.090 | +0.000 [-0.005, +0.005] | 1 |
| waveform RMSE | N-I1 | 0.093 | 0.091 | +0.002 [-0.001, +0.006] | 1 |
| waveform RMSE | S-B4 | 0.086 | 0.116 | -0.030 [-0.039, -0.021] | 1.8e-07 |
| waveform RMSE | N-B5 | 0.089 | 0.083 | +0.006 [+0.002, +0.010] | 1 |
| waveform RMSE | S-K | 0.086 | 0.085 | +0.001 [-0.003, +0.004] | 1 |
| waveform RMSE | S-K-sound | 0.085 | 0.085 | -0.000 [-0.003, +0.003] | 1 |
| waveform RMSE | S-AI1+K | 0.087 | 0.087 | +0.000 [-0.003, +0.005] | 1 |
| waveform RMSE | N-AI1+K | 0.088 | 0.088 | +0.000 [-0.004, +0.004] | 1 |
| waveform RMSE | S-M2+K | 0.086 | 0.088 | -0.002 [-0.006, +0.002] | 1 |
| waveform MAE | B0-freqshift | 0.099 | 0.099 | -0.001 [-0.005, +0.004] | 0.57 |
| waveform MAE | B1-global-mean | 0.074 | 0.074 | +0.000 [-0.002, +0.003] | 0.16 |
| waveform MAE | B2-A-logmel | 0.085 | 0.086 | -0.001 [-0.007, +0.006] | 1 |
| waveform MAE | B2-I-resnet50 | 0.095 | 0.069 | +0.026 [+0.011, +0.043] | 0.08 |
| waveform MAE | B2-AI-logmel+resnet50 | 0.075 | 0.069 | +0.006 [-0.002, +0.017] | 1 |
| waveform MAE | B3-spectrum-logmel-k20 | 0.065 | 0.067 | -0.002 [-0.005, +0.002] | 1 |
| waveform MAE | M2-cnn-segments-paired | 0.070 | 0.075 | -0.005 [-0.011, +0.000] | 1 |
| waveform MAE | I1-cnn-image | 0.072 | 0.070 | +0.002 [-0.001, +0.005] | 1 |
| waveform MAE | AI1-cnn-audio+image | 0.070 | 0.071 | -0.001 [-0.005, +0.004] | 1 |
| waveform MAE | B4-zhan | 0.065 | 0.067 | -0.003 [-0.006, +0.000] | 0.62 |
| waveform MAE | B5-cai | 0.069 | 0.065 | +0.004 [+0.000, +0.007] | 1 |
| waveform MAE | TV-frames-M2 | 0.066 | 0.070 | -0.004 [-0.009, +0.000] | 1 |
| waveform MAE | TV-frames-AI1 | 0.067 | 0.068 | -0.000 [-0.004, +0.004] | 1 |
| waveform MAE | S-B1 | 0.070 | 0.070 | +0.000 [-0.002, +0.003] | 0.17 |
| waveform MAE | S-M2 | 0.065 | 0.068 | -0.003 [-0.008, +0.001] | 1 |
| waveform MAE | S-AI1 | 0.066 | 0.066 | +0.000 [-0.004, +0.004] | 1 |
| waveform MAE | N-I1 | 0.071 | 0.069 | +0.002 [-0.001, +0.005] | 1 |
| waveform MAE | S-B4 | 0.063 | 0.085 | -0.022 [-0.028, -0.016] | 2.1e-07 |
| waveform MAE | N-B5 | 0.067 | 0.062 | +0.005 [+0.002, +0.009] | 1 |
| waveform MAE | S-K | 0.063 | 0.062 | +0.000 [-0.002, +0.003] | 1 |
| waveform MAE | S-K-sound | 0.063 | 0.063 | -0.000 [-0.002, +0.002] | 1 |
| waveform MAE | S-AI1+K | 0.064 | 0.064 | +0.000 [-0.003, +0.003] | 1 |
| waveform MAE | N-AI1+K | 0.067 | 0.067 | -0.000 [-0.003, +0.003] | 1 |
| waveform MAE | S-M2+K | 0.063 | 0.064 | -0.001 [-0.004, +0.002] | 1 |
| waveform SSIM (global, Zhan) | B0-freqshift | 0.331 | 0.323 | +0.007 [-0.007, +0.020] | 0.33 |
| waveform SSIM (global, Zhan) | B1-global-mean | 0.311 | 0.313 | -0.002 [-0.016, +0.011] | 0.16 |
| waveform SSIM (global, Zhan) | B2-A-logmel | 0.352 | 0.362 | -0.010 [-0.053, +0.026] | 1 |
| waveform SSIM (global, Zhan) | B2-I-resnet50 | 0.302 | 0.393 | -0.092 [-0.146, -0.043] | 0.11 |
| waveform SSIM (global, Zhan) | B2-AI-logmel+resnet50 | 0.383 | 0.374 | +0.009 [-0.036, +0.056] | 1 |
| waveform SSIM (global, Zhan) | B3-spectrum-logmel-k20 | 0.405 | 0.402 | +0.003 [-0.015, +0.021] | 1 |
| waveform SSIM (global, Zhan) | M2-cnn-segments-paired | 0.394 | 0.394 | -0.001 [-0.018, +0.016] | 1 |
| waveform SSIM (global, Zhan) | I1-cnn-image | 0.364 | 0.369 | -0.006 [-0.021, +0.009] | 1 |
| waveform SSIM (global, Zhan) | AI1-cnn-audio+image | 0.394 | 0.396 | -0.002 [-0.024, +0.019] | 1 |
| waveform SSIM (global, Zhan) | B4-zhan | 0.408 | 0.395 | +0.014 [-0.012, +0.039] | 1 |
| waveform SSIM (global, Zhan) | B5-cai | 0.376 | 0.392 | -0.016 [-0.037, +0.004] | 1 |
| waveform SSIM (global, Zhan) | TV-frames-M2 | 0.399 | 0.395 | +0.004 [-0.012, +0.020] | 1 |
| waveform SSIM (global, Zhan) | TV-frames-AI1 | 0.396 | 0.397 | -0.002 [-0.022, +0.017] | 1 |
| waveform SSIM (global, Zhan) | S-B1 | 0.328 | 0.330 | -0.002 [-0.016, +0.011] | 0.17 |
| waveform SSIM (global, Zhan) | S-M2 | 0.412 | 0.413 | -0.001 [-0.019, +0.016] | 1 |
| waveform SSIM (global, Zhan) | S-AI1 | 0.412 | 0.415 | -0.003 [-0.025, +0.017] | 1 |
| waveform SSIM (global, Zhan) | N-I1 | 0.367 | 0.373 | -0.006 [-0.021, +0.009] | 1 |
| waveform SSIM (global, Zhan) | S-B4 | 0.421 | 0.299 | +0.122 [+0.080, +0.168] | 7.8e-06 |
| waveform SSIM (global, Zhan) | N-B5 | 0.386 | 0.413 | -0.027 [-0.048, -0.006] | 1 |
| waveform SSIM (global, Zhan) | S-K | 0.423 | 0.427 | -0.004 [-0.021, +0.011] | 1 |
| waveform SSIM (global, Zhan) | S-K-sound | 0.423 | 0.425 | -0.002 [-0.018, +0.012] | 1 |
| waveform SSIM (global, Zhan) | S-AI1+K | 0.419 | 0.423 | -0.004 [-0.022, +0.013] | 1 |
| waveform SSIM (global, Zhan) | N-AI1+K | 0.406 | 0.410 | -0.004 [-0.023, +0.013] | 1 |
| waveform SSIM (global, Zhan) | S-M2+K | 0.420 | 0.422 | -0.002 [-0.018, +0.012] | 1 |
| ST-SIM | B0-freqshift | 0.062 | 0.062 | -0.000 [-0.000, -0.000] | 0.00078 |
| ST-SIM | B1-global-mean | 0.032 | 0.032 | +0.000 [-0.000, +0.000] | 1 |
| ST-SIM | B2-A-logmel | 0.045 | 0.040 | +0.006 [-0.008, +0.020] | 1 |
| ST-SIM | B2-I-resnet50 | 0.045 | 0.053 | -0.008 [-0.031, +0.014] | 1 |
| ST-SIM | B2-AI-logmel+resnet50 | 0.042 | 0.034 | +0.008 [-0.011, +0.027] | 1 |
| ST-SIM | B3-spectrum-logmel-k20 | 0.033 | 0.034 | -0.001 [-0.003, +0.000] | 1 |
| ST-SIM | M2-cnn-segments-paired | 0.032 | 0.033 | -0.001 [-0.002, +0.001] | 1 |
| ST-SIM | I1-cnn-image | 0.032 | 0.032 | -0.000 [-0.001, +0.000] | 1 |
| ST-SIM | AI1-cnn-audio+image | 0.032 | 0.033 | -0.001 [-0.002, -0.000] | 0.68 |
| ST-SIM | B4-zhan | 0.048 | 0.053 | -0.004 [-0.030, +0.023] | 1 |
| ST-SIM | B5-cai | 0.051 | 0.061 | -0.010 [-0.030, +0.009] | 1 |
| ST-SIM | TV-frames-M2 | 0.045 | 0.044 | +0.001 [-0.001, +0.002] | 1 |
| ST-SIM | TV-frames-AI1 | 0.045 | 0.045 | -0.000 [-0.002, +0.001] | 1 |
| ST-SIM | S-B1 | 0.085 | 0.085 | -0.000 [-0.001, +0.000] | 1 |
| ST-SIM | S-M2 | 0.085 | 0.087 | -0.002 [-0.006, +0.001] | 1 |
| ST-SIM | S-AI1 | 0.086 | 0.088 | -0.002 [-0.005, +0.000] | 1 |
| ST-SIM | N-I1 | 0.033 | 0.033 | -0.000 [-0.001, +0.000] | 1 |
| ST-SIM | S-B4 | 0.083 | 0.084 | -0.000 [-0.012, +0.010] | 1 |
| ST-SIM | N-B5 | 0.031 | 0.031 | -0.000 [-0.003, +0.003] | 1 |
| ST-SIM | S-K | 0.086 | 0.086 | -0.000 [-0.003, +0.002] | 1 |
| ST-SIM | S-K-sound | 0.086 | 0.085 | +0.000 [-0.002, +0.003] | 1 |
| ST-SIM | S-AI1+K | 0.085 | 0.086 | -0.001 [-0.003, +0.000] | 1 |
| ST-SIM | N-AI1+K | 0.035 | 0.035 | -0.001 [-0.002, +0.000] | 1 |
| ST-SIM | S-M2+K | 0.085 | 0.086 | -0.001 [-0.003, +0.001] | 1 |
| SPQI | B0-freqshift | 0.005 | 0.005 | +0.000 [+0.000, +0.000] | 1.6e-07 |
| SPQI | B1-global-mean | 0.005 | 0.005 | -0.000 [-0.000, +0.000] | 0.038 |
| SPQI | B2-A-logmel | 0.011 | 0.011 | +0.000 [-0.002, +0.002] | 1 |
| SPQI | B2-I-resnet50 | 0.007 | 0.011 | -0.004 [-0.006, -0.002] | 0.0085 |
| SPQI | B2-AI-logmel+resnet50 | 0.010 | 0.011 | -0.002 [-0.004, +0.000] | 1 |
| SPQI | B3-spectrum-logmel-k20 | 0.009 | 0.009 | +0.000 [-0.000, +0.001] | 1 |
| SPQI | M2-cnn-segments-paired | 0.007 | 0.007 | +0.000 [-0.001, +0.001] | 1 |
| SPQI | I1-cnn-image | 0.006 | 0.006 | -0.001 [-0.001, -0.000] | 0.00033 |
| SPQI | AI1-cnn-audio+image | 0.007 | 0.008 | -0.001 [-0.001, +0.000] | 1 |
| SPQI | B4-zhan | 0.012 | 0.013 | -0.002 [-0.003, -0.000] | 0.48 |
| SPQI | B5-cai | 0.008 | 0.010 | -0.002 [-0.003, -0.000] | 0.26 |
| SPQI | TV-frames-M2 | 0.010 | 0.010 | +0.000 [-0.001, +0.001] | 1 |
| SPQI | TV-frames-AI1 | 0.009 | 0.010 | -0.001 [-0.001, +0.000] | 1 |
| SPQI | S-B1 | 0.008 | 0.008 | -0.000 [-0.000, +0.000] | 0.16 |
| SPQI | S-M2 | 0.011 | 0.011 | +0.000 [-0.001, +0.002] | 1 |
| SPQI | S-AI1 | 0.011 | 0.012 | -0.001 [-0.002, +0.001] | 1 |
| SPQI | N-I1 | 0.006 | 0.006 | -0.001 [-0.001, -0.000] | 0.00029 |
| SPQI | S-B4 | 0.013 | 0.014 | -0.001 [-0.002, +0.000] | 1 |
| SPQI | N-B5 | 0.007 | 0.009 | -0.002 [-0.003, -0.001] | 0.027 |
| SPQI | S-K | 0.013 | 0.014 | -0.001 [-0.002, -0.001] | 0.00029 |
| SPQI | S-K-sound | 0.013 | 0.014 | -0.001 [-0.001, -0.000] | 0.0052 |
| SPQI | S-AI1+K | 0.012 | 0.013 | -0.001 [-0.002, -0.000] | 0.35 |
| SPQI | N-AI1+K | 0.008 | 0.008 | -0.000 [-0.001, +0.000] | 1 |
| SPQI | S-M2+K | 0.012 | 0.012 | -0.000 [-0.001, +0.000] | 1 |
| classifier top-1 (material) | B0-freqshift | 0.000 | 0.000 | +0.000 [+0.000, +0.000] | 1 |
| classifier top-1 (material) | B1-global-mean | 0.019 | 0.019 | +0.000 [+0.000, +0.000] | 1 |
| classifier top-1 (material) | B2-A-logmel | 0.065 | 0.340 | -0.276 [-0.412, -0.139] | 0.017 |
| classifier top-1 (material) | B2-I-resnet50 | 0.023 | 0.628 | -0.605 [-0.767, -0.442] | 2.1e-05 |
| classifier top-1 (material) | B2-AI-logmel+resnet50 | 0.043 | 0.525 | -0.482 [-0.624, -0.340] | 5.7e-05 |
| classifier top-1 (material) | B3-spectrum-logmel-k20 | 0.006 | 0.000 | +0.006 [+0.000, +0.019] | 1 |
| classifier top-1 (material) | M2-cnn-segments-paired | 0.016 | 0.028 | -0.013 [-0.057, +0.019] | 1 |
| classifier top-1 (material) | I1-cnn-image | 0.000 | 0.019 | -0.019 [-0.057, +0.000] | 1 |
| classifier top-1 (material) | AI1-cnn-audio+image | 0.000 | 0.053 | -0.053 [-0.116, -0.006] | 1 |
| classifier top-1 (material) | B4-zhan | 0.039 | 0.116 | -0.077 [-0.157, -0.006] | 1 |
| classifier top-1 (material) | B5-cai | 0.000 | 0.019 | -0.019 [-0.057, +0.000] | 1 |
| classifier top-1 (material) | TV-frames-M2 | 0.000 | 0.019 | -0.019 [-0.057, +0.000] | 1 |
| classifier top-1 (material) | TV-frames-AI1 | 0.000 | 0.009 | -0.009 [-0.028, +0.000] | 1 |
| classifier top-1 (material) | S-B1 | 0.013 | 0.013 | +0.000 [+0.000, +0.000] | 1 |
| classifier top-1 (material) | S-M2 | 0.050 | 0.063 | -0.013 [-0.075, +0.050] | 1 |
| classifier top-1 (material) | S-AI1 | 0.047 | 0.072 | -0.025 [-0.094, +0.038] | 1 |
| classifier top-1 (material) | N-I1 | 0.000 | 0.019 | -0.019 [-0.057, +0.000] | 1 |
| classifier top-1 (material) | S-B4 | 0.025 | 0.057 | -0.031 [-0.104, +0.035] | 1 |
| classifier top-1 (material) | N-B5 | 0.019 | 0.038 | -0.019 [-0.057, +0.000] | 1 |
| classifier top-1 (material) | S-K | 0.038 | 0.064 | -0.027 [-0.055, -0.005] | 1 |
| classifier top-1 (material) | S-K-sound | 0.053 | 0.041 | +0.013 [-0.019, +0.057] | 1 |
| classifier top-1 (material) | S-AI1+K | 0.047 | 0.091 | -0.044 [-0.107, +0.000] | 1 |
| classifier top-1 (material) | N-AI1+K | 0.024 | 0.038 | -0.014 [-0.057, +0.014] | 1 |
| classifier top-1 (material) | S-M2+K | 0.041 | 0.060 | -0.019 [-0.057, +0.000] | 1 |
| classifier top-5 (material) | B0-freqshift | 0.019 | 0.019 | +0.000 [+0.000, +0.000] | 1 |
| classifier top-5 (material) | B1-global-mean | 0.031 | 0.031 | +0.000 [+0.000, +0.000] | 1 |
| classifier top-5 (material) | B2-A-logmel | 0.116 | 0.464 | -0.349 [-0.480, -0.218] | 0.00097 |
| classifier top-5 (material) | B2-I-resnet50 | 0.047 | 0.884 | -0.837 [-0.930, -0.721] | 4.7e-08 |
| classifier top-5 (material) | B2-AI-logmel+resnet50 | 0.064 | 0.835 | -0.771 [-0.876, -0.654] | 5.5e-08 |
| classifier top-5 (material) | B3-spectrum-logmel-k20 | 0.041 | 0.041 | +0.000 [-0.038, +0.038] | 1 |
| classifier top-5 (material) | M2-cnn-segments-paired | 0.022 | 0.107 | -0.085 [-0.170, -0.019] | 0.88 |
| classifier top-5 (material) | I1-cnn-image | 0.028 | 0.035 | -0.006 [-0.019, +0.000] | 1 |
| classifier top-5 (material) | AI1-cnn-audio+image | 0.057 | 0.192 | -0.135 [-0.230, -0.053] | 0.15 |
| classifier top-5 (material) | B4-zhan | 0.104 | 0.275 | -0.171 [-0.275, -0.080] | 0.021 |
| classifier top-5 (material) | B5-cai | 0.042 | 0.047 | -0.005 [-0.061, +0.052] | 1 |
| classifier top-5 (material) | TV-frames-M2 | 0.060 | 0.104 | -0.044 [-0.119, +0.031] | 1 |
| classifier top-5 (material) | TV-frames-AI1 | 0.057 | 0.212 | -0.156 [-0.255, -0.066] | 0.039 |
| classifier top-5 (material) | S-B1 | 0.031 | 0.031 | +0.000 [+0.000, +0.000] | 1 |
| classifier top-5 (material) | S-M2 | 0.116 | 0.160 | -0.044 [-0.094, -0.006] | 1 |
| classifier top-5 (material) | S-AI1 | 0.127 | 0.164 | -0.036 [-0.099, +0.013] | 1 |
| classifier top-5 (material) | N-I1 | 0.024 | 0.033 | -0.009 [-0.028, +0.000] | 1 |
| classifier top-5 (material) | S-B4 | 0.083 | 0.204 | -0.121 [-0.219, -0.033] | 0.2 |
| classifier top-5 (material) | N-B5 | 0.038 | 0.058 | -0.020 [-0.047, +0.000] | 1 |
| classifier top-5 (material) | S-K | 0.115 | 0.192 | -0.077 [-0.148, -0.019] | 0.5 |
| classifier top-5 (material) | S-K-sound | 0.119 | 0.140 | -0.020 [-0.072, +0.022] | 1 |
| classifier top-5 (material) | S-AI1+K | 0.107 | 0.189 | -0.082 [-0.154, -0.022] | 0.5 |
| classifier top-5 (material) | N-AI1+K | 0.123 | 0.211 | -0.088 [-0.159, -0.028] | 0.2 |
| classifier top-5 (material) | S-M2+K | 0.119 | 0.148 | -0.028 [-0.075, +0.000] | 1 |
