# Round 3, steel tip. Final model: S-AI1m+K

Generated file. Mean over materials; ↑ higher is better, ↓ lower is better. Every number that was fixed in advance is shown, whichever method wins. These metrics are secondary: raw LSD stays the primary metric.

Paired metrics compare the clips as stored: no time alignment exists for these recordings.

## unseen_material_5fold

### Zhan 2024 metrics and haptic quality indices

| Method | LSD raw (dB, frozen) ↓ | LMS RMSE ↓ | LMS MAE ↓ | LMS SSIM (global, Zhan) ↑ | LMS SSIM (7x7 window) ↑ | waveform RMSE ↓ | waveform MAE ↓ | waveform SSIM (global, Zhan) ↑ | ST-SIM ↑ | SPQI ↑ | envelope SD error (dB) ↓ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| REF-ceiling | 3.36 | 0.299 | 0.235 | 0.432 | 0.077 | 0.201 | 0.155 | 0.195 | 0.049 | 0.012 | 0.75 |
| B1-global-mean | 7.80 | 0.459 | 0.385 | -0.030 | 0.011 | 0.177 | 0.138 | 0.154 | 0.032 | 0.010 | 1.48 |
| S-B1 | 7.73 | 0.380 | 0.314 | 0.055 | 0.044 | 0.175 | 0.134 | 0.160 | 0.037 | 0.010 | 0.96 |
| B4-zhan-weak | 6.31 | 0.309 | 0.251 | 0.259 | 0.079 | 0.175 | 0.136 | 0.207 | 0.039 | 0.014 | 1.20 |
| S-B4w | 6.19 | 0.335 | 0.270 | 0.228 | 0.062 | 0.176 | 0.135 | 0.204 | 0.039 | 0.013 | 0.98 |
| M1-steel | 5.95 | 0.419 | 0.337 | 0.106 | 0.028 | 0.188 | 0.147 | 0.185 | 0.035 | 0.011 | 1.40 |
| S-M1 | 5.85 | 0.332 | 0.269 | 0.228 | 0.063 | 0.184 | 0.142 | 0.191 | 0.040 | 0.012 | 0.97 |
| AI1m-steel | 5.52 | 0.415 | 0.330 | 0.126 | 0.030 | 0.188 | 0.147 | 0.183 | 0.035 | 0.011 | 1.40 |
| S-AI1m | 5.41 | 0.322 | 0.259 | 0.252 | 0.066 | 0.183 | 0.141 | 0.191 | 0.040 | 0.012 | 0.96 |
| S-M1+K | 5.60 | 0.326 | 0.263 | 0.221 | 0.065 | 0.182 | 0.140 | 0.189 | 0.040 | 0.012 | 0.98 |
| S-AI1m+K | 5.29 | 0.319 | 0.256 | 0.239 | 0.068 | 0.183 | 0.141 | 0.189 | 0.041 | 0.012 | 0.97 |
| N-AI1m+K | 5.29 | 0.322 | 0.258 | 0.241 | 0.061 | 0.182 | 0.142 | 0.191 | 0.036 | 0.011 | 1.33 |
| B0-freqshift | 24.57 | 0.762 | 0.646 | 0.041 | 0.027 | 0.222 | 0.171 | 0.156 | 0.029 | 0.005 | 1.27 |
| B2-A-logmel | 8.21 | 0.414 | 0.337 | 0.138 | 0.043 | 0.215 | 0.165 | 0.155 | 0.038 | 0.011 | 1.01 |
| B2-I-resnet50 | 8.27 | 0.411 | 0.337 | 0.129 | 0.045 | 0.225 | 0.174 | 0.142 | 0.039 | 0.009 | 0.84 |
| B2-AI-logmel+resnet50 | 7.73 | 0.398 | 0.325 | 0.163 | 0.048 | 0.220 | 0.170 | 0.148 | 0.036 | 0.010 | 0.89 |
| B3-spectrum-logmel-k20 | 6.93 | 0.453 | 0.371 | 0.029 | 0.017 | 0.188 | 0.147 | 0.162 | 0.034 | 0.011 | 1.44 |
| I1-steel | 6.51 | 0.445 | 0.361 | 0.056 | 0.022 | 0.187 | 0.146 | 0.158 | 0.034 | 0.010 | 1.44 |
| M1-steel-from-finger-sound | 6.13 | 0.420 | 0.338 | 0.098 | 0.026 | 0.181 | 0.141 | 0.187 | 0.035 | 0.011 | 1.40 |
| S-K | 5.57 | 0.326 | 0.263 | 0.211 | 0.066 | 0.187 | 0.144 | 0.184 | 0.041 | 0.011 | 0.98 |
| S-K-sound | 5.82 | 0.332 | 0.268 | 0.200 | 0.064 | 0.185 | 0.143 | 0.183 | 0.040 | 0.011 | 0.98 |
| REF-floor | 10.84 | 0.484 | 0.401 | 0.043 | 0.027 | 0.223 | 0.171 | 0.135 | 0.035 | 0.010 | 1.06 |

### Cai 2021 metrics

Classifier trained on real recordings; clips of materials without a second independent recording are left out.

| Method | top-1 ↑ | top-5 ↑ | 8 categories, balanced ↑ | FID ↓ | KID x1000 [95 % CI] ↓ |
|---|---|---|---|---|---|
| REF-self | 48.6 % | 77.1 % | 69.8 % | n/a | n/a |
| REF-ceiling | 51.2 % | 79.4 % | 70.1 % | 3.3 | -0.27 [-0.30, -0.25] |
| B1-global-mean | 1.4 % | 3.0 % | 15.1 % | 109.8 | 121.38 [112.76, 130.00] |
| S-B1 | 0.3 % | 1.3 % | 11.8 % | 47.5 | 36.61 [33.93, 39.29] |
| B4-zhan-weak | 0.8 % | 6.5 % | 35.1 % | 158.2 | 181.78 [175.36, 188.21] |
| S-B4w | 2.3 % | 11.8 % | 30.9 % | 37.9 | 28.16 [25.70, 30.62] |
| M1-steel | 1.7 % | 6.7 % | 19.1 % | 100.0 | 108.43 [98.62, 118.25] |
| S-M1 | 0.3 % | 2.9 % | 21.0 % | 39.8 | 30.16 [27.34, 32.98] |
| AI1m-steel | 1.1 % | 4.3 % | 20.6 % | 99.0 | 106.62 [95.81, 117.44] |
| S-AI1m | 0.5 % | 5.2 % | 26.1 % | 40.0 | 30.66 [27.65, 33.67] |
| S-M1+K | 0.5 % | 4.0 % | 24.7 % | 40.9 | 31.25 [28.48, 34.03] |
| S-AI1m+K | 0.8 % | 4.9 % | 27.0 % | 41.0 | 31.57 [28.66, 34.48] |
| N-AI1m+K | 0.6 % | 3.8 % | 35.4 % | 48.2 | 39.01 [32.43, 45.59] |
| B0-freqshift | 0.8 % | 3.9 % | 16.0 % | 186.3 | 218.55 [207.97, 229.13] |
| B2-A-logmel | 3.6 % | 9.8 % | 28.2 % | 7.9 | 0.08 [-0.32, 0.48] |
| B2-I-resnet50 | 0.0 % | 10.3 % | 49.4 % | 23.9 | 1.68 [0.23, 3.13] |
| B2-AI-logmel+resnet50 | 6.2 % | 13.2 % | 51.8 % | 11.7 | 0.38 [-0.26, 1.02] |
| B3-spectrum-logmel-k20 | 1.1 % | 4.2 % | 17.8 % | 104.1 | 114.61 [105.37, 123.85] |
| I1-steel | 0.8 % | 3.0 % | 18.1 % | 102.3 | 111.98 [101.77, 122.20] |
| M1-steel-from-finger-sound | 0.6 % | 4.0 % | 20.4 % | 100.5 | 109.39 [99.71, 119.07] |
| S-K | 1.0 % | 7.0 % | 27.8 % | 41.5 | 32.42 [29.53, 35.31] |
| S-K-sound | 0.8 % | 5.9 % | 29.2 % | 41.6 | 32.40 [29.52, 35.28] |
| REF-floor | 0.5 % | 3.3 % | 13.3 % | 4.4 | -0.20 [-0.48, 0.08] |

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
| classifier top-1 (material) | 0.512 | 0.014 | 0.005 | yes | no |
| classifier top-5 (material) | 0.794 | 0.030 | 0.033 | yes | no |

### Ours vs prior work (Wilcoxon over materials, Holm within each metric)

| Metric | Ours | Prior | ours | prior | p (Holm) | better |
|---|---|---|---|---|---|---|
| LSD raw (dB, frozen) | S-AI1m+K | B4-zhan-weak | 5.290 | 6.313 | 2.6e-08 | ours |
| LSD raw (dB, frozen) | S-AI1m+K | S-B4w | 5.290 | 6.194 | 4.2e-07 | ours |
| LSD raw (dB, frozen) | S-M1+K | B4-zhan-weak | 5.598 | 6.313 | 9.9e-05 | ours |
| LSD raw (dB, frozen) | S-M1+K | S-B4w | 5.598 | 6.194 | 0.00089 | ours |
| LMS RMSE | S-AI1m+K | B4-zhan-weak | 0.319 | 0.309 | 0.0015 | prior |
| LMS RMSE | S-AI1m+K | S-B4w | 0.319 | 0.335 | 0.0015 | ours |
| LMS RMSE | S-M1+K | B4-zhan-weak | 0.326 | 0.309 | 1.1e-05 | prior |
| LMS RMSE | S-M1+K | S-B4w | 0.326 | 0.335 | 0.12 | n.s. |
| LMS MAE | S-AI1m+K | B4-zhan-weak | 0.256 | 0.251 | 0.011 | prior |
| LMS MAE | S-AI1m+K | S-B4w | 0.256 | 0.270 | 0.0024 | ours |
| LMS MAE | S-M1+K | B4-zhan-weak | 0.263 | 0.251 | 0.00013 | prior |
| LMS MAE | S-M1+K | S-B4w | 0.263 | 0.270 | 0.15 | n.s. |
| LMS SSIM (global, Zhan) | S-AI1m+K | B4-zhan-weak | 0.239 | 0.259 | 0.92 | n.s. |
| LMS SSIM (global, Zhan) | S-AI1m+K | S-B4w | 0.239 | 0.228 | 1 | n.s. |
| LMS SSIM (global, Zhan) | S-M1+K | B4-zhan-weak | 0.221 | 0.259 | 0.56 | n.s. |
| LMS SSIM (global, Zhan) | S-M1+K | S-B4w | 0.221 | 0.228 | 1 | n.s. |
| LMS SSIM (7x7 window) | S-AI1m+K | B4-zhan-weak | 0.068 | 0.079 | 1.8e-07 | prior |
| LMS SSIM (7x7 window) | S-AI1m+K | S-B4w | 0.068 | 0.062 | 9.1e-05 | ours |
| LMS SSIM (7x7 window) | S-M1+K | B4-zhan-weak | 0.065 | 0.079 | 5.2e-10 | prior |
| LMS SSIM (7x7 window) | S-M1+K | S-B4w | 0.065 | 0.062 | 0.025 | ours |
| waveform RMSE | S-AI1m+K | B4-zhan-weak | 0.183 | 0.175 | 8.3e-09 | prior |
| waveform RMSE | S-AI1m+K | S-B4w | 0.183 | 0.176 | 5.6e-08 | prior |
| waveform RMSE | S-M1+K | B4-zhan-weak | 0.182 | 0.175 | 5.6e-08 | prior |
| waveform RMSE | S-M1+K | S-B4w | 0.182 | 0.176 | 1.6e-06 | prior |
| waveform MAE | S-AI1m+K | B4-zhan-weak | 0.141 | 0.136 | 4.5e-07 | prior |
| waveform MAE | S-AI1m+K | S-B4w | 0.141 | 0.135 | 5.5e-08 | prior |
| waveform MAE | S-M1+K | B4-zhan-weak | 0.140 | 0.136 | 2.7e-06 | prior |
| waveform MAE | S-M1+K | S-B4w | 0.140 | 0.135 | 2.3e-06 | prior |
| waveform SSIM (global, Zhan) | S-AI1m+K | B4-zhan-weak | 0.189 | 0.207 | 6.6e-07 | prior |
| waveform SSIM (global, Zhan) | S-AI1m+K | S-B4w | 0.189 | 0.204 | 2.1e-07 | prior |
| waveform SSIM (global, Zhan) | S-M1+K | B4-zhan-weak | 0.189 | 0.207 | 6.6e-07 | prior |
| waveform SSIM (global, Zhan) | S-M1+K | S-B4w | 0.189 | 0.204 | 6.6e-07 | prior |
| ST-SIM | S-AI1m+K | B4-zhan-weak | 0.041 | 0.039 | 0.91 | n.s. |
| ST-SIM | S-AI1m+K | S-B4w | 0.041 | 0.039 | 0.54 | n.s. |
| ST-SIM | S-M1+K | B4-zhan-weak | 0.040 | 0.039 | 0.91 | n.s. |
| ST-SIM | S-M1+K | S-B4w | 0.040 | 0.039 | 0.73 | n.s. |
| SPQI | S-AI1m+K | B4-zhan-weak | 0.012 | 0.014 | 1.2e-09 | prior |
| SPQI | S-AI1m+K | S-B4w | 0.012 | 0.013 | 1.9e-09 | prior |
| SPQI | S-M1+K | B4-zhan-weak | 0.012 | 0.014 | 8.1e-10 | prior |
| SPQI | S-M1+K | S-B4w | 0.012 | 0.013 | 1.9e-09 | prior |
| envelope SD error (dB) | S-AI1m+K | B4-zhan-weak | 0.971 | 1.201 | 5.4e-07 | ours |
| envelope SD error (dB) | S-AI1m+K | S-B4w | 0.971 | 0.976 | 1 | n.s. |
| envelope SD error (dB) | S-M1+K | B4-zhan-weak | 0.977 | 1.201 | 9e-07 | ours |
| envelope SD error (dB) | S-M1+K | S-B4w | 0.977 | 0.976 | 1 | n.s. |
| classifier top-1 (material) | S-AI1m+K | B4-zhan-weak | 0.008 | 0.008 | 1 | n.s. |
| classifier top-1 (material) | S-AI1m+K | S-B4w | 0.008 | 0.023 | 1 | n.s. |
| classifier top-1 (material) | S-M1+K | B4-zhan-weak | 0.005 | 0.008 | 1 | n.s. |
| classifier top-1 (material) | S-M1+K | S-B4w | 0.005 | 0.023 | 1 | n.s. |
| classifier top-5 (material) | S-AI1m+K | B4-zhan-weak | 0.049 | 0.065 | 0.57 | n.s. |
| classifier top-5 (material) | S-AI1m+K | S-B4w | 0.049 | 0.118 | 0.035 | prior |
| classifier top-5 (material) | S-M1+K | B4-zhan-weak | 0.040 | 0.065 | 0.47 | n.s. |
| classifier top-5 (material) | S-M1+K | S-B4w | 0.040 | 0.118 | 0.015 | prior |

## seen_material_heldout_piece

### Zhan 2024 metrics and haptic quality indices

| Method | LSD raw (dB, frozen) ↓ | LMS RMSE ↓ | LMS MAE ↓ | LMS SSIM (global, Zhan) ↑ | LMS SSIM (7x7 window) ↑ | waveform RMSE ↓ | waveform MAE ↓ | waveform SSIM (global, Zhan) ↑ | ST-SIM ↑ | SPQI ↑ | envelope SD error (dB) ↓ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| REF-ceiling | 4.22 | 0.297 | 0.233 | 0.439 | 0.091 | 0.101 | 0.074 | 0.378 | 0.055 | 0.016 | 1.06 |
| B1-global-mean | 10.01 | 0.521 | 0.455 | -0.124 | -0.009 | 0.117 | 0.092 | 0.235 | 0.025 | 0.003 | 1.52 |
| S-B1 | 10.05 | 0.446 | 0.377 | 0.137 | 0.021 | 0.114 | 0.085 | 0.250 | 0.044 | 0.003 | 0.92 |
| B4-zhan-weak | 4.62 | 0.273 | 0.218 | 0.451 | 0.095 | 0.088 | 0.067 | 0.427 | 0.035 | 0.009 | 0.94 |
| S-B4w | 4.52 | 0.299 | 0.239 | 0.499 | 0.075 | 0.089 | 0.066 | 0.429 | 0.055 | 0.009 | 0.83 |
| M1-steel | 5.13 | 0.361 | 0.292 | 0.213 | 0.043 | 0.094 | 0.073 | 0.399 | 0.029 | 0.007 | 1.36 |
| S-M1 | 5.05 | 0.309 | 0.247 | 0.383 | 0.070 | 0.093 | 0.069 | 0.407 | 0.052 | 0.008 | 0.81 |
| AI1m-steel | 4.78 | 0.354 | 0.285 | 0.245 | 0.043 | 0.096 | 0.074 | 0.390 | 0.027 | 0.006 | 1.31 |
| S-AI1m | 4.71 | 0.302 | 0.240 | 0.390 | 0.071 | 0.094 | 0.070 | 0.403 | 0.050 | 0.007 | 0.79 |
| S-M1+K | 5.62 | 0.327 | 0.263 | 0.337 | 0.064 | 0.098 | 0.072 | 0.383 | 0.050 | 0.007 | 0.82 |
| S-AI1m+K | 5.25 | 0.317 | 0.254 | 0.367 | 0.067 | 0.097 | 0.073 | 0.386 | 0.049 | 0.007 | 0.79 |
| N-AI1m+K | 5.25 | 0.321 | 0.258 | 0.359 | 0.056 | 0.096 | 0.075 | 0.382 | 0.028 | 0.005 | 1.28 |
| B0-freqshift | 19.47 | 0.598 | 0.507 | 0.226 | 0.053 | 0.220 | 0.171 | 0.238 | 0.033 | 0.001 | 1.38 |
| B2-A-logmel | 7.94 | 0.393 | 0.320 | 0.213 | 0.053 | 0.142 | 0.107 | 0.295 | 0.058 | 0.006 | 0.94 |
| B2-I-resnet50 | 4.48 | 0.299 | 0.234 | 0.425 | 0.111 | 0.099 | 0.072 | 0.366 | 0.077 | 0.022 | 1.07 |
| B2-AI-logmel+resnet50 | 6.06 | 0.343 | 0.275 | 0.288 | 0.059 | 0.123 | 0.092 | 0.346 | 0.050 | 0.008 | 0.98 |
| B3-spectrum-logmel-k20 | 8.66 | 0.480 | 0.411 | 0.008 | 0.009 | 0.116 | 0.090 | 0.294 | 0.028 | 0.004 | 1.46 |
| I1-steel | 6.98 | 0.427 | 0.354 | 0.103 | 0.018 | 0.111 | 0.087 | 0.303 | 0.028 | 0.003 | 1.40 |
| M1-steel-from-finger-sound | 5.37 | 0.361 | 0.291 | 0.225 | 0.041 | 0.097 | 0.074 | 0.380 | 0.029 | 0.005 | 1.32 |
| S-K | 6.31 | 0.345 | 0.280 | 0.283 | 0.059 | 0.104 | 0.077 | 0.365 | 0.050 | 0.006 | 0.82 |
| S-K-sound | 7.01 | 0.363 | 0.298 | 0.252 | 0.054 | 0.106 | 0.079 | 0.350 | 0.049 | 0.006 | 0.85 |
| REF-floor | 11.20 | 0.482 | 0.402 | 0.084 | 0.022 | 0.149 | 0.113 | 0.237 | 0.038 | 0.005 | 1.05 |

### Cai 2021 metrics

Classifier trained on real recordings; clips of materials without a second independent recording are left out.

| Method | top-1 ↑ | top-5 ↑ | 8 categories, balanced ↑ | FID ↓ | KID x1000 [95 % CI] ↓ |
|---|---|---|---|---|---|
| REF-self | 56.2 % | 82.9 % | 67.0 % | n/a | n/a |
| REF-ceiling | 64.6 % | 78.1 % | 72.8 % | 31.8 | -4.39 [-7.66, -1.11] |
| B1-global-mean | 5.0 % | 10.0 % | 24.2 % | 112.4 | 91.52 [66.35, 116.70] |
| S-B1 | 0.0 % | 0.0 % | 13.3 % | 91.0 | 37.21 [21.47, 52.95] |
| B4-zhan-weak | 22.5 % | 41.2 % | 25.8 % | 204.1 | 215.72 [182.24, 249.20] |
| S-B4w | 32.5 % | 47.5 % | 42.2 % | 83.9 | 22.73 [13.38, 32.09] |
| M1-steel | 12.5 % | 27.5 % | 26.5 % | 95.1 | 58.15 [32.27, 84.02] |
| S-M1 | 0.0 % | 30.0 % | 37.0 % | 82.6 | 22.77 [13.44, 32.11] |
| AI1m-steel | 12.5 % | 25.0 % | 26.2 % | 95.9 | 59.55 [33.84, 85.26] |
| S-AI1m | 2.5 % | 45.0 % | 42.3 % | 80.9 | 20.89 [12.17, 29.61] |
| S-M1+K | 0.0 % | 32.5 % | 44.5 % | 81.7 | 21.86 [12.03, 31.69] |
| S-AI1m+K | 12.5 % | 40.0 % | 49.2 % | 81.4 | 21.21 [11.63, 30.78] |
| N-AI1m+K | 12.5 % | 36.7 % | 47.8 % | 73.4 | 31.00 [13.36, 48.63] |
| B0-freqshift | 0.0 % | 5.0 % | 15.0 % | 229.8 | 221.99 [171.95, 272.04] |
| B2-A-logmel | 48.8 % | 64.9 % | 45.0 % | 55.6 | -0.60 [-5.02, 3.83] |
| B2-I-resnet50 | 70.0 % | 75.0 % | 68.3 % | 64.6 | 2.45 [-6.20, 11.09] |
| B2-AI-logmel+resnet50 | 64.1 % | 79.7 % | 61.7 % | 61.7 | 2.71 [-7.03, 12.46] |
| B3-spectrum-logmel-k20 | 5.0 % | 12.5 % | 26.7 % | 106.3 | 81.16 [55.30, 107.03] |
| I1-steel | 5.0 % | 7.5 % | 24.2 % | 103.2 | 74.78 [46.63, 102.94] |
| M1-steel-from-finger-sound | 10.0 % | 17.5 % | 31.5 % | 95.7 | 57.44 [29.55, 85.33] |
| S-K | 7.5 % | 35.0 % | 51.7 % | 86.9 | 25.15 [15.00, 35.30] |
| S-K-sound | 5.0 % | 22.5 % | 54.2 % | 86.9 | 25.68 [15.97, 35.38] |
| REF-floor | 0.0 % | 2.5 % | 21.7 % | 56.4 | 7.10 [-7.66, 21.85] |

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
| classifier top-1 (material) | 0.646 | 0.050 | 0.000 | yes | no |
| classifier top-5 (material) | 0.781 | 0.100 | 0.025 | yes | no |

### Ours vs prior work (Wilcoxon over materials, Holm within each metric)

| Metric | Ours | Prior | ours | prior | p (Holm) | better |
|---|---|---|---|---|---|---|
| LSD raw (dB, frozen) | S-AI1m+K | B4-zhan-weak | 5.247 | 4.622 | 0.11 | n.s. |
| LSD raw (dB, frozen) | S-AI1m+K | S-B4w | 5.247 | 4.522 | 0.072 | n.s. |
| LSD raw (dB, frozen) | S-M1+K | B4-zhan-weak | 5.621 | 4.622 | 0.015 | prior |
| LSD raw (dB, frozen) | S-M1+K | S-B4w | 5.621 | 4.522 | 0.0041 | prior |
| LMS RMSE | S-AI1m+K | B4-zhan-weak | 0.317 | 0.273 | 2.9e-05 | prior |
| LMS RMSE | S-AI1m+K | S-B4w | 0.317 | 0.299 | 0.0083 | prior |
| LMS RMSE | S-M1+K | B4-zhan-weak | 0.327 | 0.273 | 7.6e-06 | prior |
| LMS RMSE | S-M1+K | S-B4w | 0.327 | 0.299 | 0.0012 | prior |
| LMS MAE | S-AI1m+K | B4-zhan-weak | 0.254 | 0.218 | 8e-05 | prior |
| LMS MAE | S-AI1m+K | S-B4w | 0.254 | 0.239 | 0.015 | prior |
| LMS MAE | S-M1+K | B4-zhan-weak | 0.263 | 0.218 | 7.6e-06 | prior |
| LMS MAE | S-M1+K | S-B4w | 0.263 | 0.239 | 0.0034 | prior |
| LMS SSIM (global, Zhan) | S-AI1m+K | B4-zhan-weak | 0.367 | 0.451 | 0.022 | prior |
| LMS SSIM (global, Zhan) | S-AI1m+K | S-B4w | 0.367 | 0.499 | 0.022 | prior |
| LMS SSIM (global, Zhan) | S-M1+K | B4-zhan-weak | 0.337 | 0.451 | 0.022 | prior |
| LMS SSIM (global, Zhan) | S-M1+K | S-B4w | 0.337 | 0.499 | 0.0057 | prior |
| LMS SSIM (7x7 window) | S-AI1m+K | B4-zhan-weak | 0.067 | 0.095 | 4e-05 | prior |
| LMS SSIM (7x7 window) | S-AI1m+K | S-B4w | 0.067 | 0.075 | 0.033 | prior |
| LMS SSIM (7x7 window) | S-M1+K | B4-zhan-weak | 0.064 | 0.095 | 3.8e-05 | prior |
| LMS SSIM (7x7 window) | S-M1+K | S-B4w | 0.064 | 0.075 | 0.0084 | prior |
| waveform RMSE | S-AI1m+K | B4-zhan-weak | 0.097 | 0.088 | 0.00079 | prior |
| waveform RMSE | S-AI1m+K | S-B4w | 0.097 | 0.089 | 0.00085 | prior |
| waveform RMSE | S-M1+K | B4-zhan-weak | 0.098 | 0.088 | 0.00025 | prior |
| waveform RMSE | S-M1+K | S-B4w | 0.098 | 0.089 | 0.00025 | prior |
| waveform MAE | S-AI1m+K | B4-zhan-weak | 0.073 | 0.067 | 0.0064 | prior |
| waveform MAE | S-AI1m+K | S-B4w | 0.073 | 0.066 | 0.0014 | prior |
| waveform MAE | S-M1+K | B4-zhan-weak | 0.072 | 0.067 | 0.002 | prior |
| waveform MAE | S-M1+K | S-B4w | 0.072 | 0.066 | 0.00053 | prior |
| waveform SSIM (global, Zhan) | S-AI1m+K | B4-zhan-weak | 0.386 | 0.427 | 0.014 | prior |
| waveform SSIM (global, Zhan) | S-AI1m+K | S-B4w | 0.386 | 0.429 | 0.0036 | prior |
| waveform SSIM (global, Zhan) | S-M1+K | B4-zhan-weak | 0.383 | 0.427 | 0.0084 | prior |
| waveform SSIM (global, Zhan) | S-M1+K | S-B4w | 0.383 | 0.429 | 0.00067 | prior |
| ST-SIM | S-AI1m+K | B4-zhan-weak | 0.049 | 0.035 | 0.79 | n.s. |
| ST-SIM | S-AI1m+K | S-B4w | 0.049 | 0.055 | 0.15 | n.s. |
| ST-SIM | S-M1+K | B4-zhan-weak | 0.050 | 0.035 | 0.79 | n.s. |
| ST-SIM | S-M1+K | S-B4w | 0.050 | 0.055 | 0.15 | n.s. |
| SPQI | S-AI1m+K | B4-zhan-weak | 0.007 | 0.009 | 0.0034 | prior |
| SPQI | S-AI1m+K | S-B4w | 0.007 | 0.009 | 0.0034 | prior |
| SPQI | S-M1+K | B4-zhan-weak | 0.007 | 0.009 | 0.0034 | prior |
| SPQI | S-M1+K | S-B4w | 0.007 | 0.009 | 0.0034 | prior |
| envelope SD error (dB) | S-AI1m+K | B4-zhan-weak | 0.794 | 0.943 | 1 | n.s. |
| envelope SD error (dB) | S-AI1m+K | S-B4w | 0.794 | 0.833 | 0.42 | n.s. |
| envelope SD error (dB) | S-M1+K | B4-zhan-weak | 0.825 | 0.943 | 1 | n.s. |
| envelope SD error (dB) | S-M1+K | S-B4w | 0.825 | 0.833 | 1 | n.s. |
| classifier top-1 (material) | S-AI1m+K | B4-zhan-weak | 0.125 | 0.225 | 0.62 | n.s. |
| classifier top-1 (material) | S-AI1m+K | S-B4w | 0.125 | 0.325 | 0.44 | n.s. |
| classifier top-1 (material) | S-M1+K | B4-zhan-weak | 0.000 | 0.225 | 0.19 | n.s. |
| classifier top-1 (material) | S-M1+K | S-B4w | 0.000 | 0.325 | 0.062 | n.s. |
| classifier top-5 (material) | S-AI1m+K | B4-zhan-weak | 0.400 | 0.412 | 1 | n.s. |
| classifier top-5 (material) | S-AI1m+K | S-B4w | 0.400 | 0.475 | 1 | n.s. |
| classifier top-5 (material) | S-M1+K | B4-zhan-weak | 0.325 | 0.412 | 1 | n.s. |
| classifier top-5 (material) | S-M1+K | S-B4w | 0.325 | 0.475 | 1 | n.s. |

## Seen vs unseen materials, same recordings

unseen − seen on the recordings tested in both splits (Holm within each metric).

| Metric | Method | unseen | seen | difference [95 % CI] | p (Holm) |
|---|---|---|---|---|---|
| LSD raw (dB, frozen) | B0-freqshift | 19.501 | 19.473 | +0.028 [-0.028, +0.096] | 0.65 |
| LSD raw (dB, frozen) | B1-global-mean | 10.103 | 10.009 | +0.093 [+0.010, +0.175] | 0.22 |
| LSD raw (dB, frozen) | B2-A-logmel | 10.200 | 7.940 | +2.260 [-0.085, +4.978] | 0.23 |
| LSD raw (dB, frozen) | B2-I-resnet50 | 10.745 | 4.478 | +6.267 [+2.820, +9.947] | 0.019 |
| LSD raw (dB, frozen) | B2-AI-logmel+resnet50 | 9.973 | 6.062 | +3.911 [+0.295, +7.636] | 0.22 |
| LSD raw (dB, frozen) | B3-spectrum-logmel-k20 | 9.293 | 8.663 | +0.630 [+0.196, +1.091] | 0.18 |
| LSD raw (dB, frozen) | M1-steel | 6.974 | 5.128 | +1.847 [+0.981, +2.809] | 0.0027 |
| LSD raw (dB, frozen) | I1-steel | 8.341 | 6.984 | +1.357 [+0.160, +2.504] | 0.11 |
| LSD raw (dB, frozen) | AI1m-steel | 6.452 | 4.779 | +1.673 [+0.655, +2.745] | 0.03 |
| LSD raw (dB, frozen) | M1-steel-from-finger-sound | 7.949 | 5.371 | +2.578 [+1.292, +4.027] | 0.012 |
| LSD raw (dB, frozen) | B4-zhan-weak | 6.062 | 4.622 | +1.440 [+0.513, +2.293] | 0.021 |
| LSD raw (dB, frozen) | S-B1 | 10.140 | 10.045 | +0.095 [+0.011, +0.177] | 0.22 |
| LSD raw (dB, frozen) | S-M1 | 6.955 | 5.047 | +1.907 [+1.013, +2.901] | 0.0032 |
| LSD raw (dB, frozen) | S-AI1m | 6.454 | 4.712 | +1.742 [+0.688, +2.856] | 0.032 |
| LSD raw (dB, frozen) | S-B4w | 6.143 | 4.522 | +1.621 [+0.664, +2.479] | 0.021 |
| LSD raw (dB, frozen) | S-K | 7.459 | 6.306 | +1.153 [+0.479, +1.855] | 0.038 |
| LSD raw (dB, frozen) | S-K-sound | 7.770 | 7.013 | +0.757 [+0.085, +1.405] | 0.11 |
| LSD raw (dB, frozen) | S-AI1m+K | 6.767 | 5.247 | +1.520 [+0.679, +2.345] | 0.021 |
| LSD raw (dB, frozen) | N-AI1m+K | 6.766 | 5.246 | +1.521 [+0.680, +2.346] | 0.021 |
| LSD raw (dB, frozen) | S-M1+K | 7.164 | 5.621 | +1.543 [+0.880, +2.219] | 0.0047 |
| LMS RMSE | B0-freqshift | 0.597 | 0.598 | -0.001 [-0.003, -0.000] | 0.24 |
| LMS RMSE | B1-global-mean | 0.523 | 0.521 | +0.002 [+0.000, +0.003] | 0.25 |
| LMS RMSE | B2-A-logmel | 0.461 | 0.393 | +0.069 [-0.003, +0.153] | 0.25 |
| LMS RMSE | B2-I-resnet50 | 0.473 | 0.299 | +0.174 [+0.068, +0.292] | 0.015 |
| LMS RMSE | B2-AI-logmel+resnet50 | 0.462 | 0.343 | +0.119 [+0.022, +0.221] | 0.23 |
| LMS RMSE | B3-spectrum-logmel-k20 | 0.501 | 0.480 | +0.021 [+0.006, +0.038] | 0.24 |
| LMS RMSE | M1-steel | 0.414 | 0.361 | +0.052 [+0.020, +0.085] | 0.07 |
| LMS RMSE | I1-steel | 0.479 | 0.427 | +0.052 [+0.011, +0.089] | 0.023 |
| LMS RMSE | AI1m-steel | 0.406 | 0.354 | +0.052 [+0.022, +0.086] | 0.19 |
| LMS RMSE | M1-steel-from-finger-sound | 0.445 | 0.361 | +0.084 [+0.037, +0.132] | 0.038 |
| LMS RMSE | B4-zhan-weak | 0.325 | 0.273 | +0.052 [+0.025, +0.078] | 0.0079 |
| LMS RMSE | S-B1 | 0.447 | 0.446 | +0.001 [-0.000, +0.003] | 0.25 |
| LMS RMSE | S-M1 | 0.355 | 0.309 | +0.046 [+0.020, +0.073] | 0.041 |
| LMS RMSE | S-AI1m | 0.342 | 0.302 | +0.041 [+0.013, +0.070] | 0.19 |
| LMS RMSE | S-B4w | 0.338 | 0.299 | +0.039 [+0.015, +0.063] | 0.0092 |
| LMS RMSE | S-K | 0.373 | 0.345 | +0.028 [+0.009, +0.050] | 0.094 |
| LMS RMSE | S-K-sound | 0.381 | 0.363 | +0.018 [-0.002, +0.038] | 0.24 |
| LMS RMSE | S-AI1m+K | 0.353 | 0.317 | +0.037 [+0.014, +0.059] | 0.058 |
| LMS RMSE | N-AI1m+K | 0.357 | 0.321 | +0.036 [+0.015, +0.057] | 0.03 |
| LMS RMSE | S-M1+K | 0.362 | 0.327 | +0.036 [+0.017, +0.055] | 0.017 |
| LMS MAE | B0-freqshift | 0.506 | 0.507 | -0.001 [-0.002, +0.000] | 0.29 |
| LMS MAE | B1-global-mean | 0.457 | 0.455 | +0.002 [+0.000, +0.004] | 0.28 |
| LMS MAE | B2-A-logmel | 0.385 | 0.320 | +0.065 [-0.001, +0.144] | 0.28 |
| LMS MAE | B2-I-resnet50 | 0.395 | 0.234 | +0.161 [+0.062, +0.272] | 0.012 |
| LMS MAE | B2-AI-logmel+resnet50 | 0.385 | 0.275 | +0.110 [+0.020, +0.205] | 0.24 |
| LMS MAE | B3-spectrum-logmel-k20 | 0.433 | 0.411 | +0.021 [+0.007, +0.038] | 0.24 |
| LMS MAE | M1-steel | 0.345 | 0.292 | +0.053 [+0.022, +0.085] | 0.051 |
| LMS MAE | I1-steel | 0.406 | 0.354 | +0.052 [+0.011, +0.091] | 0.051 |
| LMS MAE | AI1m-steel | 0.335 | 0.285 | +0.050 [+0.020, +0.083] | 0.22 |
| LMS MAE | M1-steel-from-finger-sound | 0.376 | 0.291 | +0.085 [+0.039, +0.134] | 0.037 |
| LMS MAE | B4-zhan-weak | 0.266 | 0.218 | +0.048 [+0.023, +0.072] | 0.0079 |
| LMS MAE | S-B1 | 0.378 | 0.377 | +0.001 [-0.000, +0.003] | 0.29 |
| LMS MAE | S-M1 | 0.290 | 0.247 | +0.044 [+0.020, +0.068] | 0.037 |
| LMS MAE | S-AI1m | 0.278 | 0.240 | +0.038 [+0.013, +0.065] | 0.24 |
| LMS MAE | S-B4w | 0.274 | 0.239 | +0.035 [+0.013, +0.057] | 0.0092 |
| LMS MAE | S-K | 0.307 | 0.280 | +0.026 [+0.008, +0.047] | 0.11 |
| LMS MAE | S-K-sound | 0.314 | 0.298 | +0.016 [-0.003, +0.035] | 0.27 |
| LMS MAE | S-AI1m+K | 0.288 | 0.254 | +0.034 [+0.014, +0.055] | 0.1 |
| LMS MAE | N-AI1m+K | 0.291 | 0.258 | +0.033 [+0.014, +0.053] | 0.051 |
| LMS MAE | S-M1+K | 0.297 | 0.263 | +0.034 [+0.016, +0.052] | 0.0092 |
| LMS SSIM (global, Zhan) | B0-freqshift | 0.237 | 0.226 | +0.010 [+0.000, +0.029] | 0.78 |
| LMS SSIM (global, Zhan) | B1-global-mean | -0.131 | -0.124 | -0.007 [-0.010, -0.004] | 0.0079 |
| LMS SSIM (global, Zhan) | B2-A-logmel | 0.125 | 0.213 | -0.088 [-0.326, +0.156] | 0.81 |
| LMS SSIM (global, Zhan) | B2-I-resnet50 | 0.174 | 0.425 | -0.251 [-0.500, +0.019] | 0.58 |
| LMS SSIM (global, Zhan) | B2-AI-logmel+resnet50 | 0.174 | 0.288 | -0.114 [-0.353, +0.124] | 0.81 |
| LMS SSIM (global, Zhan) | B3-spectrum-logmel-k20 | -0.018 | 0.008 | -0.025 [-0.064, +0.011] | 0.78 |
| LMS SSIM (global, Zhan) | M1-steel | 0.111 | 0.213 | -0.102 [-0.160, -0.045] | 0.15 |
| LMS SSIM (global, Zhan) | I1-steel | 0.029 | 0.103 | -0.074 [-0.182, +0.038] | 0.64 |
| LMS SSIM (global, Zhan) | AI1m-steel | 0.158 | 0.245 | -0.086 [-0.142, -0.036] | 0.095 |
| LMS SSIM (global, Zhan) | M1-steel-from-finger-sound | 0.052 | 0.225 | -0.174 [-0.269, -0.075] | 0.026 |
| LMS SSIM (global, Zhan) | B4-zhan-weak | 0.346 | 0.451 | -0.105 [-0.259, +0.063] | 0.15 |
| LMS SSIM (global, Zhan) | S-B1 | 0.120 | 0.137 | -0.016 [-0.028, -0.006] | 0.011 |
| LMS SSIM (global, Zhan) | S-M1 | 0.320 | 0.383 | -0.062 [-0.206, +0.086] | 0.7 |
| LMS SSIM (global, Zhan) | S-AI1m | 0.366 | 0.390 | -0.024 [-0.205, +0.157] | 0.81 |
| LMS SSIM (global, Zhan) | S-B4w | 0.340 | 0.499 | -0.159 [-0.314, -0.011] | 0.15 |
| LMS SSIM (global, Zhan) | S-K | 0.236 | 0.283 | -0.048 [-0.113, +0.020] | 0.78 |
| LMS SSIM (global, Zhan) | S-K-sound | 0.226 | 0.252 | -0.026 [-0.081, +0.035] | 0.81 |
| LMS SSIM (global, Zhan) | S-AI1m+K | 0.285 | 0.367 | -0.082 [-0.180, +0.011] | 0.74 |
| LMS SSIM (global, Zhan) | N-AI1m+K | 0.272 | 0.359 | -0.087 [-0.185, +0.000] | 0.28 |
| LMS SSIM (global, Zhan) | S-M1+K | 0.294 | 0.337 | -0.043 [-0.140, +0.060] | 0.78 |
| LMS SSIM (7x7 window) | B0-freqshift | 0.053 | 0.053 | +0.000 [-0.000, +0.001] | 0.25 |
| LMS SSIM (7x7 window) | B1-global-mean | -0.010 | -0.009 | -0.001 [-0.001, -0.000] | 0.097 |
| LMS SSIM (7x7 window) | B2-A-logmel | 0.028 | 0.053 | -0.025 [-0.042, -0.009] | 0.088 |
| LMS SSIM (7x7 window) | B2-I-resnet50 | 0.025 | 0.111 | -0.086 [-0.163, -0.027] | 0.01 |
| LMS SSIM (7x7 window) | B2-AI-logmel+resnet50 | 0.033 | 0.059 | -0.026 [-0.051, -0.000] | 0.25 |
| LMS SSIM (7x7 window) | B3-spectrum-logmel-k20 | 0.004 | 0.009 | -0.005 [-0.010, -0.001] | 0.25 |
| LMS SSIM (7x7 window) | M1-steel | 0.026 | 0.043 | -0.017 [-0.026, -0.009] | 0.018 |
| LMS SSIM (7x7 window) | I1-steel | 0.006 | 0.018 | -0.013 [-0.023, -0.002] | 0.088 |
| LMS SSIM (7x7 window) | AI1m-steel | 0.029 | 0.043 | -0.014 [-0.023, -0.006] | 0.088 |
| LMS SSIM (7x7 window) | M1-steel-from-finger-sound | 0.015 | 0.041 | -0.027 [-0.041, -0.013] | 0.014 |
| LMS SSIM (7x7 window) | B4-zhan-weak | 0.070 | 0.095 | -0.025 [-0.036, -0.013] | 0.005 |
| LMS SSIM (7x7 window) | S-B1 | 0.021 | 0.021 | -0.001 [-0.002, -0.000] | 0.25 |
| LMS SSIM (7x7 window) | S-M1 | 0.055 | 0.070 | -0.015 [-0.023, -0.007] | 0.0087 |
| LMS SSIM (7x7 window) | S-AI1m | 0.059 | 0.071 | -0.011 [-0.021, -0.003] | 0.097 |
| LMS SSIM (7x7 window) | S-B4w | 0.061 | 0.075 | -0.013 [-0.022, -0.005] | 0.024 |
| LMS SSIM (7x7 window) | S-K | 0.051 | 0.059 | -0.008 [-0.014, -0.001] | 0.097 |
| LMS SSIM (7x7 window) | S-K-sound | 0.048 | 0.054 | -0.006 [-0.011, -0.001] | 0.088 |
| LMS SSIM (7x7 window) | S-AI1m+K | 0.057 | 0.067 | -0.010 [-0.018, -0.003] | 0.097 |
| LMS SSIM (7x7 window) | N-AI1m+K | 0.045 | 0.056 | -0.012 [-0.019, -0.004] | 0.073 |
| LMS SSIM (7x7 window) | S-M1+K | 0.053 | 0.064 | -0.011 [-0.017, -0.006] | 0.0042 |
| waveform RMSE | B0-freqshift | 0.217 | 0.220 | -0.004 [-0.007, -0.000] | 0.19 |
| waveform RMSE | B1-global-mean | 0.116 | 0.117 | -0.001 [-0.002, +0.001] | 1 |
| waveform RMSE | B2-A-logmel | 0.151 | 0.142 | +0.010 [-0.015, +0.039] | 1 |
| waveform RMSE | B2-I-resnet50 | 0.177 | 0.099 | +0.079 [+0.032, +0.133] | 0.2 |
| waveform RMSE | B2-AI-logmel+resnet50 | 0.158 | 0.123 | +0.035 [-0.001, +0.075] | 1 |
| waveform RMSE | B3-spectrum-logmel-k20 | 0.119 | 0.116 | +0.004 [-0.002, +0.010] | 1 |
| waveform RMSE | M1-steel | 0.101 | 0.094 | +0.006 [-0.002, +0.014] | 1 |
| waveform RMSE | I1-steel | 0.120 | 0.111 | +0.009 [-0.001, +0.018] | 0.72 |
| waveform RMSE | AI1m-steel | 0.104 | 0.096 | +0.008 [-0.000, +0.019] | 1 |
| waveform RMSE | M1-steel-from-finger-sound | 0.107 | 0.097 | +0.010 [+0.002, +0.019] | 0.9 |
| waveform RMSE | B4-zhan-weak | 0.091 | 0.088 | +0.003 [-0.002, +0.007] | 1 |
| waveform RMSE | S-B1 | 0.113 | 0.114 | -0.001 [-0.002, +0.001] | 1 |
| waveform RMSE | S-M1 | 0.099 | 0.093 | +0.006 [-0.001, +0.012] | 1 |
| waveform RMSE | S-AI1m | 0.101 | 0.094 | +0.007 [-0.001, +0.017] | 1 |
| waveform RMSE | S-B4w | 0.093 | 0.089 | +0.004 [-0.000, +0.009] | 1 |
| waveform RMSE | S-K | 0.107 | 0.104 | +0.003 [-0.001, +0.007] | 1 |
| waveform RMSE | S-K-sound | 0.105 | 0.106 | -0.001 [-0.006, +0.004] | 1 |
| waveform RMSE | S-AI1m+K | 0.103 | 0.097 | +0.005 [-0.000, +0.012] | 1 |
| waveform RMSE | N-AI1m+K | 0.102 | 0.096 | +0.005 [-0.001, +0.012] | 1 |
| waveform RMSE | S-M1+K | 0.100 | 0.098 | +0.002 [-0.002, +0.007] | 1 |
| waveform MAE | B0-freqshift | 0.168 | 0.171 | -0.003 [-0.006, +0.000] | 0.19 |
| waveform MAE | B1-global-mean | 0.091 | 0.092 | -0.001 [-0.002, +0.001] | 1 |
| waveform MAE | B2-A-logmel | 0.116 | 0.107 | +0.008 [-0.010, +0.031] | 1 |
| waveform MAE | B2-I-resnet50 | 0.135 | 0.072 | +0.062 [+0.025, +0.104] | 0.19 |
| waveform MAE | B2-AI-logmel+resnet50 | 0.119 | 0.092 | +0.028 [+0.000, +0.058] | 1 |
| waveform MAE | B3-spectrum-logmel-k20 | 0.093 | 0.090 | +0.003 [-0.002, +0.008] | 1 |
| waveform MAE | M1-steel | 0.078 | 0.073 | +0.005 [-0.001, +0.012] | 1 |
| waveform MAE | I1-steel | 0.094 | 0.087 | +0.007 [-0.000, +0.015] | 0.68 |
| waveform MAE | AI1m-steel | 0.081 | 0.074 | +0.007 [-0.000, +0.015] | 1 |
| waveform MAE | M1-steel-from-finger-sound | 0.083 | 0.074 | +0.009 [+0.002, +0.016] | 0.65 |
| waveform MAE | B4-zhan-weak | 0.070 | 0.067 | +0.003 [-0.001, +0.006] | 1 |
| waveform MAE | S-B1 | 0.084 | 0.085 | -0.001 [-0.002, +0.001] | 1 |
| waveform MAE | S-M1 | 0.073 | 0.069 | +0.004 [-0.001, +0.009] | 1 |
| waveform MAE | S-AI1m | 0.076 | 0.070 | +0.005 [-0.001, +0.013] | 1 |
| waveform MAE | S-B4w | 0.069 | 0.066 | +0.003 [-0.000, +0.007] | 1 |
| waveform MAE | S-K | 0.080 | 0.077 | +0.002 [-0.001, +0.006] | 1 |
| waveform MAE | S-K-sound | 0.078 | 0.079 | -0.001 [-0.005, +0.003] | 1 |
| waveform MAE | S-AI1m+K | 0.077 | 0.073 | +0.004 [-0.000, +0.009] | 1 |
| waveform MAE | N-AI1m+K | 0.079 | 0.075 | +0.004 [-0.000, +0.010] | 1 |
| waveform MAE | S-M1+K | 0.074 | 0.072 | +0.002 [-0.002, +0.005] | 1 |
| waveform SSIM (global, Zhan) | B0-freqshift | 0.249 | 0.238 | +0.011 [+0.007, +0.016] | 0.0013 |
| waveform SSIM (global, Zhan) | B1-global-mean | 0.236 | 0.235 | +0.001 [-0.004, +0.005] | 1 |
| waveform SSIM (global, Zhan) | B2-A-logmel | 0.273 | 0.295 | -0.022 [-0.103, +0.054] | 1 |
| waveform SSIM (global, Zhan) | B2-I-resnet50 | 0.221 | 0.366 | -0.145 [-0.271, -0.010] | 0.39 |
| waveform SSIM (global, Zhan) | B2-AI-logmel+resnet50 | 0.260 | 0.346 | -0.086 [-0.205, +0.030] | 1 |
| waveform SSIM (global, Zhan) | B3-spectrum-logmel-k20 | 0.282 | 0.294 | -0.012 [-0.033, +0.007] | 1 |
| waveform SSIM (global, Zhan) | M1-steel | 0.353 | 0.399 | -0.045 [-0.082, -0.012] | 0.85 |
| waveform SSIM (global, Zhan) | I1-steel | 0.267 | 0.303 | -0.036 [-0.077, +0.007] | 0.85 |
| waveform SSIM (global, Zhan) | AI1m-steel | 0.349 | 0.390 | -0.041 [-0.078, -0.005] | 1 |
| waveform SSIM (global, Zhan) | M1-steel-from-finger-sound | 0.315 | 0.380 | -0.065 [-0.122, -0.013] | 0.26 |
| waveform SSIM (global, Zhan) | B4-zhan-weak | 0.415 | 0.427 | -0.012 [-0.039, +0.012] | 1 |
| waveform SSIM (global, Zhan) | S-B1 | 0.251 | 0.250 | +0.001 [-0.004, +0.005] | 1 |
| waveform SSIM (global, Zhan) | S-M1 | 0.363 | 0.407 | -0.044 [-0.078, -0.015] | 0.5 |
| waveform SSIM (global, Zhan) | S-AI1m | 0.365 | 0.403 | -0.038 [-0.072, -0.004] | 1 |
| waveform SSIM (global, Zhan) | S-B4w | 0.406 | 0.429 | -0.023 [-0.049, +0.001] | 1 |
| waveform SSIM (global, Zhan) | S-K | 0.351 | 0.365 | -0.014 [-0.032, +0.007] | 1 |
| waveform SSIM (global, Zhan) | S-K-sound | 0.343 | 0.350 | -0.007 [-0.024, +0.010] | 1 |
| waveform SSIM (global, Zhan) | S-AI1m+K | 0.362 | 0.386 | -0.025 [-0.049, +0.002] | 1 |
| waveform SSIM (global, Zhan) | N-AI1m+K | 0.358 | 0.382 | -0.024 [-0.049, +0.002] | 1 |
| waveform SSIM (global, Zhan) | S-M1+K | 0.357 | 0.383 | -0.026 [-0.048, -0.005] | 1 |
| ST-SIM | B0-freqshift | 0.033 | 0.033 | -0.000 [-0.000, -0.000] | 0.26 |
| ST-SIM | B1-global-mean | 0.025 | 0.025 | -0.000 [-0.000, +0.000] | 1 |
| ST-SIM | B2-A-logmel | 0.057 | 0.058 | -0.001 [-0.034, +0.030] | 1 |
| ST-SIM | B2-I-resnet50 | 0.025 | 0.077 | -0.052 [-0.103, -0.013] | 0.58 |
| ST-SIM | B2-AI-logmel+resnet50 | 0.053 | 0.050 | +0.002 [-0.022, +0.027] | 1 |
| ST-SIM | B3-spectrum-logmel-k20 | 0.026 | 0.028 | -0.002 [-0.004, +0.000] | 1 |
| ST-SIM | M1-steel | 0.027 | 0.029 | -0.002 [-0.005, +0.000] | 1 |
| ST-SIM | I1-steel | 0.026 | 0.028 | -0.002 [-0.004, -0.000] | 1 |
| ST-SIM | AI1m-steel | 0.026 | 0.027 | -0.000 [-0.002, +0.002] | 1 |
| ST-SIM | M1-steel-from-finger-sound | 0.026 | 0.029 | -0.003 [-0.005, -0.001] | 0.29 |
| ST-SIM | B4-zhan-weak | 0.045 | 0.035 | +0.010 [-0.017, +0.037] | 1 |
| ST-SIM | S-B1 | 0.044 | 0.044 | +0.000 [-0.000, +0.000] | 1 |
| ST-SIM | S-M1 | 0.049 | 0.052 | -0.003 [-0.007, +0.000] | 1 |
| ST-SIM | S-AI1m | 0.047 | 0.050 | -0.003 [-0.007, +0.001] | 1 |
| ST-SIM | S-B4w | 0.052 | 0.055 | -0.003 [-0.010, +0.004] | 1 |
| ST-SIM | S-K | 0.049 | 0.050 | -0.001 [-0.005, +0.002] | 1 |
| ST-SIM | S-K-sound | 0.045 | 0.049 | -0.004 [-0.006, -0.002] | 0.046 |
| ST-SIM | S-AI1m+K | 0.048 | 0.049 | -0.002 [-0.005, +0.002] | 1 |
| ST-SIM | N-AI1m+K | 0.027 | 0.028 | -0.002 [-0.005, +0.001] | 1 |
| ST-SIM | S-M1+K | 0.047 | 0.050 | -0.003 [-0.007, -0.000] | 1 |
| SPQI | B0-freqshift | 0.001 | 0.001 | +0.000 [-0.000, +0.000] | 1 |
| SPQI | B1-global-mean | 0.003 | 0.003 | -0.000 [-0.000, +0.000] | 0.08 |
| SPQI | B2-A-logmel | 0.006 | 0.006 | -0.000 [-0.002, +0.002] | 1 |
| SPQI | B2-I-resnet50 | 0.004 | 0.022 | -0.018 [-0.039, -0.003] | 0.087 |
| SPQI | B2-AI-logmel+resnet50 | 0.007 | 0.008 | -0.001 [-0.004, +0.003] | 1 |
| SPQI | B3-spectrum-logmel-k20 | 0.004 | 0.004 | +0.000 [-0.000, +0.001] | 1 |
| SPQI | M1-steel | 0.005 | 0.007 | -0.002 [-0.003, -0.000] | 0.4 |
| SPQI | I1-steel | 0.003 | 0.003 | -0.000 [-0.001, +0.000] | 1 |
| SPQI | AI1m-steel | 0.005 | 0.006 | -0.001 [-0.003, +0.001] | 0.91 |
| SPQI | M1-steel-from-finger-sound | 0.004 | 0.005 | -0.001 [-0.003, +0.000] | 0.087 |
| SPQI | B4-zhan-weak | 0.007 | 0.009 | -0.002 [-0.004, +0.000] | 0.4 |
| SPQI | S-B1 | 0.003 | 0.003 | -0.000 [-0.000, +0.000] | 0.063 |
| SPQI | S-M1 | 0.006 | 0.008 | -0.002 [-0.004, -0.001] | 0.22 |
| SPQI | S-AI1m | 0.006 | 0.007 | -0.001 [-0.003, +0.000] | 0.91 |
| SPQI | S-B4w | 0.008 | 0.009 | -0.002 [-0.003, +0.000] | 0.91 |
| SPQI | S-K | 0.006 | 0.006 | -0.000 [-0.001, +0.000] | 1 |
| SPQI | S-K-sound | 0.006 | 0.006 | -0.000 [-0.001, +0.001] | 1 |
| SPQI | S-AI1m+K | 0.006 | 0.007 | -0.001 [-0.002, +0.001] | 0.83 |
| SPQI | N-AI1m+K | 0.005 | 0.005 | -0.001 [-0.002, +0.001] | 1 |
| SPQI | S-M1+K | 0.006 | 0.007 | -0.001 [-0.002, +0.000] | 0.57 |
| classifier top-1 (material) | B0-freqshift | 0.000 | 0.000 | +0.000 [+0.000, +0.000] | 1 |
| classifier top-1 (material) | B1-global-mean | 0.050 | 0.050 | +0.000 [+0.000, +0.000] | 1 |
| classifier top-1 (material) | B2-A-logmel | 0.000 | 0.383 | -0.383 [-0.650, -0.133] | 1 |
| classifier top-1 (material) | B2-I-resnet50 | 0.000 | 1.000 | -1.000 [-1.000, -1.000] | 0.078 |
| classifier top-1 (material) | B2-AI-logmel+resnet50 | 0.000 | 0.812 | -0.812 [-1.000, -0.438] | 1 |
| classifier top-1 (material) | B3-spectrum-logmel-k20 | 0.050 | 0.050 | +0.000 [+0.000, +0.000] | 1 |
| classifier top-1 (material) | M1-steel | 0.050 | 0.125 | -0.075 [-0.200, +0.000] | 1 |
| classifier top-1 (material) | I1-steel | 0.050 | 0.050 | +0.000 [+0.000, +0.000] | 1 |
| classifier top-1 (material) | AI1m-steel | 0.050 | 0.125 | -0.075 [-0.200, +0.000] | 1 |
| classifier top-1 (material) | M1-steel-from-finger-sound | 0.000 | 0.100 | -0.100 [-0.250, +0.000] | 1 |
| classifier top-1 (material) | B4-zhan-weak | 0.000 | 0.225 | -0.225 [-0.425, -0.050] | 1 |
| classifier top-1 (material) | S-B1 | 0.000 | 0.000 | +0.000 [+0.000, +0.000] | 1 |
| classifier top-1 (material) | S-M1 | 0.000 | 0.000 | +0.000 [+0.000, +0.000] | 1 |
| classifier top-1 (material) | S-AI1m | 0.000 | 0.025 | -0.025 [-0.075, +0.000] | 1 |
| classifier top-1 (material) | S-B4w | 0.025 | 0.325 | -0.300 [-0.500, -0.125] | 0.3 |
| classifier top-1 (material) | S-K | 0.050 | 0.075 | -0.025 [-0.075, +0.000] | 1 |
| classifier top-1 (material) | S-K-sound | 0.050 | 0.050 | +0.000 [+0.000, +0.000] | 1 |
| classifier top-1 (material) | S-AI1m+K | 0.000 | 0.125 | -0.125 [-0.275, +0.000] | 1 |
| classifier top-1 (material) | N-AI1m+K | 0.050 | 0.125 | -0.075 [-0.200, +0.000] | 1 |
| classifier top-1 (material) | S-M1+K | 0.000 | 0.000 | +0.000 [+0.000, +0.000] | 1 |
| classifier top-5 (material) | B0-freqshift | 0.050 | 0.050 | +0.000 [+0.000, +0.000] | 1 |
| classifier top-5 (material) | B1-global-mean | 0.100 | 0.100 | +0.000 [+0.000, +0.000] | 1 |
| classifier top-5 (material) | B2-A-logmel | 0.050 | 0.508 | -0.458 [-0.700, -0.217] | 0.3 |
| classifier top-5 (material) | B2-I-resnet50 | 0.222 | 1.000 | -0.778 [-1.000, -0.444] | 0.3 |
| classifier top-5 (material) | B2-AI-logmel+resnet50 | 0.500 | 0.812 | -0.312 [-1.000, +0.375] | 1 |
| classifier top-5 (material) | B3-spectrum-logmel-k20 | 0.125 | 0.125 | +0.000 [+0.000, +0.000] | 1 |
| classifier top-5 (material) | M1-steel | 0.200 | 0.275 | -0.075 [-0.200, +0.000] | 1 |
| classifier top-5 (material) | I1-steel | 0.075 | 0.075 | +0.000 [-0.075, +0.075] | 1 |
| classifier top-5 (material) | AI1m-steel | 0.125 | 0.250 | -0.125 [-0.275, +0.000] | 1 |
| classifier top-5 (material) | M1-steel-from-finger-sound | 0.075 | 0.175 | -0.100 [-0.250, +0.025] | 1 |
| classifier top-5 (material) | B4-zhan-weak | 0.087 | 0.412 | -0.325 [-0.525, -0.150] | 0.16 |
| classifier top-5 (material) | S-B1 | 0.025 | 0.000 | +0.025 [+0.000, +0.075] | 1 |
| classifier top-5 (material) | S-M1 | 0.125 | 0.300 | -0.175 [-0.375, +0.000] | 1 |
| classifier top-5 (material) | S-AI1m | 0.175 | 0.450 | -0.275 [-0.475, -0.100] | 0.5 |
| classifier top-5 (material) | S-B4w | 0.175 | 0.475 | -0.300 [-0.550, -0.050] | 0.6 |
| classifier top-5 (material) | S-K | 0.150 | 0.350 | -0.200 [-0.375, -0.050] | 0.81 |
| classifier top-5 (material) | S-K-sound | 0.150 | 0.225 | -0.075 [-0.200, +0.000] | 1 |
| classifier top-5 (material) | S-AI1m+K | 0.150 | 0.400 | -0.250 [-0.450, -0.075] | 0.5 |
| classifier top-5 (material) | N-AI1m+K | 0.075 | 0.367 | -0.292 [-0.492, -0.117] | 0.3 |
| classifier top-5 (material) | S-M1+K | 0.150 | 0.325 | -0.175 [-0.350, -0.025] | 1 |
