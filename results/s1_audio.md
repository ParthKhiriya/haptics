# S1 / S2: audio → vibration, unseen materials (test folds, 184 materials)

References: ceiling 3.99 / floor 9.28 / oracle material mean 3.72 dB raw.

| Method | LSD raw mean (median) | LSD shape | spectrum only | level err | closed gap: ceiling / oracle | fold SD |
|---|---|---|---|---|---|---|
| B0-freqshift | 23.38 (23.35) | 15.99 | 23.38 | 4.26 | -266 % / -533 % | 0.37 |
| B1-global-mean | 6.82 (6.16) | 3.03 | 6.75 | 6.20 | 46 % / 0 % | 0.55 |
| B2-A-logmel | 6.06 (5.33) | 3.53 | 6.06 | 4.94 | 61 % / 25 % | 0.39 |
| B3-spectrum-logmel-k20 | 4.95 (4.53) | 2.94 | 4.83 | 4.13 | 82 % / 60 % | 0.28 |
| B4-zhan | 4.43 (3.93) | 2.92 | 4.31 | 3.30 | 92 % / 77 % | 0.30 |
| M2-cnn-segments-paired | 4.34 (4.09) | 2.73 | 4.21 | 3.30 | 93 % / 80 % | 0.30 |

**S1 (NOT met)**: M2-cnn-segments-paired vs each baseline, raw LSD, Wilcoxon, Holm over five:

- vs B0-freqshift: 4.34 vs 23.38 dB, p_holm = 3e-31, rank-biserial r = -1.00
- vs B1-global-mean: 4.34 vs 6.82 dB, p_holm = 1.8e-20, rank-biserial r = -0.80
- vs B2-A-logmel: 4.34 vs 6.06 dB, p_holm = 1.5e-20, rank-biserial r = -0.80
- vs B3-spectrum-logmel-k20: 4.34 vs 4.95 dB, p_holm = 2e-08, rank-biserial r = -0.49
- vs B4-zhan: 4.34 vs 4.43 dB, p_holm = 0.074, rank-biserial r = -0.15

Shape LSD (secondary):

- vs B0-freqshift: 2.73 vs 15.99 dB, p_holm = 3e-31
- vs B1-global-mean: 2.73 vs 3.03 dB, p_holm = 6.2e-14
- vs B2-A-logmel: 2.73 vs 3.53 dB, p_holm = 2e-24
- vs B3-spectrum-logmel-k20: 2.73 vs 2.94 dB, p_holm = 2.1e-11
- vs B4-zhan: 2.73 vs 2.92 dB, p_holm = 1.2e-07

**S2 (met)**: closed gap to the ceiling 93 % (target ≥ 60 %).
