# Main table: unseen materials, test folds (184 materials, 5 folds)

git 8c78f64. Mean (median) over materials; lower LSD is better. Closed gap: floor = 0 %, ceiling = 100 %.

| Method | LSD raw | LSD shape | closed gap raw | level err dB |
|---|---|---|---|---|
| Floor (other material) | 9.28 | 4.06 | 0 % | — |
| B0 rule-based | 23.38 (23.35) | 15.99 | -266 % | 4.26 |
| B1 global mean | 6.82 (6.16) | 3.03 | 46 % | 6.20 |
| B2-A audio retrieval | 6.06 (5.33) | 3.53 | 61 % | 4.94 |
| B2-I image retrieval | 7.91 (7.05) | 3.89 | 26 % | 7.28 |
| B2-AI audio + image retrieval | 6.32 (5.62) | 3.66 | 56 % | 5.38 |
| B3 neighbour average (audio) | 4.95 (4.53) | 2.94 | 82 % | 4.13 |
| B4 Zhan 2024, audio (re-impl.) | 4.43 (3.93) | 2.92 | 92 % | 3.30 |
| B5 Cai 2021, image (re-impl.) | 6.13 (5.49) | 3.07 | 60 % | 5.57 |
| **Ours: audio** | 4.34 (4.09) | 2.73 | 93 % | 3.30 |
| **Ours: image** | 5.71 (5.20) | 3.01 | 67 % | 4.96 |
| **Ours: audio + image** | 4.21 (3.95) | 2.79 | 96 % | 3.12 |
| Oracle material mean (post hoc) | 3.72 | 2.45 | — | — |
| Ceiling (same material, other recording) | 3.99 | 2.60 | 100 % | — |

**Does fusion beat the best single-modality prior work?** (docs/06 §3; raw LSD, Wilcoxon, Holm over the two)

- AI1-cnn-audio+image vs B4-zhan: 4.21 vs 4.43 dB, p_holm = 0.015, r = -0.21 (shape: 2.79 vs 2.92, p_holm = 0.00014)
- AI1-cnn-audio+image vs B5-cai: 4.21 vs 6.13 dB, p_holm = 1e-19, r = -0.78 (shape: 2.79 vs 3.07, p_holm = 4.6e-10)

Exploratory (no correction), image -> vibration:

- I1-cnn-image vs B5-cai: 5.71 vs 6.13 dB, p = 0.002, r = -0.26 (shape: 3.01 vs 3.07, p = 0.14)
- B5-cai vs B1-global-mean: 6.13 vs 6.82 dB, p = 0.0016, r = -0.27 (shape: 3.07 vs 3.03, p = 0.13)
