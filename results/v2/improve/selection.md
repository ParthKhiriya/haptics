# Improvement round 2: selection on validation materials

Generated file. Test folds were not scored. Two different validation splits; every candidate is listed.

Rule: accuracy candidates need >= 0.10 dB better raw LSD on both splits; time-varying candidates need both envelope measures better on both splits at a raw-LSD cost of at most 0.05 dB.

| Candidate | Validation split | raw LSD (dB) | level error (dB) | envelope SD error (dB) | envelope correlation | Decision |
|---|---|---|---|---|---|---|
| M2+tap | 1 | 4.00 → 4.17 | 2.80 → 2.90 | 1.45 → 1.44 | -0.02 → -0.02 | not adopted |
|  | 2 | 4.22 → 4.46 | 3.06 → 3.25 | 1.39 → 1.38 | 0.01 → 0.01 |  |
| AI1+tap | 1 | 3.92 → 3.99 | 2.69 → 2.72 | 1.44 → 1.44 | -0.02 → -0.02 | not adopted |
|  | 2 | 4.09 → 4.35 | 2.86 → 2.99 | 1.39 → 1.39 | 0.01 → 0.01 |  |
| TV-env-reg-M2 | 1 | 4.00 → 4.00 | 2.80 → 2.80 | 1.45 → 1.09 | -0.02 → 0.19 | passes, not the best |
|  | 2 | 4.22 → 4.23 | 3.06 → 3.06 | 1.39 → 1.07 | 0.01 → 0.23 |  |
| TV-env-sd-M2 | 1 | 4.00 → 4.05 | 2.80 → 2.80 | 1.45 → 1.05 | -0.02 → 0.26 | not adopted |
|  | 2 | 4.22 → 4.27 | 3.06 → 3.05 | 1.39 → 0.97 | 0.01 → 0.31 |  |
| TV-frames-M2 | 1 | 4.00 → 4.03 | 2.80 → 2.79 | 1.45 → 0.93 | -0.02 → 0.32 | **adopted** |
|  | 2 | 4.22 → 4.27 | 3.06 → 3.05 | 1.39 → 0.83 | 0.01 → 0.38 |  |
| TV-env-reg-AI1 | 1 | 3.92 → 3.93 | 2.69 → 2.69 | 1.44 → 1.09 | -0.02 → 0.19 | passes, not the best |
|  | 2 | 4.09 → 4.10 | 2.86 → 2.86 | 1.39 → 1.07 | 0.01 → 0.23 |  |
| TV-env-sd-AI1 | 1 | 3.92 → 3.98 | 2.69 → 2.69 | 1.44 → 1.05 | -0.02 → 0.26 | not adopted |
|  | 2 | 4.09 → 4.14 | 2.86 → 2.86 | 1.39 → 0.97 | 0.01 → 0.31 |  |
| TV-frames-AI1 | 1 | 3.92 → 3.94 | 2.69 → 2.68 | 1.44 → 0.84 | -0.02 → 0.34 | **adopted** |
|  | 2 | 4.09 → 4.12 | 2.86 → 2.85 | 1.39 → 0.79 | 0.01 → 0.40 |  |
