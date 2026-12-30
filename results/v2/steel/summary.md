# Steel tooltip

Generated file. Mean over materials, raw and shape LSD in dB, test recordings. Sound and vibration of the steel tip are not aligned, so every model is trained at the material level.

## unseen_material_5fold

Bounds: another real recording of the material 3.36 dB raw / 2.30 shape; wrong material 10.76 / 5.26.

| Method | raw LSD ↓ | shape LSD ↓ | closed gap raw ↑ | level error ↓ | level bias | top-5 ↑ |
|---|---|---|---|---|---|---|
| B0-freqshift | 24.57 | 17.94 | -187 % | 6.00 | +0.94 | 16 % |
| B1-global-mean | 7.80 | 3.93 | 40 % | 5.37 | -1.89 | 14 % |
| B2-A-logmel | 8.21 | 4.34 | 34 % | 5.73 | -0.10 | 33 % |
| B2-I-resnet50 | 8.27 | 3.82 | 34 % | 6.28 | +0.75 | 25 % |
| B2-AI-logmel+resnet50 | 7.73 | 3.82 | 41 % | 5.50 | +0.65 | 35 % |
| B3-spectrum-logmel-k20 | 6.93 | 3.56 | 52 % | 4.79 | -1.34 | 24 % |
| B4-zhan-weak | 6.31 | 3.25 | 60 % | 4.98 | -3.25 | 37 % |
| M1-steel | 5.95 | 3.31 | 65 % | 4.36 | -1.82 | 36 % |
| I1-steel | 6.51 | 3.23 | 57 % | 4.71 | -1.14 | 28 % |
| AI1m-steel | 5.52 | 3.06 | 71 % | 3.96 | -1.62 | 42 % |
| M1-steel-from-finger-sound | 6.13 | 3.36 | 63 % | 4.50 | -2.23 | 34 % |

Raw LSD, Wilcoxon over materials, Holm over the table:

| A | B | A | B | A − B [95 % CI] | p (Holm) |
|---|---|---|---|---|---|
| M1-steel | B1-global-mean | 5.95 | 7.80 | -1.85 [-2.37, -1.32] | 1e-10 |
| M1-steel | B2-A-logmel | 5.95 | 8.21 | -2.26 [-2.74, -1.75] | 1.9e-14 |
| M1-steel | B3-spectrum-logmel-k20 | 5.95 | 6.93 | -0.98 [-1.39, -0.57] | 1.7e-05 |
| M1-steel | B4-zhan-weak | 5.95 | 6.31 | -0.36 [-0.73, +0.02] | 0.087 |
| AI1m-steel | M1-steel | 5.52 | 5.95 | -0.43 [-0.68, -0.19] | 0.00097 |
| I1-steel | B1-global-mean | 6.51 | 7.80 | -1.29 [-1.70, -0.88] | 2.2e-09 |
| M1-steel-from-finger-sound | M1-steel | 6.13 | 5.95 | +0.18 [-0.06, +0.42] | 0.087 |
| M1-steel-from-finger-sound | B1-global-mean | 6.13 | 7.80 | -1.67 [-2.16, -1.17] | 8.4e-10 |

## seen_material_heldout_piece

Bounds: another real recording of the material 4.22 dB raw / 2.67 shape; wrong material 12.33 / 5.05.

| Method | raw LSD ↓ | shape LSD ↓ | closed gap raw ↑ | level error ↓ | level bias | top-5 ↑ |
|---|---|---|---|---|---|---|
| B0-freqshift | 19.47 | 17.00 | -88 % | 10.72 | +10.46 | 36 % |
| B1-global-mean | 10.01 | 3.55 | 29 % | 7.11 | +5.48 | 25 % |
| B2-A-logmel | 7.94 | 3.81 | 54 % | 7.55 | +4.95 | 50 % |
| B2-I-resnet50 | 4.48 | 2.75 | 97 % | 3.83 | +1.34 | 70 % |
| B2-AI-logmel+resnet50 | 6.06 | 2.98 | 77 % | 5.47 | +3.51 | 61 % |
| B3-spectrum-logmel-k20 | 8.66 | 3.48 | 45 % | 6.01 | +4.49 | 28 % |
| B4-zhan-weak | 4.62 | 2.88 | 95 % | 3.18 | +0.24 | 66 % |
| M1-steel | 5.13 | 3.07 | 89 % | 3.68 | +1.17 | 65 % |
| I1-steel | 6.98 | 2.92 | 66 % | 5.64 | +4.39 | 42 % |
| AI1m-steel | 4.78 | 2.83 | 93 % | 3.48 | +1.56 | 75 % |
| M1-steel-from-finger-sound | 5.37 | 3.33 | 86 % | 4.24 | +1.84 | 64 % |

Raw LSD, Wilcoxon over materials, Holm over the table:

| A | B | A | B | A − B [95 % CI] | p (Holm) |
|---|---|---|---|---|---|
| M1-steel | B1-global-mean | 5.13 | 10.01 | -4.88 [-6.64, -3.28] | 1.5e-05 |
| M1-steel | B2-A-logmel | 5.13 | 7.94 | -2.81 [-4.86, -1.08] | 0.038 |
| M1-steel | B3-spectrum-logmel-k20 | 5.13 | 8.66 | -3.54 [-5.05, -2.18] | 0.00013 |
| M1-steel | B4-zhan-weak | 5.13 | 4.62 | +0.51 [-0.01, +1.14] | 0.13 |
| AI1m-steel | M1-steel | 4.78 | 5.13 | -0.35 [-0.88, +0.17] | 0.29 |
| I1-steel | B1-global-mean | 6.98 | 10.01 | -3.03 [-4.57, -1.51] | 0.0099 |
| M1-steel-from-finger-sound | M1-steel | 5.37 | 5.13 | +0.24 [-0.58, +0.96] | 0.29 |
| M1-steel-from-finger-sound | B1-global-mean | 5.37 | 10.01 | -4.64 [-6.42, -2.96] | 0.00022 |

## Does the photo help more with the steel tip than with the finger?

Gain from adding the photo (unseen materials, same material-level training): steel +0.43 dB, finger +0.11 dB; difference +0.32 dB, 95 % CI [+0.05, +0.59], p = 0.013 (exploratory).

The cross-probe row (steel vibration from the finger's sound) shows whether one recording with the finger is enough to predict what the tool would feel.
