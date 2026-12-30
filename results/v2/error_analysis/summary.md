# Error analysis of the frozen models (unseen materials)

Generated file. Descriptive; test folds unless stated.

## By category

| Category | materials | M2 raw LSD | AI1 raw LSD | B4 raw LSD | M2 level bias | AI1 level bias | B4 level bias |
|---|---|---|---|---|---|---|---|
| C1 | 88 | 4.12 | 3.95 | 4.07 | +0.16 | -0.20 | -0.64 |
| C2 | 24 | 4.30 | 4.30 | 4.38 | +0.18 | +0.47 | -0.25 |
| C3 | 18 | 5.72 | 5.50 | 5.82 | -2.12 | -1.63 | -2.32 |
| C4 | 4 | 2.97 | 3.93 | 3.42 | -0.90 | -2.47 | -2.45 |
| C5 | 4 | 4.80 | 4.48 | 4.36 | +1.77 | +1.06 | -2.77 |
| C6 | 28 | 4.44 | 4.34 | 4.86 | -2.52 | -1.62 | -3.52 |
| C7 | 12 | 4.22 | 4.05 | 4.34 | -1.50 | -1.36 | -2.03 |
| C8 | 6 | 3.93 | 3.68 | 4.70 | -2.44 | -0.63 | -3.13 |

## Fifteen worst materials of M2

| Material | Name | real level (dB) | M2 raw | M2 level bias | AI1 raw | B4 raw |
|---|---|---|---|---|---|---|
| C3_S1_M21 | Tar | -6.6 | 19.97 | -25.4 | 16.17 | 18.39 |
| C5_S1_M01 | float glass | -35.2 | 10.81 | +12.1 | 8.79 | 7.64 |
| C1_S2_M25 | rosewood | -31.1 | 10.55 | +10.9 | 7.67 | 6.98 |
| C3_S3_M02 | foam | -28.1 | 10.24 | +9.1 | 11.17 | 7.09 |
| C1_S2_M63 | cocobolo | -15.8 | 9.99 | -8.6 | 9.74 | 11.55 |
| C1_S1_M03 | arolla pine | -31.6 | 9.79 | +9.3 | 9.26 | 8.13 |
| C1_S2_M58 | iroko | -23.0 | 8.88 | +4.0 | 5.54 | 6.88 |
| C2_S3_M11 | artificial turtle leather | -26.7 | 8.55 | +7.5 | 7.41 | 6.33 |
| C3_S5_M02 | PE | -8.4 | 8.10 | -7.0 | 9.14 | 9.51 |
| C6_S2_M02 | brekcie | -12.8 | 7.76 | -5.2 | 8.13 | 7.41 |
| C6_S2_M03 | sand stone | -5.9 | 7.52 | -6.3 | 8.14 | 7.63 |
| C7_S1_M03 | noncorroding steel | -15.4 | 6.99 | -5.9 | 6.64 | 7.65 |
| C2_S2_M04 | rabbit fur | -27.2 | 6.89 | +0.6 | 6.72 | 5.96 |
| C1_S2_M34 | limba | -32.5 | 6.85 | +6.9 | 5.51 | 6.68 |
| C1_S1_M10 | vavona | -26.5 | 6.56 | -3.5 | 6.66 | 5.32 |

## What the error is made of

- The worst 20 % of the materials hold 42 % of M2's level error.
- Raw LSD and level error go together across materials: r = 0.92 (M2), 0.90 (B4).
- M2 and B4 miss the level in the same direction on the same materials: r = 0.85.
- Level error against the real level: rho = -0.58 (negative = predictions pulled to the average).
- Sound level against vibration level over materials: rho = 0.41.

## Which cue is related to M2's level error? (validation materials only)

| Cue | Spearman rho | p (uncorrected) | materials |
|---|---|---|---|
| sound level | -0.14 | 0.21 | 88 |
| tap: impact level | -0.16 | 0.13 | 88 |
| tap: late level | -0.04 | 0.71 | 88 |
| tap: decay | -0.14 | 0.2 | 88 |
| tap: high minus low bands | +0.10 | 0.35 | 88 |
