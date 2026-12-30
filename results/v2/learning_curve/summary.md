# Learning curve (unseen materials, raw LSD in dB)

Generated file. 2 random nested subsets per fraction; the 100 % column is the committed run.

| Method | 25 % (31 materials) | 50 % (62 materials) | 75 % (94 materials) | 100 % (125 materials) | gain from 75 to 100 % [95 % CI] |
|---|---|---|---|---|---|
| B1-global-mean | 6.87 | 6.83 | 6.81 | 6.82 | -0.01 [-0.03, +0.01] |
| I1-cnn-image | 6.00 | 5.92 | 5.77 | 5.71 | +0.06 [-0.01, +0.14] |
| M2-cnn-segments-paired | 4.78 | 4.52 | 4.51 | 4.34 | +0.17 [+0.08, +0.28] |
| AI1-cnn-audio+image | 4.71 | 4.42 | 4.32 | 4.21 | +0.10 [+0.02, +0.20] |

A gain whose interval lies above 0 means the error was still falling when all materials were used, so more materials would be expected to help. An interval that includes 0 leaves that open.
