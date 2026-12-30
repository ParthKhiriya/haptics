# Illustration only: a random split that leaks

**These are not results.** The split mixes copies and overlapping windows of one recording between training and test, as the random 8 : 1 : 1 splits of the prior work do. It only shows how much such a split flatters each method. Raw LSD (dB), same recordings.

| Method | leak-free, unseen materials | leaking random split | flattered by [95 % CI] |
|---|---|---|---|
| B0-freqshift | 23.34 | 23.07 | +0.27 [+0.14, +0.44] |
| B1-global-mean | 7.00 | 6.91 | +0.09 [+0.02, +0.16] |
| B2-A-logmel | 6.65 | 3.75 | +2.90 [+1.91, +3.91] |
| B2-I-resnet50 | 7.22 | 3.14 | +4.09 [+3.33, +4.90] |
| B2-AI-logmel+resnet50 | 5.59 | 2.41 | +3.18 [+2.48, +3.92] |
| B3-spectrum-logmel-k20 | 5.18 | 4.72 | +0.46 [+0.12, +0.83] |
| B4-zhan | 4.44 | 2.92 | +1.52 [+1.11, +1.96] |
| M2-cnn-segments-paired | 4.35 | 2.77 | +1.58 [+1.20, +2.00] |
| I1-cnn-image | 5.45 | 4.23 | +1.22 [+0.88, +1.59] |
| AI1-cnn-audio+image | 4.30 | 2.77 | +1.53 [+1.19, +1.90] |
