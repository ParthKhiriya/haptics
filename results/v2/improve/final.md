# Improvement round 2: test run of the adopted candidates (post hoc)

Generated file. Post hoc: chosen on validation materials after the frozen models were evaluated. The frozen M2 and AI1 remain the main results.

## unseen_material_5fold (test)

| Method | raw LSD ↓ | shape LSD ↓ | level error ↓ | envelope SD error ↓ | envelope correlation ↑ |
|---|---|---|---|---|---|
| M2-cnn-segments-paired | 4.34 | 2.73 | 3.30 | 1.41 | 0.01 |
| AI1-cnn-audio+image | 4.21 | 2.79 | 3.12 | 1.41 | 0.01 |
| TV-frames-M2 | 4.38 | 2.81 | 3.29 | 0.85 | 0.33 |
| TV-frames-AI1 | 4.24 | 2.85 | 3.10 | 0.80 | 0.34 |

Difference to the base model (Wilcoxon over materials, Holm within each metric):

| Metric | Candidate | Base | difference [95 % CI] | p (Holm) |
|---|---|---|---|---|
| lsd_raw | TV-frames-M2 | M2-cnn-segments-paired | +0.04 [+0.02, +0.05] | 5e-05 |
| lsd_raw | TV-frames-AI1 | AI1-cnn-audio+image | +0.03 [+0.01, +0.04] | 0.00037 |
| lsd_shape | TV-frames-M2 | M2-cnn-segments-paired | +0.07 [+0.06, +0.09] | 8.7e-21 |
| lsd_shape | TV-frames-AI1 | AI1-cnn-audio+image | +0.06 [+0.05, +0.08] | 9e-22 |
| rms_err_db | TV-frames-M2 | M2-cnn-segments-paired | -0.01 [-0.02, +0.01] | 0.21 |
| rms_err_db | TV-frames-AI1 | AI1-cnn-audio+image | -0.02 [-0.03, -0.00] | 0.0023 |
| env_sd_err | TV-frames-M2 | M2-cnn-segments-paired | -0.57 [-0.69, -0.45] | 4.1e-16 |
| env_sd_err | TV-frames-AI1 | AI1-cnn-audio+image | -0.61 [-0.72, -0.50] | 9.2e-20 |
| env_r | TV-frames-M2 | M2-cnn-segments-paired | +0.33 [+0.29, +0.37] | 9.6e-27 |
| env_r | TV-frames-AI1 | AI1-cnn-audio+image | +0.34 [+0.30, +0.37] | 7e-28 |

## seen_material_heldout_piece (test)

| Method | raw LSD ↓ | shape LSD ↓ | level error ↓ | envelope SD error ↓ | envelope correlation ↑ |
|---|---|---|---|---|---|
| M2-cnn-segments-paired | 3.68 | 2.58 | 2.40 | 1.32 | 0.00 |
| AI1-cnn-audio+image | 3.49 | 2.46 | 2.22 | 1.33 | 0.00 |
| TV-frames-M2 | 3.68 | 2.67 | 2.34 | 0.86 | 0.33 |
| TV-frames-AI1 | 3.50 | 2.53 | 2.17 | 0.77 | 0.33 |

Difference to the base model (Wilcoxon over materials, Holm within each metric):

| Metric | Candidate | Base | difference [95 % CI] | p (Holm) |
|---|---|---|---|---|
| lsd_raw | TV-frames-M2 | M2-cnn-segments-paired | +0.00 [-0.09, +0.07] | 0.35 |
| lsd_raw | TV-frames-AI1 | AI1-cnn-audio+image | +0.01 [-0.05, +0.06] | 0.42 |
| lsd_shape | TV-frames-M2 | M2-cnn-segments-paired | +0.09 [+0.06, +0.13] | 9.6e-06 |
| lsd_shape | TV-frames-AI1 | AI1-cnn-audio+image | +0.07 [+0.05, +0.10] | 9.6e-06 |
| rms_err_db | TV-frames-M2 | M2-cnn-segments-paired | -0.06 [-0.16, +0.02] | 0.36 |
| rms_err_db | TV-frames-AI1 | AI1-cnn-audio+image | -0.06 [-0.12, -0.01] | 0.084 |
| env_sd_err | TV-frames-M2 | M2-cnn-segments-paired | -0.46 [-0.85, -0.09] | 0.059 |
| env_sd_err | TV-frames-AI1 | AI1-cnn-audio+image | -0.56 [-0.92, -0.24] | 0.0071 |
| env_r | TV-frames-M2 | M2-cnn-segments-paired | +0.33 [+0.23, +0.42] | 3e-07 |
| env_r | TV-frames-AI1 | AI1-cnn-audio+image | +0.32 [+0.22, +0.42] | 4.7e-07 |

