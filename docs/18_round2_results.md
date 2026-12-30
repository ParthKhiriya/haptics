# 18 — Round 2 results

*Run 2026-12-29/30. How it works: [17_round2_guide.md](17_round2_guide.md). All tables: `results/v2/`. Everything here is
secondary or post hoc: raw LSD stays the primary metric, and S1 (not met), S2 (met) and S3 (met, fragile) do not change.*

LSD values are raw LSD in dB on unseen materials unless stated; lower is better.

## 1. Metrics of the prior papers (bare finger, `prior_metrics/`)

| Method | raw LSD ↓ | spectrogram RMSE ↓ | spectrogram SSIM ↑ | waveform RMSE ↓ | top-5 material ↑ | KID × 1000 ↓ |
|---|---|---|---|---|---|---|
| Real, same material | 3.99 | 0.312 | 0.447 | 0.154 | 85 % | −0.2 |
| B1 global mean | 6.82 | 0.393 | 0.096 | 0.136 | 3 % | 92 |
| B4 Zhan (re-run) | 4.44 | **0.265** | **0.514** | 0.139 | 10 % | 91 |
| B5 Cai (re-run) | 6.20 | 0.302 | 0.309 | **0.135** | 3 % | 291 |
| M2 | 4.34 | 0.352 | 0.240 | 0.145 | 6 % | 85 |
| AI1 | **4.21** | 0.349 | 0.250 | 0.145 | 6 % | 84 |
| AI1, time-varying (post hoc) | 4.24 | 0.338 | 0.319 | 0.143 | 7 % | **35** |

- **B4 beats M2 and AI1 on Zhan's spectrogram metrics and waveform RMSE / MAE; waveform SSIM is a tie.** B5 also beats
  them on the spectrogram metrics.
- **Limits of these metrics here:**
  - B4 and B5 score *better than another real recording of the same material* on spectrogram RMSE, so a low value is not
    the same as realistic. Likely reason: point-by-point metrics favour smooth predictions; ours have random texture.
  - Waveform RMSE / MAE put the global mean above a real recording: not valid for ranking.
  - B4 is trained directly on spectrogram error; our models are trained on the spectrum over the clip.
- Spectrogram RMSE / MAE and waveform SSIM do pass the validity check, so B4's lead on RMSE / MAE has to be reported.
- **Classifier:** no generated output is recognised as its material (top-1 at most 4 %, real 61 %).
- **FID / KID** judge realism of the whole set, not the material: real recordings of the wrong material also score near 0.
- B4 also follows the strength over time best (envelope correlation 0.47; ours 0.01; time-varying 0.34).

## 2. Seen vs unseen, same 53 materials (`seen_vs_unseen/`)

| Method | unseen | seen | gap |
|---|---|---|---|
| AI1 | 4.21 | 3.49 | 0.72 |
| M2 | 4.31 | 3.68 | 0.63 |
| B4 | 4.33 | 3.89 | 0.44 (see §3) |
| B5 | 5.28 | 4.93 | 0.35 (n.s.) |
| B2-I nearest image | 7.83 | 3.96 | 3.87 |

- About 0.15 dB of each gap comes from more training materials in the seen split (gap of B1).
- **Leaking random split, illustration only** (`leaky_split/`, other recordings): B4 4.44 → 2.92, M2 4.35 → 2.77,
  AI1 4.30 → 2.77. A split like Zhan's makes scores about 1.5 dB better.
- **Learning curve:** from 94 to 125 training materials M2 gains 0.17 dB and AI1 0.10 dB (both CIs above 0). More materials
  should still help.

## 3. B4 is not repeatable

- The re-run on the seen split gave 4.17 instead of 3.89 dB and stopped the check in `save_outputs.py`.
- Cause: the GPU backward pass of reflection padding has no deterministic version in PyTorch. Same seed, same start
  weights, different first gradient.
- Five identical fits (`rerun_check/b4_seen_refits.json`, `analysis/step4_round2/b4_seen_refits.py`):
  3.89 (committed), 4.17 (round 2), 3.96, 3.64, 3.71 → **mean 3.87, SD 0.21**. The committed value is typical.
- `prior_metrics/` uses the 4.17 run, the worst of the five: B4's *seen* rows there may be slightly pessimistic, and the
  "ours better" raw-LSD rows against B4 on the seen split must not be quoted. M2 was better than B4 in 1 of 5 runs, AI1 in 3
  of 5 (p < 0.05, uncorrected).
- Gap seen–unseen of B4: positive in 5 of 5 runs (0.17–0.70 dB), significant in 3 of 5 (uncorrected).
- Unseen: the mean over 184 materials hardly moved (4.43 → 4.44).

## 4. Improvement round 2 (`improve/`)

- **Tap sound: not adopted.** Worse on both validation splits for M2 and AI1.
- **Time-varying strength: adopted for both** (post hoc). AI1: envelope correlation 0.01 → 0.34, envelope SD error
  1.41 → 0.80 dB, raw LSD 4.21 → 4.24, shape LSD 2.79 → 2.85 (both small but significant losses).
- M2 and AI1 stay the main models. The time-varying version is a candidate for the experiment (open decision).
- Errors are concentrated: the worst 20 % of materials hold 42 % of M2's level error (tar, float glass, rosewood).

## 5. Steel tip (`steel/`)

| Method | raw LSD, unseen |
|---|---|
| AI1 (material-level) | **5.52** |
| M1 audio | 5.95 |
| M1 from the *finger's* sound | 6.13 |
| B4, trained on unaligned pairs | 6.31 |
| I1 image | 6.51 |
| B1 global mean | 7.80 |

- AI1 beats M1 (p 0.001) and B4 (p < 0.001). M1 vs B4 is borderline (p 0.043 or 0.087, depending on the correction family).
- The photo helps more than with the finger: +0.43 vs +0.11 dB (exploratory, p 0.013).
- B4 leads on most of Zhan's metrics here too.
- The seen split has only 20 materials: weak evidence.
