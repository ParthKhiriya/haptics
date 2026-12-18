# 13 — Post-hoc model improvements (2026-12-18 → 12-20)

*Decided by Parth 2026-12-18. Rules written before any trial was run.*

## Rules

- The frozen results (M2, AI1, S1–S3) stand as reported. **S1 stays "not met"** whatever happens here.
- Every candidate is scored on the **unseen-material validation folds only**. Reference: M2 validation raw LSD **4.00 dB**.
- A candidate is adopted only if its validation raw LSD is **≥ 0.05 dB lower** than M2 (smaller gaps are within
  seed noise; the Day 3 seed spread was of this order).
- At most **one** adopted candidate is then scored on test, **once**. It is reported next to the frozen M2, labelled
  **post hoc**, with Wilcoxon vs M2 and vs B4.
- If an audio candidate is adopted, AI1 is retrained on top of it with the frozen image config (`configs/image_model.yaml`).
- Time box: end of 2026-12-20. The model used for the experiment stimuli is the adopted candidate, else M2.

## Candidates

| ID | Idea | Cost | Note |
|---|---|---|---|
| P1 | M2 at **width 64** (5-net ensemble, all else frozen) | ~20 min GPU | tests "is size the limit?" |
| P2 | **M2 + B4 average**: mean of the two predicted log spectra (dB), equal weights, no tuning | ~2 h GPU (B4 retrain on val folds) | includes Zhan's 16.7 M model |
| P3+P4 | **whole-clip level offset** (`global_level`): one dB offset per clip from the time-averaged features, added to every frame | ~20 min GPU | merged 2026-12-18: level is the largest error, and each frame sees only ≈ ±70 ms; zero-initialised, so it starts as M2 |
| P5 | **time-varying strength** from the sound envelope | check first | invisible to LSD; for perception only. Adopted only if the sound envelope predicts the vibration envelope on aligned clips (check below) |

## Results

### P1: width 64 (2026-12-18) → not adopted

- Validation raw **4.01** vs M2 4.00 (shape 2.69 vs 2.72). 4× the parameters, no gain.
- With width 16 → 32 (+0.05 dB) and Zhan's 75× larger nets (no better), this supports: **data, not model size, limits us.**

### P2: M2 + B4 average (`scripts/run_post_hoc.py p2`, 2026-12-18) → not adopted

| Method (validation, 5 folds) | raw | shape | level err |
|---|---|---|---|
| M2 (re-trained, reproduces 4.00) | 3.996 | 2.718 | 2.80 |
| B4 | 4.321 | 2.889 | 3.05 |
| average | **3.964** | **2.690** | 2.87 |

- Gain −0.03 dB < 0.05 bar. The two models fail on the same materials (per-material raw LSD r = 0.76, signed level error r = 0.79), so
  averaging them helps little. Not worth a second 16.7 M model in the pipeline.

### P3+P4: whole-clip level offset (`--set global_level=true`, 2026-12-18) → **adopted**

- Validation raw **3.89** vs M2 4.00 (−0.11 dB, > 2× the bar); spectrum-only 3.74 vs 3.86; shape 2.71 vs 2.72.
- The gain is level (shape unchanged), as intended: the clip-wide offset fixes the overall strength.
- Log: `results/post_hoc/p34_log.txt`, `results/audio_models/tuning_log.jsonl`.
- → the one test run (`scripts/run_post_hoc.py final`): M2GL and AI1GL (AI1 retrained on top, frozen image
  config), results below.

### The one test run (2026-12-18, `results/post_hoc/final_summary.md`) → **no gain on test**

Unseen test, raw LSD mean (median) / shape / level error:

| Model | val | test raw | shape | level err |
|---|---|---|---|---|
| M2 (frozen) | 4.00 | 4.34 (4.09) | 2.73 | 3.30 |
| **M2GL** (post hoc) | 3.89 | 4.32 (3.98) | 2.80 | 3.23 |
| AI1 (frozen) | 3.92 | 4.21 (3.95) | 2.79 | 3.12 |
| **AI1GL** (post hoc) | 3.87 | 4.16 (3.79) | 2.80 | 3.01 |
| B4 | 4.31 | 4.43 (3.93) | 2.92 | 3.30 |

- M2GL vs M2: 4.32 vs 4.34, p_holm 0.77 (no difference); **shape worse**, 2.80 vs 2.73, p_holm 0.006.
- M2GL vs B4: p_holm 0.12 → would still not meet S1 (and S1 stays "not met" anyway).
- The −0.11 dB validation gain was **selection optimism** (validation was already 0.34 dB optimistic for M2 because of
  early stopping). Lesson for the paper: a 0.05 dB validation bar is too small for this noise level.
- Supporting, post hoc: the image gain replicates on the second audio model (AI1GL − M2GL −0.16 dB,
  CI [−0.28, −0.06], vs frozen S3 −0.13 [−0.25, −0.01]); AI1GL vs B4 p_holm 0.005 (exploratory).
- Seen split: same picture (M2GL 3.65 vs M2 3.68; AI1GL 3.47 vs AI1 3.49).
- **Recommendation:** use the **frozen M2 / AI1** for the experiment stimuli. The rule above said "the adopted
  candidate", but it brings no test gain and has a worse spectral shape. Choosing the frozen model is the default,
  not a pick on test. Decision: Parth.

### Summary of the post-hoc round

- Bigger (P1), averaging with Zhan (P2), whole-clip level (P3+P4): none improves the frozen models on test.
  Consistent with the data limit (≈ 125 training materials per fold): the main error is level on unseen materials.
- P5 (time-varying strength) is the only open item, and it is perceptual, not LSD.

### P5 check: temporal envelope (`analysis/step3_posthoc/envelope_check.py`, 2026-12-18)

Envelope = frame RMS in dB (30 ms window, 10 ms hop), linear trend removed. 697 aligned distinct recordings.

| Question | Real | Comparison |
|---|---|---|
| How much does the vibration strength fluctuate? (SD of envelope) | **1.83 dB** (median) | shaped noise with the same spectrum: **0.95 dB**; real > noise in 96 % of recordings |
| Does the sound envelope follow the vibration envelope? (Pearson r) | **0.34** (median) | control, sound of another material: −0.01 (95th pct 0.36); 48 % of real pairs above it |

- Real sliding has about **twice the strength fluctuation** of what we play. Our stationary output is missing it;
  B4 (Griffin-Lim over time) is not, which could matter in the experiment even though LSD cannot see it.
- The sound envelope predicts part of it (r ≈ 0.34, r² ≈ 0.13: weak but clearly above chance).
- Caveat: the clips are those selected as aligned, so the coupling is an upper estimate for unaligned use.
- **→ P5 passes the check.** Next: modulate the shaped noise with a gain taken from the sound envelope, fitted on
  training folds, and score it with envelope metrics (post hoc, secondary; the experiment decides).

### P5: sound-envelope modulation on validation (`src/haptics/temporal.py`, `analysis/step3_posthoc/envelope_modulation.py`)

Shaped noise from each recording's **own real spectrum** (isolates timing), modulated with its own sound; beta fitted on
training folds (stable: regression 0.28–0.31, match_sd 0.64–0.67). Mean over validation materials:

| Output | envelope SD (real: 2.33 dB) | envelope r with real | LSD raw (oracle spectrum) |
|---|---|---|---|
| stationary (what we play now) | 0.96 | −0.01 | 1.08 |
| regression beta | 1.31 | 0.17 | 1.10 |
| **match_sd beta** | **2.15** | **0.24** | 1.22 |

- match_sd gives realistic fluctuation size and the best time-course match; it costs +0.14 dB LSD here. With a model's
  spectrum (LSD ≈ 4 dB) the relative cost should be smaller; not measured, since LSD cannot decide P5 anyway.
- LSD cannot judge this (it averages over time), so the frozen selection rule does not apply. **P5 is a perceptual
  question**: options are a pilot on the actuator, or one extra condition in the experiment (decision: Parth + supervisor).
