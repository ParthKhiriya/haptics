# 20. Round 3: results

Test run, exam and steel tip (§6) on 2027-01-01, each run once. Model choice, model code and playback were committed before (`a42fddf`);
the steel script and its rules were written before the steel run, but committed after it.
Plan and rules: `docs/19`. Full tables: `results/v3/test/round3.md`, `results/v3/test/summary.md`, `results/v3/exam/exam.md`, `results/v3/steel/steel.md`.

**Status of the frozen criteria does not change:** S1 not met, S2 met, S3 met (fragile). Everything here is post hoc.

---

## 1. What the final model is

| Part | What it does | New in round 3? |
|---|---|---|
| AI1 | network: sound + photo → vibration spectrum | no, frozen since 2026-12-17 |
| Kernel model | ridge regression on sound and photo features → spectrum, averaged with AI1 | yes |
| Sound-carrier playback | the recorded sound is filtered until it has the predicted spectrum, and that is played | yes, no training |

Sound-only version (fair against Zhan, who has no photo): M2 + kernel model, same playback.

---

## 2. Test run, 184 unseen materials

Lower is better for LSD, RMSE, KID; higher for SSIM and correlation.

| Method | raw LSD | shape LSD | spectrogram RMSE | SSIM | correlation over time | KID × 1000 |
|---|---|---|---|---|---|---|
| Another real recording of the material | 3.99 | 2.60 | 0.312 | 0.447 | 0.02 | 0 |
| Zhan (B4), as published | 4.44 | 2.90 | 0.265 | 0.514 | 0.47 | 91 |
| Zhan (B4) with our playback | 4.32 | 2.77 | 0.261 | 0.509 | 0.57 | 20 |
| AI1 before round 3 | 4.21 | 2.79 | 0.349 | 0.250 | 0.01 | 84 |
| Sound-only version | 4.08 | 2.49 | 0.258 | 0.502 | 0.57 | 23 |
| **Final model** | **3.94** | **2.52** | **0.255** | **0.522** | **0.57** | **23** |

**Main question, raw LSD** (Wilcoxon over materials, Holm over the two tests):

| Comparison | Difference [95 % CI] | p | Materials where ours is better |
|---|---|---|---|
| Final vs Zhan as published | −0.50 dB [−0.67, −0.34] | 6e-8 | 125 / 184 |
| Final vs Zhan with our playback | −0.38 dB [−0.54, −0.22] | 3e-5 | 113 / 184 |
| Sound-only vs Zhan as published | −0.36 dB [−0.52, −0.20] | 2e-6 | |
| Sound-only vs Zhan with our playback | −0.24 dB [−0.39, −0.09] | 4e-4 | |

- Without "Tar" (C3_S1_M21, probably mislabelled) the conclusions are the same: 3.87 vs 4.35 and 4.23.
- All targets of docs/19 are reached: LSD ≤ 4.05, RMSE ≤ 0.265, SSIM ≥ 0.51, correlation ≥ 0.50, KID ≤ 35.

**What each step adds (raw LSD):** new playback −0.13 dB; kernel model −0.15 dB [−0.22, −0.08].

---

## 3. What we must say openly

- **SSIM is a tie with Zhan**, not a win (p = 1). Its value only passes our own target.
- **Zhan as published is still better on fluctuation error** (0.76 vs 0.86 dB, p = 1e-5). On SPQI, Zhan with our playback is slightly
  better (0.015 vs 0.014).
- **The gains over time come from the playback, not from the model.** Any method played with the sound gets the same correlation (0.57),
  even the global mean. Our model is better in the spectrum: raw and shape LSD.
- **Spectrogram RMSE is a weak judge here:** our model and Zhan both "beat" a real recording (0.312).
- **Close to a real recording on raw LSD** (3.94 vs 3.99, no significant difference) does not mean "as good as real". A prediction close
  to the average has an advantage over a single recording; the average of the material's own recordings would reach 3.72 dB.
- **The classifier does not recognise our output:** 2 % top-1 (Zhan 4 %, real recordings 59 %).
- **Large errors remain:** 6 materials above 8 dB (8 before). Zhan has only 4: our mean is better, our worst cases are not.
- The 184 test materials had been scored in earlier rounds, and those results motivated round 3. That is why the exam in §5 exists.

---

## 4. Seen materials (53)

| Method | raw LSD |
|---|---|
| Zhan (B4), as published | 4.17 |
| Zhan (B4) with our playback | 4.29 |
| AI1 with new playback | **3.39** |
| Final model | 3.47 |

- **The kernel model does not help on seen materials** (+0.08 dB, CI [−0.10, +0.26], not significant). It helped on the unseen test materials (§2).
- Do not claim a win over Zhan here: B4 changes from fit to fit on this split (3.87 ± 0.21 dB over five fits, docs/18).
- Unseen minus seen for the final model: +0.61 dB (AI1 with the same playback: +0.73).

---

## 5. Final exam, 15 new materials

No model or decision had used them. Trained on all 184, scored once: 71 recordings of 9 plastics, 3 ceramics and 3 stones (no wood, no textiles).

| Method | raw LSD | shape LSD | spectrogram RMSE | SSIM | correlation over time |
|---|---|---|---|---|---|
| Another real recording (11 materials) | 3.55 | 2.82 | 0.293 | 0.561 | 0.00 |
| Zhan (B4), as published | 4.45 | 2.91 | 0.258 | 0.461 | 0.47 |
| Zhan (B4) with our playback | 4.31 | 2.79 | 0.250 | 0.467 | 0.58 |
| M2 (sound only) with our playback | 3.72 | 2.43 | 0.240 | 0.509 | 0.58 |
| AI1 with our playback | 3.83 | 2.50 | 0.238 | 0.476 | 0.58 |
| Sound-only version | 3.74 | 2.40 | 0.238 | 0.503 | 0.59 |
| **Final model** | **3.71** | **2.43** | **0.239** | **0.484** | **0.59** |

**Against Zhan, raw LSD:**

| Comparison | Difference [95 % CI] | p (Holm) | Materials where ours is better |
|---|---|---|---|
| Final vs Zhan as published | −0.74 dB [−1.34, −0.13] | 0.11 | 10 / 15 |
| Final vs Zhan with our playback | −0.60 dB [−1.19, −0.01] | 0.14 | 10 / 15 |
| Sound-only vs Zhan as published | −0.71 dB [−1.29, −0.13] | 0.15 | 10 / 15 |
| Sound-only vs Zhan with our playback | −0.57 dB [−1.13, −0.01] | 0.15 | 10 / 15 |

- **Same direction and at least the same size as in the test, but not statistically confirmed.** The test fixed in advance (Wilcoxon) is not
  significant. The intervals exclude 0, but we fixed the Wilcoxon test as the judge, so we do not switch to the interval afterwards.
- Zhan is clearly better on PET (2.24 vs 3.51) and porcelain (3.42 vs 4.54), slightly on PVC-U; the two stonewares are level.
- **The errors did not grow on new materials:** final model 3.71 dB here, 3.94 dB in the test. The two sets contain different materials,
  so this says "no collapse", not "better".
- **The photo and the kernel model show no benefit here:** final 3.71, M2 alone 3.72 (difference −0.01, CI [−0.37, +0.34]). With 15 materials
  an effect of 0.15 dB cannot be seen either way.
- Spectral shape is better than Zhan on 14 of 15 materials (looked at afterwards, descriptive only).
- The scores are saved, the exam clips are not.

---

## 6. Steel tip

Run once on 2027-01-01 (`scripts/v3/steel_tip.py`, tables in `results/v3/steel/steel.md`). Nothing was chosen on steel data: the choice made on
the finger was carried over, and the comparisons were written into docs/19 §4 before the run. Networks and Zhan are the saved round-2
steel fits. Steel sound and vibration were not recorded in step, so **no number here says anything about timing**.

**184 unseen materials:**

| Method | raw LSD | shape LSD | spectrogram RMSE | SSIM | fluctuation error | KID × 1000 |
|---|---|---|---|---|---|---|
| Another real recording | 3.36 | 2.30 | 0.299 | 0.432 | 0.75 | 0 |
| Zhan, as published (trained on random pairs) | 6.31 | 3.25 | **0.309** | **0.259** | 1.20 | 182 |
| Zhan with our playback | 6.19 | 3.16 | 0.335 | 0.228 | 0.98 | **28** |
| AI1 before round 3 | 5.52 | 3.06 | 0.415 | 0.126 | 1.40 | 107 |
| AI1 with our playback | 5.41 | 2.89 | 0.322 | 0.252 | **0.96** | 31 |
| Sound-only version | 5.60 | 3.04 | 0.326 | 0.221 | 0.98 | 31 |
| **Final model** | **5.29** | **2.84** | 0.319 | 0.239 | 0.97 | 32 |

| Raw LSD | Difference [95 % CI] | p (Holm) | Materials where ours is better |
|---|---|---|---|
| Final vs Zhan as published | −1.02 dB [−1.36, −0.69] | 1e-8 | 126 / 184 |
| Final vs Zhan with our playback | −0.90 dB [−1.23, −0.57] | 1e-7 | 121 / 184 |
| Sound-only vs Zhan as published | −0.71 dB [−1.05, −0.38] | 1e-4 | 116 / 184 |
| Sound-only vs Zhan with our playback | −0.60 dB [−0.93, −0.26] | 9e-4 | 111 / 184 |

- **Most of this lead is not new.** AI1 was already 0.79 dB ahead of Zhan in round 2. Round 3 adds 0.23 dB: playback −0.11 (p 2e-23),
  kernel model −0.12 [−0.27, +0.04], **not significant** (p 0.07).
- **The sound carrier helps here too, although it cannot bring the right moments.** Same spectrum, sound instead of noise: fluctuation error
  0.97 vs 1.33 dB (p 7e-17), KID 32 vs 39. It brings the right *kind* of rhythm.
- **Zhan as published stays better on spectrogram RMSE** (0.309 vs 0.319, p 0.0015) and on SPQI. SSIM is a tie. With our playback, Zhan has the
  better classifier top-5 (12 % vs 5 %; real recordings 79 %).
- **Much harder than the finger:** 5.29 dB against 3.94, while a second real recording is closer with the steel tip (3.36 against 3.99).
  22 materials are above 8 dB (AI1 before: 30, Zhan: 48).

**Seen materials (only 20, weak evidence): Zhan is ahead.**

| Method | raw LSD |
|---|---|
| Zhan as published / with our playback | 4.62 / **4.52** |
| AI1 with our playback | 4.71 |
| Final model | 5.25 |
| Sound-only version | 5.62 |

- Final vs Zhan: +0.63 and +0.73 dB, not significant (p 0.11, 0.07). Sound-only vs Zhan: +1.00 and +1.10 dB, **significant** (p 0.005, 0.002).
- The kernel model looks harmful on seen materials, as with the finger (+0.54 dB here, p 0.18).

---

## 7. What we can claim on 6 January

1. On 184 unseen materials, our final model has a lower raw LSD than Zhan's method, by 0.50 dB, and by 0.38 dB when Zhan gets our playback too.
   This also holds with sound only. (Post hoc; S1 stays "not met".)
2. Playing the sound itself, filtered to the predicted spectrum, gives the vibration a realistic course over time without any training.
   It helps every method, including Zhan's.
3. On 15 materials nobody had touched, the advantage has the same direction (10 of 15) but is not significant.
4. With the steel tip, on unseen materials, the raw-LSD advantage over Zhan holds and is larger (1.02 dB; 0.90 dB with our playback). Most of it
   was there in round 2. Timing cannot be judged, and on seen materials Zhan is ahead.

Not to claim: that we beat Zhan on every metric; that the output is as good as a real recording; that people will feel the difference. Only
the experiment can show the last one.

---

## 8. Open until the code freeze (3 January, end of day)

- Done on 2027-01-01: figures 17–22, docs 12, 14, 15 and the slides with these results; full test suite.
- Parth and the supervisor: which of our models goes into the experiment, and whether the same spectrum played with noise is an extra condition.
- Actuator details for the experiment software.
