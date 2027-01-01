# 20. Round 3: results

Test run and exam on 2027-01-01, code and model choice committed before (`a42fddf`). Each was run once.
Plan and rules: `docs/19`. Full tables: `results/v3/test/round3.md`, `results/v3/test/summary.md`, `results/v3/exam/exam.md`.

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
- **Large errors remain:** 6 materials above 8 dB (8 before).
- The 184 test materials had been scored in earlier rounds, and those results motivated round 3. That is why the exam in §5 exists.

---

## 4. Seen materials (53)

| Method | raw LSD |
|---|---|
| Zhan (B4), as published | 4.17 |
| Zhan (B4) with our playback | 4.29 |
| AI1 with new playback | **3.39** |
| Final model | 3.47 |

- **The kernel model does not help on seen materials** (+0.08 dB, CI [−0.10, +0.26], not significant). It helps on new materials.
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

## 6. What we can claim on 6 January

1. On 184 unseen materials, our final model has a lower raw LSD than Zhan's method, by 0.50 dB, and by 0.38 dB when Zhan gets our playback too.
   This also holds with sound only. (Post hoc; S1 stays "not met".)
2. Playing the sound itself, filtered to the predicted spectrum, gives the vibration a realistic course over time without any training.
   It helps every method, including Zhan's.
3. On 15 materials nobody had touched, the advantage has the same direction (10 of 15) but is not significant.

Not to claim: that we beat Zhan on every metric; that the output is as good as a real recording; that people will feel the difference. Only
the experiment can show the last one.

---

## 7. Open until the code freeze (3 January, end of day)

- Steel tip with the new playback (docs/19 W6).
- Figures, docs 12, 14, 15 and the slides with these results.
- Full test suite once more before the freeze.
