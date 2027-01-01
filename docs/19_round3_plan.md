# 19 — Round 3: the last improvement round

*Written 2027-01-01. **Code freeze: 2027-01-03, end of day.** BTP evaluation: 2027-01-06. Status: **plan, waiting for Parth's OK**.*

All numbers in §1–2 are **pilots on validation materials**. No test material was scored. They show what is worth building; they
are not results. S1 (not met), S2 (met) and S3 (met, fragile) do not change, and everything in this round is post hoc.

---

## 1. The idea in one picture

```
now:    sound + photo → network → average spectrum → random noise with that spectrum → vibration
new:    sound + photo → network → average spectrum ┐
                                                   ├→ the sound itself, filtered to that spectrum → vibration
        sound ─────────────────────────────────────┘
```

- Today we throw away the sound after reading the spectrum from it, and play **random noise**. So every rub, stick and slip in
  the recording is lost. That is exactly where Zhan's model beats us.
- New: use **the contact sound as the carrier**. The network still decides the spectrum and the strength; the sound supplies
  the timing. It is a source–filter model, as in speech synthesis.
- It needs no new training, and the input is the same as before.

### What the pilots show (AI1, the same predictions as now; only the playback changes)

| Playback | raw LSD ↓ | spectrogram RMSE ↓ | spectrogram SSIM ↑ | strength over time, correlation ↑ |
|---|---|---|---|---|
| AI1 as it is now | 3.92 | 0.335 | 0.28 | −0.02 |
| + spectrum matched exactly | 3.79 | 0.336 | 0.27 | −0.02 |
| + sound as the carrier | 3.79 | 0.295 | 0.48 | 0.57 |
| + full band, 0–1500 Hz | 3.79 | 0.276 | 0.53 | 0.58 |
| **+ 60 % of the sound's fluctuation, smoothed** | **3.78** | **0.246** | **0.567** | **0.55** |
| B4 Zhan, as published | 4.29 | 0.256 | 0.560 | 0.47 |
| *B4 Zhan with our new playback* | 4.17 | 0.250 | 0.563 | 0.56 |

- **Ahead of B4 as published on all four measures on validation**, clearly on LSD and correlation, only slightly on the two
  spectrogram measures (significance not tested yet). On the *amount* of fluctuation B4 stays slightly better
  (error 0.80 dB, ours 0.90, was 1.44).
- **Be honest about the last row:** our playback helps Zhan's model too. With equal playback we are clearly ahead on LSD and
  about level on Zhan's metrics. So the gain on Zhan's metrics comes from the **playback**, the gain on LSD from the **network**.

### Two controls

| Check | Result |
|---|---|
| Carrier = sound of a **wrong material** | correlation 0.01, RMSE 0.288 → the timing really comes from the right sound |
| Burstiness (kurtosis, median) | real 1.11, **new 1.15**, our noise today 0.0 |
| Humming tones added by the sound? | no: strongest narrow line 12.3 dB, real vibration 13.5 dB |

---

## 2. What else the pilots found

| Finding | Evidence | What we do |
|---|---|---|
| **Our validation scores are too optimistic.** The networks stop training on the same materials we score them on | scored honestly, the sound-only network gets 4.22 and 4.44 dB (two splits) instead of 4.07 and 4.14 (a part of this comes from fewer training materials). This likely explains why round 1's −0.11 dB became −0.02 on test | W2: honest validation |
| **Averaging the network with a simple kernel model helps**, if the kernel model uses pretrained sound features (AST) | sound only: −0.14 dB, 95 % CI [−0.23, −0.05], p = 0.005; with the photo: −0.21 dB [−0.30, −0.13], p < 0.001. Better on both splits | W3b, **now a main candidate** |
| Letting each network stop on a different fifth of the materials does not help | −0.01 and −0.02 dB | dropped |
| **A network trained every 10 ms works** | sound only, 3 networks: spectrogram RMSE 0.241 vs 0.251 for M2, LSD 3.88 vs 3.85 | W3 |
| **15 complete materials on disk were never used** (the database has more than the official 184) | 75 clips, 60 aligned; no shared recordings with the 184 | W5: a final exam on untouched materials |
| Training on those 15 helps little | −0.05 dB, 95 % CI [−0.13, +0.03] | do not train on them; they are worth more as a test |
| **"Tar" is probably mislabelled.** Its recordings are the same as those of an unused material, "polyaramids" | copies match at 0.99–1.00, sound and vibration | keep it in the test; report with and without it |

"Tar" is the worst material of M2, AI1 and B4 (16–20 dB error), and photo and recording may not belong together.

**Tried and dropped today:** averaging all clips of a material (worse, +0.1 dB); smooth playback without the sound (worse SSIM);
a kernel model on simple sound features only (no gain).

*Correction, 2027-01-01 midday:* the first version of this plan dropped the kernel blend. That comparison was unfair: the network had
stopped on the scored materials, the kernel model had not. The −0.21 dB is against a **sound-only** network, so part of it is
the photo; the gain over AI1 itself still has to be measured (W3b).

---

## 3. Work packages

### W1. Sound-driven playback (the main gain, no training)

- New module: exact spectrum matching, sound carrier, full band, one texture setting (share of the sound's fluctuation, 0.6).
- The band above 1000 Hz is needed for Zhan's metric only. The actuator chain still cuts it off.
- **Done when:** unit tests pass (level and spectrum hit the target within 0.1 dB, same input gives the same output, silent
  sound falls back to noise) and the table in §1 is reproduced by the final code.

### W2. Honest validation

- Validation materials are **only scored**, never used for stopping. The networks stop on a separate part of the training materials.
- **Done when:** AI1 has an honest reference score on both validation splits.

### W3. AI2: one network, two outputs

- Same small CNN + photo branch as AI1. New: it is trained on the **average spectrum and on every 10 ms frame**, full band.
- Two playbacks are compared on validation: the sound's time course only (as W1), or 70 % network + 30 % sound. In the pilot
  the mix had the better RMSE, the sound alone the better correlation (about 0.54 vs 0.51).
- Options tested on top, one at a time: loss equal to the metric (LSD instead of its square); speeding up and slowing down sound and
  vibration together as extra training data.
- **Done when:** adopted or rejected by the rule in §4. If rejected, AI1 takes its place.

### W3b. Second opinion: the kernel blend

- Final spectrum = plain average of the network and a kernel ridge model on log-mel statistics, AST features and the photo.
  Fixed equal weights. The kernel settings come from cross-validation inside the training materials.
- It trains in seconds on the CPU. AST features are already computed for the 184; the 15 new materials need them too.
- **Done when:** compared with AI1 and AI2 by the rule in §4. In the W4 ablation it is its own row.

### W4. Fair comparison with Zhan

- Every method gets the new playback in one extra table. The existing tables stay as they are.
- Report B4 **both** as published and with our playback.
- Ablation: global mean + new playback (timing only) → M2 → AI1 → AI2, so each part's share is visible.

### W5. Final exam on 15 untouched materials

- 9 plastics, 3 ceramics, 3 stones. We have worked on the 184 for weeks; a professor can fairly ask whether we tuned to them.
- Train AI2, M2 and B4 on all 184, run **once** on the 15.
- Photos: 12 of the 15 have the close-up photo. First check that we can cut crops the same way as the database; if not,
  the exam is sound only.
- 15 materials are few: report the differences with intervals, and expect weak p-values.

### W6. The rest

- Seen split, and the steel tip with the new playback. Steel sound and vibration are not aligned, so its timing cannot be checked.
- Prior-work metrics again (Zhan, Cai: classifier, FID / KID) for the new outputs.
- Docs 12, 14, 15, slides, figures, full test suite.

---

## 4. Rules, fixed before the runs

1. **Selection on validation only**, on both splits, with honest validation (W2).
2. A candidate is adopted if it is better on **both** splits and by **at least 0.05 dB raw LSD** on average, or (for W3's frame
   training) spectrogram RMSE is at least 0.005 better on both at a cost of at most 0.03 dB LSD.
3. The texture setting of W1 stays at **0.6**, as chosen in the pilot, and W3 has only the two playbacks named there. No
   further tuning.
4. Everything is committed **before** the test run. **One** test run, then the exam in W5, once. All numbers are reported.
5. Main question: **AI2 vs B4, raw LSD**, against both versions of B4 (Wilcoxon over materials, Holm over the two).
   Zhan's metrics and the correlation are secondary, Holm within each metric.
6. The frozen M2 / AI1 results stay in the main table. Round 3 is a separate, labelled row.

---

## 5. Targets on the test materials

| | AI1 now | B4 | another real recording | **Target** |
|---|---|---|---|---|
| raw LSD ↓ | 4.21 | 4.43 | 3.99 | **≤ 4.05**, and better than both versions of B4 (p < 0.05) |
| spectrogram RMSE ↓ | 0.349 | 0.265 | 0.312 | **≤ 0.265** |
| spectrogram SSIM ↑ | 0.250 | 0.514 | 0.447 | **≥ 0.51** |
| strength over time, correlation ↑ | 0.01 | 0.47 | 0.02 | **≥ 0.50** |
| KID × 1000, realism of the set ↓ | 84 | 91 | −0.2 | **≤ 35** |

- Why 4.05: exact matching gave −0.14 dB on validation, which puts AI1 at about 4.07 on test. W3 and W3b
  have to add a little. If the kernel blend gains 0.1 dB over AI1 as well, about 3.97 is possible. That is a hope, not a promise.
- The last column of real recordings is a useful yardstick: below 3.99 we would be as close to a recording as a second real
  recording of the same material.

---

## 6. Schedule

GPU times are measured on this laptop (about 25 s per small network, 20 min per fold for B4).

| When | Work | GPU |
|---|---|---|
| **Fri 1 Jan** | W1 with tests. W2. W3 code. Start the selection runs for the night | — |
| **night** | selection: AI1 reference, AI2 and its options, both splits | ≈ 3–4 h |
| **Sat 2 Jan, morning** | choose by the rule, **commit**, one test run (unseen + seen), W4 tables | ≈ 1 h |
| **Sat 2 Jan, afternoon** | W5: train on all 184, exam on the 15. Cai / Zhan metrics | ≈ 1.5 h |
| **Sun 3 Jan** | steel tip, figures, docs, full test suite. **Freeze in the evening** | ≈ 1 h |
| **4–5 Jan** | slides and rehearsal only, no code changes | — |

- **Gate, Sat 2 Jan 12:00:** if AI2 is not adopted by then, stop working on it. Final model = AI1 with the new playback.
- **If time runs out, cut in this order:** steel tip → speed option → loss option → seen split. **Never cut:** W1, W4, W5, tests.

---

## 7. Risks

| Risk | What we do |
|---|---|
| The gain shrinks on the test materials, as in round 1 | W1 does not depend on training, so it is the safest part; W2 removes the likely cause |
| "You just play the sound back" | No: the global-mean row in W4 uses the same carrier and gets LSD 6.71. And B0, which only shifts the sound, has LSD 23 |
| "You improved Zhan's model too" | Yes, and we show it. It is a finding: the playback method is useful for any spectrum model |
| People may not feel the timing | Possible. In a 2026 study with 14 people, textures rebuilt from a fixed spectrum with random phase were already rated well [1]. Only our experiment can decide: play AI2 **with and without** the sound carrier |
| In live use the microphone also hears the room | Not tested. Say so; robustness to noise is future work |

---

## 8. What we could claim on 6 January

- **If the targets hold:** "From sound and a photo, for materials never seen in training, our model is closer to the real vibration
  than the best published method we re-implemented, on our metric, and at least level on theirs."
- **If only W1 holds:** "A simple playback method closes the gap on Zhan's metrics without retraining, and lowers the error of
  our models and of theirs."
- **In no case:** "people feel the difference". That is the experiment after 6 January.

---

## 9. Related work used here

1. Balasubramanian & Vardar, *Perceptually Lossless Tactile Texture Synthesis with Compact Spectral Envelope Models*,
   arXiv 2605.23804 (2026). Friction signals on a touchscreen, 14 participants.
2. Engel et al., *DDSP: Differentiable Digital Signal Processing*, ICLR 2020, arXiv 2001.04643. Network-controlled filters on a noise source.
3. *Sound2Hap*, CHI 2026, arXiv 2601.12245. One of its rule-based baselines (Okazaki et al.) also plays the sound itself, shifted
   down; it has no learned spectrum.

I found no paper that filters the contact sound with a learned vibration spectrum for unseen materials. The search was short, so
**do not claim "first"** before a proper search for the paper.

---

## 10. Decisions

| ID | Question | Recommendation |
|---|---|---|
| R3-A | Go ahead with W1–W6? | yes |
| R3-B | Use the 15 new materials as a final exam, or as training data? | final exam |
| R3-C | "Tar": keep it in the test? | yes, and report both with and without it |

Pilot scripts are in `cache/pilots/` (not in git). They move to `analysis/step5_round3/` with W1.
