# 12 — What we did and what we got, in plain words

*Written 2026-12-18, updated 2027-01-01 with rounds 2 and 3. For readers who know the plan (docs/05, docs/06) but not the code.*
*Numbers: `results/main_table.md` (§1–5), docs/18 (round 2), docs/20 (round 3).*

## 0. The whole project in six lines

- **Task:** from the sound of a finger on a material (and a photo), make the vibration, for materials the model never saw.
- **Frozen models (December):** sound only 4.34 dB, sound + photo 4.21 dB. Best published method (Zhan 2024), re-trained on our data: 4.43 dB.
- **Final model (round 3, January):** **3.94 dB** with the photo, **4.08 dB** with sound only. Zhan: 4.44, or 4.32 with our playback. Ours is clearly better on 184
  unseen materials.
- **How:** the same network as before, averaged with a simple second model, and the *recorded sound itself* is played after filtering it to the
  predicted spectrum.
- **Honest limits:** found after the first test (post hoc); not significant on 15 extra materials; Zhan is still better on some measures.
- **Open:** do people feel it? Only the experiment can tell.

## 1. The test in one paragraph

- Task: hear the sound of a finger sliding on a material (or see a photo of it) → produce the vibration a finger would feel.
- **Every test is on materials the model never saw** (5-fold split by material: train on ~147, test on the other ~37,
  repeat 5 times so all 184 are tested once).
- Output: the model predicts the vibration **spectrum** (how strong each frequency is, 20–1000 Hz). The frozen models play it as
  noise shaped to that spectrum (decision D8); the final model plays the filtered sound instead (§7).
- Score: **LSD** = average dB difference between the generated and the real spectrum. **Lower is better.**
  - **Raw LSD**: includes overall strength (loudness of the vibration).
  - **Shape LSD**: strength removed; only "which frequencies, relative to each other".

## 2. The two ends of the ruler

| Reference | Meaning | Raw | Shape |
|---|---|---|---|
| Floor | a real recording of a **wrong** material | 9.28 | 4.06 |
| Ceiling | **another real recording of the same** material | 3.99 | 2.60 |

- "Closed gap" = how far from floor (0 %) to ceiling (100 %).
- ⚠ Above ~90 % the closed gap overstates quality: a smooth average spectrum can score *better* than another real
  recording (the "oracle" true material average scores 3.72, i.e. 105 %), because LSD rewards averages.
  So 93 % does **not** mean "almost as good as real". That is why the human test (S4) matters.

## 3. The targets (frozen before coding) and the outcome

*Judged with the frozen models. Rounds 2 and 3 came later and do not change this table.*

| # | Target | Why it matters | Result | |
|---|---|---|---|---|
| S1 | Our audio model beats every audio baseline (significant) | Shows the model is needed, and better than prior work | Beats B0, B1, B2-A, B3 clearly. **Ties B4 (Zhan 2024)**: 4.34 vs 4.43 dB, p = 0.074 | ❌ not met |
| S2 | Close ≥ 60 % of the gap | Clearly better than "average texture" | **93 %** (4.34 dB, bar 6.11) | ✅ met, but easy: B3 and B4 also pass |
| S3 | Measure what the image adds (95 % CI must exclude 0) | The supervisor's ablation question | Audio + image 4.21 vs audio 4.34: −0.13 dB, CI [−0.25, −0.005] | ✅ met, but fragile |
| S4 | People rate ours more similar to real than B0, B2 (and B4) | The main result of a haptics paper | — | ⏳ experiment |
| S5 | People cannot tell ours from real (optional) | Strongest possible claim | — | ⏳ experiment |

**S1 in detail.** Against Zhan's model the raw difference (0.09 dB) could be chance. But:
- on **shape** ours is clearly better (2.73 vs 2.92, p = 1e-7);
- ours is **15× smaller** (5 nets × 0.22 M = 1.1 M vs 16.7 M parameters).
- Fair claim: "matches the best published architecture on raw LSD, beats it on spectral shape, at a fraction of the size".

**S3 in detail.** The rule we froze says "met". Honest fine print:
- the image helps on only 92 of 184 materials, and in 2 of 5 folds it hurts;
- the standard Wilcoxon test is not significant (p = 0.13); shape gets slightly worse;
- the gain comes from a few materials where audio fails badly (tar 20 → 16 dB, iroko 8.9 → 5.5, rosewood 10.6 → 7.7).
- Meaning: the photo mostly helps guess the **overall strength** when the sound is misleading.

## 4. The main table, simplified (unseen materials, frozen models)

| Method | What it is | Raw ↓ | Shape ↓ |
|---|---|---|---|
| B0 | fixed signal processing (no learning) | 23.4 | 16.0 |
| B1 | always the average vibration | 6.82 | 3.03 |
| B2-A / B2-I | copy the vibration of the most similar sound / photo | 6.06 / 7.91 | 3.53 / 3.89 |
| B3 | average of the 20 most similar sounds | 4.95 | 2.94 |
| B4 | **Zhan 2024** (audio, re-implemented) | 4.43 | 2.92 |
| B5 | **Cai 2021** (image GAN, re-implemented) | 6.13 | 3.07 |
| **Ours, audio** | small CNN | **4.34** | **2.73** |
| **Ours, image** | small head on a frozen image network | **5.71** | 3.01 |
| **Ours, audio + image** | both | **4.21** | 2.79 |

Extra test planned in docs/06 §3, "does fusion beat the best prior work?": **yes**, audio + image beats Zhan
(p = 0.015, small effect) and Cai (p = 1e-19).

## 5. What the numbers tell us (frozen models)

1. **Learning from sound works on unseen materials**: ours is far better than every simple method, including the industry
   default B0 and copying the nearest example.
2. **Spectral shape is nearly solved**: 2.73 vs 2.60 for a real recording. **The remaining error is overall strength**
   (level error ≈ 3.3 dB): the sound tells us the frequencies well, but not exactly how strongly to vibrate.
3. **The published image GAN (Cai) does not generalise**: on new materials it barely beats "always the average". It
   memorises its training materials. Our simple image model is better.
4. **Images help a little**, mainly on level, on materials where the sound misleads.
5. **Zhan's model and ours are equally good on raw LSD.** People will decide between them (S4).

## 6. Round 2 (29–30 December): a fair check against prior work

- **Their metrics.** On Zhan's spectrogram metrics, Zhan's model was clearly better than our frozen models (RMSE 0.265 vs 0.35). Reason: our output was
  steady noise, Zhan's follows the sound over time.
- **Not every published metric works.** On waveform RMSE, pure silence wins. We say which metrics can be trusted.
- **Known vs new materials.** A new material costs our models about 0.7 dB.
- **Leaking splits.** With a random split like in the papers, our scores would look about 1.5 dB better. That is memory, not skill.
- **Zhan's model is not repeatable:** five identical trainings gave 3.64 to 4.17 dB on known materials.

## 7. Round 3 (1 January): the final model

**Two changes, no new neural network:**

1. **Play the sound itself.** Before: noise with the right spectrum, but random timing. Now: the recorded sound is filtered until it has exactly the
   predicted spectrum. The model decides *which frequencies and how strong*, the sound decides *when*.
2. **A second opinion.** A simple classical model (kernel ridge regression on sound and photo features) predicts the spectrum too; we
   average it with our network. The two make partly different mistakes.

**Result on the 184 unseen materials** (one test run, code committed before):

| | Raw LSD ↓ | Spectrogram RMSE ↓ | SSIM ↑ | Follows strength over time ↑ | Fluctuation error ↓ |
|---|---|---|---|---|---|
| **Final model** | **3.94** | **0.255** | 0.52 | **0.57** | 0.86 |
| Sound-only version | 4.08 | 0.258 | 0.50 | 0.57 | 0.85 |
| Zhan, as published | 4.44 | 0.265 | 0.51 | 0.47 | **0.76** |
| Zhan with our playback | 4.32 | 0.261 | 0.51 | 0.57 | 0.86 |
| Ours before round 3 | 4.21 | 0.349 | 0.25 | 0.01 | 1.41 |

- Better than Zhan on raw LSD on 125 of 184 materials (p = 6e-8), also when Zhan gets our playback (p = 3e-5), and with sound only.
- SSIM is a tie. Zhan as published is still better on the amount of fluctuation.
- The better timing comes from the playback: every method gets it.

**Final exam, 15 materials nobody had used:** 3.71 vs 4.45 dB, better on 10 of 15, but **not significant** (p = 0.11). Same direction, not a proof.

**Steel tip, 184 unseen materials:** 5.29 vs 6.31 dB (p = 1e-8), nothing chosen on steel data. Most of this lead was there before round 3. On the 20 *known*
steel materials, Zhan is ahead.

## 8. Is this good enough for WHC?

**Strengths**
- Stricter protocol than prior papers in this line: unseen materials, 184 materials instead of 9, prior work re-run on the same split,
  targets frozen before training, honest reporting of misses.
- First audio + image → vibration result on unseen materials that we know of.
- A clear advantage over the best prior method on the main metric (0.50 dB, or 0.38 dB with the same playback), also with sound only.
- A simple playback idea that helps every spectrum model, including Zhan's.
- Data-quality and metric findings (overlapping recordings, leaking splits, metrics that silence wins) are useful to others.

**Weaknesses**
- The frozen S1 failed, and the improvement is post hoc. The exam points the same way, but is too small to confirm it.
- The gain from the photo is small.
- A few materials are still missed badly (6 above 8 dB, Zhan 4).
- One dataset, 1 s clips, free-hand recordings.
- No objective metric shows that people feel the difference.

**Verdict**
- Objective results: **solid and defensible**, clearly better than in December.
- WHC is a haptics conference: **the human experiment carries the paper.** Most important now: the actuator, its equalisation, masking noise,
  enough participants.
- Suggested question for the experiment: does the sound-driven playback feel more real than the same spectrum played as noise?
