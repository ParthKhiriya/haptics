# 12 — What we did and what we got, in plain words (2026-12-18)

*For readers who know the plan (docs/05, docs/06) but not the code. Numbers: `results/main_table.md`.*

## 1. The test in one paragraph

- Task: hear the sound of a finger sliding on a material (or see a photo of it) → produce the vibration a finger would feel.
- **Every test is on materials the model never saw** (5-fold split by material: train on ~147, test on the other ~37,
  repeat 5 times so all 184 are tested once).
- Output: the model predicts the vibration **spectrum** (how strong each frequency is, 20–1000 Hz). We play it as
  noise shaped to that spectrum (decision D8).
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

## 4. The main table, simplified (unseen materials)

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

## 5. What the numbers tell us

1. **Learning from sound works on unseen materials**: ours is far better than every simple method, including the industry
   default B0 and copying the nearest example.
2. **Spectral shape is nearly solved**: 2.73 vs 2.60 for a real recording. **The remaining error is overall strength**
   (level error ≈ 3.3 dB): the sound tells us the frequencies well, but not exactly how strongly to vibrate.
3. **The published image GAN (Cai) does not generalise**: on new materials it barely beats "always the average". It
   memorises its training materials. Our simple image model is better.
4. **Images help a little**, mainly on level, on materials where the sound misleads.
5. **Zhan's model and ours are equally good on raw LSD.** People will decide between them (S4).

## 6. Is this good enough for WHC?

**Strengths**
- Stricter protocol than any prior paper in this line: unseen materials, 184 materials instead of 9, prior work re-run
  on the same split, targets frozen before training, honest reporting of misses.
- First audio + image → vibration result on unseen materials; it beats both prior-work methods.
- Data-quality findings (overlapping and sign-flipped instances, leaking official 108 split) are useful to the community.

**Weaknesses**
- Margins over the strongest prior work are small (0.1–0.2 dB). S1 failed.
- The image gain is small and fragile.
- LSD only checks the average spectrum; our output is stationary shaped noise, without the bumps and changes over time
  of real sliding.
- One dataset, bare-finger sliding, 1 s clips.

**Verdict**
- Objective results: **solid and defensible, but modest**. On their own they would make a weak WHC paper.
- WHC is a haptics conference: **the human experiment carries the paper**. If people rate ours closer to real than B0
  and retrieval, and at least as close as Zhan's, it is a credible submission. If people can't tell ours from Zhan's,
  the "same quality, 15× smaller, plus images" story still holds, but is weaker.
- Most important now: a careful perceptual experiment (good actuator equalisation, masking noise, enough participants).
