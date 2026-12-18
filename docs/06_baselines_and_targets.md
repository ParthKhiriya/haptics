# 06 — Baselines and targets (short version)

*2026-12-16. Answers your notes on D13 and D15 in `docs/05`. Point form only.*

> **FROZEN 2026-12-16** together with `docs/05`. Changes only as dated amendments at the end.

---

## 1. Your idea: "beat Zhan, Cai/Neshov and Song on their results"

**Partly right.**

- ✅ **Right:** each task needs a prior-work method to compare against, and we must beat it.
- ❌ **Wrong:** we cannot beat their *published numbers*. Those numbers are not comparable with ours,
  for four reasons:

| Paper | Their data | Their split | Their metric | Their output |
|---|---|---|---|---|
| Zhan 2024 (audio → vib) | LMT-69, **9 materials** | random 8:1:1, leaks | SSIM on spectrograms | vibration |
| Cai 2021 (image → vib) | LMT-108, **9 materials** | 8:1:1 inside each material, seen | classifier accuracy, FID | vibration spectrogram |
| Neshov 2026 (image → vib) | LMT-108, **9 materials** | 80/10/10 by pairs, seen | LPIPS, FID | vibration spectrogram |
| Song 2023 (audio + image) | LMT-184, wood only | random 8:1:1, leaks | RMSE | **friction**, not vibration |

- Different dataset, different split, different metric. A number like "SSIM 0.80" cannot be placed
  next to our LSD on unseen materials.
- Song predicts **friction**, a different output. Song cannot be a vibration baseline.

**What reviewers expect instead:**

1. Take the prior method.
2. **Re-run it on our data, our split and our metric.**
3. Beat it there.

Their published numbers go into the related-work section as context only, labelled "not comparable".

---

## 2. Two kinds of baselines

**(a) Prior-work baselines:** "does our model beat what others published?"

- We re-implement or re-run their method on our setup.

**(b) Simple baselines:** "do we need a deep model at all?"

- Very simple methods. If our model cannot beat these, the model is not useful.
- Reviewers always ask for them.

**Plus two reference points.** These are not baselines but the ends of the scale:

- **Ceiling:** another real recording of the same material. This is the best anyone can do, because
  two real strokes are never identical.
- **Floor:** a real recording of a wrong material. This is "no information".

---

## 3. The baseline list, per task

### Audio → vibration (phase 1)

| ID | Baseline | Kind | What it does |
|---|---|---|---|
| B0 | Rule-based conversion | simple | Turns the sound into vibration with fixed signal processing (frequency shift / envelope on a carrier, as in Sound2Hap §4.2). No learning. The industry default. |
| B1 | Global mean | simple | Always outputs the average vibration spectrum of all training materials. Ignores the input. |
| B2-A | Audio retrieval | simple, strong | Finds the training recording whose **sound** is most similar (pretrained audio embedding), then outputs **its real vibration**. |
| **B4** | **Zhan 2024 re-implementation** | **prior work** | Residual U-Net, log-Mel in → log-Mel out, Griffin-Lim. Retrained on our folds. |

### Image → vibration (phase 2)

| ID | Baseline | Kind | What it does |
|---|---|---|---|
| B1 | Global mean | simple | same as above |
| B2-I | Image retrieval | simple, strong | Finds the training material with the most similar **photo** and outputs its real vibration |
| **B5** | **Cai 2021, re-run** | **prior work** | Their GAN (U-Net generator + residue fusion), adapted to our 3 kHz, 1 s spectrograms. **Their code is public** (github.com/shaoyuca/Visual-Tactile-Data-Generation). |

**Why Cai and not Neshov:**

- Cai's code is public; Neshov's is not, as far as we know.
- Neshov beats Cai only slightly (LPIPS 0.311 vs 0.320, on 9 seen materials). Cai therefore represents
  this line well.
- In the paper, we cite Neshov as the latest work.

### Audio + image → vibration (phase 2)

- **There is no prior work** for vibration. Song is friction-only. That gap is our contribution.
- So the comparison is:

| Compared against | Question it answers |
|---|---|
| Our audio-only model | does the image add anything? |
| Our image-only model | does the sound add anything? |
| B2-AI: retrieval with audio + image embeddings | does fusion beat simple retrieval? |
| B4 (Zhan) and B5 (Cai) | does fusion beat the best single-modality prior work? |

- We **cite Song's ablation** as the only earlier evidence. On friction, audio-only error was 53 %
  higher than audio + image. We test whether the same holds for vibration on unseen materials.
- We **do not re-implement Song.** Their Swin-Transformer needed about 4 days of training, and it
  predicts a different output.

---

## 4. The table we will fill (the paper's main result)

Metric: **LSD** (log-spectral distance) = the average dB difference between the generated and real
vibration spectra (20–1000 Hz). **Lower is better, and 0 means identical.**

All rows use the same unseen-material 5-fold split.

| Method | LSD raw (dB) ↓ | LSD shape (dB) ↓ | Closed gap ↑ |
|---|---|---|---|
| Floor (wrong material) | 8.19 | 3.88 | 0 % |
| B1 global mean | 6.11 | 2.73 | 39 % |
| B0 rule-based | ? | ? | ? |
| B2-A / B2-I / B2-AI retrieval | ? | ? | ? |
| B4 Zhan (re-impl.) | ? | ? | ? |
| B5 Cai (re-run) | ? | ? | ? |
| **Ours: audio** | ? | ? | ? |
| **Ours: image** | ? | ? | ? |
| **Ours: audio + image** | ? | ? | ? |
| Ceiling (same material, other recording) | 2.90 | 2.19 | 100 % |

- Floor, B1 and ceiling are already measured (`analysis/step2_baseline/`). They will shift a little
  when recomputed per fold.
- **Raw** LSD includes loudness; **shape** LSD removes it. We report both because loudness carries
  most of the material information (91 % of the level variance is between materials).

---

## 5. The targets (D15, explained)

### "Closed gap": how far we are from the floor towards the ceiling

```
closed gap = (floor − ours) / (floor − ceiling)
```

- Example: the global mean has LSD 6.11 → (8.19 − 6.11) / (8.19 − 2.90) = **39 %**.
- 0 % = as bad as a wrong material. 100 % = as good as a real recording.

### Our targets, fixed before training

| # | Target | In plain words | Number |
|---|---|---|---|
| S1 | Beat every baseline | Our audio model has a lower LSD than B0, B1, B2-A and B4, on unseen materials | statistically significant: paired Wilcoxon test over materials, Holm correction, p < 0.05 |
| S2 | Be clearly better than "average texture" | Close ≥ 60 % of the gap | **raw LSD ≤ 5.0 dB** (B1 is 6.1) |
| S3 | Measure what the image adds | Audio + image vs audio-only, with a 95 % confidence interval | "image helps" only if the interval excludes 0; otherwise we report "no gain", honestly |
| S4 | People prefer ours | In the similarity test, ours rated higher than B0, B2 and B4 | effect size dz ≥ 0.7, N = 20 participants |
| S5 (optional) | People can't tell ours from real | Discrimination accuracy within 50 ± 10 % | equivalence test (TOST) |

**Why 60 %:** it is a judgement, written down *before* seeing results so we cannot move it later. It
sits well above the trivial global mean (39 %) and below a real recording (100 %).

**If we fail S1 against retrieval (B2):** that is still a result ("retrieval is as good as generation
for this data"). But the paper's claim changes, and we must say so.

---

## 6. Order of work

Software target **12-23** (2–3 days beyond 12-20 are allowed; quality first). Cheap, certain baselines come first, then our models, then the prior-work re-runs. The day-by-day plan is in `docs/05` Section H.

---

## Amendment 2026-12-16 (Day 1): reference numbers and aggregation

**Why:** two problems found on Day 1.
1. Instances overlap (`docs/01`, correction box), so the old ceiling sometimes compared a window with
   half of itself. That made it too optimistic.
2. How to average over recordings had not been written down.

**Aggregation rule (now frozen):**
- metric per distinct test recording (one per copy group);
- then mean **per material**;
- then **mean over materials** (primary), pooled over the 5 folds;
- median, IQR and the SD of fold means are also reported.

**Ceiling, redefined:** compare only with same-material recordings that share **no vibration samples**.
10 of 839 recordings have no such partner and are left out of the ceiling.

**New reference values** (`results/reference_bounds.json`):

| | LSD raw: mean (median) | LSD shape: mean (median) |
|---|---|---|
| Ceiling | 3.99 (3.24) dB | 2.60 (2.33) dB |
| Floor | 9.28 (8.58) dB | 4.06 (3.94) dB |
| **S2 target = 60 % closed gap** | **≤ 6.11 dB** | ≤ 3.19 dB |

- **S2 is unchanged as a criterion (≥ 60 % closed gap).** Only its value in dB moves, from 5.0 to
  6.11 dB, because the old references were optimistic and used a different average.
- The §4 table values (2.90 / 6.11 / 8.19 and B1's 39 %) are superseded. B1 is recomputed per fold on
  Day 2 with this rule.

---

## Amendment 2026-12-16 (Day 2): baseline details and table v1

**Details fixed before any model exists:**
- **B0** has two variants (Sound2Hap §4.2): frequency shifting (Okazaki) and envelope on a 200 Hz carrier
  (HapticGen-style, re-implemented from the description).
  - Level: Sound2Hap normalises to a fixed RMS, which has no unit here. Instead, one global gain is fitted
    on the training recordings (median level difference); level differences between sounds are kept.
- **B2** has one variant per embedding. B2-I retrieves the nearest training *material* (image embedding
  averaged over its crops) and outputs its medoid recording.
- **Variant rule:** where a baseline has variants, S1 uses the one with the lower **validation** raw LSD
  (unseen folds). All variants are reported.
- **Synthesis (D8):** one noise draw per test recording, scored as played. All spectral methods use the
  same seed per recording. The draw itself costs about 1 dB LSD (measured).

**Embeddings (all frozen, downloaded with Parth's OK on 2026-12-16):**
- audio: hand-crafted log-mel statistics; AST (AudioSet) pooled output (`ast_pool`); AST mean of the patch
  tokens inside the real 1 s (`ast_mean`; AST pads every clip to 10 s);
- image, per material (mean of 350 crops): DINOv2-S (CLS + mean patch); ResNet-50 (ImageNet).
- Sanity check: nearest *other* material has the same class for 76 % (DINOv2) / 73 % (ResNet) of
  materials; chance is 28 %.

**Table v1, unseen materials** (184 materials, mean over materials; S1 variant chosen on validation;
full table incl. all variants and the seen split: `results/baselines/summary.md`):

| Method | LSD raw | LSD shape | Closed gap raw | vs B1 (Wilcoxon, Holm) |
|---|---|---|---|---|
| Floor / ceiling | 9.28 / 3.99 | 4.06 / 2.60 | 0 % / 100 % | |
| B0 frequency shift | 23.38 | 15.99 | −266 % | worse, p < 0.001 |
| B1 global mean | 6.82 | 3.03 | 46 % | |
| B2-A audio retrieval (log-mel) | **6.06** | 3.53 | **61 %** | better, p = 0.049 |
| B2-I image retrieval (ResNet-50) | 7.91 | 3.89 | 26 % | worse, p = 0.004 |
| B2-AI audio + image (log-mel + ResNet-50) | 6.32 | 3.66 | 56 % | n.s., p = 0.11 |

What it shows:
- **B0** is far worse than a wrong material: its energy sits only in 150–400 Hz (15–33 dB too low
  elsewhere). Its role is the perceptual comparison (S4), as the no-learning default.
- **S2 alone is a weak bar:** plain log-mel retrieval already reaches 61 % (S2 is ≤ 6.11 dB). **S1 (beat
  B2-A = 6.06 dB significantly) is the real test.** S2 stays as frozen.
- **Retrieval copies one real recording.** It helps on level but is worse than B1 on shape (3.5 vs 3.0 dB),
  because one recording carries its own random detail. A model that predicts a mean spectrum can win on both.
- **On new materials, the nearest photo is a poor guide** (worse than B1). AST beats log-mel at finding the
  same material, but log-mel retrieval transfers better to unseen materials.
- **Validation is noisy** (≈ 22 materials per fold): it picked ResNet-50 (val 7.29 vs 7.62), but DINOv2 is
  better on test (7.08). The rule is kept; both rows are reported. Our model's image encoder is chosen
  separately, on its own validation loss (D10).
- **Seen split (53 materials):** image retrieval finds the same material 99 % of the time, so both encoders
  return the same recording. Audio + image retrieval reaches 3.5 dB, *above* the ceiling (107 %): it picks the
  most similar recording of the right material, which beats the *average* same-material recording that
  defines the ceiling (3.66 vs 4.02 dB). Not a leak (pieces share no samples), but the closed-gap scale can
  exceed 100 % for methods that select.

---

## Amendment 2026-12-16 (Day 2b): B3 added, and it is the bar for S1

**Why:** level carries most of the information, and a reviewer will ask whether a deep model beats a
simple neighbour average. Parth decided to add it before any model exists.

**B3, neighbour average** (`baselines.NeighbourLevel`), in the same audio embedding space as B2:
- `level` mode: B1's spectral shape + the mean level of the k most similar training recordings;
- `spectrum` mode: the mean spectrum of the k most similar recordings (plain k-NN regression);
- fixed grid: mode × {log-mel, AST-mean} × k ∈ {5, 10, 20}; the variant is chosen on validation, as for B0/B2.
- It replaces D13's "B3 (MLP on hand-crafted features)", which stays our model's simplest variant.

**Result (unseen materials, test):**

| Method | LSD raw | LSD shape | Closed gap raw / shape |
|---|---|---|---|
| B2-A retrieval (log-mel) | 6.06 | 3.53 | 61 % / 37 % |
| **B3 k-NN spectrum, log-mel, k = 20 (selected)** | **4.95** | **2.94** | **82 % / 77 %** |

- B3 beats B1 and B2-A clearly (Wilcoxon, Holm: p < 1e-11, rank-biserial r ≈ −0.6).
- **S1 now includes B3. It is the strongest baseline, so our audio model must beat 4.95 dB.**
- Averaging 20 neighbours works because it keeps the level information from the sound and smooths
  away the random detail of single recordings.
- k = 20 is the edge of the grid. The grid stays fixed (it was set before the run), so B3 may be
  slightly under-tuned; this is noted, not changed.
- AST is better than log-mel on the seen split (4.39 dB), but log-mel transfers better to new materials.

---

## Amendment 2026-12-16 (Day 3): a second reference for averaging models (post hoc)

- Found after the first test run of our model, so it is labelled **post hoc** and changes no criterion.
- The ceiling (another real recording, 3.99 dB) is not an upper bound for a method that outputs an average
  spectrum: the **exact material mean** of the other, sample-disjoint recordings scores **3.72 / 2.45 dB**
  (raw / shape, synthesised like every spectral method).
- We report both scales: closed gap to the ceiling (frozen) and B1 → oracle mean (fair for averaging
  models). Day 3 result: our model 93 % / 80 %; B3 82 % / 60 %.

---

## Amendment 2026-12-17 (Day 4): B4 result, and S1 is not met

- **B4** (Zhan 2024 re-implementation, `docs/09`): 4.43 dB raw, 2.92 shape on unseen-material test folds.
- **S1 result** (`results/s1_audio.md`, M2 vs B0, B1, B2-A, B3, B4, Holm over five):
  - B0, B1, B2-A, B3: beaten, p_holm ≤ 2e-8.
  - **B4: 4.34 vs 4.43 dB, p_holm = 0.074 → not significant. S1 is NOT met.**
- Secondary: M2 beats B4 on shape LSD (2.73 vs 2.92, p_holm = 1.2e-7).
- S2 met (93 %).
- No criterion changes. Any new model built after seeing this result is labelled **post hoc**, selected on
  validation only, and reported next to the frozen M2 result, never instead of it.
- What the paper can still claim: "a model 15× smaller matches the best published architecture on raw LSD
  and beats it on spectral shape; both beat retrieval." S4 (people) now decides M2 vs B4.

---

## Amendment 2026-12-17 (Day 5): S3 result, and B5 status

- Image models in `docs/10`. Config frozen before the test run; encoder DINOv2-S chosen on validation (D10).
- **S3 (frozen): audio + image (AI1) − audio only (M2) = −0.125 dB raw, 95 % CI [−0.247, −0.005] → met by the rule.**
- Report it as **small and fragile**: Wilcoxon p_holm 0.13; better on 92/184 materials; two of five folds worse;
  shape slightly worse (+0.055 dB, CI excludes 0). The gain is in level, from a few materials where the audio fails badly.
- Image only (I1) 5.71 dB: beats B1 6.82 and image retrieval B2-I 7.91 (exploratory).
- **B5 (Cai 2021):** the public code cannot run on our protocol as written. It is conditioned on a classifier of their 9 seen
  materials, and its spectrogram settings and waveform path are missing (docs/10 §5). Parth decided (2026-12-17) to
  re-implement it, documented in docs/11 like B4.

---

## Amendment 2026-12-18 (Day 5b): B5 result, and the §4 table filled

- **B5** (Cai 2021 re-implementation, `docs/11`): budget fixed at 6,000 iterations after the fold-0 check, before the final run.
  Unseen test: **6.13 dB raw, 3.07 shape**, level biased 2.4 dB low.
  - Beats B1 on raw (p = 0.002) but not on shape (p = 0.13); exploratory.
  - Our image-only model I1 beats it: 5.71 vs 6.13, p = 0.002 (exploratory).
- **§3 "does fusion beat the best single-modality prior work?"** (AI1, Wilcoxon, Holm over the two):
  - vs B4: 4.21 vs 4.43, **p_holm = 0.015**;
  - vs B5: 4.21 vs 6.13, **p_holm = 1e-19**;
  - shape too (p_holm ≤ 1.4e-4).
  - **Yes**, but small against B4 (r = −0.21).
- **§4 table, filled** (`results/main_table.md`, unseen test, raw / shape / closed gap). References were recomputed per fold on Day 1,
  so floor and ceiling differ from the Step 2 numbers above.

  | Method | LSD raw | LSD shape | Closed gap |
  |---|---|---|---|
  | Floor (other material) | 9.28 | 4.06 | 0 % |
  | B0 rule-based | 23.38 | 15.99 | −266 % |
  | B1 global mean | 6.82 | 3.03 | 46 % |
  | B2-A / B2-I / B2-AI retrieval | 6.06 / 7.91 / 6.32 | 3.53 / 3.89 / 3.66 | 61 / 26 / 56 % |
  | B3 neighbour average (audio) | 4.95 | 2.94 | 82 % |
  | B4 Zhan (re-impl.) | 4.43 | 2.92 | 92 % |
  | B5 Cai (re-impl.) | 6.13 | 3.07 | 60 % |
  | **Ours: audio (M2)** | 4.34 | 2.73 | 93 % |
  | **Ours: image (I1)** | 5.71 | 3.01 | 67 % |
  | **Ours: audio + image (AI1)** | 4.21 | 2.79 | 96 % |
  | Oracle material mean (post hoc) | 3.72 | 2.45 | — |
  | Ceiling (same material, other recording) | 3.99 | 2.60 | 100 % |

- Status of the objective targets: S1 not met (M2 vs B4 n.s.); S2 met; S3 met by the frozen rule, fragile.
  S4/S5 (people) are next.
