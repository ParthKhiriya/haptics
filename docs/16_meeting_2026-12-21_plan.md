# 16 — Supervisor meeting 2026-12-21: feedback and plan up to the BTP evaluation

*2026-12-21. Status: **draft for discussion**. Nothing here is decided until Parth (and, where marked, Dr. Bharadwaj)
agrees. Point form on purpose.*

---

## 0. What changed

- Dr. Bharadwaj liked the progress review (deck of 2026-12-20).
- **Timeline change:** the human perceptual experiment moves to **after the BTP evaluation (2027-01-06)**.
- **New priority until 2027-01-06: make the software as good as possible.**
- New timeline:

| Date | Milestone |
|---|---|
| 2026-12-22 → 2027-01-05 | Software improvement (this document) |
| **2027-01-06** | **BTP evaluation** (demo + objective results; no experiment results yet) |
| 2027-01-07 → ≈ 01-20 | Perceptual experiment (actuator, participants) |
| **2027-01-29** | **WHC paper deadline** |

- ⚠ **Risk:** the experiment now has ≈ 2 weeks between the evaluation and the paper deadline. Analysis and writing
  need ≈ 1 week. So the experiment software and stimuli must be **ready on 01-06**, not started on 01-07 (§7).

---

## 1. The supervisor's four points

1. Also compare with Zhan 2024 and Cai 2021 **on the metrics those papers used**. Otherwise reviewers may say we
   picked the metric that favours us.
2. Which split did Zhan and Cai use: **seen or unseen materials**?
3. Build a **seen-material vs unseen-material comparison** with our final models.
4. Once bare-finger sliding is as good as we can get it, also work on the **steel-tooltip** data.

Plus the general instruction: **improve the software** before 01-06 (§5).

---

## 2. Point 1 — the prior papers' metrics

### 2.1 What they actually used (checked in the papers)

| Paper | Metric | Computed on | Notes |
|---|---|---|---|
| **Zhan 2024** (Sec. V-A, Eqs. 5–7; Tables III–V) | **RMSE, MAE, SSIM** | (a) the generated log-mel spectrogram (LMS), scaled to [−1, 1]; (b) the **waveform** after inverse mel | SSIM is the **global** formula (Eq. 7: mean, variance, covariance of the whole matrix; L = max − min), not the usual windowed SSIM. Computed per material, then averaged. Headline: waveform SSIM 0.801, LMS SSIM 0.550 |
| | t-SNE of encoder latents | qualitative | not a number; skip |
| **Cai 2021** (docs/03 §4.2) | **Classification accuracy** of a classifier trained on real spectrograms, applied to generated ones | vibration log-STFT spectrogram | 9-way, seen materials. Full model 83.8 %, pix2pix 40.9 % |
| | **FID** | spectrogram images | 48.4 (full model) |
| Neshov 2026 (follows Cai, optional) | LPIPS, FID | spectrogram images | only if cheap |

### 2.2 What we already report that is related

- `material_rank` (top-1 / top-5 retrieval among test materials, nearest class mean) is the non-parametric
  version of Cai's classifier accuracy. It is in every per-recording CSV.
- Frozen secondary metrics (docs/05 D14): RA / PC band-energy error, spectral-centroid error, RMS level error.
  These are computed but not shown in the main table yet. **ST-SIM / SPQI** was frozen but never computed.

### 2.3 Proposal: one "prior-work metrics" table

Compute, for **every** method (B0–B5, M2, I1, AI1) on **both** splits, from the generated **waveforms**
(the same pipeline for all methods, so nobody is favoured by their internal representation):

| ID | Metric | How |
|---|---|---|
| Z1–Z3 | LMS RMSE, MAE, SSIM (global, as Eq. 7) | 128-mel LMS of generated and real vibration (B4's settings), **one** training-set scale to [−1, 1] (never per signal: it would delete the level) |
| Z4 | LMS SSIM, standard windowed (7 × 7) | for readers who expect the normal SSIM |
| Z5–Z7 | waveform RMSE, MAE, SSIM (global) | same scale for all methods |
| C1 | 184-way classifier accuracy (top-1, top-5) | small CNN trained on **real** spectrogram crops of all 184 materials (an evaluation instrument, not a model); its accuracy on held-out real pieces is the ceiling |
| C2 | 8-category accuracy (balanced) | the 184 has 8 categories present (very unequal: 88 / 28 / 24 / 18 / 12 / 6 / 4 / 4); closest to Cai's 9 classes |
| C3 | FID + **KID** | Inception-v3 features of spectrogram images. FID is biased for small sample sizes (we have ≈ 920 test clips), so KID (unbiased) is reported next to it, with bootstrap CIs |
| T1 | ST-SIM / SPQI | the haptics-specific perceptual quality measures (TUM; `vibromaf`); frozen in D14, finally computed |

### 2.4 Metric validity check (the important part)

- For every metric, also score the **reference rows**: ceiling (another real recording of the same material),
  floor (a recording of another material) and B1 (global mean).
- A metric that cannot rank **ceiling > B1 > floor** cannot measure fidelity on this data.
- **Hypothesis, not a result:** the waveform metrics (Z5–Z7) will fail this check. A texture vibration is noise-like,
  and every method (Griffin-Lim in B4, shaped noise in M2) produces an arbitrary phase, so a sample-by-sample
  comparison of two noise signals mostly measures their level. Zhan's own numbers hint at this: the unseen materials
  score a *higher* waveform SSIM (0.823) than the seen ones (0.801).
- Then the answer to a reviewer is: "we computed every metric the prior papers used; here they are; here is which
  ones can separate a real recording of the right material from one of the wrong material, and which cannot."
  That is stronger than either ignoring them or only reporting them.
- **Note:** frame-level LMS metrics (Z1–Z4) see the **time course**, which LSD averages away. B4 predicts a
  time-varying spectrogram, M2 a stationary one. If B4 wins there, that is a real finding (it matches the P5
  envelope check in docs/13) and points to improvement I6 (§5).

### 2.5 Rules

- This metric list is **fixed now, before computing anything**, and every number is reported, whichever method wins.
- The frozen primary metric (raw LSD) and criteria S1–S3 do **not** change. These are secondary / reviewer-facing.
- Practical: the per-recording CSVs only store metrics, not the generated outputs. The final fits must be **re-run
  with output saving** (waveforms + spectra in `cache/outputs/`). Estimated ≈ 1 day of GPU time, mostly B5 (≈ 5 h).

---

## 3. Point 2 — which split did Zhan and Cai use?

**Both evaluated on materials the model had seen in training.** Neither had a material-level held-out test.

| | Zhan 2024 | Cai 2021 |
|---|---|---|
| Data | LMT-69 *testing* set: 9 materials (one per category) × 10 recordings of 7 s | LMT-108: 9 materials |
| Split | random **8 : 1 : 1 over 4,050 pairs** (Sec. IV-D). The pairs are 5 random 3 s crops × 9 frequency-masked copies of each of the 90 recordings, so overlapping crops and augmented copies of the **same recording** sit in train and test | **8 : 1 : 1 inside each material** (seen), images and vibrations randomly paired within a material |
| Leak | yes, at the recording level (worse than seen-material) | seen materials; overlap depends on the crops |
| "Unseen" test | Sec. V-F: 5 new recordings of training materials + **4 new materials from the same categories** (Cork, FoamPlate, Cardboard, Jeans). Only waveform RMSE / MAE / SSIM (Table V) | none |

- Our **seen split** (53 materials, held-out leak-free piece; docs/05 A1) is the closest analogue to their setting,
  and it is still stricter than theirs (no shared samples).
- Our **unseen split** (5-fold, 184 materials) has no counterpart in their papers. That is our main contribution
  on the protocol side.

---

## 4. Point 3 — seen vs unseen comparison

### 4.1 What already exists

All final models were already run on both splits (`results/*/seen_material_heldout_piece_per_recording.csv`):

| Method | Unseen (184 mat.) | Seen (53 mat.) |
|---|---|---|
| B1 global mean | 6.82 | 6.36 |
| B2-I image retrieval | 7.91 | **3.96** |
| B4 Zhan | 4.43 | 3.89 |
| M2 audio | 4.34 | 3.68 |
| I1 image | 5.71 | 5.19 |
| AI1 audio + image | 4.21 | **3.49** |

But this table is **not a fair comparison**: the two columns are averaged over different materials.

### 4.2 What to add

1. **Same-material comparison:** restrict the unseen results to the same 53 materials and compare per material
   (paired Wilcoxon, seen vs unseen, per method). Reference bounds on the same 53.
2. **Generalisation gap** = unseen − seen per method, with a CI. Expected pattern (to be checked): retrieval has a
   huge gap (image retrieval finds the same material 99 % of the time when it was seen), learned models a smaller one.
3. **Per-material view:** which materials gain most from being seen (likely the level failures: tar, iroko, ...).
4. *(Optional, decision D-B)* a **"prior-work protocol" row**: a random split over overlapping instances, like
   Zhan / Cai. It shows how much a leaking split inflates every method, retrieval included. Clearly labelled as an
   illustration, never as a result.
5. **Learning curve:** unseen-split LSD when training on 25 / 50 / 75 / 100 % of the training materials. Shows
   whether more materials would still help (our "data limit" claim from docs/13). Cheap with 0.22 M-parameter nets.
6. Prior-work metrics (§2) on both splits.

Deliverable: `results/seen_vs_unseen/`, one figure, a short doc.

---

## 5. Main priority — improving the software

### 5.1 Where we stand

- Frozen M2: 4.34 dB raw; B4 4.43; S1 **not met** (p_holm 0.074). AI1 4.21 beats B4 (p_holm 0.015).
- The largest remaining error is the **vibration level** (3.3 dB level error for both M2 and B4); shape is good.
- Post-hoc round 1 (docs/13): bigger net, M2 + B4 average and a whole-clip level offset gave **no test gain**.
  Lesson: with ≈ 125 training materials per fold, more capacity does not help; **new information** might.
- Rule: the frozen M2 / AI1 remain the pre-registered results. Anything new is reported as post hoc next to them.

### 5.2 Candidates (ranked by expected value / cost)

| ID | Idea | Why it might help | Cost | Risk |
|---|---|---|---|---|
| **I0** | **Error analysis first** | which materials / categories fail on level; does sound level track vibration level across materials; quiet (soft) materials | ½ day | none; decides what to try |
| **I1** | **Tap sound as an extra audio input** (`soundTap`, one per material) | a tap encodes hardness, which may predict vibration level; it is audio of the same material, available for unseen materials | 1 day | taps are one per material (copied into 5 instances); scenario change → ask sir (D-F) |
| **I2** | **Temporal realism**: time-varying output (sound-envelope modulation from docs/13 P5, or a frame-level spectrogram head) | real sliding fluctuates 2× more than our output; the experiment is later now, so there is time to do it properly | 1–2 days | LSD cannot see it; judged by envelope metrics, ST-SIM and LMS metrics (§2) |
| **I3** | Fine-tuned pretrained audio encoder (BEATs / PANNs / CLAP) with a small head | better audio features | 1–2 days | frozen AST already transferred worse than log-mel; may overfit |
| **I4** | Auxiliary losses: material category; contrastive audio ↔ vibration pre-training on all 920 clips (incl. non-aligned) | uses more of the data | 1–2 days | uncertain gain |
| **I5** | Extra data: LMT-108 (tool-based, material-level pairs) for pre-training; or download **LMT-69** (6.9 GB, docs/03 §7.6) | more materials. LMT-69 would also let us run **on Zhan's own data and protocol** and compare with their published numbers (answers point 1 directly) | 2–3 days | domain shift (tool vs finger); download + loader time |

Suggested order: **I0 → I1 → I2**, then I3 or I5 if time remains.

### 5.3 Selection protocol (fixed before the trials)

- Lesson from P3: a 0.05 dB validation bar is too small; validation was 0.34 dB optimistic.
- New rule: select on **two different validation splits** (or inner CV); adopt only if both improve by ≥ 0.10 dB;
  one test run per adopted candidate; report all candidates, adopted or not.
- Time-box each candidate (≤ 2 days). If it does not work, write it down and move on.

---

## 6. Point 4 — steel tooltip

### 6.1 What we know (Step 1, docs/04)

- Every recording also exists with a 6 mm steel hemisphere: `accelDFTSteelTooltip` (3 kHz) and `soundSteelTooltip`
  (44.1 kHz), 920 clips.
- **Sound and vibration are not coupled at any lag** → no aligned segments; only material-level supervision
  (like our M1 clip → material-mean model). Zhan's method needs aligned pairs, so B4 must use random pairing within
  a material (Cai's "weak pairing").
- The copy structure differs from the finger data in 123 / 184 materials → copy groups, pieces and the seen split
  must be **recomputed** for the steel tip.

### 6.2 Plan (after the bare-finger work is frozen)

1. Make the tip a config option (`tip = finger | steel`) through the loader, splits and scripts.
2. Reference bounds (ceiling / floor / B1) for the steel tip: how wide is the range?
3. Baselines B1, B2, B3; models M1-type audio, I1 image, AI1 fusion; B4 with weak pairing.
4. Both splits; same metrics.
5. Questions worth answering: does the image help more with a tool than with a finger? Can finger sound predict
   steel-tip vibration (cross-probe)?
- Cost ≈ 3 days, mostly re-running existing code.

---

## 7. Proposed schedule (2026-12-22 → 2027-01-06)

| Days | Work | Deliverable |
|---|---|---|
| 12-22 | Freeze §2 metric list; re-run final fits with output saving | `cache/outputs/` |
| 12-23 → 12-24 | Prior-work metrics + validity check; seen vs unseen; learning curve | `results/prior_metrics/`, `results/seen_vs_unseen/`, docs/17 |
| 12-25 → 12-31 | Improvement round 2: I0, then I1, I2 (+ I3 / I5 if time) | docs/18, `results/post_hoc_v2/` |
| 01-01 → 01-03 | Steel tooltip | docs/19, `results/steel/` |
| 01-04 → 01-05 | Freeze v2; main table, figures, deck, docs/14 update; rehearsal | updated deck |
| **01-06** | **BTP evaluation** | |

**In parallel (teammate, from ≈ 12-26):** experiment software (playback, actuator EQ, calibration, rating UI) and the
ethics / participant question with sir, so the experiment can start on 01-07. Still needed from Parth: actuator
model and datasheet, amplifier / sound card, accelerometer or DAQ, headphones.

---

## 8. Decisions needed

| ID | Question | Recommendation |
|---|---|---|
| D-A | Approve the prior-work metric list (§2.3) and freeze it before computing | yes |
| D-B | Add the "prior-work protocol" (leaking split) illustration row (§4.2 item 4)? | yes, clearly labelled |
| D-C | Download LMT-69 to test on Zhan's own data and protocol (I5)? | only if I0–I2 finish by 12-29 |
| D-D | Improvement order I0 → I1 → I2 → (I3 / I5)? | yes |
| D-E | Teammate builds the experiment software in parallel? | yes, otherwise the paper deadline is at risk |
| D-F | *(ask sir)* Is tap sound (or steel-tip sound) a fair extra "audio" input, or must the input be the sliding sound only? | ask; report as a separate variant either way |
