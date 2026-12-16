# 05 — Project decisions to freeze before coding

> **FROZEN 2026-12-16.** Decisions accepted by Parth (see the "Your decision" column). D13 and D15 are specified in `docs/06_baselines_and_targets.md`. Changes after this date must be added as a dated amendment at the end, never by editing a decision in place.
>
> **Timeline amended 2026-12-16:** software may take 2–3 days beyond 12-20 (target **12-23**); quality is not to be traded for time. See Section H.

*Written 2026-12-14, end of Step 2. For Parth, the teammate and Dr. Bharadwaj.*

This document lists every decision that must be fixed **before** we write model code. For each
decision it compares the two most likely options and gives my recommendation, with the evidence.

- Facts come from our own measurements (`analysis/`) or from papers we have read (`docs/03`).
- Where something is a judgement call or unknown, it says so.
- The last column of the summary table is for **your** decision.

**Why freeze now:** if the split, metric or baselines are chosen *after* seeing results, every number
becomes suspect, because we could have picked whatever made the model look good. A WHC reviewer (and the
BTP panel) will ask "was this decided in advance?". This file, committed with a date, is the answer.

**Time check:** today is 2026-12-14, and software is due 2026-12-20. That leaves **6 working days**
(plan in Section H). Every recommendation below is sized to fit that.

---

## Summary of all decisions

| # | Decision | Option A | Option B | **Recommendation** | Your decision |
|---|---|---|---|---|---|
| D0 | Research question / main claim | — | — | see Section 0 | Approved |
| D1 | Dataset | **LMT-184** | LMT-108 | **A** (LMT-69 not needed) | A |
| D2 | Contact condition | **bare finger** | steel tip | **A** | A |
| D3 | Interaction | **sliding** | tapping | **A**; taps = future work | Same as your recommendation |
| D4 | Scope by 12-20 | audio → vib only | **audio, image, audio + image** | **B**, audio first | B, audio first |
| D5 | Split | **unseen materials, 5-fold CV** | seen materials, held-out instance | **A primary + B secondary** | A primary + B secondary |
| D6 | Training pairs | clip-level weak pairs (5 × 5) | frame-level aligned pairs | **both, as a planned ablation** | both, as a planned ablation |
| D7 | Target representation | waveform | **spectral (log-PSD / log-spectrogram)** | **B** | B |
| D8 | Waveform synthesis | **noise shaped by predicted spectrum** | Griffin-Lim / neural vocoder | **A** | A |
| D9 | Audio input | **log-mel + small CNN** | frozen pretrained audio encoder | **A**, B inside the retrieval baseline | A |
| D10 | Image input | **frozen pretrained encoder** | trained / fine-tuned CNN | **A** | A |
| D11 | Model family | **deterministic regressor** | conditional generative model | **A**; B = stretch goal | A; B = stretch goal |
| D12 | Fusion | **late concatenation** | cross-attention / FiLM | **A**, separate models per modality | A, separate models per modality |
| D13 | Baselines | **full set (B0, B1, B2, B4, refs)** | reduced set | **A**, B4 time-boxed | The baselines part I don't get it actually, what are we going to make, please make a more clear document of the baselines first, what are the base results that we are going to mention, and then what is our target, I mean how much do we have to improve those base results(base results are the results from any prior work done in the field), so we have to define those things right? What I am thinking currently is using the Zhan 2023 as base for audio to tactile base paper, and the Cai 2021 or Neshov 2026 for image to tactile base paper, and Song 2026 as audio+image to tactile base paper, so we have to beat their respective results, am I thinking correct? Make sure the document is not soo big, try to write in points that I can understand directly, I currently don't have time to read through a large document, please be precise as well as understandable.|
| D14 | Primary metric | **LSD on PSD (with level)** | ST-SIM / SPQI | **A** + shape-only LSD | **A** + shape-only LSD |
| D15 | Success criteria | — | — | see D15 (numbers given) | Explain me this part also in the new baseline file that you create |
| D16 | Perceptual task | **similarity rating to the real reference (MUSHRA-style)** | forced-choice discrimination | **A main + short B** | **A main + short B** |
| D17 | Stimulus level | equalised RMS | **predicted level kept** | **B** (new evidence) | **B** (new evidence) |
| D18 | Actuator | Tactonic (in the lab) | HapCoil (to buy) | **measure the Tactonic first; decide by 12-18** | **measure the Tactonic first; decide by 12-18** |
| D19 | Code base | keep existing code | **restart on a new branch from `main`** | **B** (your call, as agreed) | **B** |

---

## 0. The research question (D0)

All other decisions follow from this. Proposed wording:

> **Given the contact sound (and a photo) of a surface the model has never seen, can we generate a
> vibrotactile texture signal that people judge as similar to the real recording, and more similar
> than (i) rule-based audio-to-vibration conversion and (ii) retrieving the vibration of the most
> similar known surface? And how much does the image add to the sound?**

This wording deliberately says:

- **"never seen"**: generalisation, not memorisation (D5).
- **"similar … judged by people"**: the human experiment is the main result (CLAUDE.md §7).
- **"more similar than … retrieval"**: retrieval is the baseline a generator must beat to justify
  itself (D13).
- **"how much does the image add"**: the supervisor's audio + image ablation (D4).

It does not claim a sample-accurate waveform. Our data cannot support that claim (`docs/04` §1.4).

---

## A. What data, what condition

### D1 — Which dataset?

Your requirement: **one dataset that has both audio and images**, so that no second dataset is needed
for the image modality.

| | **A. LMT-184** (on disk) | **B. LMT-108** (on disk) |
|---|---|---|
| Audio + vibration + image in one set | **yes**: 3 photos (12 MP) per instance + 70 crops (500 × 500) per instance in the paper's set (64,400) | yes, but the images are webcam 320 × 480, 20 + 20 per *material*, not tied to a recording |
| Materials | **184** (8 classes) | 108 (9 categories) |
| Sliding data per material | 5 × 1 s windows, often overlapping cuts of one recording; 838 distinct vibrations (≥ 3 per material) | ≈ 4.8 s train + test clips; test is cut from train (leaks) |
| Vibration sampling | 3 kHz (band up to 1.5 kHz, enough for 20–1000 Hz) | 10 kHz |
| Sound ↔ vibration | **bare finger: alignable** after a per-instance shift, 81 % of clips (`docs/04`) | material-level pairing only; no re-pairing works (`docs/02`) |
| Contact | bare finger + 6 mm steel tip | 2.75 mm steel tip only |
| Prior work on it | Song 2023 (audio + image → friction) | Ujitoko 2018, Cai 2021, Neshov 2026 (image → vibration) |
| Extra asset | — | 108 × 108 human similarity data (30 subjects) |

**Recommendation: A, LMT-184, for both phases.**

- It meets your one-dataset requirement best: the photos are taken per instance and the crops are
  already prepared.
- It has the most materials. An unseen-material split needs many materials so that every fold still
  covers every class.
- It is the only one of the two where sound and vibration can be paired below the material level.
- LMT-108's leaking split and material-only pairing make it a poor main dataset. Keep it as an
  optional cross-dataset check only if time remains (it won't before 12-20).

**What about LMT-69?** It also has images (magnified smartphone photos, ToH 2017 §3.2) and a test set
that Zhan et al. say is same-stroke. Its advantage over the 184 was pairing, but our 184 bare-finger
data turned out to be alignable (`docs/04` §1.2). It has fewer materials (69) and is not downloaded
(6.9 GB) or verified. **Recommendation: do not use it before 12-20.** It is a possible addition for the
WHC paper only, to compare directly with Zhan.

### D2 — Bare finger or steel tip?

| | **A. Bare finger** (`accelDFT`, `sound`) | **B. Steel tip** (`*SteelTooltip`) |
|---|---|---|
| Sound ↔ vibration alignment | **743 / 920 coupled** at the per-instance lag | **none** (chance level, `docs/04`) |
| Distinct vibrations | 838 | 770 |
| Default channel of the database | yes | no |
| Relation to the experiment | participants feel the actuator with a finger | tool-mediated texture, as in most rendering work (Culbertson 2014) |

**Recommendation: A, bare finger.**

- It is the only condition where frame-level supervision is possible (D6).
- It is the database's default.
- Steel tip could be a second condition later (clip-level only). Not before 12-20.

### D3 — Sliding or tapping?

| | **A. Sliding** | **B. Tapping** |
|---|---|---|
| Distinct examples | 838 bare-finger clips (many overlap) | **184** (one tap per material, copied into all 5 instances) |
| Training examples per fold (unseen split) | ≈ 640 clips from ≈ 147 materials | ≈ 147 taps, one per material |
| Alignment | per-instance lag (`docs/04`) | onset-aligned, ≈ 43–45 ms ± jitter |
| What it tests | texture (roughness, fineness) | hardness / impact |

**Recommendation: A, sliding only.**

- With one tap per material, a learned tap model would have about 147 training examples per fold,
  far too few.
- Taps are future work. If they are included at all, include them as a retrieval/baseline-only
  comparison.

### D4 — Scope by 2026-12-20

| | A. Audio → vibration only | **B. Audio, image, audio + image** |
|---|---|---|
| Matches the supervisor's plan | phase 1 only | phases 1 + 2 |
| Extra work | — | ≈ 1 day (frozen image encoder, D10) |
| Paper value | a benchmark | benchmark + **modality ablation**, the novel part (`docs/03` §5, `docs/04` §1.5) |

**Recommendation: B, built in the order audio → image → audio + image.**

The image branch is cheap if the encoder is frozen. The ablation is the most novel part of the paper.
If time runs out, the audio-only results are still complete on their own.

---

## B. How the data is used

### D5 — Split

This was explained in full in `docs/04` §2.

| | **A. Unseen materials** | **B. Seen materials** |
|---|---|---|
| Test | all instances of materials **not** in training | a held-out distinct instance of every material |
| Question answered | generate for a **new** surface | generate another vibration for a known surface |
| Risk | harder; numbers look worse | duplicates leak unless removed; reduces to "recognise the material + look up its spectrum" |
| Used by | Ujitoko 2018 / Cai 2021 (partly), retrieval literature | Zhan 2024, Song 2023 (both random 8:1:1, which leaks) |

**Recommendation: A as the primary result, B as the secondary.**

How A works:

- Material-grouped **5-fold cross-validation**, stratified by class (C1–C8).
- Brass and bronze (C7_S3_M02/M03, shared recordings) go in the same fold.
- Within each training fold, 15 % of the training materials are held out for early stopping.
- Folds are saved to `splits/` with a fixed seed.
- We report mean ± SD over folds.

How B works:

- One distinct instance per material is the test.
- Its whole copy group is removed from training.
- B shows the in-distribution upper bound. **The gap between A and B is itself a result.**

**For the perceptual experiment**, we use **out-of-fold predictions**. With 5-fold CV, every material
is "unseen" for exactly one of the five models. So any material can be used in the experiment, played
through the model that never saw it. We do not need a separate experiment split.

### D6 — Training pairs and deduplication

| | A. Clip-level weak pairs | B. Frame-level aligned pairs |
|---|---|---|
| Pairs | every (sound, vibration) of the same material, distinct only: up to 5 × 5 per material | the stored pair, after undoing the per-instance lag (`out/coupled_184.csv`) |
| Amount | ≈ 640 vibrations × ≈ 4 sounds each, per fold | ≈ 600 aligned clips per fold, 0.64–0.96 s each |
| Target | one spectrum per clip | a spectrum per frame (time-varying) |
| Uses | all data | 81 % of bare-finger clips |
| What it can learn | the average texture of the material | also how the texture changes over the stroke |

**Recommendation: build both. Run them as a planned ablation, and pick the main model by a rule fixed
now:**

> The main model is the one with the lower mean **validation** LSD (D14) over the 5 folds. Test folds
> are never used for this choice.

Deduplication, for both options and both splits:

- One representative per copy group (max |NCC| ≥ 0.97, including sign-flipped copies).
- Copies are removed within each split; a copy of a test recording is never in training.

Both decisions are fixed now so they cannot be tuned later.

### D7 — Target representation

| | A. Waveform | **B. Spectral** |
|---|---|---|
| What the model outputs | 3,000 samples per second | log-PSD (clip level) or log-spectrogram (frame level), 20–1000 Hz |
| Needs phase alignment | **yes**; we do not have it (median coherence 0.28 even when aligned) | no; the magnitude spectrum does not change with a time shift |
| Known failure | L2 on unaligned targets → output ≈ 0 (old code, PCC ≈ 0.2) | — |
| Perceptual relevance | phase of a texture is not felt | energy in RA/PC bands is what the skin senses |

**Recommendation: B.** Reasoning in `docs/04` §3.

### D8 — From predicted spectrum to playable waveform

| | **A. Noise shaped by the predicted spectrum** | B. Griffin-Lim or a neural vocoder |
|---|---|---|
| How | white noise → filter with the predicted magnitude; frame-level: STFT of noise × predicted magnitude, overlap-add | iteratively estimate a phase consistent with the magnitude; or train a vocoder |
| Training | none | none (GL) or a separate model (vocoder) |
| Precedent | Culbertson et al. 2014 (AR-filtered noise) | Zhan 2024 (inverse-Mel + Griffin-Lim) |
| Risk | none known for noise-like textures | GL artefacts; a vocoder needs more data than we have |

**Recommendation: A.**

- It is deterministic given a seed and has no extra model.
- It is the standard for textures.
- B4 (the Zhan re-implementation) keeps Griffin-Lim, as in their paper.
- The same synthesis is applied to B1, B2 (optional) and our model, so differences come from the
  predicted spectra, not from the synthesis.

---

## C. Model inputs and model

### D9 — Audio input

| | **A. Log-mel spectrogram + small CNN, trained from scratch** | B. Frozen pretrained audio encoder (e.g. PANNs CNN14, BEATs, CLAP) + small head |
|---|---|---|
| Time resolution | chosen by us (e.g. 10 ms hop), matches frame-level targets | fixed by the encoder, often coarser |
| Training data | only ours (≈ 147 materials per fold); overfitting risk | general-purpose sounds; may generalise better to unseen materials |
| Domain | our 16 kHz contact sounds | everyday sounds; contact scraping is a small part |
| Explainability for the panel | high | lower |

**Facts that shape this choice:**

- The 184 microphone is specified for **10 Hz–7.5 kHz** (ToH 2020 p. 407–408). So resampling to
  **16 kHz** (Nyquist 8 kHz) keeps all the information and cuts the input size by about 3×.
- The sound level predicts the vibration level only weakly: r = 0.42 across materials (computed today).
  The model must learn more than loudness.

**Recommendation: A for our model, B inside the retrieval baseline B2.**

- A is the main input: 16 kHz, 64 mel bands, 10 ms hop.
- If B2 (pretrained-embedding retrieval) clearly beats our model on validation, that is a signal to
  try B as our model's input too. It would be a one-line change in a config.

### D10 — Image input

| | **A. Frozen pretrained encoder** (e.g. DINOv2 ViT-S/14 or ResNet-50) | B. Train or fine-tune a CNN |
|---|---|---|
| Data needed | none | ≈ 147 materials per fold: far too few for training from scratch; fine-tuning risks memorising materials |
| Cost | one forward pass per crop, cached once | GPU training per fold |
| Precedent | standard for small datasets | Ujitoko 2018, Cai 2021 trained GANs on 108 materials with a seen-class split |

**Recommendation: A, frozen.**

- Input: crops from the paper's set (`TexTUM_Adjusted_64400`, 70 crops per instance).
- At training time, sample a random crop as augmentation; at test time, average the embeddings of
  all 70 crops of the instance.
- Cache the embeddings to disk once, so image experiments cost almost nothing.
- Which pretrained encoder: pick one on validation folds in a short pilot, and fix it before the test
  folds are touched.

### D11 — Model family

| | **A. Deterministic regressor** (CNN / MLP → spectrum) | B. Conditional generative model (cVAE / GAN / diffusion over spectrograms) |
|---|---|---|
| Output | the mean spectrum given the input | a sample from the distribution of spectra |
| Training time on a 6 GB laptop GPU | minutes per fold | hours; needs tuning |
| Risk before 12-20 | low | high |
| What it misses | stroke-to-stroke variation (the 5 instances differ) | — |

**Recommendation: A.** B is a stretch goal for the WHC version, only if A is finished and evaluated.
Spectrum-shaped noise (D8) already adds natural randomness to every playback.

### D12 — Fusion of audio and image

| | **A. Late concatenation** of the audio and image embeddings → shared decoder | B. Cross-attention or FiLM (the image modulates the audio decoder) |
|---|---|---|
| Parameters | few | more |
| Interpretability | high | medium |
| Precedent | Song 2023 used a transformer fusion for friction | — |

**Recommendation: A, plus modality dropout.**

For the ablation, train **three separate models** (audio-only, image-only, audio + image) with the
same decoder, per fold. Separate models make the comparison fair: each has the same training budget.

---

## D. Evaluation

### D13 — Baselines

| ID | Baseline | On unseen materials | Effort | In A (full) | In B (reduced) |
|---|---|---|---|---|---|
| B0 | Rule-based audio → vibration conversion (Sound2Hap §4.2: frequency shift / envelope on carrier) | works | ½ day | ✓ | ✓ |
| B1 | **Global mean**: the average log-PSD of all *training* materials, played as noise | works | 1 h | ✓ | ✓ |
| B2 | **Retrieval**: nearest training recording by audio embedding (and, for the image ablation, by image embedding); output its real vibration | works; strong | ½ day | ✓ | ✓ |
| B3 | Simple spectral regression (MLP on hand-crafted audio features) | works | ½ day | becomes our model's simplest variant | — |
| B4 | Zhan et al. 2024 re-implementation (Residual U-Net, log-Mel, L2, Griffin-Lim) | works | 1–2 days | ✓ (time-boxed to 1 day) | — |
| Ref | Real–real ceiling and wrong-material floor | — | done today | ✓ | ✓ |

**Recommendation: A, the full set, with B4 time-boxed to 1 day.**

- B4 is the only published audio → texture-vibration model. Without it, a reviewer will ask "how do you
  compare with Zhan?". If it does not train within the time box, report that honestly.
- B1 is not the "material mean": on unseen materials the material mean is unknown. It is the
  training-set mean.

### D14 — Primary objective metric

**Measured today** (`analysis/step2_baseline/reference_bounds_184.py`; bare-finger sliding, 920
recordings; 20–1000 Hz; Welch PSD). Values are median [IQR]:

| Reference | LSD raw (level included) | LSD shape only (level removed) |
|---|---|---|
| Ceiling: another *distinct* recording of the same material | **2.90 dB** [2.19, 4.39] | **2.19 dB** [1.77, 2.79] |
| B1, global mean of the other materials | 6.11 dB [4.14, 9.03] | 2.73 dB [2.02, 3.45] |
| Floor: a recording of a random other material | **8.19 dB** [5.49, 12.39] | **3.88 dB** [3.03, 4.98] |

What this shows:

1. **With level included, there is a wide range to work in.** Floor 8.2 dB, ceiling 2.9 dB. The
   global mean closes only 39 % of that gap.
2. **On spectral shape alone, the range is narrow.** Floor 3.9 dB, ceiling 2.2 dB. The global mean
   already closes 68 %. So the bare-finger vibration spectra of different materials have similar
   *shapes*, and much of the material information is in the **level**.
3. Level check: **91 % of the variance in vibration level is between materials** (between-material SD
   7.3 dB, within 2.3 dB; material means span 37.6 dB). So level is a material property, not noise from
   the operator.

| | **A. LSD on the PSD, level included** (+ shape-only LSD as a second number) | B. ST-SIM / SPQI (`vibromaf`) |
|---|---|---|
| Needs alignment | no | yes (compares time-frequency patterns of aligned signals) |
| Range on our data | measured above | unknown |
| Familiar to WHC reviewers | LSD is standard in audio | ST-SIM is from the haptic-codec literature (TUM) |

**Recommendation: A as the primary metric.** Report both LSD variants and the normalised score:

> **closed gap = (floor − model) / (floor − ceiling)**, where 0 = as bad as a wrong material and 1 = as
> good as another real recording of the same material.

Secondary metrics (frozen, from `docs/03` §7.3):

- RA (5–50 Hz) and PC (40–1000 Hz) band-energy error;
- spectral-centroid error;
- RMS level error;
- material retrieval accuracy (top-1 / top-5 among the test materials);
- ST-SIM/SPQI on the aligned subset only.

*Caveat:* the RA band (5–50 Hz) sits partly below our 20 Hz high-pass and near the 1 s clip's
resolution, so RA numbers will be noisy. We report them but do not draw conclusions from them alone.

### D15 — Success criteria (the benchmark to beat)

Fixed now, before any model exists:

| ID | Criterion | Test |
|---|---|---|
| S1 (primary) | Our audio model has a lower raw LSD than **every** baseline (B0, B1, B2, B4) on unseen materials | paired Wilcoxon signed-rank over test materials, pooled over the 5 folds; Holm-corrected; α = 0.05 |
| S2 | Our model closes **≥ 60 %** of the floor–ceiling gap on raw LSD | B1 is at 39 %, so 60 % means clearly better than "average texture". This number is a judgement, set before seeing results. |
| S3 (modality) | Audio + image vs audio-only: report the LSD difference and its 95 % CI over materials | "the image helps" only if the CI excludes 0. A null result is reported as a result, not hidden. |
| S4 (perceptual) | In the similarity task, our model scores higher than B0 and B2 | Friedman, then Wilcoxon with Holm; effect size dz ≥ 0.7 |
| S5 (perceptual, optional) | Discrimination real vs ours: accuracy within 50 ± 10 % | TOST equivalence test, not "not significant" |

If S1 fails against B2 (retrieval), that is still a publishable finding ("retrieval is as good as
generation for this data"). But then the paper's claim changes, and we must say so.

**Statistics rules (frozen):**

- the unit of analysis is the **material**;
- no test-fold peeking: all tuning on validation folds;
- one seed per fold for the main table, three seeds for the final model to show stability.

---

## E. Perceptual experiment

### D16 — Task design

| | **A. Similarity rating against the real reference** (MUSHRA-style: the real vibration is the reference; several test stimuli rated 0–100, including a hidden copy of the reference and a low anchor) | B. Forced-choice discrimination (ABX or 3-interval oddity: "which one is different?") |
|---|---|---|
| Measures | how close each condition is, on a graded scale | whether ours can be told apart from real |
| Conditions per trial | all at once: real (hidden), ours, B2, B0, B4, anchor (wrong material) | two at a time |
| Built-in checks | hidden reference should score ≈ 100, anchor low; participants who fail are excluded by a rule fixed in advance | chance level 50 % or 33 % |
| Time per participant | ≈ 25 min for 10 materials | many trials needed for equivalence |

**Recommendation: A as the main task, plus a short B block (ours vs real only).**

- It answers the project goal ("does it match the ground truth?") directly, with effect sizes for every
  condition.
- Our two "audio" parts from `docs/03` §7.4 are optional: P1 (audio–vibration match) and P4
  (identification).

Fixed details:

- **10 test materials**, chosen to span the 8 classes and the level range, each played through its
  out-of-fold model (D5).
- **Stimuli:** 1 s with 50 ms fades. That is the length of the real recordings.
- **Participants:** **N = 20.**
  - With N = 20, a within-subject comparison has 80 % power only for large effects (dz ≈ 0.66 at
    α = 0.05; dz = 0.7 gives 84 %).
  - For dz = 0.5 we would need about 34 people. So S4 is stated for dz ≥ 0.7, and per-condition
    averages over the 10 materials make each participant's score more reliable.
- **Headphones** with pink noise mask the actuator's sound.
- **Passive touch**: the finger rests on the actuator. This differs from the active stroke of the
  recording, so it is a known limitation to state in the paper.
- **Ethics approval and the timing** (Dec 20 – Jan 5 includes holidays; recruiting may be hard):
  **confirm with Dr. Bharadwaj this week.**

### D17 — Stimulus level

| | A. Equalised RMS (all stimuli at the same intensity) | **B. Predicted level kept** (relative levels preserved, one global scale to fit the actuator) |
|---|---|---|
| What participants judge | spectral shape only | shape + intensity |
| Effect on the task | the floor and ceiling are close on shape (D14), so even a wrong material may feel similar → the experiment may not separate the conditions | uses the dimension where materials differ most |
| Fairness | equal for all conditions | equal for all conditions; level error becomes part of the result |

**Recommendation: B.** This changed from `docs/03`, where I had leaned towards equalising. The
measurements in D14 show that level carries most of the material information:

- 91 % of the level variance is between materials;
- the shape-only floor and ceiling are only 1.7 dB apart.

If we equalise, the task loses most of its power to separate good from bad conditions.

- A global gain maps the loudest test stimulus to the actuator's maximum clean output.
- All stimuli, real ones included, get identical processing (EQ, band-limit, gain).

### D18 — Actuator

| | A. Tactonic (in the lab) | B. HapCoil (to be bought) |
|---|---|---|
| Available now | yes | no (purchase + delivery time) |
| Specs | **unknown to us**; must be measured or read from its datasheet | wideband voice-coil; check the datasheet for 20–1000 Hz output |
| Risk | may not cover 20–1000 Hz cleanly | may arrive after Dec 20 |

**Recommendation:**

1. Get the Tactonic's datasheet, or measure its frequency response with an accelerometer on its
   surface, by **12-17**.
2. If, after equalisation, it reproduces 20–1000 Hz without audible distortion at the needed level,
   use it.
3. If not, ask for the HapCoil immediately.

Requirements either way:

- the playback chain (audio interface → amplifier → actuator) is calibrated once;
- a fixed EQ filter is computed from the measured response;
- the code takes the actuator's sample rate, band and EQ from a config file (CLAUDE.md §2), so the
  choice does not block software.

---

## F. Engineering

### D19 — Keep the existing code or restart?

| | A. Keep and fix the existing branches | **B. Restart: new branch from `main`, small clean package** |
|---|---|---|
| Formulation | waveform losses (Sound2Hap port, EnCodec), unsuitable for our data (D7) | spectral, built around the frozen decisions here |
| Known state | "nothing working well" (your assessment), PCC ≈ 0.23 | — |
| Reuse | everything, including its unverified assumptions | only utilities we test (e.g. `.mat` loading, DFT321) |
| Risk | hidden bugs and leaks (old splits were by window) | 1 day of set-up |

**Recommendation: B.** This is your decision, as agreed in CLAUDE.md.

Engineering defaults (not decisions, just how I will write it unless you object):

- PyTorch; YAML configs; fixed seeds;
- every run logs its config, git hash and split file;
- metrics in one module shared by all baselines and models;
- results as CSV per fold;
- tests for the data loader (deduplication, no material in two folds).

---

## G. What I need from you (and from the supervisor)

1. **Fill in the "Your decision" column.** Where you agree, just write ✓.
2. **With Dr. Bharadwaj:**
   - D0 wording;
   - D4 scope;
   - D16 participant count and ethics approval;
   - experiment dates over the holidays;
   - D18 actuator (datasheet, or permission to buy the HapCoil).
3. **Then I freeze this document:**
   - mark it "FROZEN 2026-12-xx";
   - write `splits/` and the metric module;
   - we start coding.

## H. Software plan (amended 2026-12-16: target 12-23)

| Date | Work | Output |
|---|---|---|
| 12-17 | New code skeleton; split files; data loader (dedup + aligned list); metric module; unit tests; reference bounds per fold | `splits/`, tests pass |
| 12-18 | B0, B1, B2 (audio / image / audio + image retrieval); cache pretrained embeddings | baseline table v1 |
| 12-19 | Our audio model: clip-level and frame-level (D6 ablation) | audio results on 5 folds |
| 12-20 | B4 (Zhan re-implementation) | prior-work row, audio |
| 12-21 | Our image and audio + image models; B5 (Cai re-run) | full ablation table |
| 12-22 | Experiment software: actuator EQ, calibration, trial randomiser, rating UI, logging; out-of-fold stimuli | pilot run on ourselves |
| 12-23 | Buffer; final numbers with 3 seeds; code clean-up | software complete |

- In parallel (Parth / teammate): Tactonic datasheet or frequency-response measurement; ethics approval and participant recruitment.
- Quality first: if a step needs more time, the plan moves, not the standard. If B4 or B5 cannot be made to train properly, we report exactly what was tried.

Original plan (superseded by the table above, kept for the record):

| Date | Work | Output |
|---|---|---|
| 12-15 | Freeze decisions; split files; data loader (dedup + aligned list); metric module; reference bounds (done today) | `splits/`, tests pass |
| 12-16 | B0, B1, B2 (audio and image retrieval); cache image embeddings | baseline table v1 |
| 12-17 | Our audio model: clip-level and frame-level (D6 ablation); actuator measured | audio results on 5 folds |
| 12-18 | B4 (Zhan), time-boxed; image-only and audio + image models | full ablation table |
| 12-19 | Experiment software: EQ, calibration, trial randomiser, rating UI, logging; out-of-fold stimuli for the 10 materials | pilot run on ourselves |
| 12-20 | Buffer; final numbers with 3 seeds; code clean-up | software complete |

---

## Sources and scripts

- Measurements:
  - `analysis/step2_alignment/` (alignment and pairing; `docs/04`);
  - `analysis/step2_baseline/reference_bounds_184.py`: ceiling, floor and B1 (output
    `out/reference_bounds_184.csv`), plus the level-variance and sound-level correlation numbers used
    in D9, D14 and D17; ≈ 2 min.
- Papers (details and DOIs in `docs/03`):
  - Strese et al., IEEE ToH 2020 (LMT-184) and IEEE ToH 2017 (LMT-69);
  - Zhan et al., IEEE TIM 2024;
  - Song et al., IEEE TIM 2023;
  - Culbertson et al., IEEE ToH 2014;
  - Ujitoko & Ban, EuroHaptics 2018;
  - Cai et al., IEEE RA-L 2021;
  - Li & Seifi, CHI 2026 (Sound2Hap).

---

## Amendment A1 — 2026-12-16: secondary split (D5 B) needs a new decision

- **Found on Day 1:** many instances are overlapping windows of one recording (`docs/01`, correction box).
  Holding out an "instance" therefore leaks, because the neighbouring training windows contain half of
  the test signal.
- **Primary split (D5 A, unseen materials): not affected.** Whole materials are held out.
- **Options for the secondary split:**
  - **(a) Drop it.** Report the unseen-material result only.
  - **(b) Leak-free version** (implemented: `splits/seen_material_heldout_piece.json`).
    - Only the **53 materials** that have ≥ 2 pieces sharing no vibration *and* no sound samples are tested.
    - One piece per material is held out; everything else is training data.
    - No separate validation set: hyperparameters come from the primary protocol.
- **Recommendation: (b).** It keeps the in-distribution vs unseen comparison, and it is leak-free.
  Caveat: the 53 materials are not a random sample (they are the ones recorded in several pieces).
- **Decision (Parth, 2026-12-16): (b).** The secondary split is the leak-free held-out piece on 53 materials
  (`splits/seen_material_heldout_piece.json`). Results on it are labelled "seen materials, 53 of 184".
