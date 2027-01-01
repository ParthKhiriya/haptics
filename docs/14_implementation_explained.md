# 14 — The implementation, explained from the ground up

*Written 2026-12-18 for Parth and the teammate, to prepare for the meeting with Dr. Bharadwaj.*
*Covers everything after the dataset study (Step 1): the metrics, every coding step from Day 1 to the post-hoc round,
the reasons behind each choice, the outcomes, and a long list of questions the panel may ask, with answers.*
*Updated 2027-01-01 for the evaluation on 6 January: rounds 2 and 3 (C10, C11), where we stand (C12), questions Q68–Q85. Answers that
changed carry a line starting with "Update".*

This document is deliberately long and written in full sentences. It does not explain code line by line. It explains
**what each part does, why we chose it, what the alternatives were, and what came out**, so that you can defend every
decision at the conceptual level. Where a number appears, it comes from the result files in `results/`; the shorter
step notes (docs/05 to docs/13) are the sources, and this document ties them together.

---

## Contents

- Part A — The problem as an engineering task
- Part B — How we measure success: the metrics, the scale, the statistics, the targets
- Part C — Step by step: what we did, why, and what came out
  - C0. Before coding: freezing the decisions
  - C1. Day 1: the data pipeline, deduplication, the splits, the reference scale
  - C2. Turning a spectrum into a vibration: shaped noise
  - C3. Day 2: the simple baselines (B0, B1, B2)
  - C4. Day 2b: the neighbour-average baseline B3
  - C5. Day 3: our audio model (M0, M1, M1b, M2)
  - C6. Day 4: re-implementing Zhan et al. 2024 (B4)
  - C7. Day 5: image-only and audio + image models (I0, I1, AI1)
  - C8. Day 5b: re-implementing Cai et al. 2021 (B5) and the main table
  - C9. The post-hoc improvement round (P1–P5)
  - C10. Round 2: the metrics and splits of the prior papers, time-varying strength, the steel tip
  - C11. Round 3: playing the sound, the kernel model, the final exam
  - C12. Where we stand and what comes next
- Part D — Questions the supervisor or panel may ask, with answers (Q1–Q85)
- Part E — Glossary

---

# Part A — The problem as an engineering task

## A1. What we are trying to do, in one paragraph

A person slides a bare finger over a surface (wood, metal, fabric, stone, and so on). Two things are recorded at the
same time: the **sound** of the contact, with a microphone, and the **vibration** of the finger, with an accelerometer.
We want a model that **hears the sound (and, in the second phase, sees a photo of the surface) and produces the
vibration** a finger would feel on that surface. Then people will feel the generated vibration on an actuator and judge
whether it feels like the real one. The ML part produces the vibration; the perceptual experiment decides whether it
is any good for humans.

## A2. Why this is harder than it sounds

Three facts about the data, all found in Step 1 and Step 2, shaped every later decision:

1. **The sound and the vibration are not sample-synchronised.** There is a time offset between the two files that
   depends on the instance number (about 43 + 160·(n − 3) ms for instance n). After undoing it, 769 of 920 bare-finger
   clips show coupling, but the coupling is weak: the median coherence is only 0.28. In plain words, even when aligned,
   the sound tells you roughly **which frequencies** vibrate and **how strongly**, but not the exact wiggle of the
   waveform at each millisecond.
2. **There is very little data.** 184 materials, 5 one-second clips each, and many of those 5 clips are overlapping
   cut-outs of one recording, sometimes sign-flipped copies. After removing copies there are 838 distinct vibration
   clips. When we hold out materials for testing, a model trains on about 125 materials per fold. That is tiny by deep
   learning standards.
3. **The test must be on new materials.** A model that only works on materials it has already heard is not useful
   (you could just look up the recording). So the honest test is: train on some materials, test on materials the
   model has never seen.

## A3. The consequence: we predict a spectrum, not a waveform

Because of fact 1, asking a model to output the exact waveform (3,000 numbers per second) is asking for something the
data cannot teach. If you train a network with a squared error on waveforms whose phase is effectively random relative
to the input, the best it can do is output the average waveform, which is close to zero. That is exactly what happened
to the old code in this repository (a correlation of about 0.23).

So we predict the **power spectrum** of the vibration: how much energy there is at each frequency between 20 and
1000 Hz. A spectrum does not change if you shift the signal in time, so the missing synchronisation does not matter.
The spectrum is also what the skin is sensitive to: vibrotactile receptors respond to energy in frequency bands (the
Pacinian channel peaks around 250 Hz), not to the phase of a random texture signal. To play the prediction, we generate
random noise whose spectrum matches the predicted one (Part C2). This is the same idea as the classic texture-rendering
work of Culbertson et al. (IEEE ToH 2014), where textures are played as filtered noise. (Since round 3 the final model filters
the recorded sound instead of noise; the prediction is still a spectrum. See C11.)

This one decision (decision D7, "spectral target") explains most of what follows: the metric is spectral (LSD), the
model outputs spectra, and the baselines are compared as spectra.

---

# Part B — How we measure success

Before any model existed, we fixed **how we would judge** every method: the metric, the reference scale, the way to
average, the statistical tests, and the targets. This section explains each one. It comes first because every result
later is expressed in these terms.

## B1. What exactly is compared

Every method, whatever it is internally, must produce a **waveform at 3 kHz, 1 second long** (3,000 samples), because
that is what will be played on the actuator. For a fair comparison, every metric is computed **on that waveform**, as it
would be played, against the real recorded vibration of the test recording. This matters: a method cannot look good by
reporting an internal representation that is then damaged when turned into sound. For example, Zhan's method (B4)
predicts a mel spectrogram and needs Griffin-Lim phase reconstruction to become a waveform; we score it after that step,
just as it would be felt.

The comparison band is **20–1000 Hz**:
- Below about 20 Hz, a 1-second clip has very little frequency resolution, and the accelerometer data contain slow
  drift and hand motion, not texture.
- Above about 1000 Hz, human vibrotactile sensitivity falls off strongly, and typical voice-coil actuators do not
  reproduce it well. The commonly quoted vibrotactile range is about 20–1000 Hz, which is also in our CLAUDE.md rules.
- The data are sampled at 3 kHz, so the highest representable frequency is 1500 Hz; 1000 Hz is safely inside.

## B2. How the spectrum is estimated: Welch's method

The spectrum of a signal is estimated with **Welch's method**, the standard way to estimate a power spectral density
(PSD) from a noisy signal:
1. Cut the 1-second signal into overlapping windows of 256 samples (85 ms), each overlapping the next by half.
   One second gives about 22 windows.
2. Multiply each window by a Hann window (a smooth bell shape, which reduces spectral leakage) and compute its FFT.
3. Average the squared magnitudes over all windows.

Why average? The spectrum of one short window of a random signal is very noisy (each frequency bin fluctuates a lot).
Averaging 22 of them reduces that noise. The price is frequency resolution: 256 samples at 3 kHz give bins 11.7 Hz
apart. Between 20 and 1000 Hz that is **84 frequency bins**. So every spectrum in this project, real or predicted,
is a vector of **84 numbers**, in decibels.

Why these settings (256 samples, 50 % overlap, Hann)? They are the common default. They balance frequency resolution
(11.7 Hz is fine enough to see texture peaks) against estimation noise (about 22 averaged windows). They were fixed in
the metric module before any model was trained and never changed.

Why decibels? Vibration energies of different materials span more than a factor of 1000 (material means span 37.6 dB).
On a linear scale, a few strong materials would dominate any error. Human perception of intensity is roughly
logarithmic too. So all spectra are compared as 10·log10(power), in dB.

## B3. The primary metric: log-spectral distance (LSD), "raw"

Given the predicted spectrum (84 dB values) and the real one (84 dB values), take the difference at each frequency,
square it, average over the 84 bins, and take the square root:

  LSD_raw = sqrt( mean over f of ( P_gen(f) − P_real(f) )² ), with P in dB.

So LSD is the **root-mean-square difference between two spectra, in dB**. It is 0 if the spectra are identical. An LSD
of 4 dB means that, on a typical frequency, the generated spectrum is about 4 dB too strong or too weak. Lower is better.

"Raw" means nothing is removed: if the generated vibration has the right shape but is 5 dB too weak everywhere, raw LSD
is 5 dB. Raw LSD therefore measures **both** the overall strength of the vibration (its level) and its spectral shape.

Why LSD and not something else? Four reasons:
1. It does not need time alignment (it only compares spectra), which we do not have.
2. It is the standard spectral distance in audio and speech (bandwidth extension, vocoders), so reviewers know it.
3. It is in dB, which matches perception better than linear errors.
4. It is simple and transparent: anyone can recompute it from the waveforms.

## B4. The second number: LSD "shape"

LSD_shape is the same computation after subtracting the **average dB difference** across the 84 bins. In other words,
we first slide the generated spectrum up or down so that, on average, it sits at the same level as the real one, and
then measure what is left. It ignores the overall strength and measures only **which frequencies are relatively strong
or weak**.

Why report both? Because of a key measurement from Step 2: **91 % of the variance of the vibration level is between
materials**. Level is not random noise from the operator; it is a property of the material. A rough stone vibrates far
more strongly than smooth glass. So the level carries most of the material information, and raw LSD (with level) is the
primary metric. But shape LSD tells us separately whether a method gets the spectral pattern right. Several results
later only make sense with both numbers: for example, retrieval gets level fairly right but shape badly wrong.

## B5. Secondary metrics

These were also frozen in advance. They are reported for diagnosis, not used to declare a winner:
- **Level error** (`rms_err_db`): the absolute difference in total energy in 20–1000 Hz, in dB. Its signed version
  (generated minus real) is the **level bias**: negative means the method generates vibrations that are too weak on
  average.
- **RA band error** (5–50 Hz) and **PC band error** (40–1000 Hz): energy differences in the bands of two types of skin
  receptors (Meissner / rapidly adapting, and Pacinian). The RA band is noisy here: on our 11.7 Hz grid it has only 4
  bins, and part of it is below our 20 Hz limit. So it is reported, but we draw no conclusions from it alone.
- **Spectral centroid error**: the difference in the "centre of mass" frequency of the spectrum, in Hz. A rough
  indicator of whether the vibration feels "higher" or "lower".
- **Top-5 material retrieval**: given the generated vibration, how often the true material is among the 5 closest real
  materials. It asks whether the output is material-specific.

## B6. The scale: floor, ceiling, closed gap, and the oracle

An LSD of 4.3 dB means nothing on its own. Is that good? We need two reference points measured on the same data.

- **Ceiling (best realistic)**: compare a real recording with **another real recording of the same material**. Two real
  strokes on the same material are never identical (different speed, pressure, spot), so even a perfect "copy the
  material" method cannot beat this. Value: **3.99 dB raw, 2.60 dB shape** (mean over materials).
  - Important detail (Day 1 amendment): because many instances are overlapping cut-outs of one recording, a naive
    ceiling would sometimes compare a window with half of itself and look too good. We only compare with same-material
    recordings that **share no vibration samples**. 10 recordings had no such partner and are left out of the ceiling.
- **Floor (no information)**: compare a real recording with a real recording of a **random other material**. This is
  what you get if you know nothing about the surface. Value: **9.28 dB raw, 4.06 dB shape**.

The **closed gap** puts any method on this scale:

  closed gap = (floor − method) / (floor − ceiling).

0 % means as bad as a wrong material; 100 % means as good as another real recording. For example our audio model, at
4.34 dB raw: (9.28 − 4.34) / (9.28 − 3.99) = 93 %.

**Why the closed gap can exceed 100 %, and why 93 % does not mean "almost real".** LSD is a squared error. For a squared
error, the best possible single guess is the **average** of all possible answers. A real recording is one random draw
around the material's average spectrum; another real recording is another random draw. Comparing two draws counts the
random deviation of **both**. Comparing the average with one draw counts only one deviation. So a method that outputs a
smooth average spectrum can beat the ceiling. We measured this directly after Day 3 (labelled post hoc because it was
found after seeing results): the **exact material mean** spectrum (computed from the other recordings of the test
material, which no real method could know) scores **3.72 dB raw, 2.45 shape**, better than the ceiling. We call it the
**oracle material mean**. For averaging methods, the fair scale is from the global mean (B1) to the oracle: on that scale
our audio model closes 80 % of the gap, not 93 %.

This is one of the most important conceptual points to defend: **LSD rewards averaged spectra; it cannot tell whether a
vibration feels natural over time**. That is why the human experiment is the main result, and why the time-variation
check in the post-hoc round (P5) matters.

## B7. How numbers are averaged (the aggregation rule)

The rule, frozen on Day 1:
1. Compute the metric for every **distinct** test recording (one per vibration copy group, so a sign-flipped copy is not
   counted twice).
2. Average **per material**.
3. Average **over materials**. With 5-fold cross-validation, every material is tested exactly once, so the final
   number is the mean over all 184 materials. We also report the median, the interquartile range, and the standard
   deviation of the five fold means.

Why per material first? Materials have different numbers of distinct recordings (3 to 5). Without this step, materials
with more recordings would count more. The research question is about **materials** ("a surface the model has never
seen"), so each material should count once. This also makes the material the **unit of analysis** for statistics:
recordings of the same material are not independent of each other, so treating them as independent samples would
exaggerate the significance.

## B8. The statistics

**Paired comparison over materials.** To compare method A with method B, we have, for every one of the 184 materials,
A's error and B's error on the same material. We look at the 184 differences. Pairing removes the large variation
between materials (some materials are hard for every method) and asks only "on the same material, which is better?".

**Wilcoxon signed-rank test (two-sided).** Instead of assuming the differences are normally distributed (as a paired
t-test does), it ranks their absolute sizes and checks whether positive and negative differences are balanced. Why
non-parametric? The per-material errors are skewed: a few materials have very large errors (tar is around 20 dB for
the audio model). A t-test would be driven by those few outliers. Wilcoxon is robust to them.

**Holm correction.** When you run several tests (for S1, our model against five baselines), the chance that at least one
is "significant" by luck grows. Holm–Bonferroni fixes this: sort the p-values, multiply the smallest by the number of
tests, the next by one less, and so on (keeping them in order). It is always at least as powerful as plain Bonferroni and
makes no assumptions about the dependence between tests. Corrected p-values are written p_holm.

**Effect size: rank-biserial correlation r.** A p-value says whether a difference is likely real, not whether it is
large. The rank-biserial r goes from −1 to +1: it is the share of the rank weight on the "A better" side minus the share
on the "B better" side. In our tables, negative r means the first method has the lower error. |r| ≈ 0.1 is small,
0.3 moderate, 0.5 large.

**Paired bootstrap confidence interval (for S3).** For the image question we wanted an estimate of **how much** the image
helps, with uncertainty. We take the 184 per-material differences (audio + image minus audio only), resample materials
with replacement 10,000 times, compute the mean each time, and take the 2.5th and 97.5th percentiles. That gives a 95 %
interval for the mean improvement. If the whole interval is below 0, the image helps.

**No test-fold peeking.** Every choice (hyperparameters, which variant, which encoder, how long to train) was made on
**validation materials**, never on test folds. Test folds were scored once per frozen configuration.

## B9. Why not the metrics used in the prior papers?

You will likely be asked this, because the prior papers use other numbers:
- **Waveform MSE or Pearson correlation (PCC)**: need sample-accurate alignment, which we do not have. A perfect texture
  with a random phase would score near zero correlation. The old code in this repository reported PCC ≈ 0.23, which is
  what you get from this mismatch.
- **SSIM on spectrograms** (Zhan 2024): compares time–frequency images pixel by pixel; it also assumes the two
  spectrograms are aligned in time, and its value has no physical unit.
- **FID / LPIPS** (Cai 2021, Neshov 2026): image-quality measures based on networks trained on photographs (Inception,
  VGG). They tell you whether a spectrogram "looks like" real spectrograms as an image, not whether its energy at
  each frequency is right; their values also depend on the sample size.
- **ST-SIM / SPQI** (the TUM haptic-codec metrics): designed for comparing a signal with a compressed version of
  itself, so they assume alignment. We noted them as possible extras for the aligned subset only.

LSD on the Welch PSD is the measure that fits our data (no alignment), our output (a spectrum, played as noise), and
the perceptual band. Its limitation (it ignores how the vibration changes over time) is stated openly and is the reason
for the perceptual experiment.

**Update (round 2):** the supervisor asked for these metrics too, so we computed all of them, undoing the known time offset first, and checked
which ones can be trusted here (C10.1). LSD stays the primary metric.

## B10. The targets (S1–S5): what each one tests and why it was chosen

All five were written down on 2026-12-16, before any model was trained (docs/05 D15, docs/06 §5).

**S1 — beat every baseline (primary).** Our audio model must have a significantly lower raw LSD than every baseline
on unseen materials: B0 (rule-based), B1 (global mean), B2-A (audio retrieval), B3 (neighbour average, added before
any model existed), and B4 (Zhan 2024). Test: Wilcoxon over materials, Holm-corrected, α = 0.05. Why: if a simple
method or the best prior work is as good, our model has not shown it is needed. Requiring **every** comparison to be
significant is strict on purpose.

**S2 — close at least 60 % of the floor–ceiling gap.** In dB, raw LSD ≤ 6.11. Why: the global mean (which ignores the
input entirely) already closes 46 %, so 60 % means clearly better than "average texture". The number 60 % is a
judgement, set before results so it could not be moved later. It turned out to be an easy bar: retrieval already
reaches 61 %. That is why S1 is the real test.

**S3 — measure what the image adds.** Audio + image minus audio only, mean raw LSD difference over materials with a
95 % bootstrap CI. "The image helps" only if the entire interval is below 0. A null result would be reported as a
result. Why: this is the supervisor's modality ablation, and the most novel part of the project.

**S4 — people prefer ours (perceptual, main result).** In a similarity rating task against the real vibration
(MUSHRA-style: the real one as reference, all conditions rated 0–100, with a hidden copy of the reference and a low
anchor), our model is rated higher than B0 and B2 (and B4). Test: Friedman, then Wilcoxon with Holm. Target effect
size dz ≥ 0.7 with N = 20 participants. Why dz ≥ 0.7: with 20 people, a within-subject test has about 80 % power only
for large effects (dz ≈ 0.66); a smaller effect would need about 34 people.

**S5 — people cannot tell ours from real (optional).** In a discrimination task, accuracy within 50 ± 10 %, tested with
an equivalence test (TOST). Why an equivalence test: "not significantly different from chance" does not prove
"indistinguishable"; TOST tests that the accuracy lies inside a band around chance.

**Status now:** S1 not met (our frozen model ties Zhan's on raw LSD), S2 met (93 %), S3 met by the frozen rule but fragile,
S4 and S5 wait for the experiment. Details in Part C. Round 3 found a model that does beat Zhan's on raw LSD, but after the test results
were known, so it does not change S1 (Q79).

---

# Part C — Step by step

## C0. Before coding: freezing the decisions (docs/05, docs/06)

Before writing any model code we wrote down twenty decisions (D0–D19) and the baselines and targets, compared the
options for each, and marked the documents **FROZEN 2026-12-16**. Any later change had to be a dated amendment
appended at the end, never an edit in place.

**Why freeze?** If you choose the split, the metric or the baselines after seeing results, every number becomes
suspect: you could have picked whatever made the model look good. This is called the "garden of forking paths" or
HARKing (hypothesising after results are known). A reviewer, or a professor, will ask "was this decided in advance?".
The dated, committed document is the answer.

The decisions that matter most for understanding the code:

| # | Decision | Choice | Short reason |
|---|---|---|---|
| D1 | Dataset | LMT-184 | audio + vibration + images per instance; 184 materials; the only set where sound and vibration can be paired below the material level |
| D2 | Contact | bare finger | sound and vibration are alignable only for the finger (steel tip: no coupling at any lag); it is the database default |
| D3 | Interaction | sliding | taps: one tap per material, copied into all 5 instances → about 125 examples per fold, far too few |
| D4 | Scope | audio, then image, then audio + image | supervisor's order; the modality ablation is the novel part |
| D5 | Split | unseen-material 5-fold CV (primary) + leak-free seen split (secondary) | test generalisation to new surfaces |
| D6 | Training pairs | clip-level weak pairs vs frame-level aligned pairs, as a planned ablation | we did not know in advance whether alignment helps |
| D7 | Target | spectrum (log-PSD), not waveform | no phase alignment; perception is spectral |
| D8 | Waveform | noise shaped by the predicted spectrum | standard for textures; no extra model; same for every method |
| D9 | Audio input | log-mel + small CNN trained from scratch | time resolution under our control, explainable; pretrained encoders used inside the retrieval baseline |
| D10 | Image input | frozen pretrained encoder | far too few materials to train an image network |
| D11 | Model family | deterministic regressor | generative models (GAN, diffusion) need more data and time; stretch goal |
| D12 | Fusion | late fusion, separate models per modality | fair ablation, interpretable |
| D14 | Metric | raw LSD + shape LSD | see Part B |
| D16 | Experiment | similarity rating (MUSHRA-style) + a short discrimination block | graded closeness for every condition |
| D17 | Stimulus level | keep the predicted level | level carries most material information; equalising would remove it |
| D19 | Code | restart on a new branch (`spectral-pipeline`) | the old waveform pipeline did not work and had leaky splits |

The full research question (D0): *Given the contact sound (and a photo) of a surface the model has never seen, can we
generate a vibrotactile texture signal that people judge as similar to the real recording, and more similar than
rule-based conversion and retrieval? And how much does the image add to the sound?* Note what it does **not** claim:
a sample-accurate waveform. Our data cannot support that claim.

---

## C1. Day 1: the data pipeline, deduplication, the splits, the reference scale

### C1.1 Reading the data once into a cache

The raw `.mat` files of the 184 official materials (920 recordings) are read once and stored in a compact cache:
the 1 s vibration at 3 kHz (`accelDFT`, bare finger) and the 1 s sound at 44.1 kHz for every recording, plus labels.
All later steps read the cache, not the raw files. Two details from Step 1 are built in:
- The **instance index is taken from the file name**, not from the `instance` field inside the struct, which repeats
  values in 11 materials.
- **Labels come from the folder name**, because one file is mislabelled inside (`C6_S1_M8_P4_X1_I5` says "foam glass"
  but is diabase).

### C1.2 Deduplication: copy groups

In Step 1 we found that many of the 5 instances of a material are copies: identical or sign-flipped (I2 = −I1), or
nearly identical. If a copy of a test clip were in training, the model could memorise it, and if copies were counted
several times in the metric, those materials would count more. So we group recordings whose vibrations are copies:
two clips are copies if the maximum absolute normalised cross-correlation is ≥ 0.97 (the absolute value catches sign
flips), and groups are merged transitively (union-find). Result: **838 distinct vibration groups** out of 920
recordings, and every material keeps at least 3. Only one representative per group is scored.

### C1.3 The overlap discovery: "pieces"

On Day 1 we found a second, subtler problem. Many instances are not separate strokes but **overlapping windows cut
from one longer recording**: the vibration windows start every 0.5 s and the sound windows every 0.34 s, often
sign-flipped. Two such windows are not copies (they are shifted), but they **share samples**: the second half of one
is the first half of the next. We detect shared samples by checking whether the common segment correlates at
|r| ≥ 0.95 at some shift, and merge recordings that share samples into **pieces**. Findings:
- 49 materials are a single continuous vibration recording cut into 5 windows; 65 have five independent pieces.
- Only **53 materials** have at least 2 pieces that share **no vibration and no sound** samples.
- The different hop sizes (0.5 s vs 0.34 s, a difference of 0.16 s) also explain the per-instance sound lag
  (43 + 160·(n − 3) ms) found in Step 2: it is a cutting error in the database.

This discovery changed two things: the ceiling (C1.5) and the seen-material split (C1.4).

### C1.4 The splits

**Primary: unseen-material 5-fold cross-validation.**
- The unit is the **material group**. Materials that share recordings (brass and bronze, C7_S3_M02/M03) are merged into
  one group, so no recording appears on both sides.
- Groups are split into 5 folds, **stratified by class** (C1–C8), so every fold has a similar mix of material types.
  (Classes C4 and C5 have fewer than 5 groups, so they cannot appear in every fold.)
- In each round, one fold (about **37 materials**) is the test set. Of the remaining materials, **15 % (about 22)** are
  held out as **validation** materials, used only for early stopping and choosing settings. About **125 materials**
  are used for training.
- Over the 5 rounds every material is tested exactly once, by a model that never saw it.
- The split is saved to `splits/unseen_material_5fold.json` with a fixed seed, so every method uses exactly the same
  folds.

Why 5 folds and not a single train/test split? With 184 materials, a single 20 % test set would be only 37 materials,
and the result would depend heavily on which 37 happened to be chosen. Cross-validation tests all 184. Why not
leave-one-material-out (184 folds)? Training cost would be 37 times higher for every method, including the slow prior
work re-implementations, for little gain in precision.

Why a separate validation set inside the training part? Early stopping and hyperparameter choice are "learning from
data" too. If they used the test materials, the test result would be optimistic. The validation materials are also
unseen materials, so validation mimics the test situation.

A useful consequence for the experiment: every material has an **out-of-fold** model, the one that did not see it. Any
material can be used as an experiment stimulus, generated by a model that never saw it.

**Secondary: seen materials, held-out piece (53 materials).** The original idea (D5 B) was to hold out one instance per
material and train on the rest: "generate another vibration for a known material". The overlap discovery showed that
this leaks (the neighbouring training windows contain half of the test signal). Parth decided on Day 1 (amendment A1)
to use a leak-free version: only the 53 materials with ≥ 2 independent pieces are tested; one piece per material is
held out; everything else is training data. There is no validation set; settings come from the primary protocol (for
early stopping, the median best epoch of the unseen folds). Caveat: the 53 materials are not a random sample.

What the two splits tell you together: the unseen split measures **generalisation to new surfaces**; the seen split is
an **in-distribution reference**. The gap between them is itself a result (for example, image retrieval is excellent on
seen materials, because the photo identifies the material, and useless on unseen ones).

### C1.5 The reference scale, recomputed

With the overlap rule, the ceiling and floor from Step 2 (2.90 and 8.19 dB, computed as medians over recordings) were
replaced by values under the frozen aggregation rule: **ceiling 3.99 / 2.60 dB, floor 9.28 / 4.06 dB** (raw / shape,
mean over materials). The S2 criterion (60 % closed gap) did not change; only its value in dB moved, to **6.11 dB**.
This amendment was made on Day 1, before any model existed.

### C1.6 Tests

Unit tests check the things that would silently ruin the results: that no material (or copy, or shared piece) appears
in two sides of a split, that the metric gives 0 for identical signals and that a pure gain changes raw LSD but not shape LSD,
that the synthesis reproduces the requested spectrum and is deterministic per seed, that a planted leak is detected,
and so on. The suite grew from 29 tests on Day 1 to 79 now, and all pass.

---

## C2. Turning a spectrum into a vibration: shaped noise (decision D8)

Most of our methods predict a spectrum (84 dB values). To play it on an actuator, and to score it with the same
waveform-based metric as everything else, it must become a waveform. We do this with **shaped noise**:
1. Generate one second of white Gaussian noise at 3 kHz (white noise has the same energy at every frequency).
2. Take its FFT. Multiply each frequency by a gain so that the expected spectrum equals the predicted one (the gain is
   the square root of the predicted power, scaled correctly). The 84 predicted values are interpolated onto the FFT
   grid and held constant outside 20–1000 Hz.
3. Inverse FFT. The result is a random signal whose spectrum is the predicted one.

**Why shaped noise?**
- Texture vibrations from sliding are noise-like. Culbertson et al. (2014) render textures exactly this way (with
  autoregressive filters on noise), and it is the standard in haptic texture rendering.
- It needs no extra model, no training and has no artefacts to tune.
- It is deterministic given a seed, so results are reproducible.
- Using the **same synthesis for every spectral method** (B1, B3, our models) means differences between methods come
  only from the predicted spectra.

**Why not Griffin-Lim or a neural vocoder?** Griffin-Lim estimates a phase that is consistent with a time-varying
magnitude spectrogram; it is what Zhan et al. use, so we keep it inside B4. A neural vocoder would be a second model
that needs much more data than we have. For a stationary noise-like texture, shaped noise is the natural choice.

**Common random numbers.** Every spectral method uses the **same noise seed for the same test recording**. So when we
compare two methods on a recording, both outputs were made from the same random noise; only the spectral shaping differs.
This removes noise-draw luck from the comparison.

**The cost of the noise draw.** A finite noise signal never has exactly the target spectrum: its Welch estimate
fluctuates around it. We measured that this costs about **1 dB of LSD** (1.07 dB for a real recording's own spectrum
turned into noise). This is the same estimation noise that a real recording has, so it is fair, and we score exactly
what would be played.

**The known limitation, and the reason for P5.** Shaped noise is **stationary**: its strength does not rise and fall
over the second the way real sliding does (bumps, stick-slip, speed changes). LSD cannot see this, because it averages
over time. We checked this carefully in the post-hoc round (C9, P5), and solved it in round 3 by using the sound itself as the
carrier (C11.2).

---

## C3. Day 2: the simple baselines

Simple baselines answer the question "do we need a learned model at all?". Reviewers always ask for them. Every method
in the project has the same interface: `fit` on the training recordings of a fold, then `predict` a 3 kHz waveform
(and, for spectral methods, the 84-value spectrum) for each test recording.

### B0 — rule-based conversion (no learning)

This is how audio is usually turned into vibration in practice today, without learning. We implemented the two
variants described in Sound2Hap (Li & Seifi, CHI 2026, §4.2):
- **Frequency shifting** (after Okazaki et al.): add one- and two-octave down-shifted copies of the sound to the sound
  itself, high-pass at 10 Hz, band-pass around 250 Hz (Q = 1, about 154–404 Hz, where Pacinian sensitivity peaks),
  and resample to 3 kHz.
- **Carrier envelope** (HapticGen-style): a 200 Hz sine whose amplitude follows the sound's 10 ms loudness envelope and
  whose frequency is modulated by ±50 Hz.

Sound2Hap normalises the output to a fixed RMS, which has no physical meaning here, so we fitted **one global gain** on
the training recordings (the median level difference). Level differences between sounds are kept. As with every
baseline that has variants, the variant used in S1 was chosen on validation (frequency shifting).

**Result: 23.38 dB raw, 15.99 shape** — far worse than even a wrong material (the floor, 9.28). The reason is clear in
the spectra: its energy sits only in the 150–400 Hz band, and it is 15–33 dB too low everywhere else. B0 is not meant
to win on LSD. Its role is in the perceptual experiment, as the "no learning" default that people currently use.

### B1 — global mean

Always output the **average spectrum of all training recordings**, played as shaped noise. It ignores the input. It
answers: "what if we just play a generic texture?". Note that it is not the "material mean": on an unseen material, the
material mean is unknown.

**Result: 6.82 dB raw, 3.03 shape, closed gap 46 %.** On shape it is already fairly good (3.03, between the ceiling 2.60
and the floor 4.06). This confirms a Step 2 observation: bare-finger vibration spectra of different materials have
**similar shapes**; they differ mostly in **level**.

### B2 — retrieval

Find the **most similar training recording** and output **its real vibration**. Similarity is measured in an embedding
space:
- **B2-A, audio**: the sound embedded with hand-crafted log-mel statistics, or with **AST** (Audio Spectrogram
  Transformer, Gong et al., Interspeech 2021, pretrained on AudioSet). For AST we tried the pooled output and the mean
  of the patch tokens inside the real 1 s (AST pads every clip to 10 s, so the plain pooled output also summarises the
  padding).
- **B2-I, image**: the material's photos embedded with **DINOv2-S** (Oquab et al., 2023, self-supervised ViT) or
  **ResNet-50** (ImageNet), averaged over the material's 350 crops; it retrieves the nearest training **material** and
  outputs its medoid recording.
- **B2-AI, audio + image**: both embeddings combined.

A sanity check showed the image embeddings make sense: the nearest other material has the same class for 76 %
(DINOv2) and 73 % (ResNet) of materials, against 28 % by chance.

**Results (unseen test): B2-A 6.06 raw / 3.53 shape (61 %); B2-I 7.91 / 3.89 (26 %); B2-AI 6.32 / 3.66 (56 %).**

What this taught us:
- **Audio retrieval helps on level, but is worse than the global mean on shape** (3.53 vs 3.03). One real recording
  carries its own random detail, which is wrong for a different material. An average spectrum does not have this
  problem. So a model that predicts a mean spectrum can beat retrieval on both raw and shape.
- **On new materials, the nearest photo is a poor guide** (worse than the global mean). The nearest-looking known
  surface does not vibrate like the new one.
- **S2 is easy**: plain audio retrieval already passes 60 %. So S1 is the real test.
- Validation is noisy (about 22 materials per fold): the rule picked ResNet-50 for B2-I (validation 7.29 vs 7.62), but
  DINOv2 is better on test (7.08). We kept the rule and report both rows. This is what pre-registration means: you
  live with the rule even when it is unlucky.
- **Seen split**: image retrieval finds the right material 99 % of the time, and audio + image retrieval reaches
  3.5 dB, *better than the ceiling*. That is not a leak (pieces share no samples); it picks the closest recording of
  the right material, which beats the average same-material recording.

---

## C4. Day 2b: the neighbour-average baseline B3

After Day 2 it was clear that level carries most of the information, and that averaging beats copying. A reviewer would
naturally ask: "does a deep model beat a simple average of the most similar examples?". Parth decided to add this
baseline **before any model existed**, so it could not be designed to lose.

**B3** works in the same audio embedding space as B2, but instead of copying one recording it averages **the spectra of
the k most similar training recordings** (k-nearest-neighbour regression). A second mode keeps the global mean shape
and only takes the level from the neighbours. The grid was fixed in advance: mode × {log-mel, AST} × k ∈ {5, 10, 20},
chosen on validation.

**Result: log-mel, spectrum mode, k = 20: 4.95 dB raw, 2.94 shape, 82 %.** It beats B1 and B2-A by a wide margin
(p < 1e-11). Averaging 20 neighbours keeps the level information carried by the sound and smooths away the random
detail of single recordings.

B3 became **the bar for S1**: our audio model had to beat 4.95 dB. k = 20 was the edge of the grid, so B3 might be slightly
under-tuned; the grid was not extended after seeing this, and the fact is noted. (This B3 replaced the original D13
"B3 = MLP on hand-crafted features", which became our model's simplest variant, M0.)

---

## C5. Day 3: our audio model (docs/08)

### C5.1 The idea

The sound goes in; a vibration spectrum (84 dB values) comes out; it is played as shaped noise, exactly like B1 and B3.
Internally, the network looks at the sound's spectrogram and predicts a vibration spectrum **for every 10 ms of
sound**. These per-frame spectra are then averaged into the clip's spectrum.

### C5.2 The input: log-mel spectrogram

- The sound is resampled from 44.1 kHz to **16 kHz**. Why: the microphone in the LMT-184 setup is specified for
  10 Hz–7.5 kHz (ToH 2020, pp. 407–408), so a Nyquist frequency of 8 kHz keeps everything the microphone captures,
  and the input becomes about 3 times smaller.
- A short-time Fourier transform with a **25 ms window and 10 ms hop**, mapped to **64 mel bands**, in dB. A 1 s clip
  becomes a 64 × 101 image (64 frequency bands × 101 time frames). The mel scale spaces bands more finely at low
  frequencies, as in hearing; it is the standard input for audio networks.
- **Normalisation per mel band with the training-set mean and SD, not per clip.** This is an important choice: if each
  clip were normalised on its own, its loudness would be erased, and loudness is information about the vibration level.

### C5.3 The network

| Part | What it does | Why |
|---|---|---|
| 4 × 2-D convolution blocks | 3×3 convolutions, batch normalisation, GELU activation, pooling by 2 **along frequency only** | learns local time–frequency patterns; time resolution (10 ms) is kept so each frame keeps its own prediction |
| 2 × 1-D convolutions over time | dilated convolutions with dropout | lets each frame see context: the receptive field is about ±70 ms |
| Head | 1×1 convolution → 84 dB values per frame | one vibration spectrum per frame |
| Head bias initialisation | starts at the training mean spectrum | an untrained network outputs exactly B1, so training only has to learn corrections |
| Pooling | **power mean** over frames: 10·log10(mean of 10^(dB/10)) | Welch's method averages powers, not dB values, so this matches what the metric measures |

At width 32 the network has about **0.22 million parameters**. We train 5 of them with different seeds per fold (an
ensemble, C5.6), so about 1.1 M in total. This small size is deliberate: with about 125 training materials, a large
network would memorise materials.

### C5.4 The variants: the planned D6 ablation

We did not know in advance whether the alignment between sound and vibration (found in Step 2) actually helps. So
decision D6 planned an ablation, with a selection rule fixed in advance: **the main model is the variant with the
lowest mean validation raw LSD**. All variants share the network and trainer; only the training target changes.

| ID | Target | Pairs | Question it answers |
|---|---|---|---|
| M0 | material mean spectrum, by **ridge regression** on log-mel statistics | weak, per material | is a linear model enough? |
| M1 | material mean spectrum, CNN | weak, per material (D6 A) | clip-level, no alignment needed |
| M1b | the recording's **own** vibration, whole aligned overlap | aligned (769 coupled clips) | does the own stroke help? |
| M2 | the recording's own vibration in **3 segments** of about 0.2–0.3 s | aligned (D6 B) | does time-resolved supervision help? |

Two subtle points worth knowing:
- **Why M1 uses the material mean directly.** The weak-pair idea was "pair each sound with every vibration of its
  material". With a squared-error loss, fitting several targets at once is mathematically the same as fitting their
  average (plus a constant that does not depend on the model). So M1 simply regresses on the material mean spectrum.
- **Segment bias correction for M2.** A log-spectrum estimated from a short segment is, on average, slightly lower than
  one estimated from the full clip (about 0.6 dB here): fewer Welch windows are averaged, and the log of a noisier
  estimate is biased downwards (Jensen's inequality). This bias is measured on the training targets and removed, so
  segment targets and full-clip targets are on the same scale.
- M1b and M2 undo the per-instance lag found in Step 2: vibration time t is paired with sound time t + lag.

### C5.5 Training

- **Loss**: mean squared dB error over the 84 bins, which is the square of raw LSD. So the network is trained directly
  on the metric we report. **Every material is weighted equally** in the loss, matching the aggregation rule.
- **Optimiser**: AdamW (Adam with decoupled weight decay), learning rate 0.002, weight decay 0.01, batch 64.
- **Augmentation**: SpecAugment-style masking of random frequency bands and time stretches of the input spectrogram.
  **No loudness augmentation**, on purpose, because loudness is information.
- **Early stopping** on the validation materials: training stops when validation error has not improved for 30
  epochs, and the best epoch is kept. Typical stopping points were between about 5 and 130 epochs.
- **Deterministic**: one seed per fold derived from the training set, so reruns give the same numbers (verified: a
  rerun gave 3.996 against the logged 4.00).
- **Seen split**: no validation set, so it trains for the median best epoch of the unseen folds.

### C5.6 Tuning (validation folds only)

Every trial is logged in `results/audio_models/tuning_log.jsonl`. Validation raw LSD, M1 / M2:
- default settings 4.34 / 4.18;
- width 32 (wider network) 4.23 / 4.13;
- dropout 0.5: 4.30 / 4.21; learning rate 1e-3: 4.33 / 4.28; weight decay 0.05: 4.33 / 4.26;
- **width 32 + a 5-network seed ensemble: 4.12 / 4.00 (chosen and frozen).**

The ensemble trains five networks that differ only in their random seed and averages their predicted spectra. Each
network makes slightly different mistakes, so averaging reduces the random part of the error. It gave the largest
single gain (0.13 dB on M2). The configuration was frozen in `configs/audio_model.yaml` before any test fold was
scored.

### C5.7 Results (unseen test, 184 materials)

| Method | Raw LSD | Shape LSD | Level error |
|---|---|---|---|
| B1 global mean | 6.82 | 3.03 | 6.20 |
| B2-A retrieval | 6.06 | 3.53 | 4.94 |
| B3 k-NN average (the bar) | 4.95 | 2.94 | 4.13 |
| M0 ridge | 4.59 | 2.75 | 3.46 |
| M1 CNN, material mean | 4.42 | 2.87 | 3.32 |
| M1b CNN, own pair | 4.45 | 2.81 | 3.43 |
| **M2 CNN, 3 segments (main model)** | **4.34** | **2.73** | **3.30** |
| Oracle material mean (reference) | 3.72 | 2.45 | |
| Ceiling (reference) | 3.99 | 2.60 | |

How to read this:
- **M2 beats every simple baseline clearly**, including B3: 4.34 vs 4.95 dB, p_holm = 1e-8, r = −0.49 (a large effect).
  It also beats B3 on shape (2.73 vs 2.94). S2 is met (93 % closed gap).
- **The D6 ablation shows no significant difference.** Segments vs clip: 4.34 vs 4.42 (p_holm = 0.18). Own pair vs
  material mean: 4.45 vs 4.42 (p = 0.79). M2 was chosen by the frozen rule (best on validation), but the honest summary
  is: *alignment is not needed for this result*. This fits the weak coupling (coherence 0.28): the sound tells us about
  the material, not about the exact stroke.
- **Deep vs linear**: the CNN beats ridge regression (4.34 vs 4.59, p = 0.006, exploratory). The CNN helps, but most of
  the gain over B3 is already reached by a linear model on log-mel statistics. This is a sign that data, not model
  capacity, is the limit (confirmed later in C9).
- **Validation was optimistic**: 4.00 on validation vs 4.34 on test. Early stopping picks the epoch that happens to fit
  the validation materials best, so the validation score is biased downwards. Ridge regression, which has no early
  stopping, shows no gap (4.58 vs 4.59). This becomes important in the post-hoc round.
- **What is left is level**: the level error (3.30 dB) is the largest remaining part of the error. The model predicts
  the spectral pattern of a new material well but is uncertain how strongly it vibrates. The level bias is −0.65 dB
  (slightly too weak on average). The fold-to-fold SD is 0.30 dB.
- **Seen split**: M2 3.68 dB (better than the ceiling, for the averaging reason of B6).

---

## C6. Day 4: re-implementing Zhan et al. 2024 (B4, docs/09)

### C6.1 Why re-implement prior work at all?

We cannot compare our number with the number in their paper: they used a different dataset (LMT-69, 9 materials),
a random 8:1:1 split that leaks (crops of the same recording in train and test), and a different metric (SSIM on
spectrograms). A number like "SSIM 0.80" cannot be placed next to "LSD 4.3 dB on unseen materials". The accepted way
is to **re-run their method on our data, our split and our metric**. Their published numbers go into the related work
as context, labelled not comparable.

Zhan, Sun, Wang, Nai, "Method for Audio-to-Tactile Cross-Modality Generation Based on Residual U-Net", IEEE
Transactions on Instrumentation and Measurement 73, 2024, is the only published audio-to-texture-vibration model we
found. No code was published, so we re-implemented it from the paper's text and Tables I–II.

### C6.2 What was kept exactly

- Input and output: log-amplitude mel spectrogram (LMS) of the sound → LMS of the vibration, same size (image-to-image).
- The network of Table I: a 7×7 convolution with 64 channels, two stride-2 downsampling convolutions (128, 256),
  **nine residual blocks** at 256 channels, two transposed convolutions back up (128, 64), a 7×7 output convolution
  with tanh; InstanceNorm and ReLU; a global residual (output = input + correction). This is the CycleGAN generator
  architecture.
- Data scaled to [−1, 1]; L2 loss; Adam with lr 2e-4, β = (0.5, 0.999), batch 5, Xavier initialisation; 50 epochs with
  linear decay after epoch 25; no early stopping.
- Augmentation: random crops of each aligned pair, frequency masking of the audio.
- Waveform: inverse mel + Griffin-Lim phase reconstruction (32 iterations).
- Aligned pairs only (they aligned with CCA; we use our per-instance lag and only the 769 coupled recordings).

### C6.3 What had to change, and why

- **Clip length**: they used 3 s crops of 7 s recordings; ours are 1 s, so 0.6 s random crops for training, full 1 s
  for testing.
- **Spectrogram size**: their 256 × 256 does not fit a 3 kHz vibration (256 mel bands cannot be built from a 256-point
  STFT). We used 128 mel bands × 100 frames per second for both signals, the most that inverts cleanly.
- **Scaling constants**: "mapped to [−1, 1]" could mean per signal. Per-signal scaling would erase the vibration level,
  which is most of the material information, so we used one dB range per modality from the training set. **This is the
  reading most favourable to B4.**
- Adam β1: the text says 0.9, Table II says 0.5; we used 0.5 (the hyperparameter table, and the CycleGAN default).
- Weight decay: not given, so 0.
- Split: our unseen-material folds (the whole point).

We checked that the representation does not handicap B4: a **real** vibration sent through our LMS + Griffin-Lim comes
back with only 0.91 dB LSD (our own shaped-noise round trip costs 1.07 dB).

### C6.4 Results

| Method | Raw (median) | Shape | Level error / bias |
|---|---|---|---|
| B3 | 4.95 (4.53) | 2.94 | 4.13 |
| **B4 Zhan** | **4.43 (3.93)** | 2.92 | 3.30 / −1.45 |
| **M2 ours** | **4.34 (4.09)** | **2.73** | 3.30 / −0.65 |

- B4 trained without trouble (about 20 minutes per fold; loss 0.114 → 0.020). Without Griffin-Lim, its predicted
  spectrum scores 4.31, so phase reconstruction costs it only about 0.1 dB.
- **M2 vs B4 on raw LSD: 4.34 vs 4.43, p_holm = 0.074, r = −0.15. Not significant. S1 is NOT met.** M2 is better on
  99 of 184 materials. B4 has the better median (3.93 vs 4.09); M2 has fewer bad failures, so its mean is lower.
- **Shape: 2.73 vs 2.92, p_holm = 1.2e-7. M2 is clearly better** (a secondary metric).
- Both have the same level error (3.30 dB). B4 predicts vibrations that are too weak (−1.45 dB bias).
- Size: B4 has **16.7 M parameters**; M2 has 0.22 M per network (1.1 M for the ensemble), about 15 times fewer in total.
- Seen split: B4 3.89, M2 3.68.

**What we did with the failure.** We changed no criterion (docs/06 Day 4 amendment). S1 is reported as not met. Any model
built after this point is labelled **post hoc**, chosen on validation only, and reported next to the frozen M2, never
instead of it. The fair claim is: *our model, about 15 times smaller, matches the best published architecture on raw
LSD and beats it on spectral shape; both beat retrieval and the neighbour average*. The human experiment (S4) now
decides M2 vs B4.

---

## C7. Day 5: image-only and audio + image models (docs/10)

### C7.1 The question

The supervisor's ablation: how much does a **photo of the surface** add to the **sound**, for materials the model has
never seen? The frozen test is S3 (mean difference with a bootstrap CI).

### C7.2 Design

- **Frozen pretrained image encoder.** Each material has 350 close-up crops (from the database's image set). Each crop
  is embedded once with a pretrained network and cached. The network is never trained. Why: with about 125 training
  materials per fold, training or fine-tuning an image network would simply memorise "which material is this".
- **Encoder choice on validation**: DINOv2-S (5.50) beat ResNet-50 (5.76) for the image-only model, so DINOv2-S was
  chosen (decision D10 said: choose on validation, before test).
- **Augmentation**: one random crop (of 350) per training step, so the model sees 350 views of each material instead
  of one picture. At test time, the mean embedding over all crops is used.
- **Image unit = material**: the photos are per material, and the mapping from crop to recording is not verified, so
  the image is one input per material.
- **Same trainer as M2** (loss, material weighting, early stopping, 5-net ensemble), so every modality gets the same
  training budget. That makes the ablation fair.

The three models:
- **I0 (image, linear)**: ridge regression from the material's mean embedding to the spectrum.
- **I1 (image only)**: a small branch (linear projection → GELU → dropout → linear head whose bias starts at the mean
  spectrum). Because the image is constant within a material, its target is the material mean spectrum. It has about
  14 thousand trainable parameters per network.
- **AI1 (audio + image)**: **M2 plus an image branch whose output is added at M2's output head.** This is late fusion
  (D12). The audio path is exactly M2's network with the same initialisation, so the S3 difference measures only what
  the image adds.
- **Modality dropout** (randomly removing the image term for some training samples, so the network cannot ignore the
  audio) was tried at 0, 0.3 and 0.6. Validation preferred 0 (3.92 vs 3.99 vs 3.97), so it is off.

Tuning results (validation): I1 branch width 16 / 64 / 256 gave 5.47 / 5.50 / 5.48 (noise-level differences; 16 kept);
mean embedding at test beat mean output over crops (5.47 vs 5.51); AI1 width 64 beat 16. The configuration was frozen
in `configs/image_model.yaml` before the test folds were scored.

A telling detail: many I1 networks stop after only 1–7 epochs. The image branch overfits very fast because it can
memorise about 125 materials. Early stopping on unseen validation materials is what keeps it honest.

### C7.3 Results (unseen test)

| Input | Retrieval | Ours |
|---|---|---|
| none (global mean) | 6.82 | — |
| image only | 7.91 (B2-I) | **5.71** (I1); ridge I0 5.83 |
| audio only | 6.06 (B2-A) | **4.34** (M2); B4 Zhan 4.43 |
| audio + image | 6.32 (B2-AI) | **4.21** (AI1) |

**S3: AI1 − M2 = −0.125 dB, 95 % CI [−0.247, −0.005] → by the frozen rule, the image helps.** But report it honestly as
**small and fragile**:
- the upper end of the interval (−0.005) almost touches zero;
- the Wilcoxon test is not significant (p_holm = 0.13); AI1 is better on exactly 92 of 184 materials;
- per fold: −0.39, −0.26, −0.15, +0.06, +0.12 dB (two folds worse);
- spectral shape gets slightly **worse** (+0.055 dB, CI [+0.013, +0.101]);
- the gain is in **level** (level error 3.30 → 3.12 dB), and it comes from a few materials where audio failed badly:
  tar 20.0 → 16.2 dB, iroko 8.9 → 5.5, rosewood 10.6 → 7.7, float glass 10.8 → 8.8. On materials M2 already gets
  right, the image tends to hurt slightly (crockery 3.5 → 6.6, boar leather 4.1 → 6.0).

**Plain reading:** the photo acts as a check on the level when the sound is misleading. It fixes some big failures; it
does not improve the typical material. The mean improves, the median material does not.

Other results:
- **Image only beats the global mean** (5.71 vs 6.82, p = 3e-7) and image retrieval (vs 7.91, p = 1e-15). So a photo
  carries vibration information that **generalises** to new materials, while copying the nearest-looking material does
  not. The learned model can combine cues (roughness, material type) that the single nearest neighbour does not.
- Seen split: AI1 3.49, M2 3.68 (S3 there: −0.19 dB, CI [−0.39, −0.001], and shape also improves).

---

## C8. Day 5b: re-implementing Cai et al. 2021 (B5, docs/11) and the main table

### C8.1 Why re-implement instead of running their code

Cai, Zhu, Ban, Narumi, "Visual-Tactile Cross-Modal Data Generation using Residue-Fusion GAN with Feature-Matching and
Perceptual Losses", IEEE Robotics and Automation Letters 2021, generate a vibration spectrogram from a texture image.
Their code is public (MIT licence), and we read it line by line. It cannot run on our protocol as written:
- It is **conditioned on a DenseNet-121 classifier of their 9 training materials**. A classifier of seen classes has no
  meaning for a material it has never seen.
- The spectrogram settings and the waveform reconstruction are not in the code (the data come pre-made).
- It runs on TensorFlow 2.1, a 2020-era stack.

So we wrote our own PyTorch version (copying no code), keeping everything we could.

### C8.2 Kept, and changed

Kept: the task (grayscale image → log-magnitude spectrogram, tanh), the generator (U-Net with "residue fusion": the
condition map is concatenated in the bottleneck and processed by 9 residual blocks at 1024 channels, about 170 M
parameters), the conditional PatchGAN discriminator, the WGAN-GP loss, the generator loss (adversarial + 10 × VGG19
perceptual + 100 × feature matching), the optimiser, the image augmentations, and weak pairing (random image–vibration
pairs within each material).

Changed, each for a stated reason:
- **Condition**: frozen **DINOv2-S patch tokens** of the same image (a 4 × 4 × 384 feature map) instead of the 9-class
  DenseNet. A generic pretrained map does the same job without assuming seen classes; and it is the encoder that won
  on our validation, which favours B5.
- **Size**: 128 × 128 spectrograms (128 frequency bins 0–1488 Hz × 128 frames ≈ 1 s at 3 kHz) instead of 256 × 256,
  because our clips are 1 s at 3 kHz, and 256 px would need about 10 h of GPU per run on our 6 GB laptop GPU.
- **Waveform**: Griffin-Lim, as for B4 (real-vibration round trip: 0.53 dB).
- **Training length**: their 720 k iterations would take about 80 h per run. We ran a fold-0 check first: validation
  error was best at 2,000 iterations (6.07 dB) and did not improve after that, while the training losses kept falling.
  Parth fixed the budget at **6,000 iterations**, with the checkpoint chosen on validation every 1,000 iterations.
- **Test time**: no augmentation (their code augments at test time, a bug), spectrogram averaged over 8 crops.
- **Data pipeline**: properly random batches (theirs were mostly from one material because of a small shuffle buffer).

Every choice we could make was made **in B5's favour** (best checkpoint on validation, crop averaging, our best encoder).

### C8.3 Results

- Unseen test: **B5 6.13 dB raw (median 5.49), 3.07 shape**, level bias **−2.40 dB** (much too quiet).
- It beats the global mean on raw LSD (p = 0.002) but not on shape (3.07 vs 3.03, p = 0.13): it learns a little about
  level and nothing transferable about spectral shape.
- Validation curves per fold were flat and noisy (5.8–7.3 dB), with best iterations 2k, 4k, 6k, 2k, 4k. The GAN fits
  its training materials and **does not transfer** to new ones.
- **Our image-only I1 beats it** (5.71 vs 6.13, p = 0.002), with about 14 k trainable parameters per network against
  170 M.
- Seen split: B5 4.93, better than our image-only I1 (5.19) but worse than plain image retrieval (3.96). It
  memorises; it does not generalise.

### C8.4 The main table (unseen test, `results/main_table.md`)

| Method | Raw LSD | Shape LSD | Closed gap |
|---|---|---|---|
| Floor (wrong material) | 9.28 | 4.06 | 0 % |
| B0 rule-based | 23.38 | 15.99 | −266 % |
| B1 global mean | 6.82 | 3.03 | 46 % |
| B2-A / B2-I / B2-AI retrieval | 6.06 / 7.91 / 6.32 | 3.53 / 3.89 / 3.66 | 61 / 26 / 56 % |
| B3 neighbour average | 4.95 | 2.94 | 82 % |
| B4 Zhan 2024 (re-impl.) | 4.43 | 2.92 | 92 % |
| B5 Cai 2021 (re-impl.) | 6.13 | 3.07 | 60 % |
| **Ours: audio (M2)** | **4.34** | **2.73** | 93 % |
| **Ours: image (I1)** | **5.71** | 3.01 | 67 % |
| **Ours: audio + image (AI1)** | **4.21** | 2.79 | 96 % |
| Oracle material mean (post hoc) | 3.72 | 2.45 | — |
| Ceiling (other real recording) | 3.99 | 2.60 | 100 % |

**Does fusion beat the best single-modality prior work?** (planned in docs/06 §3, Holm over two): AI1 vs B4: 4.21 vs
4.43, p_holm = 0.015 (small effect, r = −0.21); AI1 vs B5: p_holm = 1e-19. Shape too. So yes, but the margin over
Zhan's audio model is small.

---

## C9. The post-hoc improvement round (docs/13)

### C9.1 Why, and the rules

Parth asked whether the models could still be improved before the experiment stimuli are generated. Any change made
after seeing test results is **post hoc**: it risks fitting the test set by trial and error. So we wrote the rules
**before** running any trial:
- every candidate is scored on the unseen **validation** folds only (reference: M2's 4.00 dB);
- a candidate is adopted only if it is at least **0.05 dB better** on validation (smaller gaps are within seed noise);
- at most **one** adopted candidate is then scored on test, **once**, labelled post hoc, with Wilcoxon against the
  frozen M2 and B4;
- if an audio candidate is adopted, AI1 is retrained on top of it;
- **S1 stays "not met" whatever happens**;
- time box: end of 2026-12-20.

### C9.2 The candidates and what happened

**P1 — a bigger network (width 64, four times the parameters).** Question: is model size the limit, given that B4 is
much larger? Result: validation **4.01** vs 4.00. No gain. Not adopted. Together with the earlier evidence (width 16 →
32 gave only 0.05 dB, ridge regression already reaches 4.59, early stopping after tens of epochs, and Zhan's 16.7 M
network is no better), this supports a clear statement: **data, not model size, limits us.**

**P2 — average the M2 and B4 spectra.** Idea: if the two models make different mistakes, their average is better. Result
(both retrained on the validation folds; M2 reproduced 3.996): average **3.96** vs M2 4.00 — a gain of 0.03 dB, below the
bar. Not adopted. The reason: the two models fail on the **same** materials (per-material error correlation r = 0.76;
signed level error r = 0.79). Two models that miss the same way cannot correct each other.

**P3+P4 — a whole-clip level correction.** The level is the biggest error, and each frame of M2 only hears about ±70 ms
of sound. So we added one extra output: a single dB offset per clip, computed from the time-averaged features of the
whole clip and added to every frame. It is initialised at zero, so training starts from exactly M2. Result: validation
**3.89** vs 4.00, a gain of 0.11 dB, more than twice the bar. **Adopted**, so it got the single test run, together with
an audio + image version retrained on top (AI1GL).

**The test run:**

| Model | Validation | Test raw | Test shape |
|---|---|---|---|
| M2 (frozen) | 4.00 | 4.34 | 2.73 |
| M2 + whole-clip level (M2GL) | 3.89 | 4.32 | 2.80 |
| AI1 (frozen) | 3.92 | 4.21 | 2.79 |
| AI1 + whole-clip level (AI1GL) | 3.87 | 4.16 | 2.80 |
| B4 | 4.31 | 4.43 | 2.92 |

- M2GL vs M2: 4.32 vs 4.34, **p_holm = 0.77** (no difference); shape is significantly **worse** (2.80 vs 2.73,
  p_holm = 0.006). M2GL vs B4: p_holm = 0.12.
- **The validation gain did not transfer.** It was selection optimism: M2's validation score was already 0.34 dB better
  than its test score because of early stopping, and a 0.11 dB validation gain is small against that bias. Lesson for
  the paper: a 0.05 dB validation bar is too lenient for this noise level.
- A useful side result: **the image gain replicates** on this second audio model (AI1GL − M2GL = −0.16 dB, CI
  [−0.28, −0.06]), with a confidence interval further from zero than the frozen S3. It is still labelled post hoc, but it
  makes the S3 conclusion less fragile.
- Recommendation (awaiting Parth's decision): use the **frozen M2 and AI1** for the experiment. The rule said "use the
  adopted candidate", but it brings no test gain and has a worse shape; keeping the frozen model is the default, not a
  choice made by looking at test numbers.

**P5 — time-varying strength.** This one is different: it is about what LSD cannot see.
- **The check**: we measured the frame-by-frame strength (the "envelope": the RMS level in 30 ms windows every 10 ms,
  in dB, with the slow trend removed) of 697 aligned distinct real recordings. Real sliding fluctuates with a standard
  deviation of **1.83 dB** (median); shaped noise with the same spectrum fluctuates only **0.95 dB**. Real fluctuation
  is larger in 96 % of recordings. So our stationary output is missing about half of the real fluctuation, while B4
  (which reconstructs a time-varying spectrogram) is not.
- **Does the sound predict it?** The sound's envelope correlates with the vibration's envelope at a median r = **0.34**,
  against −0.01 for a control (the sound of another material); 48 % of real pairs exceed the 95th percentile of the
  control. So the sound carries part of the timing (r² ≈ 0.13: weak but clearly above chance). Caveat: these are the
  clips selected as aligned, so this is an upper estimate.
- **The modulation**: we multiply the shaped noise by a gain that follows the sound's envelope, with a strength β fitted
  on the training folds (two ways: a regression fit, β ≈ 0.3, and a fit that matches the real fluctuation size,
  β ≈ 0.65), and evaluate on validation using each recording's own true spectrum (so only the timing differs):

  | Output | Fluctuation SD (real 2.33 dB) | Correlation with the real envelope | LSD (oracle spectrum) |
  |---|---|---|---|
  | stationary (what we play now) | 0.96 | −0.01 | 1.08 |
  | regression β | 1.31 | 0.17 | 1.10 |
  | realistic β | 2.15 | 0.24 | 1.22 |

- The realistic version fluctuates almost as much as real sliding and partly at the right moments, at a small LSD cost
  (+0.14 dB), because LSD averages over time and cannot reward this. So the frozen selection rule (validation LSD)
  cannot decide P5. **It is a perceptual question**: either a pilot on the actuator, or one extra condition in the
  experiment (steady vs modulated). That decision belongs to Parth and the supervisor.

### C9.3 What the post-hoc round means for the paper

Making the model bigger, averaging it with Zhan's, and adding a whole-clip level correction all failed to improve the
frozen models on test. This is consistent with a data limit: about 125 training materials per fold, with the level of
unseen materials as the main error. The negative results are worth reporting: they show the conclusions are not an
accident of one architecture.

---

## C10. Round 2: a fair check against prior work (29–30 December, docs/17, docs/18)

After the meeting on 21 December the supervisor asked four things: compute the metrics of the prior papers, use splits like theirs,
compare seen with unseen materials, and then do the steel tip. The teammate wrote the code. Nothing in round 2 changed S1–S3.

### C10.1 The metrics of Zhan and Cai

- **Which metrics.** Zhan: RMSE, MAE and SSIM, on the log-mel spectrogram and on the waveform. Cai: can a classifier trained on real
  vibrations recognise the material, and FID (we add KID, which is more reliable for small sets).
- **Made fair first.** These metrics compare two signals point by point, so the known cutting offset between sound and vibration is undone
  and only the overlapping part is compared. One scale per fold, from the training materials.
- **Result for the frozen models:** Zhan's model was clearly better on the spectrogram metrics (RMSE 0.265 vs 0.352 and 0.349) and followed the strength
  over time much better (correlation 0.47 vs 0.01). We reported this openly.
- **Can the metrics be trusted?** A useful metric must rank another real recording above a wrong material. Waveform RMSE fails a simple test: pure
  silence gets the best score. Spectrogram RMSE passes.
- About half of Zhan's spectrogram lead came from the random noise we played. That observation is what led to round 3.

### C10.2 Their kind of split

- **Seen vs unseen** on the same 53 materials and the same recordings: a new material costs M2 0.63 dB and AI1 0.72 dB. About 0.15 dB of this comes only from more
  training materials in the seen test.
- **A leaking random split** (parts of one recording in both training and test) makes Zhan's model look like 2.92 instead of 4.44 dB, and M2 like 2.77
  instead of 4.35. We show this as an illustration and never as a result.
- **Zhan's training is not repeatable**: five identical fits on the seen split gave 3.87 ± 0.21 dB, because one GPU operation has no repeatable version.

### C10.3 Improvements and the steel tip

- Tap sound as an extra input: worse on validation, not adopted.
- A network that predicts the strength over time: correlation 0.01 → 0.34 at a cost of 0.03 dB raw LSD. Adopted, later replaced by round 3.
- Steel tip: the sound and vibration files are not coupled at any offset, so the models are trained at the material level. Unseen materials: AI1 5.52,
  M1 5.95, Zhan (trained on random pairs within a material) 6.31 dB.

---

## C11. Round 3: the final model (1 January 2027, docs/19, docs/20)

### C11.1 Why another round, and the rules

Round 2 showed two weaknesses: our output had no realistic course over time, and validation scores had been too optimistic (early stopping used the
same materials that were scored). The rules were written down before the runs:
- selection only on validation materials, and never on materials that had decided when to stop a network;
- a candidate needs at least 0.05 dB on average and a gain on both validation sets;
- everything committed before **one** test run, then **one** exam on 15 materials nobody had used.

### C11.2 Step 1: play the sound itself (no training)

**The idea (source and filter).** In speech, the vocal cords make a raw sound and the mouth filters it. Here the recorded contact sound is the raw
signal, and our predicted spectrum is the filter.
1. The sound is brought to 3 kHz, the rate of the vibration.
2. It is cut into short windows (85 ms, every 10 ms). In every frequency band its *average* strength is replaced by the predicted one. Its rise and
   fall around that average is kept to 60 %.
3. A few Griffin-Lim steps turn the changed windows back into a clean signal.
4. A fixed filter makes the final spectrum equal to the prediction, exactly.

**What each part gives:**
- **The exact spectrum gives the raw-LSD gain** (4.21 → 4.09 dB). Filtered noise misses its target by about 1 dB in a single clip. Noise with an exact spectrum
  gets the same raw LSD as the sound carrier (3.94 both for the final model).
- **The sound gives the timing:** correlation with the real rise and fall 0.01 → 0.57, spectrogram RMSE 0.349 → 0.258, and the whole set looks more like real
  recordings (KID 84 → 23).
- **Control:** with the sound of a wrong material the correlation is 0.01. So the right sound matters.
- It works for any spectrum model. Zhan's improves too (4.44 → 4.32), so we always report Zhan's model both ways.

### C11.3 Step 2: a second opinion (the kernel model)

- **Kernel ridge regression** is a classical method: the prediction for a new sound is a weighted mix of the training spectra, where similar sounds get more
  weight. Similarity is measured on three descriptions: simple log-mel statistics, features of a pretrained audio network (AST), and the photo features.
- It trains in seconds on the CPU and needs no stopping set, so it can also use the validation materials.
- The final spectrum is the plain average of AI1 and the kernel model. Equal weights, fixed in advance.
- Gain on test: −0.15 dB, CI [−0.22, −0.08]. Alone, each gets 4.09 (AI1) and 4.02 (kernel); together 3.94. They miss many of the same materials
  (correlation of errors 0.85), but not by the same amount, so averaging removes part of the error.

### C11.4 What was rejected

- **AI2**, a network with a second output for the time course: no gain over AI1 on validation (4.18 / 4.44 against 4.16 / 4.47). Rejected by the fixed rule.
- Variants of AI2 (another loss, speeding clips up and down) could not be chosen, because the rule asked for AI2 first. One of them, with the kernel model, was 0.09 dB
  better than our choice on validation. It is the first thing to try after the evaluation. We did not change the rule afterwards.

### C11.5 Results

| Unseen materials (184) | raw LSD | shape LSD | spectrogram RMSE | SSIM | correlation over time | fluctuation error |
|---|---|---|---|---|---|---|
| **Final model** (AI1 + kernel, sound carrier) | **3.94** | 2.52 | **0.255** | 0.522 | **0.57** | 0.86 |
| Sound-only version (M2 + kernel) | 4.08 | **2.49** | 0.258 | 0.502 | **0.57** | 0.85 |
| Zhan, as published | 4.44 | 2.90 | 0.265 | 0.514 | 0.47 | **0.76** |
| Zhan with our playback | 4.32 | 2.77 | 0.261 | 0.509 | **0.57** | 0.86 |
| Another real recording | 3.99 | 2.60 | 0.312 | 0.447 | 0.02 | 1.03 |

- **Main question, fixed in advance:** the final model is better than Zhan as published by 0.50 dB (p = 6e-8) and than Zhan with our playback by 0.38 dB (p = 3e-5). The
  sound-only version is better by 0.36 and 0.24 dB (p = 2e-6, 4e-4).
- SSIM is a tie. Zhan as published is better on fluctuation error.
- **Exam, 15 new materials:** 3.71 vs 4.45 dB, better on 10 of 15, p = 0.11: same direction, not confirmed.
- **Steel tip, unseen:** 5.29 vs 6.31 dB (p = 1e-8). Most of this lead was there in round 2. Seen steel materials (20): Zhan is ahead, 4.62 vs 5.25 (n.s.).
- **Seen materials, finger (53):** the kernel model does not help there (3.47 vs 3.39 without it, n.s.).

---

## C12. Where we stand and what comes next

**Done**: data pipeline with deduplication and leak-free splits; frozen metrics and statistics; baselines B0–B3; our models M2, I1 and AI1;
re-implementations of Zhan (B4) and Cai (B5); the main table; three improvement rounds; the metrics and splits of the prior papers; the steel tip; an exam on
15 new materials; 137 automatic tests; every result reproducible from the scripts.

**Objective targets (frozen models)**: S1 not met (tie with Zhan on raw LSD, clear win on shape); S2 met (93 %); S3 met by the frozen
rule, fragile, and replicated post hoc. **Post hoc:** the final model of round 3 beats Zhan on raw LSD.

**Next: the perceptual experiment** (7–20 January). Its software still needs the actuator details (model and datasheet, amplifier and
sound card, accelerometer or DAQ for calibration, how participants touch it, masking headphones). It will:
- use stimuli for about 10 materials spanning the classes and the level range, each from a model that never saw the material;
- equalise the actuator (a fixed filter from its measured frequency response), apply the same processing and one
  global gain to every stimulus (real ones included), keeping relative levels (D17);
- run the MUSHRA-style similarity task (real reference; hidden reference; low anchor; ours, B4, B2, B0) and a short
  discrimination block; randomise, log, and analyse (Friedman, Wilcoxon with Holm, dz; TOST for S5).
- Suggested extra condition (to be decided by Parth and the supervisor): the same predicted spectrum played with the sound and with noise. It is the
  only way to learn whether people feel the timing.

---

# Part D — Questions the supervisor or panel may ask, with answers

**⭐ Marked for revision (Parth, 2026-12-20):** Q1, Q2, Q5, Q7, Q8, Q9, Q16, Q17, Q22, Q23, Q37, Q45, Q52, Q53.
**New and likely on 6 January (suggested by Claude, 2027-01-01):** Q68, Q74, Q76, Q78, Q79, Q80, Q81, Q83.

The answers are written so you can say them in your own words. Numbers are from the unseen-material test unless stated.

## D1. The problem and the formulation

**⭐ Q1. Why do you predict a spectrum instead of the actual vibration waveform?**
Because the sound and vibration are not sample-synchronised, and even after alignment the coupling is weak (median
coherence 0.28). A waveform loss on unaligned targets drives the model to output the average waveform, close to zero;
the old code here showed exactly that (PCC ≈ 0.23). The spectrum does not depend on time shifts, and it is what
vibrotactile receptors respond to (energy per frequency band), not the phase of a random texture. We then play the
spectrum as shaped noise, the standard way of rendering textures (Culbertson et al. 2014).

**⭐ Q2. Then is your output not just random noise? How is that a "generated vibration"?**
It is random noise whose spectrum, and therefore whose perceived roughness, frequency content and strength, is
predicted from the sound. Real sliding vibrations are themselves noise-like; two real strokes on the same material
never have the same waveform either. What is lost is the slow rise and fall of strength over time; we measured this
(P5) and have a modulation method ready to test perceptually.

**Update (round 3):** the final model no longer plays noise. It filters the recorded sound to the predicted spectrum, so the strength rises and
falls with the real stroke (correlation 0.57 instead of 0.01). See C11.2 and Q74.

**Q3. Why 20–1000 Hz?**
It is the usual vibrotactile range: below 20 Hz a 1 s clip has little resolution and contains hand motion; above
about 1000 Hz skin sensitivity falls off and voice-coil actuators reproduce little. The data are sampled at 3 kHz, so
1000 Hz is well inside the representable band (1500 Hz).

**Q4. Why only sliding, bare finger, LMT-184?**
Sliding: the database has only one tap per material (copied into all instances), so about 125 tap examples per fold,
far too few. Bare finger: it is the only condition where sound and vibration can be aligned (steel tip shows no
coupling at any lag), and it is the database default. LMT-184: it has audio, vibration and per-instance photos in one
set, the most materials, and pairing below the material level. LMT-108's official split leaks (test files are cut out
of train files) and its sound and vibration can only be paired by material.

**⭐ Q5. Why not a generative model (GAN, VAE, diffusion), since the task is "generation"?**
With about 125 training materials per fold, a generative model has very little to learn the distribution from, needs
long training and careful tuning, and on our 6 GB GPU would take days. The Cai 2021 GAN, which we re-implemented,
illustrates the risk: it memorises its training materials and barely beats the global mean on new ones. A deterministic
regressor predicts the expected spectrum, and the shaped noise already provides natural randomness at playback.
A generative model remains a possible extension.
Note: of the two prior works, **only Cai is a GAN**. Zhan uses the CycleGAN *generator architecture* but trains it with a
plain L2 loss and no discriminator, so it is a regressor like ours (16.7 M parameters vs our 1.1 M). Also, a GAN outputs
one realistic sample rather than the average; under a squared-error metric like LSD a sample scores worse than the mean
(as retrieval does), so LSD could not show a GAN's benefit; only the perceptual test could.

## D2. Data, deduplication and splits

**Q6. How do you know there is no data leakage?**
Splits are by material group (brass and bronze, which share recordings, are one group). Copies (|NCC| ≥ 0.97, including
sign flips) and overlapping windows (shared samples) were detected and handled: in the unseen split whole materials are
held out, and in the seen split only pieces that share no vibration and no sound samples are separated. Unit tests check
that no material, copy or shared piece crosses a split. All choices were made on validation materials, never on test.

**⭐ Q7. Why 5-fold cross-validation and not a fixed train/test split?**
A single test set of about 37 materials would make the result depend on which 37 were picked. Five folds test all
184 materials, each by a model that never saw it. Leave-one-material-out would cost 37 times more compute for every
method (including the slow re-implementations) for little extra precision.

**⭐ Q8. Why a separate validation set? Why not tune on the test folds?**
Choosing settings is learning from data. If test materials were used, the reported test error would be optimistic.
Validation materials are also unseen materials, so they simulate the test situation.

**⭐ Q9. What is the seen-material split, and why only 53 materials?**
It asks how well we do on a known material, using a different recording of it. Because many instances overlap (windows
of one recording), a fair version needs pieces that share no samples. Only 53 materials have two or more such pieces.
It is a secondary, in-distribution reference, not the main result.

**Q10. How many training examples does the model actually see?**
About 125 training materials per fold, about 554–575 distinct training recordings (1 s each), plus about 22
validation materials. That is why we use a small network, a frozen image encoder and strong regularisation.

## D3. Metrics

**Q11. What does an LSD of 4.34 dB mean?**
On a typical frequency between 20 and 1000 Hz, the generated spectrum differs from the real one by about 4.3 dB
(root mean square). For scale: a real recording of the wrong material is 9.28 dB away; another real recording of the
same material is 3.99 dB away.

**Q12. Your model is better than the ceiling on some measures. Isn't that impossible?**
No. LSD is a squared error, and for a squared error the best guess is the average. Two real recordings each have their
own random deviation from the material's average, so comparing them counts two deviations; comparing an average
spectrum with one recording counts only one. Even the exact material mean (oracle) beats the ceiling (3.72 vs 3.99).
That is why we also report the B1 → oracle scale (M2 closes 80 %) and why we do not claim "almost as good as real".

**Q13. Why both raw and shape LSD?**
Raw includes level, which carries most of the material information (91 % of level variance is between materials).
Shape removes level and asks whether the frequency pattern is right. Some methods differ mainly on one of them
(retrieval: decent level, bad shape; M2 vs B4: same level error, M2 better shape).

**Q14. Why not SSIM, FID, LPIPS or PCC, as in the prior papers?**
SSIM and PCC need time alignment, which we do not have. FID and LPIPS measure whether a spectrogram looks like real
spectrograms as an image, using networks trained on photos; they do not measure whether the energy at each frequency
is right, and they depend on sample size. LSD needs no alignment, is in physical units (dB), and is standard in audio.
We also re-ran prior work on our metric instead of comparing with their published numbers.

**Update (round 2):** we now report their metrics too, after undoing the time offset, and say which of them can be trusted here (C10.1, Q68, Q69).

**Q15. Does a lower LSD mean it will feel more similar?**
Not necessarily, and we say so. LSD only compares average spectra; it ignores how the vibration changes over time.
That is why the human experiment is the main result, and why S4 is a perceptual target. We have no validated mapping
from LSD to perceived similarity; the experiment will provide evidence on that.

**⭐ Q16. Why average per material before averaging over materials?**
The question is about materials, and materials have 3–5 distinct recordings. Without per-material averaging, materials
with more recordings would count more. Recordings of one material are not independent, so the material is the unit for
statistics.

**⭐ Q17. Why does every method have to output a waveform for scoring?**
Because the waveform is what is played. Scoring after the waveform step catches any damage done by turning an internal
representation into a signal (for example Griffin-Lim in B4 and B5). It makes the comparison fair across methods with
different internal outputs.

## D4. Statistics

**Q18. Why Wilcoxon and not a t-test?**
Per-material errors are skewed, with a few very bad materials (tar around 20 dB). A paired t-test would be dominated by
those outliers. Wilcoxon uses ranks and is robust to them. It is paired over materials, so each comparison is "same
material, which method is better".

**Q19. Why Holm correction?**
For S1 we compare against five baselines; with five tests the chance of a false positive grows. Holm keeps the overall
false-positive rate at 5 % and is more powerful than Bonferroni, without assumptions about dependence between tests.

**Q20. For S3 you used a bootstrap CI instead of Wilcoxon. Why, and why do they disagree?**
S3 asks "how much does the image add?", so it needs an estimate of the mean difference with uncertainty; that was frozen
as a bootstrap CI on the mean. The mean is pulled by a few large improvements (tar, iroko, rosewood), so the CI on the
mean excludes zero, while Wilcoxon, which looks at ranks and treats a big improvement like a small one, sees 92 better
and 92 worse materials and finds no significant shift. Both are reported; we call the result small and fragile.

**Q21. What is the rank-biserial r?**
An effect size for Wilcoxon, from −1 to +1: the share of rank weight where method A is better minus the share where B
is better. M2 vs B3 has r = −0.49 (large); M2 vs B4 r = −0.15 (small).

## D5. Baselines and prior work

**⭐ Q22. Why didn't you just compare with the numbers in Zhan's and Cai's papers?**
Different datasets (LMT-69 and LMT-108 with 9 materials), leaky random splits, and different metrics (SSIM, FID,
classifier accuracy). Their numbers are not comparable with ours. The accepted practice is to re-run their method on our
data, split and metric.

**⭐ Q23. Is your re-implementation of Zhan faithful? Maybe you handicapped it.**
We kept the architecture, loss, optimiser, schedule and synthesis from their Tables I–II. Changes were forced by our
1 s, 3 kHz data (clip length, spectrogram size), and where the paper was ambiguous we chose the reading most favourable to
B4 (dataset-level scaling that keeps level). A real vibration passes through its representation and Griffin-Lim with
only 0.91 dB LSD, less than our own shaped-noise round trip (1.07 dB). It trained stably.

**Q24. Cai trained for 720 k iterations; you trained for 6 k. Isn't that unfair?**
On the fold-0 check, validation error was best at 2 k iterations and flat afterwards, while the training losses kept
falling. Longer training fits the training materials better, not new ones. We also chose every option in B5's favour:
best checkpoint on validation, averaging over 8 crops, and our best image encoder as its condition.

**Q25. Why did you replace Cai's DenseNet condition with DINOv2?**
Their condition is a classifier of their 9 training materials. For an unseen material, "which of my training classes is
this" has no meaning. A generic pretrained feature map does the same job (a spatial condition) without assuming seen
classes, and DINOv2 was our best encoder on validation.

**Q26. Why is the rule-based baseline (B0) so bad? Is it implemented correctly?**
It follows Sound2Hap §4.2 (frequency shifting and band-pass around 250 Hz). By design it puts energy only in about
150–400 Hz, so it is 15–33 dB too low elsewhere. That is a property of the method, not a bug; real texture vibrations are
broadband. B0 is there for the perceptual experiment, as the current non-learned practice.

**Q27. Why is retrieval worse than the global mean on shape?**
Retrieval copies one real recording, including its random detail, which does not match a different material. The
global mean is smooth. Predicting an average spectrum avoids that penalty, which is why B3 (average of 20 neighbours)
and our model beat retrieval on both metrics.

**Q28. Why did you add B3 after the plan was frozen?**
It was added on Day 2, before any model existed, after the baselines showed that averaging beats copying. A reviewer would
ask whether a deep model beats a simple neighbour average. Adding a stronger baseline before modelling makes our target
harder, not easier, and it was documented as a dated amendment.

**Q29. Why didn't you re-implement Song 2023 for audio + image?**
Song predicts friction, not vibration, so it is a different output. It also needed about 4 days of training. We cite
its ablation as the only earlier evidence that images help (on friction).

## D6. Our audio model

**Q30. Why log-mel and a small CNN, not a pretrained audio model like AST?**
The CNN keeps 10 ms time resolution under our control and is easy to explain. Pretrained encoders were tested inside
the retrieval baselines: AST was better at finding the same material, but log-mel transferred better to unseen
materials. The CNN with log-mel already beats every baseline.

**Q31. Why normalise per mel band with training statistics, not per clip?**
Per-clip normalisation would erase the loudness of the sound, and loudness is information about the vibration level.

**Q32. Why pool frames with a power mean?**
The metric's Welch PSD averages powers over windows. Averaging the per-frame dB predictions directly would give a
different (lower) quantity. The power mean matches what is measured.

**Q33. Why initialise the output bias at the training mean spectrum?**
So that an untrained network outputs B1, the global mean. Training then only learns corrections from the sound, which
is easier and more stable with little data.

**Q34. Why 3 segments for M2? Did alignment help?**
M2 uses the aligned own vibration in 3 short segments to give time-resolved supervision. It won on validation, so the
frozen rule chose it, but the difference from the clip-level variants is not significant on test (p_holm 0.18 and
0.79). The honest conclusion: alignment is not needed for this result.

**Q35. Why an ensemble of five networks?**
Five networks with different seeds make different random errors; averaging their spectra reduces the variance. It was
the largest single gain in tuning (about 0.13 dB on validation).

**Q36. Why is the validation score (4.00) better than the test score (4.34)?**
Early stopping picks the epoch that fits the validation materials best, so validation is optimistically biased. Ridge
regression, which has no early stopping, has no such gap (4.58 vs 4.59). This is also why the post-hoc candidate that
looked better on validation did not improve on test.

**⭐ Q37. What is the main remaining error?**
The overall level of the vibration of a new material: level error 3.30 dB for both M2 and B4. The spectral shape is
close to the ceiling (2.73 vs 2.60). Sound loudness depends on things that are not vibration (microphone distance,
speed, pressure), so it predicts vibration level only partly (r = 0.42 across materials).

**Q38. Is the model small enough for real time?**
Yes in principle: about 0.22 M parameters per network and 1.1 M for the ensemble, against 16.7 M for Zhan. We have not
measured latency; the current pipeline works on 1 s clips offline.

## D7. Images and fusion

**Q39. Why freeze the image encoder?**
With about 125 training materials per fold, training or fine-tuning an image network would memorise the materials.
A frozen pretrained encoder (DINOv2-S, chosen on validation) gives general visual features; only a tiny branch is trained.

**Q40. Why late fusion (adding the image term at the output) instead of attention or FiLM?**
It keeps the audio path identical to M2 (same network, same initialisation), so the difference measures only what the
image adds. It has few parameters (less overfitting) and is interpretable. More complex fusion would add parameters we
cannot afford with this data.

**Q41. Why is image-only better than image retrieval?**
Retrieval copies the vibration of the nearest-looking training material, which on a new material is often wrong. The
learned model combines visual cues across all training materials and predicts a spectrum, so it generalises
(5.71 vs 7.91).

**Q42. So does the image help or not?**
By the frozen rule, yes: −0.125 dB, CI [−0.247, −0.005]. But it is small and fragile: not significant by Wilcoxon, better
on only half of the materials, slightly worse shape. It helps mainly on level, for materials where the sound misleads.
Post hoc, the same gain appears on a second audio model with a CI further from zero (−0.16, [−0.28, −0.06]). Honest
summary: the image adds a small, consistent level correction on hard materials.

**Q43. Why did modality dropout not help?**
It was meant to stop the network from ignoring the audio. On validation, zero dropout was best (3.92 vs 3.99 and
3.97), probably because the image branch is small and the audio path is already strong. We followed the validation result.

## D8. Post-hoc work

**Q44. What does "post hoc" mean and why do you label it?**
Anything designed after seeing test results. It risks fitting the test set by trial and error. We label it, select it on
validation only, test it once, and report it next to the frozen results, never instead of them. S1 stays not met.

**⭐ Q45. Why not make the model bigger, like Zhan's?**
We tested it: four times wider gave no gain (4.01 vs 4.00 on validation). With ridge regression already at 4.59 and
Zhan's 16.7 M network no better than ours, the limit is the amount of data, not model capacity.

**Q46. Your adopted candidate looked better on validation. Why not use it?**
On its one test run it did not improve raw LSD (4.32 vs 4.34, p = 0.77) and its shape got worse (p = 0.006). The
validation gain was selection optimism. Keeping the frozen model is the default and is not a choice made on test.

**Q47. What is the time-variation issue (P5)?**
Real sliding vibration rises and falls in strength over the second about twice as much as our shaped noise (envelope SD
1.83 vs 0.95 dB). The sound's envelope predicts part of it (r = 0.34 vs 0 for a control). We built a modulation that adds
realistic fluctuation following the sound. LSD cannot judge it (it averages over time), so it needs a perceptual decision:
a pilot on the actuator or an extra experiment condition.

**Update (round 3):** replaced by playing the sound itself (C11.2). The perceptual question is the same.

## D9. The experiment and the paper

**Q48. Why keep the predicted level in the stimuli instead of equalising intensity?**
Level is where materials differ most (91 % of level variance is between materials). On shape alone, floor and ceiling are
only about 1.5 dB apart, so an equalised experiment might not separate good and bad methods. Every stimulus, real ones
included, gets the same processing and one global gain.

**Q49. Why N = 20 participants and dz ≥ 0.7?**
With 20 participants a within-subject test has about 80 % power for a large effect (dz ≈ 0.66). A medium effect (dz =
0.5) would need about 34 people, which is not realistic over the holidays. Averaging each participant's ratings over 10
materials makes each score more reliable.

**Q50. How will the stimuli for an experiment material be generated if the model was trained on it?**
They are not. Each material is played through the fold model that never saw it (out-of-fold), so every experiment
stimulus is a prediction for an unseen material.

**Q51. S1 failed. Is the project a failure?**
No. S1 required significantly beating every baseline, including the best published architecture, re-run faithfully on a
stricter protocol. We tie it on raw LSD, beat it clearly on spectral shape, with a model about 15 times smaller, and
beat every simple baseline by a wide margin. Audio + image beats both prior-work methods. The human experiment decides
between our model and Zhan's.

**Update (round 3):** the final model, and also its sound-only version, now beat Zhan's model on raw LSD. This came after the first test, so we report it as
post hoc and S1 stays "not met" (Q79).

**⭐ Q52. What is new in this work compared with prior papers?**
(1) The first audio + image → vibration result on unseen materials, with a modality ablation. (2) A stricter protocol
than prior work: 184 materials instead of 9, unseen-material cross-validation, leak checks, prior work re-run on the same
split, targets frozen in advance. (3) Data-quality findings on LMT-184 and LMT-108 (overlapping and sign-flipped
instances, a per-instance audio lag that is a cutting error, a leaking official 108 split). (4) Evidence that a small
model matches a large published one, and that data, not size, is the limit.

**Update (rounds 2, 3):** (5) A playback that turns any predicted spectrum into a vibration with realistic timing, without training. (6) A check of which
published metrics work on texture vibrations: silence wins waveform RMSE.

**⭐ Q53. What are the limitations?**
One dataset; bare-finger sliding only; 1 s clips; free-hand recordings with uncontrolled speed and force; LSD ignores
temporal structure; stationary shaped noise lacks real fluctuation (P5); the image is per material, not per recording;
passive touch in the experiment differs from the active stroke of the recording.

**Update (round 3):** the timing problem is largely solved on paper, but not tested on people. New limits: the improvement is post hoc and only supported, not
confirmed, by the 15-material exam; in live use the microphone would also pick up room noise, which we have not tested.

**Q54. If you had more time, what would you do next?**
Test the envelope modulation perceptually; try a conditional generative model for stroke-to-stroke variation; add the
steel-tip condition and taps; test on LMT-69 or LMT-108 across datasets; find better cues for the vibration level, the
main remaining error.

**Update:** the steel tip and the tap sound were done in round 2. First in line now: the AI2 variant with speed augmentation (C11.4), and a test with background noise.

## D10. Doubts raised while reading (added 2026-12-20)

**Q55. What is the difference between B1 (global mean) and the oracle material mean?**
Both output one average spectrum, played as shaped noise. The difference is **what is averaged**:
- **B1** averages the spectra of the **training materials** (about 125 per fold, each material counted once). It gives
  the **same** output for every test recording, whatever the material. It uses no information about the test material,
  so it is a real method that could be used in practice. It answers: "what if we play a generic texture?".
- **The oracle** averages the **test material's own other recordings** (only those sharing no samples with the test
  recording). So every test material gets its **own** exact average spectrum. No real method can do this: it needs
  real recordings of the very material we claim not to know. It answers: "how good could a perfect averaging method be?".
- On the unseen test: B1 6.82 / 3.03 dB, oracle 3.72 / 2.45 dB (raw / shape). Everything between them is what a model
  could learn from the input. M2 (4.34) closes (6.82 − 4.34) / (6.82 − 3.72) = 80 % of that gap.
- Analogy: predicting a student's exam score. B1 = the class average for everyone; the oracle = that student's own
  average over their other exams; our model = a prediction from what we can observe about the student.

**Q56. Zhan and Cai used only 9 materials and we use 184. How can their models give results comparable to ours?**
Because we did **not** use their trained models or their published numbers. We took their **architectures and training
recipes** and **trained them from scratch on our data**: the same 184 materials, the same 5 unseen-material folds, the
same about 125 training materials per fold, the same metric. "9 materials" describes the experiments in their papers,
not the models we compared. So the comparison is method against method, with identical data. That is the reason for
re-implementing them (C6.1).
- Zhan's network is a strong, general image-to-image architecture (the CycleGAN generator). Given our data, it learns
  about as much as our model on raw LSD. Both models are limited by the same thing (the data), and both miss the level
  on the same materials (error correlation r = 0.76, P2).
- Cai's GAN, on the same data, does poorly on unseen materials (6.13 dB): it memorises its training materials. On their
  9 seen materials this did not show, because their test images came from the same materials as training.
- Their published scores (SSIM, FID, LPIPS on 9 seen materials) cannot be compared with ours at all; they go into
  related work, labelled not comparable.

## D11. Doubts raised while preparing the slides (added 2026-12-21)

**Q57. What is "median coherence 0.28"?**
Coherence compares two signals one frequency at a time: C(f) = |S_xy(f)|² / (S_xx(f) · S_yy(f)), between 0 and 1. It is
the fraction of the vibration's power at frequency f that a **linear filter of the sound** could explain, moment by
moment. 1 = fully predictable from the sound; 0 = unrelated.
- For each aligned bare-finger recording we averaged the coherence over 20–1000 Hz (one number per clip), then took the
  median over the 743 coupled clips: **0.28**. As a control, pairing a vibration with another material's sound gives
  about **0.05**.
- Meaning: only about a quarter of the vibration follows the sound waveform. So the exact waveform cannot be predicted,
  which is why we predict the spectrum (Q1).
- Why the spectrum is still predictable: predicting a spectrum does not need the sound to track every wiggle, only to
  tell what kind of surface it is and how rough it is, a statistical relation that survives low coherence.
- Why coherence is low at all: the microphone records air-borne sound (surface, finger, room), the accelerometer the
  mechanical vibration of the device body. They are related, but not the same signal.

**Q58. What does "91 % of the variance in vibration strength is between materials" mean?**
Each recording gets one **level**: its total vibration power in 20–1000 Hz, in dB. Across the recordings the levels
vary, and that variance splits into two parts:
- **between materials**: how much the material averages differ from each other (SD **7.3 dB**; material averages span
  37.6 dB);
- **within a material**: how much a material's recordings differ from their own average (SD **2.3 dB**).

Between-material share = 7.3² / (7.3² + 2.3²) = 53.3 / 58.6 ≈ **91 %**. So how strongly a surface vibrates is mainly a
property of the material, not noise from how the operator pressed. Consequences: a model must predict the level, not
just the shape; raw LSD (which includes level) is the primary metric; and the experiment keeps the predicted level
instead of equalising loudness (D17).

**Q59. What exactly is the 5-fold cross-validation? Do we train 5 times?**
Yes. The 184 materials are divided into **5 groups of about 37**, stratified by class (each group has a similar mix of
wood, stone, …). For fold k, group k is the test set; of the remaining ~147 materials, 15 % (~22) are held out for
validation and ~125 are used for training.
- Every model is trained **5 times from scratch**, once per fold (M2 is itself 5 seeds, so 25 networks in total).
- Validation materials are used for early stopping and tuning; test materials are never used in training or choices.
- At the end, **every one of the 184 materials has exactly one test score**, from a model that never saw it; we report
  the mean over the 184.
- Why not a single split: 37 test materials would give a noisy number that depends on which 37 were drawn.
  Cross-validation tests on all 184 and still never tests a model on its own training materials.

**Q60. In target S4, what do "d_z ≥ 0.7" and "N = 20" mean?**
N = 20 is the number of participants. d_z is the effect size for a **paired** comparison (each person rates both ours
and the baseline):
1. for each participant, average their ratings over the 10 materials, for ours and for the baseline;
2. take the difference per participant, d (e.g. 72 − 60 = +12);
3. d_z = mean(d) / SD(d) over the 20 participants.

Example: mean difference 10 points, SD across people 14 points → d_z ≈ 0.71. d_z measures how **consistently** people
prefer ours, not just by how much. Conventional labels: 0.2 small, 0.5 medium, 0.8 large.
The pairing of 0.7 with 20 people is a **power** calculation: with N = 20 and α = 0.05, a true effect of d_z = 0.7 is
detected 84 % of the time. Smaller effects need more people (d_z = 0.5 needs about 34). So S4 is stated honestly for
what 20 participants can show: a clear, large preference (see also Q49).

**Q61. Walk through the pipeline figure (slide 11 / Fig. 1): what is the data at each step?**
Top row, the audio model M2:
- **Contact sound** (1 s, 44.1 kHz): 44,100 samples of the microphone signal of a finger sliding on the surface.
- **Log-mel spectrogram** (16 kHz, 64 bands, 10 ms frames, 64 × 101): the sound is resampled to 16 kHz and cut into
  short overlapping frames every 10 ms (101 frames in 1 s). In each frame the energy in **64 bands spaced like human
  hearing** ("mel") is measured and taken in dB (log). Result: a 64 × 101 image, frequency × time.
- **Audio CNN** (0.22 M parameters per network, 5-network ensemble): 4 convolution blocks pool along frequency only
  (keeping time resolution), then 2 dilated 1-D convolutions along time let each output frame hear about **±70 ms**.
  The output head gives **84 dB values for each of the 101 frames**. Five networks trained with different seeds are
  averaged.
- **Vibration spectrum** (84 values, dB, 20–1000 Hz): the 101 frame spectra are averaged (in power) into one 84-value
  spectrum. The 84 bins are the metric's grid: at 3 kHz with a 256-sample window the bins are 11.7 Hz apart, and 84 of
  them lie between 20 and 1000 Hz.
- **Shaped noise** (3 kHz): 1 s of white noise (3,000 samples) whose frequencies are scaled so its power matches the
  predicted spectrum (C2). The phase is random, which is fine because the skin does not feel phase.
- **Actuator**: this waveform is what participants will feel.

Bottom row, the image path of AI1:
- **Surface photo** (350 crops per material): close-up crops of the material's photo.
- **DINOv2-S (frozen) + small trained branch**: DINOv2 turns a crop into a 384-number description (one random crop per
  training step; the mean over all crops at test time). A small trained layer maps it to **84 dB corrections**.
- **Image term added at the output**: the 84 corrections are added to every frame of the audio output, nudging the
  spectrum up or down.

Dashed box, scoring: the Welch PSD of the played waveform (20–1000 Hz) is compared bin by bin, in dB, with the real
recording's; the root-mean-square difference is the LSD, computed on unseen test materials only.

**Q62. What is DINOv2-S?**
A pretrained image model from Meta AI (Oquab et al., "DINOv2: Learning Robust Visual Features without Supervision",
2023). It is a Vision Transformer trained by **self-supervision** on about 142 million images without labels: it learns
to give matching descriptions to different views of the same image. "-S" is the small version (ViT-S/14, about 21 M
parameters, a 384-number embedding per image). Its features are known to be strong and general, including texture.
We keep it **frozen**: with about 125 training materials per fold we cannot train an image network, so we reuse its
general description of the surface and train only a tiny layer on top. ResNet-50 was the alternative; DINOv2 was better
on validation (5.50 vs 5.76 dB, D10).

**Q63. Zhan has 16.7 M and Cai 170 M parameters. How could they be trained on a 6 GB laptop GPU, and why not make our
model as big?**
GPU memory is mostly the parameters, the optimiser's copies of them, and the activations of one batch:
- **Zhan (16.7 M)**: about 67 MB of weights, roughly 270 MB with Adam's extra state; batch 5. Fits easily, about
  **20 min per fold**.
- **Cai (170 M)**: about 680 MB of weights, roughly 2.7 GB with Adam; batch 8. Fits, but is slow (≈ 0.4 s per step).

Where the hardware **did** limit us is Cai's training length: the paper trains 720,000 steps on 256 × 256
spectrograms, which would take about 80 h per run on this GPU (and we need 5 runs). We used 128 × 128 inputs (which
also match our 1 s clips at 3 kHz) and 6,000 steps (≈ 40 min per fold), chosen from a learning curve: Cai's validation
error stopped improving after 1,000–2,000 steps, so longer training would mostly memorise more (docs/11). This is an
honest caveat: B5 is an adapted re-implementation, not the exact published run.
Our own model is small because **data, not size or hardware, is the limit**: width 16 → 32 gained 0.05 dB, width 64
gained nothing (4.01 vs 4.00 on validation), and Zhan's much larger network is not better (Q45, Fig. 8).

**Q64. Why are the vibration powers in Fig. 3 negative?**
They are in decibels, 10 · log₁₀(power), which is negative whenever the power is below 1 unit. The accelerometer values
are small (standard deviation ≈ 0.04–0.07 in the raw units, undocumented but probably g), so the power per frequency
bin is around 10⁻⁵–10⁻⁶, i.e. −50 to −60 dB. Only differences matter: −40 dB is 10 times the power of −50 dB. LSD is
built from differences between real and generated spectra, so the unknown unit cancels completely.

**Q65. What does "Wilcoxon p_holm = 0.074" (ours vs Zhan) show, and how is it calculated?**
The question: across materials, is our model reliably better than Zhan's, or could a difference this small be chance?
The **Wilcoxon signed-rank test**:
1. for each of the 184 materials, d = LSD(ours) − LSD(Zhan) (negative = we did better);
2. rank the materials by |d|, smallest to largest;
3. sum the ranks of the materials where we won and of those where Zhan won;
4. if the two models were equal, the sums would be about the same; the p-value is the probability of an imbalance at
   least this large when they are equal.

It uses ranks, so a few extreme materials (tar) cannot dominate, and it is paired, so it compares both models on the
same material, which removes "some materials are hard for everyone".
**Holm correction**: S1 compares our model with five baselines (B0, B1, B2-A, B3, B4). With five tests, the chance that
one looks significant by luck grows. Holm sorts the five p-values and multiplies the smallest by 5, the next by 4, and
so on. Zhan's comparison had the largest p-value, so its multiplier is 1: raw and Holm p are both 0.074.
Meaning: 0.074 > 0.05. We are ahead on average (4.34 vs 4.43) and win on 99 of 184 materials, but we cannot claim to be
better on raw LSD, so S1 is not met. On shape the same test gives p_holm = 1.2 × 10⁻⁷: there we are clearly better.

**Q66. What is "mean gain −0.13 dB, 95 % CI [−0.25, −0.005]" for the image?**
The gain per material is LSD(audio + image) − LSD(audio only); negative means the photo helped (lower LSD is better).
The mean over the 184 materials is **−0.125 dB**.
The 95 % confidence interval comes from the **bootstrap**:
1. draw 184 materials **with replacement** from our 184 (some appear twice, some not at all);
2. compute the mean gain of that resampled set;
3. repeat 10,000 times;
4. the middle 95 % of the 10,000 means runs from **−0.247 to −0.005**.

Meaning: the whole interval is below zero, so the data are consistent with "the photo helps", and S3 is met by the
rule frozen in advance. But the upper end almost touches zero, so the gain is small and fragile: 92 materials improved
and 92 got worse, and the mean is driven by a few big rescues (tar, iroko, rosewood). Hence the wording "the image
helps on a few large failures".

**Q67. What is the whole-clip level offset (post-hoc P3+P4), and why was it not kept?**
The problem it targeted: the largest remaining error is the overall **level**, but in M2 each output frame hears only
about ±70 ms of sound, while "how strongly this material vibrates" is a property of the whole clip.
The change (`global_level` in the code):
1. average the CNN's internal features over all 101 frames, giving one summary of the whole 1 s clip;
2. a small extra layer turns it into **one number in dB**;
3. that number is added to all 84 frequencies of every frame, moving the whole spectrum up or down (louder or quieter)
   without changing its shape;
4. the new layer starts at **zero**, so training starts from exactly M2 and only learns an offset if it helps.

Outcome:

| | Validation | Test raw | Test shape |
|---|---|---|---|
| M2 (frozen) | 4.00 | 4.34 | 2.73 |
| M2 + level offset | 3.89 | 4.32 (p = 0.77) | 2.80 (worse, p = 0.006) |

On validation it gained 0.11 dB, over twice the 0.05 dB bar, so by the pre-set rules it was adopted and given its one
test run. On test the gain almost vanished and shape got slightly worse (probably because the rest of the network
re-adapts during joint training; the offset itself is the same at every frequency and cannot change the shape).
The reason is **selection optimism**: the change was picked because it scored well on the same 22 validation materials
used for early stopping, so part of the 0.11 dB was luck on those materials. The single test run is the honest check,
and it said "no real gain", so the frozen M2 / AI1 remain the models for the stimuli. This is a point in our favour:
the protocol caught an improvement that was not real (see also Q46).

## D12. Round 2: metrics and splits of the prior papers (added 2027-01-01)

**Q68. How do you do on the metrics of Zhan and Cai?**
With the frozen models we were clearly behind Zhan on the spectrogram metrics (RMSE 0.35 vs 0.265). With the final model we are slightly ahead on RMSE (0.255 vs 0.265,
p = 2.5e-5), level on SSIM (0.52 vs 0.51), and behind on the amount of fluctuation (0.86 vs 0.76 dB). On Cai's classifier nobody succeeds: 2 % of our outputs and 4 % of Zhan's are
recognised as the right material, against 59 % of real recordings.

**Q69. Why do you say waveform RMSE is not valid?**
It compares the signals sample by sample. Two recordings of the same surface never have their peaks at the same instant, so they look unrelated, and then the
quietest output has the smallest error. Pure silence scores 0.110, better than every model and better than a real recording (0.154). A metric that silence wins cannot rank
vibrations.

**Q70. How much harder is a new material than a known one?**
For the frozen models 0.63 dB (M2) and 0.72 dB (AI1), for the final model 0.61 dB, measured on the same 53 materials and the same recordings. About 0.15 dB of that is only the effect of more
training materials.

**Q71. Why not use the same random split as the papers?**
Because it leaks. Many recordings in this database overlap, so a random split puts parts of one recording into training and test. We measured it: scores look 1.2–1.6 dB better.
That measures memory. We show it once, as a warning.

**Q72. Why does Zhan's model give a different number every time?**
One operation in the network (reflection padding) has no repeatable version on the GPU in PyTorch. Same seed, same start, slightly different gradients. The average over 184
unseen materials hardly moves (4.43 and 4.44), but on the 53 seen materials five runs gave 3.64 to 4.17 dB. So we claim no win over Zhan on seen materials.

**Q73. What did the steel tip show?**
The approach also works for a tool. On 184 unseen materials the final model gets 5.29 dB, Zhan 6.31 (p = 1e-8). Nothing was chosen on steel data. Limits: sound and vibration of the steel
tip were not recorded in step, so timing cannot be judged; on the 20 seen steel materials Zhan's model is ahead (4.62 vs 5.25, not significant; significantly better than our
sound-only version, 5.62).

## D13. Round 3: the final model (added 2027-01-01)

**Q74. You play back the recorded sound. Isn't that cheating?**
No, for three reasons.
- The sound is the *input* of the task. The system is allowed to use it; the real vibration is never used.
- The sound alone is not the vibration. Shifting the sound into the tactile range by rules (B0) gives 23 dB, and the sound filtered to the *average* spectrum (global mean) gives 6.75 dB. With our predicted
  spectrum it gives 3.94. The prediction is what makes it right.
- Zhan's model also gets its timing from the sound: its input is the sound's spectrogram, frame by frame.

**Q75. How does the playback work, in one minute?**
Like a voice: the vocal cords make a raw sound, the mouth shapes it. The recorded sound is our raw signal. We cut it into short windows, replace its average
strength in every frequency band by the predicted one, keep 60 % of its rise and fall, and put it together again. A last filter makes the spectrum exactly the predicted one.
The model decides which frequencies and how strong; the sound decides when.

**Q76. Why does Zhan's model get your playback too?**
To be fair. Otherwise one could say that our advantage is only the playback. With it, Zhan's model improves from 4.44 to 4.32 dB, and we are still 0.38 dB better. So the better spectrum
is our model's own contribution, and the timing is the contribution of the playback.

**Q77. What is the kernel model, and why does averaging help?**
A classical regression: the prediction for a new sound is a weighted mix of training spectra, with more weight for similar sounds and photos. It learns in a different way from
the neural network, so its errors differ in size even where both miss the same materials. Averaging two such predictions removes part of the error: 4.09 and 4.02 alone, 3.94 together.

**Q78. 3.94 dB is lower than the 3.99 dB of another real recording. Is your output better than real?**
No. A single real recording has its own random deviation from the material's average. A prediction close to the average avoids that, so it can score lower without being more real. The average of the
material's own recordings would reach 3.72 dB. The difference between 3.94 and 3.99 is not significant, and a classifier still recognises real recordings (59 %) and not ours (2 %).

**Q79. So is S1 met now?**
No. S1 was a promise about the models frozen in December, tested once: 4.34 vs 4.43, p = 0.074. Round 3 was designed after seeing those results, so we call it post hoc. The
sound-only version of round 3 does beat Zhan on raw LSD (4.08 vs 4.44, p = 2e-6), and we report that next to S1, not instead of it.

**Q80. You had seen the test results before round 3. How do we know you did not tune to the test set?**
We cannot remove that doubt completely, and we say so. What we did against it:
- all choices on validation materials, with rules written down and committed before the test run;
- one test run only, every number reported, also the ones we lose;
- an exam on 15 materials that no model and no decision had used. It points the same way (0.74 dB), but 15 materials are too few for significance.

**Q81. Why is the exam not significant although the difference is larger than in the test?**
Significance depends on the size of the difference, on how much it varies, and on the number of materials. The difference is 0.74 dB, but single materials range from −2.8 to +1.3 dB, and there are only 15. Ours is
better on 10 and worse on 5 (most on PET and porcelain). The test fixed in advance gives p = 0.11. The 95 % interval of the mean excludes 0 ([−1.34, −0.13]), but we do not switch to another
judge after seeing the result.

**Q82. Why does the kernel model not help on known materials?**
It is a smooth average over similar materials. For a new material that is a good guess. For a known material the network has learned that material itself, and mixing in an average pulls the
prediction away from it (finger 3.39 → 3.47, steel 4.71 → 5.25; neither is significant).

**Q83. Where is Zhan's model still better?**
- Amount of fluctuation: 0.76 vs 0.86 dB error.
- Worst cases: 4 materials above 8 dB, ours 6.
- SPQI: slightly better with our playback on the finger, and in both versions on the steel tip.
- Steel tip: spectrogram RMSE as published (0.309 vs 0.319), and the 20 seen materials.

**Q84. Would this work live, on a device?**
In principle yes: in live use the sound and the vibration happen at the same moment, which is what the playback needs. Not tested: the delay (our code works on finished 1 s clips) and background noise
in the microphone.

**Q85. Which version goes into the experiment?**
Not decided yet (Parth and the supervisor). Suggestion: the final model as "ours", Zhan's model as published, and the same predicted spectrum played with noise as an extra condition. Only that
comparison shows whether people feel the timing.

---

# Part E — Glossary

- **Accelerometer**: sensor measuring vibration (acceleration); here, on the finger, at 3 kHz.
- **AdamW**: a gradient-descent optimiser (Adam) with weight decay applied separately.
- **Aligned pair**: a sound and a vibration from the same stroke, after undoing the per-instance time lag.
- **AST**: Audio Spectrogram Transformer, a pretrained audio network (AudioSet).
- **Bootstrap CI**: a confidence interval made by resampling the data with replacement many times.
- **Carrier**: the raw signal that is filtered to the predicted spectrum: noise until round 2, the recorded sound since round 3.
- **Ceiling / floor**: the best and worst realistic references (another real recording of the same material / of a
  random other material).
- **Closed gap**: position between floor (0 %) and ceiling (100 %).
- **Copy group**: recordings whose vibrations are identical or sign-flipped copies (|NCC| ≥ 0.97).
- **Cross-validation (k-fold)**: split the data into k parts; train on k − 1, test on the remaining one; repeat k times.
- **dB (decibel)**: 10·log10 of a power ratio; a difference of 3 dB is a factor of 2 in power.
- **DINOv2**: a self-supervised vision transformer (Meta, 2023), used frozen as the image encoder.
- **Early stopping**: stop training when the validation error stops improving; keep the best epoch.
- **Ensemble**: average of several networks trained with different seeds.
- **Envelope**: the slowly varying strength of a signal over time.
- **Envelope correlation**: does the strength of the output rise and fall together with the real one? 1 = perfectly, 0 = not at all.
- **Griffin-Lim**: an algorithm that recovers a waveform from a magnitude spectrogram by estimating a consistent phase.
- **Holm correction**: adjustment of p-values for several tests at once.
- **Kernel ridge regression**: a prediction made as a weighted mix of training examples, with more weight for similar ones.
- **KID**: how different a whole set of generated spectrograms looks from a set of real ones (lower is better; 0 = no difference).
- **Level**: the overall strength (energy) of a vibration in 20–1000 Hz, in dB.
- **Log-mel spectrogram**: a time–frequency picture of sound on the perceptual mel frequency scale, in dB.
- **LSD (raw / shape)**: root-mean-square dB difference between two spectra (with / without the overall level).
- **Oracle material mean**: the exact average spectrum of the test material, unknowable in practice; a reference.
- **Out-of-fold prediction**: a prediction for a material made by the fold model that did not see it.
- **Piece**: recordings that share samples (overlapping windows of one recording).
- **Post hoc**: designed after seeing test results; labelled and reported separately.
- **PSD (power spectral density)**: how a signal's power is distributed over frequency.
- **Rank-biserial r**: effect size for the Wilcoxon test (−1 to +1).
- **Ridge regression**: linear regression with a penalty on large weights.
- **Shaped noise**: white noise filtered so that its spectrum equals a given spectrum.
- **SpecAugment**: augmentation by masking random frequency bands and time spans of a spectrogram.
- **Validation set**: data held out from training and used only to choose settings and stop training.
- **Welch's method**: PSD estimate by averaging the spectra of overlapping windowed segments.
- **Wilcoxon signed-rank test**: a non-parametric paired test based on the ranks of differences.
