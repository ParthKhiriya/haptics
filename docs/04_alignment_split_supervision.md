# 04 — Alignment, data split and supervision: three decisions before the architecture

*Written 2026-12-13 (Step 2). Answers three questions from Parth. Every number below comes from the
scripts in `analysis/step2_alignment/` run on the official 184 materials × 5 instances (920 sliding
recordings per tip), unless a paper is cited.*

> **Update 2026-12-16 (Day 1):**
> - **The lag rule is explained.** The database cut the five vibration windows every 0.50 s but the
>   five sound windows every 0.34 s. The difference, **0.16 s per instance**, is the step of the lag rule.
>   It is a cutting error in the database, which our per-instance shift undoes.
> - **Recomputed with the file-name instance index** (the struct field is wrong in 11 materials):
>   **769 / 920** bare-finger clips are coupled (was 743), in 180 materials.
> - The ≈ 10.5 min of aligned clips **overlap each other** (neighbouring windows share samples), so the
>   unique aligned signal is shorter.
> - §2 (seen-material split): instances overlap, so holding out an "instance" leaks. See the
>   `docs/05` amendment.

| Script | What it does | Output |
|---|---|---|
| `align_184.py` | Part 1: whether sound and vibration share the same copy structure. Part 2: for every recording, its own sound vs a control (the sound of a random **other** material). Tests: waveform cross-correlation, log-envelope cross-correlation, Zhan-style CCA on MFCCs, magnitude-squared coherence at 0 ms and at a 43 ms lag. | `out/align_184.csv` |
| `crosspair_184.py` | Inside each material, vibration of instance *i* vs sound of instance *j* (all 5 × 5 pairs), coherence at the 43 ms lag. | `out/crosspair_184.csv` |
| `lag_per_instance_184.py` | For each recording, the sound shift (−450…+450 ms) that maximises coherence, plus a control. | `out/lag_per_instance_184.csv` |
| `coupled_subset_184.py` | Scores each recording at its instance's lag; writes the list of coupled (alignable) recordings with their lag and usable duration. | `out/coupled_184.csv` |

Reproduce by running them in that order from `analysis/step2_alignment/` with the project venv's
Python. `align_184.py` takes ≈ 30 min, `lag_per_instance_184.py` ≈ 10 min, the others < 1 min.

**The control is the key idea.** A score means nothing alone. It means something only if the real pair
scores higher than pairs that *cannot* be related (sound from a different material). Below, a
recording counts as "aligned" if its score is above the **99th percentile of the controls**. So about
1 % of unrelated pairs pass by chance; that is ≈ 9 of 920.

---

## 0. Short answers

1. **Q1 (align the 184 with Zhan's CCA and claim novelty).** Your main idea is more right than I first
   said. Two of the four details are wrong.
   - *Right: the 184 bare-finger sliding data can be aligned.*
     - **743 / 920 recordings (81 %), in 180 / 184 materials,** show a clear sound–vibration coupling once
       each instance gets its own lag.
     - The lag follows a strict rule: **lag(I*n*) ≈ 43 + 160·(*n* − 3) ms**. That gives I1 −277, I2 −117,
       I3 +43, I4 +203 and I5 +363 ms.
     - The 43 ms for I3 is the same latency we measured on the taps.
     - So the stored audio clips are cut with an offset that grows by ≈ 160 ms per instance. That offset
       is a property of how the database was cut, and we can undo it.
   - *Wrong (1): Zhan's CCA does not work as a test.* CCA on MFCCs gives **0.89 for real pairs and 0.87
     for unrelated pairs**. We find the alignment with coherence against a control instead.
   - *Wrong (2): the steel-tip set cannot be aligned.* Its sound and vibration are not coupled at any
     lag (chance level).
   - *Caveat: alignment gives frame-level, not waveform-level, supervision.* Even after alignment, only
     about a quarter of the vibration (median coherence 0.28) is linearly predictable from the sound.
   - *Caveat: "a new dataset" alone is not novelty* that a WHC reviewer will accept. The novelty is in
     other places (Section 1.5), and the alignment audit is one of them.
2. **Q2 (split).** The unseen-material split should be the **primary** evaluation. The seen-material
   split (held-out instances, after removing duplicates) is a **secondary**, in-distribution condition.
   The perceptual experiment uses unseen materials. **This is the decision we must make together
   before the architecture** (Section 2.5).
3. **Q3 (training without alignment).** Supervised learning needs pairs (x, y). It does **not** need y
   to be time-aligned with x, provided the loss ignores what we do not know (the time shift and phase).
   For a 1 s texture clip, the target is the **spectrum** (PSD, band energies, envelope statistics). It
   is the same whatever the time shift. At playback we synthesise a waveform with that spectrum. This is
   how texture rendering has been done since Culbertson et al. (2014) (Section 3).

---

## 1. Q1 — Can we align the 184 the way Zhan et al. aligned LMT-69, and is that our novelty?

### 1.1 What you got right

- **Zhan et al. (2024, IEEE TIM) aligned the sound and vibration of the LMT-69 *testing* set with CCA on
  MFCCs.** They could do it because those two signals were recorded **during the same stroke**, with a
  constant delay between them.
- **The ToH 2020 paper says the 184 sound and acceleration were also recorded in parallel during the
  same TU1 scan, and cut at the same indices.** So it is reasonable to expect a fixed delay there too.
  The 108 is different: there, sound and vibration come from different strokes (see `docs/02`).
- **The images are material-level anyway.** The same 184 data therefore supports both problems:
  audio → vibration, and audio + image → vibration.

### 1.2 Correction to what I told you before

In `CLAUDE.md` and `docs/01` I wrote that 184 sliding synchronisation was "unverified". It is now
measured. The analysis went in three rounds, and each round corrected the previous one. Keep this in
mind if you ever see the earlier numbers.

**Round 1: one fixed lag for all recordings** (`align_184.py`, bare finger, `accelDFT` vs `sound`):

| Test | Real pair, median [5 %, 95 %] | Control, median [5 %, 95 %] |
|---|---|---|
| Waveform cross-correlation, max over ±150 ms | 0.092 [0.044, **0.411**] | 0.064 [0.032, 0.132] |
| Log-envelope cross-correlation | 0.270 [0.160, 0.625] | 0.244 [0.157, 0.434] |
| **CCA on MFCCs (Zhan-style)**, max over lag | **0.893** [0.837, 0.978] | **0.870** [0.836, 0.925] |
| Coherence 20–1000 Hz, 0 ms | 0.050 [0.034, 0.076] | 0.046 [0.033, 0.064] |
| Coherence 20–1000 Hz, **sound delayed 43 ms** | 0.056 [0.038, **0.389**] | 0.048 [0.035, 0.066] |

The medians are almost equal, but the upper tail of the real pairs is far above anything a control
reaches.

- At 43 ms, **293 / 920** recordings pass the coherence threshold. By chance we would expect ≈ 9.
- Their waveform cross-correlation lag has median **43.3 ms**, IQR 38–45 ms.
- Almost all of them were instance **I3** (169 of 184 materials). Instances I4 and I5 never passed.

At this point it looked as if only I3 was usable.

**Round 2: search a wider range of lags** (`lag_per_instance_184.py`, ±450 ms). The I4 and I5
recordings *are* coupled, just at a different lag, and the lag depends on the instance index:

| Instance | Coupled (strict threshold) | Best lag, median [IQR] |
|---|---|---|
| I1 | 92 / 183 | two groups: ≈ **−277 ms** (41) and ≈ +43 ms (46) |
| I2 | 110 / 182 | two groups: ≈ **−114 ms** (71) and ≈ +43 ms (26) |
| I3 | 109 / 184 | **+43 ms** [39, 45] |
| I4 | 106 / 183 | **+203 ms** [199, 205] |
| I5 | 103 / 188 | **+361 ms** [361, 365] |

Positive lag means the sound must be delayed to match the vibration. Negative means the stored sound
starts later in the stroke than the vibration.

**The lag grows by ≈ 160 ms per instance: lag(I*n*) ≈ 43 + 160·(*n* − 3) ms.** The I1/I2 recordings
that sit at +43 ms are probably the ones that share content with I3. In Step 1 we found that I1/I2
are often sign-flipped copies or overlapping cuts. We do not know why the cut offset steps by 160 ms;
the ToH 2020 paper does not describe the cutting code. The rule itself is very regular: the IQRs are
a few ms wide.

**Round 3: score every recording at its instance's lag** (`coupled_subset_184.py`; max of the predicted
lag and 43 ms, against a control at the same two lags):

| | Bare finger | Steel tip |
|---|---|---|
| Coupled recordings | **743 / 920 (81 %)** | 15 / 920 (≈ chance) |
| Materials with ≥ 1 coupled | **180 / 184** | 15 |
| Coupled per instance (I1…I5) | 132, 139, 153, 161, 158 | 1, 1, 0, 0, 13 |
| Coupled instances per material (count → materials) | 5 → 98, 4 → 44, 3 → 13, 2 → 13, 1 → 12, 0 → 4 | — |
| Aligned audio after trimming the shift | ≈ **10 min** | — |
| Median coherence of coupled clips | 0.28 | 0.11 |

Two caveats on the 10 minutes:

- Shifting by the lag costs part of each 1 s clip: I1 keeps 0.72 s and I5 keeps 0.64 s.
- I1/I2 copies of I3 are counted again. After deduplication the figure will be lower.

**Steel tip: no coupling.** The 15 passes are about what chance gives, and the strict wide-lag search
found 4–6 per instance at scattered lags. Treat the steel-tip sound as **not alignable** with the
steel-tip vibration.

### 1.3 What the earlier pairing checks mean now

- The 5 × 5 cross-pairing test (`crosspair_184.py`) used the single 43 ms lag. It therefore found I3
  paired in 169 materials and I4/I5 almost never. With the per-instance lag, I4/I5 are as well paired
  as I3. **The stored instance pairing is mostly correct. What is wrong is the time offset of the audio
  cut.**
- Part 1 of `align_184.py` found that in **53 / 184** bare-finger materials (123 / 184 steel), the copy
  structure of the sounds differs from that of the vibrations. 63 bare-finger instances sit in a
  sound-only copy. That is still true, and it explains part of the ≈ 19 % of bare-finger clips that do
  not couple: a copied sound cannot match two different vibrations.
- Also, about 20 % of clips are quiet or noisy enough that the coupling is below the threshold. The
  coupled fraction is about the same in every class (C1–C8), so this is not one material type failing.

### 1.4 Where you were wrong, or partly wrong

1. **CCA does not *create* alignment, and Zhan's CCA is not a valid test on our data.**
   - CCA finds the lag only when the two signals come from the same event.
   - On our 1 s clips (≈ 200 MFCC frames, 13 + 13 dimensions), it finds a correlation of ≈ 0.87 even
     between a vibration and the sound of a *different material*. That is overfitting: with that few
     frames and that many dimensions, some linear combination always correlates.
   - Zhan et al. report no such control, so we cannot tell how well their alignment worked.
   - **We should not copy their method.** We use coherence (and cross-correlation), always against a
     control. This is a point we can make in the paper.
   - It also shows why a control matters. In Round 1 I would have concluded "I4/I5 are not paired" if I
     had not searched further. A test with a fixed assumption can miss a structure that is really there.
2. **Alignment gives frame-level, not waveform-level, supervision.**
   - Inside the coupled clips, the mean coherence (20–1000 Hz) has median **0.28**, and the
     best single clip is ≈ 0.6. The waveform correlation at the right lag has median ≈ 0.19.
   - Coherence is the fraction of the vibration power at each frequency that a *linear* filter of the
     sound can explain. So about ¾ of the vibration is not linearly predictable from the sound, even
     when aligned.
   - That is not surprising. The microphone records air-borne sound radiated by the surface, the
     finger and the room. The accelerometer records the mechanical vibration of the Texplorer body.
     The two paths share a source but have different, unknown transfer functions and different noise.
   - What alignment *does* give is that the **time course** (frame-by-frame energy, short-time spectrum)
     of the sound and the vibration belong to the same instants. A model can learn "when the sound gets
     louder or brighter, the vibration does too", not only the average spectrum.
   - Zhan et al. also predicted only the **magnitude** (log-Mel spectrogram, inverse-Mel back to a
     waveform). Alignment gave them frame-to-frame correspondence, not phase.
3. **The steel-tip data cannot be aligned.**
   - Only the bare-finger channels (`accelDFT`, `sound`) can be aligned.
   - That is fine: the bare finger is the default condition of the 184, and the perceptual experiment
     also uses the bare finger on an actuator.
4. **"Zhan's method on a new dataset" is not a WHC-level novelty.**
   - Reviewers judge the *question* and the *evidence*, not the dataset name.
   - Changing the dataset is incremental on its own.
   - Our results would also not be comparable with Zhan's. They used a random 8:1:1 split of augmented
     crops from 9 materials, which leaks (`docs/03` §2).
   - What *is* new is the measured, reproducible alignment of a 184-material set (Section 1.5 b), plus
     what we do with it.
5. **Song et al. (2023) predicted friction.** Friction is the TU2 coefficient, essentially one number
   per material, from a separate slide. They predicted it from audio + image of the *wood* class with
   random within-material pairing. Predicting **vibration** from audio + image is indeed different. But
   the reason is not that sound and vibration "are now aligned": the images are material-level, so
   image → vibration is material-level regardless. The difference is the *output*: a perceptually
   relevant vibration spectrum on an actuator, versus one friction number on an electrovibration
   display.
   - Alignment helps the **audio** branch only, by giving it frame-level targets.

### 1.5 What *is* novel and defensible

Each claim is checked against what we have read (`docs/03`). Zhang 2026 is still unread [A], so claims
(a) and (c) carry a small risk.

- **(a) Audio → vibrotactile generation evaluated on materials the model has never seen,** across all
  8 classes of a 184-material database. Zhan et al. used 9 materials and a random split; their
  "unseen" test had 4 materials.
- **(b) A measured synchronisation audit and an alignment of LMT-184.** It covers:
  - the per-instance cut offset (43 + 160·(*n* − 3) ms);
  - the coupled subset (743 bare-finger clips, 180 materials);
  - that the steel-tip audio is not coupled;
  - that CCA on MFCCs is not a valid detector.

  Released as a list of recordings with their lags, it is a small dataset contribution that other
  groups using LMT-184 can use.
- **(c) An audio vs image vs audio + image ablation for vibration generation,** with the same metrics
  and the same unseen-material protocol. Ujitoko (2018) and Cai (2021) did image → vibration on LMT-108;
  Song (2023) did audio + image → friction.
- **(d) A perceptual experiment against real baselines** (B0–B4 in `docs/03` §7). Zhan's user study had
  10 participants and no baselines.
- **(e) A sound–vibration coherence ceiling** (Section 1.4, point 2). It tells the reader how much of
  the vibration can be predicted from sound at all, so our numbers can be put in context.

### 1.6 How the aligned subset changes the plan

- **Frame-level targets become possible.**
  - Before, I recommended clip-level spectral targets only (Section 3).
  - Now we can also train on **short-time** targets: a log-spectrogram or band-energy envelope of the
    vibration, frame by frame, from the time-aligned sound.
  - This is the main way alignment can help, and it is an ablation we can run: clip-level vs
    frame-level targets.
- **Evaluation of time structure.** On the aligned test clips, we can check whether the predicted
  vibration envelope follows the real one over time, not only the average spectrum.
- **Taps:** align by onset, using the measured 43–45 ms latency (Step 1).
- **What it does not change:**
  - phase is still not learnable;
  - the split question (Section 2) is unchanged;
  - images are still material-level.

### 1.7 Open check

**Why does the cut offset step by 160 ms?** One hypothesis: the five instances were cut from one long
recording, and the audio indices were computed with a slightly wrong rate or a fixed offset per window.
We cannot verify this without the original long recordings or the TUM cutting code. It does not affect
our use: the rule is measured and the lags are stored per recording in `out/coupled_184.csv`. It could
be worth a polite e-mail to the TUM authors, which would also be a good way to confirm the finding.

---

## 2. Q2 — Which split: unseen materials, or 80/20 over instances of all materials?

### 2.1 The two options, stated precisely

| | **A. Unseen-material split** | **B. Seen-material split** |
|---|---|---|
| Train | instances of ~80 % of the materials | ~80 % of the instances of **every** material |
| Test | all instances of the other ~20 % of materials | the held-out instances of the same materials |
| Question it answers | "Given the sound (and photo) of a **new** surface, can we generate its vibration?" | "For a surface in our library, can we generate *another* plausible vibration from a new sound?" |
| Used by | Ujitoko 2018 / Cai 2021 (partly), the standard in material-retrieval work | Zhan 2024, Song 2023 (both random 8:1:1, which is worse than B because crops of one recording end up in train and test) |

### 2.2 Why B is weaker than it looks

1. **Leakage through duplicates.** In the 184, instances are often sign-flipped copies (I2 = −I1) or
   overlapping cuts (Step 1; also Section 1.3 above). A naive 80/20 instance split puts copies of
   training recordings into the test set. B is only valid **after deduplication**. We have checked
   that every material keeps **≥ 3 distinct bare-finger vibrations** (838 distinct in total; overlaps: see update at top), so a
   deduplicated B split is possible: for example, 1 distinct instance per material for test, the rest
   for training.
2. **B degenerates into classification + lookup.** If every test material was seen in training, the
   model only needs to recognise the material from its sound and output that material's average
   spectrum. Baseline **B2 (nearest-neighbour retrieval)** and **B1 (material-mean spectrum)** will be
   very hard to beat, and a reviewer will ask why a neural generator is needed at all.
3. **The perceptual experiment becomes uninformative.** For a seen material, playing back a real
   recording of that material (retrieval) is a near-perfect answer. Participants would compare a
   recording against a recording.

### 2.3 Why A is the right primary condition

- **It is the real cross-modal question.** A new surface has a sound and a photo but no
  accelerometer. That is the use case for "audio/visual → tactile" (content creation, telepresence).
- **It is where the modalities can show their value.** The audio vs image vs audio + image ablation is
  only meaningful when the model cannot memorise the material.
- **The numbers will look worse.** That is honest, and the material-mean and retrieval baselines tell
  the reader what "good" means.

### 2.4 Recommended protocol (for discussion, not frozen)

- **Primary: A, material-grouped 5-fold cross-validation.**
  - 184 materials → ≈ 37 per fold.
  - Stratified by class (C1–C8), so each fold has wood, stones, metals and so on.
  - Brass and bronze (C7_S3_M02/M03, shared recordings) always in the same fold.
  - Only official 184 materials. The fold assignment is saved to `splits/` with a fixed seed.
  - Report mean ± SD over folds.
- **Within each training fold:** hold out ≈ 15 % of the training materials for early stopping and
  model selection (also by material).
- **Perceptual test set:** 10–12 materials chosen in advance to span the classes and the RA/PC
  spectrum. They are unseen by the model used in the experiment.
- **Secondary: B, deduplicated held-out instance.** One distinct bare-finger instance per material is
  the test, and the rest trains. It is reported as the in-distribution upper bound and for loose
  comparison with Zhan and Song. **The gap between A and B (the generalisation gap) is itself a
  result** worth reporting.
- **Pairing inside training:** use all 5 × 5 within-material sound–vibration combinations as
  (weakly paired) training pairs for clip-level spectral targets (Section 3.3). Use the aligned
  bare-finger pairs (`out/coupled_184.csv`, Section 1.2) for frame-level targets.
- **Deduplication and the aligned list are applied inside each split, never across:** a copy of a test
  recording must not appear in training.

### 2.5 The decision

Options for you and the supervisor:

- (i) A primary + B secondary (my recommendation);
- (ii) A only;
- (iii) B only.

I advise against (iii) for the reasons in Section 2.2.

---

## 3. Q3 — If sound and vibration are not aligned, how can we train a supervised model?

### 3.1 What supervision actually requires

A supervised model learns a map from input x to target y using pairs (x, y). Two conditions matter:

1. **y must depend on x.** Each y must really belong to its x: the same material, the same kind of
   contact.
2. **The loss must compare only what x can predict.** If the loss asks for something the input cannot
   determine, the model learns the *average* of all possible answers.

Pairing can exist at four levels. Each level supports a different kind of target:

| Pairing level | What is shared | Target that can be learned | Available in the 184? |
|---|---|---|---|
| Sample (phase-exact) | same stroke, same instant | the waveform itself | **No.** Coherence is ≤ 0.6 even in the best clips. |
| Frame (≈ 10–50 ms) | same stroke, known delay | short-time spectrogram, envelope | **Yes, for 81 % of bare-finger clips** (743, after undoing the per-instance offset; ≈ 10 min). Not for the steel tip. |
| Recording (1 s) | same surface, same scan | clip spectrum, band energies, statistics | Yes, where the pairing is correct |
| Material | same surface, different strokes | material spectrum / distribution | **Yes, everywhere** (all 5 × 5 pairs) |

### 3.2 Why the old models predicted almost nothing (PCC ≈ 0.2)

- If the target waveform is shifted by an unknown time τ, the L2-optimal prediction is the average of
  y(t − τ) over all τ.
- For a texture vibration (zero-mean, random phase), that average is **≈ 0**.
- So a waveform L2 loss trained on unaligned pairs pushes the network towards a quiet, smoothed output.
  This matches the old code's PCC ≈ 0.2. It is not a training bug; the target was impossible.

### 3.3 What we do instead: shift-invariant targets

- **A 1 s sliding clip is close to a stationary random signal.** What a person feels from it is mainly
  its **power spectrum** (how much energy in which frequency band) and its envelope statistics.
  Sinusoids with random phases and the same amplitudes feel the same, because the skin's
  mechanoreceptors respond to energy in bands (RA ≈ 5–50 Hz, PC ≈ 40–1000 Hz), not to phase.
- **The magnitude spectrum does not change with a time shift:** |FFT(x(t − τ))| = |FFT(x(t))|. A target
  defined on the spectrum is therefore the same whether or not the clips are aligned.
- **Training pairs:** (sound clip of material m, vibration clip of material m), all 5 × 5 combinations.
  This is "weak pairing". Song (2023), Cai (2021) and Neshov (2026) all did this.
- **Targets:**
  - log-PSD (Welch, 20–1000 Hz, e.g. 64 log-spaced bins);
  - plus RMS level and RA/PC band energies, so loudness is learned explicitly.
- **Loss:** log-spectral distance (LSD) on the PSD, plus band-energy terms. These are exactly the
  objective metrics frozen in `docs/03` §7.3, so we train on what we evaluate.
- **From spectrum to waveform:** shape white noise with the predicted spectrum (or fit an
  auto-regressive filter and drive it with noise), then band-limit and equalise for the actuator.
  This is how data-driven texture rendering has worked since **Culbertson, Unwin & Kuchenbecker
  (2014)**. They model each texture vibration with an AR model, play back filtered noise, and the
  original phase is never used. Griffin-Lim with random initial phase is an alternative when a
  time-varying spectrogram is predicted.
- **Not identical, but similar.** The generated vibration will never match the recording sample by
  sample, and it does not need to. The perceptual experiment asks whether it *feels like* the real one.
  That is also why waveform metrics (PCC, waveform SSIM) are not our main metrics.

### 3.4 Where alignment matters, and what we now have

- **Taps (transients):** the timing of the impact matters. We align by onset (≈ 43–45 ms latency),
  and the loss can be computed on the energy envelope.
- **Time-varying sliding** (speed or pressure changes within the clip): this needs frame-level
  pairing. The bare-finger 184 now provides it for 81 % of clips (Section 1.2).
- **So the bare-finger data supports both levels of supervision:**
  - (i) clip-level spectral targets, on all pairs including the 5 × 5 weak pairs;
  - (ii) frame-level short-time spectral targets, on the aligned pairs.

  Neither level needs the phase. Whether (ii) beats (i) on unseen materials is an experiment, not an
  assumption.

### 3.5 One step further (optional, only if time allows)

- The vibration of material m is not one fixed spectrum but a *distribution*: five strokes give five
  different spectra.
- A deterministic model predicts the mean of that distribution. A **generative** model (conditional
  VAE, GAN or diffusion over spectra) can sample from it.
- Given the 2026-12-20 software deadline, the deterministic spectral model plus filtered-noise
  synthesis is the realistic main method; the generative version is a stretch goal.

---

## 4. Open items

| Item | Status |
|---|---|
| Split decision (Section 2.5) | **needs Parth + supervisor** |
| Cause of the 160 ms-per-instance offset (Section 1.7) | unknown; optional e-mail to the TUM authors |
| Deduplicated + aligned bare-finger list, per split | to build once the split is decided |
| Zhang 2026 (Displays): not accessible to us | one option is to e-mail the corresponding author for a copy; until then it stays [A] in `docs/03` |
| LMT-69 download (to compare its sync with the 184) | open decision from `docs/03` §7.6; less needed now that the 184 bare-finger data has a coupled subset |
