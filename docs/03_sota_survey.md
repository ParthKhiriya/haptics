# Step 2: State of the art in audio → haptic and image (+ audio) → haptic generation

*Study guide for both BTP team members. **Draft 2, 2026-12-13.** It is the first half of Step 2:
what others have done. The second half, a frozen baseline and metric specification, is proposed in
Section 7 and needs your decision.*

> **Changes in draft 2.** Four more papers were read in full from `context/`: Zhan et al. 2024
> (TIM), Song et al. 2023 (TIM), Hassen & Steinbach 2020 (ToH, ST-SIM) and Culbertson et al. 2014
> (ToH). The main corrections:
> - the "closest competitor" (Zhan) used the **LMT-69** database, not the 108 or 184, and a
>   **random split of overlapping crops**, so its numbers are not comparable with ours;
> - the authors are from **Jilin University**, not Beihang;
> - according to Zhan, the LMT-69 *testing* set has sound and vibration **from the same strokes**.
>   That could make the 69 database better suited to audio→vibration than ours (new Section 7.6).
> - Song 2023 used **LMT-184** (88 wood materials) and reports a real audio-only / image-only /
>   fusion ablation.

How far to trust each statement:

| Tag | Meaning |
|---|---|
| **[R]** | **Read** by us in the full text (PDF or full HTML) |
| **[A]** | Only the **abstract** or the publisher page was read; numbers come from it |
| **[S]** | Known only from a **secondary source** (a survey or a citing paper). Verify before quoting to the panel |

Several key papers sit behind paywalls (IEEE Xplore, ScienceDirect) that automated fetching
cannot pass. Section 9 lists them. Please download them through the IITJ library so the [A]/[S]
items can be upgraded to [R].

---

## 0. The short answer

1. **Audio → vibration for *textures* has been done only a handful of times, and never in a way we
   can directly compare against.**
   - The closest work comes from Xiaoying Sun's group at **Jilin University**:
     - **Zhan et al., *IEEE TIM* 73, 2024** [R]. A Residual U-Net maps the log-Mel spectrogram of
       pen-sliding sound to the log-Mel spectrogram of acceleration.
       - Data: the **LMT-69** testing set, 9 materials, with sound and vibration aligned by CCA.
       - Split: a **random 8 : 1 : 1 split of overlapping 3 s crops**, which leaks.
       - Results: waveform "SSIM 0.80"; 10 participants could not tell generated from recorded.
     - Zhang et al., *Displays* 2026: audio + text adjective → vibration, 94.1 % "rendering
       fidelity" [A, still not downloaded].
   - None of them uses a material-level split or releases code.
2. **Audio → vibration in HCI** (Sound2Hap, CHI 2026; HapticGen, CHI 2025) is a *different
   problem*. Their targets are vibrations **designed** from sound by signal-processing rules and
   then rated by people. They are not **recorded** contact vibrations. They teach us how to run
   and analyse a user study, not how to model contact physics.
3. **Image → vibration on the LMT-108 database is a small sub-field.** Ujitoko & Ban 2018, Cai
   et al. 2021 (RA-L), Neshov et al. 2026 (*Sensors*) and others all share one recipe:
   - texture image → conditional GAN → **log-amplitude spectrogram** of Z-axis acceleration →
     Griffin-Lim → waveform;
   - **only 9 of the 108 materials** (one per category);
   - **random splits within each material**, so every test material was seen in training;
   - evaluated with spectrogram-image metrics (classifier accuracy, FID, LPIPS), plus at most one
     small user study.
4. **Audio + image → vibration has not been done.** The nearest is Song, Sun & Liu, *IEEE TIM*
   2023 [R]: audio + image → **friction coefficient** (not vibration) on **LMT-184, wood only (88
   materials)**, with a Transformer.
   - Its ablation: audio-only gives **53 % higher RMSE** than fusion; image-only gives a **73 %
     higher relative error**.
   - Its split is random over augmented crops, not by material.
   - Nobody has published the audio vs image vs audio + image ablation *for vibration*.
5. **No paper on this task evaluates on unseen materials with a proper material-level split.**
   - Zhan's "unseen" test includes 4 new materials, but they come from the same 9 categories as
     training, and the main results use a leaking split.
   - The only 184-based paper (Song) predicts friction, not vibration.
   - The image→vibration papers use the leaking LMT-108 files.

   That gap is our opportunity, and also our main claim.
6. **The classical haptics view: texture vibration should be modelled spectrally.** Culbertson's
   AR models, Heravi et al.'s magnitude-DFT predictor and the GAN papers' spectrograms all treat
   phase as unimportant for sliding. This matches our Step 1 finding that sound and vibration are
   not sample-synchronised.

---

## 1. Map of the field

| Line of work | Input → output | Data | Representative papers | Relevance to us |
|---|---|---|---|---|
| A. Learned audio → texture vibration | contact sound → recorded acceleration | **LMT-69** test set (Zhan); own recordings (Zhang) | Zhan 2024 (TIM), Zhang 2026 (Displays) | **Direct competitors**; Zhan fully specified, so it can be re-implemented |
| B. Audio → vibration for media / UX | any sound → *designed* vibration | AudioSet, ESC-50, BBC, user ratings | Sound2Hap 2026, HapticGen 2025, rule-based converters | Baselines (rule-based) and user-study design |
| C. Image → texture vibration | texture photo → recorded acceleration | **LMT-108** (9 classes), Penn HaTT | Ujitoko 2018, Cai 2021, Neshov 2026, Li 2021, Heravi 2024 | **Direct precedent for phase 2** (image) |
| D. Audio + image → tactile | sound + photo → friction coefficient | **LMT-184** (wood, 88 materials) | Song 2023 (TIM) | The only multimodal precedent; same data as ours, different target |
| E. Action → vibration (+ sound) | force, speed (+ history) → acceleration and sound | own controlled recordings, HaTT | Culbertson 2014, Joolee 2024, Heravi 2024 | Representation and rendering ideas; their input differs |
| F. Perceptual quality metrics | real vs processed vibration → predicted quality | VTQA database | ST-SIM (Hassen & Steinbach), SPQI / VibroMAF (Noll et al.) | **Objective metrics for us** |

---

## 2. A. Learned audio → texture vibration (direct competitors)

### 2.1 Zhan, Sun, Wang, Nai: "Method for Audio-to-Tactile Cross-Modality Generation Based on Residual U-Net", *IEEE Trans. Instrumentation and Measurement* 73:2500414, 2024 (published online Nov 2023), doi 10.1109/TIM.2023.3336453 [R]

*Jilin University, College of Communication Engineering. The nearest published version of our
phase 1. Read this section carefully.*

**Data** (Section IV of the paper):
- They use **LMT-69**: the older 69-surface database with the haptic stylus, 9 categories. We
  don't have it on disk; it is the public `LMT_TextureDB_1.4.zip`, 6.9 GB.
- **Only the *testing* set is used**: 10 recordings per material, made by 10 participants. In the
  authors' words, in that set sound and vibration come from **the same motions**, while in the
  training set they "did not originate from the same motion recordings".
  - This matches what we found in the 108 (Step 1).
- Even in the testing set there is "a notable time delay between the sound and vibration … due to
  recording limitations". They **align each pair with CCA on MFCCs**: they search the time offset
  that maximises the canonical correlation.
  - This is the same latency problem we measured in the 184 taps (≈43–45 ms).
- **9 materials**, one per category: EpoxyRasterPlate, Brick, Brass, Beech, FineRubber, Carpet,
  BumpyFoam, BubbleFoil, FloorCloth.
- Each aligned pair is cut to 7 s. Random **3 s crops** are taken 5 times per pair, and the audio is
  augmented 9 times with frequency masking: 10 × 9 × 5 × 9 = **4,050 pairs**.
- **Split: random 8 : 1 : 1 over these 4,050 pairs.**
  - Overlapping crops of the *same* recording therefore land in both train and test. This is
    exactly the leakage our Step 1 rules forbid.

**Representation and model:**
- Input: **log-amplitude Mel spectrogram** (LMS) of 3 s of audio at 44.1 kHz, 256 × 256.
- Output: LMS of 3 s of acceleration at 10 kHz, 256 × 256.
- Residual U-Net, essentially the pix2pix/CycleGAN generator:
  - 2 down-sampling blocks (3 × 3, stride 2, InstanceNorm, ReLU);
  - **9 residual blocks**;
  - 2 up-sampling blocks; 7 × 7 output convolution with tanh.
- Loss: plain **L2** on the LMS, with no adversarial term. Signals are normalised to [−1, 1].
- Training: Adam (lr 2e-4, linear decay after 25 of 50 epochs), batch 5, about half a day on a
  GTX 3070 Ti; 0.06 s per generation.
- Waveform: **inverse Mel transform** of the generated LMS, which implies Griffin-Lim-style phase
  reconstruction; the details are not given.

**Results:**

| Measure | Value |
|---|---|
| LMS: RMSE / MAE / SSIM | 0.092 / 0.071 / **0.550** |
| Waveform after inverse Mel: RMSE / MAE / SSIM | 0.139 / 0.110 / **0.801** (lowest: Brick 0.497) |
| "Unseen" data: 5 new recordings of training materials + 4 **new materials from the same categories** (Cork, FoamPlate, Cardboard, Jeans); waveform RMSE / MAE / SSIM | 0.147 / 0.130 / **0.823** |

**User study** (10 participants, Tactile Labs MM3C voice coil):
- *Similarity*: real vs real and real vs generated pairs, rated 1–10, for 5 seen and 4 new
  materials.
  - Scores ranged 6.04–7.99, with no significant difference per texture (paired t-tests).
  - Even identical real–real pairs only scored 7–8.
- *Realism* while sliding a stylus on a tablet: 1–10. Generated signals scored 5.77–6.36 for the
  roughest textures, close to the recorded ones.

**Critical reading (what to say to a panel):**
1. **Leaking split.** Random crops of the same 7 s recordings appear in train and test, so the
   "seen" numbers measure memorisation. Only 4 genuinely new materials were tested, all from
   categories seen in training.
2. **SSIM on a waveform is not a meaningful perceptual metric.** The unseen materials score
   *higher* (0.823) than the seen ones (0.801), which suggests SSIM is measuring something other
   than fidelity. It isn't a standard vibrotactile metric (ST-SIM would be).
3. **"No significant difference" with n = 10** is not evidence of equivalence; no equivalence test
   or power analysis is reported.
4. **The statistics have internal inconsistencies.** For example, "F(8,342) = 3.654, p = 0.755" is
   impossible: that F with those degrees of freedom gives p < 0.001.
5. **No baselines at all.** There is no rule-based conversion, retrieval or simpler model, so we
   don't know how much the U-Net adds.

**What we take from it:**
- It is a fully specified architecture (Tables I–II of the paper), so we can **re-implement it
  as baseline B4** and evaluate it on a material-level split.
- The CCA alignment idea is useful.
- Evidence that the LMT-69 testing set may contain *synchronised* sound and vibration (Section
  7.6).
- Their own conclusion: soft materials (cotton, down) make almost no sound, so sound-only
  generation fails there. They suggest adding other sensors, which supports our phase 2 with
  images.

### 2.2 Zhang, Wang, Wu, Fu: "Semantically guided audio-to-vibrotactile rendering: Real-time tactile display and perceptual evaluation", *Displays*, 2026 (doi 10.1016/j.displa.2026.103488) [A]

- **Task:** audio from an on-board microphone during sliding, **plus a text adjective** (e.g.
  "rough") encoded with BERT → acceleration spectrogram → waveform → voice coil.
- **Data:** a synchronised audio–text–acceleration dataset with paired haptic adjectives (details
  unknown).
- **Model:** a dual-stream network fusing log-Mel audio features with linguistic features.
- **Results** [A]:
  - relative RMSE **11.67 % lower than a flow-based model** and **14.52 % lower than a
    condition-guided diffusion model**;
  - user evaluation: **94.1 % "haptic rendering fidelity"** against measured signals;
  - removing the text made it significantly worse (p < 0.001).
- **Caution:** "rendering fidelity" is not a standard metric; we need the paper to know what it
  measures.

### 2.3 What line A tells us

- Our idea is legitimate and current: papers in instrumentation and display journals (2024, 2026)
  work on it.
- Both use **spectrogram-to-spectrogram** models, which matches our Step 1 conclusion.
- **Zhan is the published reference point**, so we must compare against it. Its protocol is weak:
  - a leaking split;
  - 9 materials;
  - waveform SSIM as the headline number;
  - no baselines;
  - n = 10 with non-significance taken as success.

  A rigorous, reproducible benchmark (material-level split, baselines, perceptual metrics) is
  still missing.
- Related background cited by Zhan: Liu, Lu & Culbertson, "Texture classification by audio-tactile
  crossmodal congruence", IEEE Haptics Symposium 2022 [S]. They show audio and vibration of
  texture contact share material information in the frequency domain.

---

## 3. B. Audio → vibration for media and UX (HCI line)

### 3.1 Li & Seifi: "Sound2Hap: Learning Audio-to-Vibrotactile Haptic Generation from Human Ratings", CHI 2026 [R]

*This is the paper our `main` branch was ported from, so understand it well.*

- **Problem:** environmental sounds (dog bark, typing, rain) → a vibration that "matches" the
  sound for a VR or game user. There is **no recorded ground-truth vibration.**
- **Data (Study 1):**
  - 1,000 sounds, each converted by **four signal-processing algorithms**: Frequency Shifting,
    Pitch Matching, Perception-Level Mapping and HapticGen's envelope method;
  - 34 participants rated all 4,000 audio–vibration pairs from 0 to 100 (8,000 ratings), holding a
    Haptuator Redesign voice coil;
  - vibrations rendered at 8 kHz.
- **Model:** a CNN autoencoder.
  - Encoder + quantiser: **pretrained EnCodec, frozen**, on 24 kHz audio. Decoder: **SEANet**,
    trained.
  - *Top-Pair* variant: learns to reproduce the best-rated vibration of each clip. Loss = MSE +
    multi-resolution STFT (FFT 1024/512/256) + Mel L1 + amplitude loss.
  - *Preference-Weighted* variant: pre-trained on a rating-weighted blend of the 4 vibrations, then
    fine-tuned adversarially with a discriminator and a rating loss.
  - 80/20 split of the rated set; augmentation (pitch shift, mixup and others).
- **Results (Study 2, 15 participants, unseen ESC-50 and BBC clips):**
  - match ratings: Baseline (best algorithm per sound class) **58.3** (σ 16.2), Top-Pair **76.3**
    (σ 10.1), Preference-Weighted **73.3** (σ 10.1);
  - repeated-measures ANOVA F(1.43, 20.0) = 10.47, p = .002, η² = .43; both models beat the
    baseline (Holm-corrected p ≈ .01); the two models did not differ;
  - Haptic Experience Index (HXI): significant gains on Harmony, Discord, Realism (Preference-
    Weighted only) and the General Score;
  - objective check: RMSE to the clip-level best vibration 0.335, versus 0.358 to the baseline.
- **Why it doesn't transfer to our problem:**
  - Their target is a *designed* vibration whose envelope follows the sound sample by sample, so a
    waveform loss makes sense there.
  - Our target is a *recorded* contact vibration that is not synchronised with the sound, so the
    same waveform losses chase an unknowable phase.
  - This is a likely reason our ported model reached a waveform PCC of only ≈ 0.2.
- **What we should take from it:**
  1. the four **rule-based audio→haptic algorithms**, which make an essential *non-learned
     baseline*;
  2. the **user-study design**: 0–100 match rating, within-subject, counterbalanced, repeated-
     measures ANOVA with Greenhouse–Geisser correction and Holm post-hoc tests, effect sizes, and
     ≈ 15 participants;
  3. EnCodec as a frozen, pretrained **audio encoder** is a reasonable idea. The decoder and the
     losses are what must change.

### 3.2 Sung, John, Yoon, Seifi: "HapticGen: Generative Text-to-Vibration Model for Streamlining Haptic Design", CHI 2025 [R, partly]

- Text prompt → vibration.
- Trained on **335k audio clips converted into vibrations** by an audio-to-haptic rule, using an
  autoregressive Transformer (MusicGen/AudioGen style) with an **EnCodec tokenizer retrained for
  haptic signals**.
- Then aligned to expert haptic designers' thumbs-up/down votes with **Direct Preference
  Optimization (DPO)**.
- In an A/B study it beat "text-to-audio + automatic conversion" significantly (p < 0.05).
- **Relevance:** low for our task. It confirms, though, that the HCI community treats "audio
  converted by rule" as the default way to create vibration, so our learned model must beat those
  rules.
- Follow-up: *HapticLDM* (arXiv 2605.09971, 2026), a latent-diffusion text-to-vibration model [A].

### 3.3 Rule-based audio → vibration converters (classic baselines)

Summarised from Sound2Hap §4.2 [R]:

| Method | Idea |
|---|---|
| **Frequency shifting** | move the audio spectrum down into the tactile band (≤ 1 kHz) and keep the envelope |
| **Pitch matching** (Kim et al.) | estimate the audio pitch and loudness per segment; drive a vibration whose frequency follows the pitch, mapped into the tactile range |
| **Perception-level mapping** (Lee & Choi, 2013) | map perceived loudness and roughness of audio to perceived vibration intensity and roughness, using equal-loudness and vibrotactile sensitivity curves |
| **Envelope on a carrier** (HapticGen style) | RMS envelope of the audio modulates a fixed ~200 Hz sine, near peak Pacinian sensitivity |

These need no training. They are the "what you get without machine learning" floor that any
learned model must clearly beat.

### 3.4 Related: VibNet and HapticLLaMA (from the supervisor's folder) [R]

- **Lim et al., "Can a Machine Feel Vibrations?", *IEEE ToH* 2025 (VibNet):** predicts *perceived
  roughness, valence and arousal* from a vibration, using a mechanoreceptor-inspired 2-channel
  spectrogram (RA vs PC bands) and an RNN + ResNet dual-stream network. 82 % of predictions fall
  within one SD of human ratings.
  - Possible use: a *learned perceptual metric* ("does the generated vibration feel as rough as the
    real one?").
  - Caveat: it was trained on phone "tactons", not texture recordings.
- **Hu et al., HapticLLaMA:** vibration → natural-language caption. Not a generator. The
  EnCodec-based haptic tokenizer is the only reusable idea.

---

## 4. C. Image → texture vibration (precedent for phase 2)

### 4.1 Ujitoko & Ban: "Vibrotactile Signal Generation from Texture Images or Attributes using GANs", EuroHaptics 2018 [R]

- **Data:** LMT-108 (Texplorer), **9 materials** (one per category), movement acceleration at
  10 kHz, 4 s.
- **Representation:**
  - 512-point STFT, log amplitude, cropped and resized to **128 × 128**;
  - this keeps only **0–256 Hz and 1.625 s**, which throws away most of the Pacinian band;
  - waveform recovered with **Griffin-Lim**.
- **Model:** a ResNet-50 image encoder (ImageNet-pretrained, > 95 % accuracy) turns the image into a
  class-label vector; an AC-GAN-style conditional generator turns label + noise into a
  spectrogram.
  - So the image only selects *which material*; the generator is essentially a **class-conditional
    texture sampler**.
- **User study** (10 participants, pen-type device with an ALPS Haptic Reactor on an iPad, 180
  trials each):
  - **Discrimination:** two stimuli, one real (from the LMT test set) and one generated; "which is
    generated?". Correct rate **47.7 ± 1.5 %** (label input) and **48.2 ± 2.5 %** (image input),
    i.e. chance.
  - **Realism** (0–100 visual analogue scale): real **72.9**, generated **73.1** (label input);
    real 71.4, generated 70.3 (image input); no overall difference.
- **Critical reading:**
  - "Not significantly different from chance" with 10 people is **not proof of
    indistinguishability**. An equivalence test would be needed.
  - The materials were seen in training.
  - The LMT test files overlap the training files (our Step 1 finding).
  - With only 0–256 Hz kept, both stimuli were heavily band-limited, which makes discrimination
    easier to fail.

### 4.2 Cai, Zhu, Ban, Narumi: "Visual-Tactile Cross-Modal Data Generation using Residue-Fusion GAN with Feature-Matching and Perceptual Losses", *IEEE RA-L* 2021 [R]

- **Data:** LMT-108, **9 materials**, Z-axis acceleration at 10 kHz.
  - The first 1 s is dropped (3.8 s left); STFT with a 512-point Hamming window and hop 128; log
    scale; random crops of **256 × 256** (3.24 s).
  - Images: no-flash, grayscale, 256 × 256.
- **Pairing:** images and vibrations are **not recorded together** in LMT-108, so they are
  *randomly* paired within each material ("weak pairing"), giving 18,000 pairs.
- **Split:** **8 : 1 : 1 within each material.** Test materials were all seen in training.
- **Model:**
  - pix2pix-style U-Net generator + PatchGAN discriminator, trained with WGAN-GP;
  - a "residue-fusion" module injects features from a DenseNet-121 material classifier into the
    bottleneck;
  - losses: adversarial + feature-matching + VGG perceptual loss.
- **Results**, visual→tactile (Table I):

  | Model | Accuracy of a real-data classifier on generated spectrograms | FID |
  |---|---|---|
  | pix2pix (baseline) | 40.89 % | 165.60 |
  | full model | **83.78 %** | **48.40** |

- **No user study**, and no evaluation of the time-domain waveform.
- **Code and data:** github.com/shaoyuca/Visual-Tactile-Data-Generation.

### 4.3 Neshov, Tonchev, Manolova, Petkova, Bozhilov: "Visual-to-Tactile Cross-Modal Generation Using a Class-Conditional GAN with Multi-Scale Discriminator and Hybrid Loss", *Sensors* 26(2):426, 2026 [R, partly: tables via a summary of the full text]

- **Data:** LMT-108, **9 materials**, training portion only.
  - Z-axis; STFT 512 / hop 128; 256 × 256 log spectrograms; random within-class pairing (9,000
    pairs);
  - **80/10/10 split at the pair level**, not by material.
- **Model:** pix2pix U-Net with class-conditional BatchNorm at the bottleneck (labels from a frozen
  DenseNet-201, 98.9 % accurate), 3 multi-scale PatchGAN discriminators, adversarial + L1 + feature
  matching.
- **Results** (Table 4, mean ± sd over 10 runs; lower is better):

  | Model | LPIPS | FID |
  |---|---|---|
  | pix2pix | 0.351 ± 0.009 | 52.2 ± 2.0 |
  | pix2pixHD | 0.335 ± 0.011 | 43.6 ± 1.9 |
  | Residue-Fusion GAN (Cai 2021) | 0.320 ± 0.008 | 40.8 ± 1.8 |
  | **Proposed** | **0.311 ± 0.009** | **38.8 ± 1.9** |

- **No user study**; Griffin-Lim waveforms not evaluated (the authors list this as a limitation).
- Shows the state of this sub-field in 2026: **image-metric improvements on 9 seen materials**.

### 4.4 Others in this line

| Paper | What | Status |
|---|---|---|
| Li et al., "Research on visual-tactile cross-modality based on GAN", *Cognitive Computation and Systems* 2021 | end-to-end GAN from texture image to signal, LMT-108; oddly uses the LMT **audio** as the "vibration" signal (1,780 training images) | [A] |
| A CycleGAN-based image→vibration framework on LMT-108 (cited by Cai 2021) | unpaired translation | [S] |
| Heravi, Culbertson, Okamura, Bohg: "Development and Evaluation of a Learning-based Model for Real-time Haptic Texture Rendering", 2024 (arXiv 2212.13332; earlier version ICRA 2020) | GelSight image + force + speed → **magnitude DFT** of acceleration (0.1 s, up to 1 kHz) → phase by SPSI → Haptuator on a Touch stylus; Penn HaTT data | [R] |
| Cao et al., "Vis2Hap", ICRA 2023 | image → height map + friction spectrogram, for a *friction* display (not vibration) | [A] |
| "LMT108-CAP" (arXiv 2603.26804, 2026) | GPT-4o captions for LMT-108 surfaces, for vibration ↔ text | [A] |
| Song et al., "Multi-dimensional texture haptic cross-modal generation… Bi-Mamba", *IEEE TIM* 2025 (doi 10.1109/TIM.2025.3619260) | Jilin University group (Song, Sun et al.); details unknown, PDF not obtained | [S] |

**Heravi et al. in more detail**, because it is the strongest-evaluated texture generator:
- 25 participants on a 1–7 similarity scale. The neural model was **as similar to the real texture
  as Culbertson's AR model** (no significant difference).
- In forced choice it was preferred for 8 of 12 textures (significant for 2).
- For **unseen textures** it replaced the predicted texture embedding with its **nearest neighbour
  among training textures**. The authors found direct extrapolation worked worse.
- **Lesson:** a *nearest-neighbour retrieval* baseline is very hard to beat on unseen materials, so
  we must include one.

### 4.5 What line C tells us

- The **standard representation** is a log-magnitude STFT, 512-point window, of a *single axis*,
  inverted with Griffin-Lim. It is simple, and it fits non-synchronised data.
- The **standard evaluation** is image metrics on spectrograms (FID, LPIPS, classifier accuracy) on
  **seen** materials. No paper tests unseen materials, and only Ujitoko ran a perceptual test.
- **Images and vibrations were never recorded together** in LMT-108, so every image→vibration
  paper pairs them randomly within a material. The model then learns *material identity → typical
  spectrum*, not *this photo → this stroke*.
  - In the 184 the photos are per instance, but the vibrations are partly copies. So the honest
    framing for phase 2 is "photo of a material → typical vibration of that material".

---

## 5. D. Audio + image → tactile (the only multimodal precedent)

**Song, Sun, Liu: "Cross-Modal Generation of Tactile Friction Coefficient From Audio and Visual
Measurements by Transformer", *IEEE TIM* 72:2525912, 2023** [R]. Jilin University; the same group
as Zhan.

**Data: the LMT-184 database we have**, but only the **wood class (88 materials, subclasses
S1–S5)**. The authors chose it because it is the largest class and friction ranges differ a lot
between classes.
- *Audio*: the 1 s bare-finger sliding `sound`, 100 samples trimmed from each end; 10 overlapping
  crops of 22,300 samples per recording.
- *Image*: the 3024 × 4032 photo, cut into 10 non-overlapping tiles.
- *Target*: the **friction coefficient** = `frictionForce` / `normalForce`. This is the TU2
  signal, so a *different* device and slide from the audio (our Step 1 finding). 10 crops of
  2,560 samples.
- The authors state openly that the audio, visual and tactile data were "collected independently".
  So they use **weak pairing**: within each material, crops of the three modalities are paired at
  random. 5 instances × 10 augmentations = 50 samples per material, 4,400 in total.
- **Split: random 8 : 1 : 1 over the 4,400 weak pairs.** Every test material was seen in training,
  and crops of the same recording appear on both sides.

**Model:**
- Input: STFT amplitude **and phase** of the audio (Hamming window 256, hop 64, chosen by a sweep),
  stacked with the RGB tile as a 5-channel image.
- A Swin-style windowed-attention Transformer encoder–bottleneck–decoder predicts the amplitude and
  phase of the friction signal; inverse STFT gives the 1-D friction coefficient.
- Charbonnier (smooth L1) loss; about 4 days of training.

**Results:**
- RMSE of the friction signal **0.0273 (±0.0006)**: 28.5 % better than AVHR (audio–visual-aided
  haptic reconstruction) and 33.3 % better than a convolutional autoencoder.
- **Modality ablation** (Table III):

  | Input | Result |
  |---|---|
  | Audio only | RMSE **53.1 % higher** than audio + image |
  | Image only | average relative error **73.3 % higher** than audio + image |
  | Low-light image | RMSE 24.1 % higher than a normal image; adding audio compensates |

- User study: 12 participants, an **electrovibration touchscreen** (not a vibration actuator),
  ratings of fidelity to the measured friction. The Transformer was best ("92.3 % rendering
  fidelity", two-way repeated-measures ANOVA, p < 0.05).

**Critical reading:**
- The modalities are not recorded together, the pairing is random, and the split is random. So the
  model learns *material identity → typical friction signal*. The RMSE measures closeness to one
  random crop.
- The audio-vs-image comparison mixes two things: how informative each modality is, and how easy
  it is to recognise a seen material from it.
- The ablation reports different metrics for the two single-modality rows (RMSE for audio,
  relative error for image), which makes them hard to compare.

**Relevance:** it is the only multimodal (audio + image) tactile generation paper, and it uses
*our* database. It shows fusion helps for *friction* on seen materials. For **vibration**, on
**unseen materials**, the audio / image / audio + image ablation is still **open**. That is our
phase-2 contribution.

---

## 6. E and F. Classical texture modelling, and perceptual metrics

### 6.1 Culbertson, Unwin, Kuchenbecker: "Modeling and Rendering Realistic Textures from Unconstrained Tool-Surface Interactions", *IEEE ToH* 7(3):381–393, 2014 [R]

- **Recording:** a human moves an instrumented stylus *freely*, like our data. It carries a
  stainless-steel hemispherical tip 1.6 mm in diameter, a Nano17 force sensor and accelerometers,
  recorded at 10 kHz, plus magnetic position tracking.
- **Model:** the acceleration is cut into short, roughly stationary segments. Each segment is
  fitted with an **autoregressive (AR) model**: white noise through an all-pole filter. Each model
  is labelled with its segment's median **force and speed** and stored in a Delaunay
  triangulation.
- **Rendering:** while the user slides a Haptuator-equipped stylus on a Wacom tablet, the AR
  coefficients are interpolated for the current force and speed, and filtered noise is played.
  **The phase is random.**
- **User study:** two groups of 10 participants. The virtual textures **reproduced roughness
  well**, but hardness and slipperiness need other rendering channels.
- Later version: the Penn Haptic Texture Toolkit (HaTT), 100 textures (Haptics Symposium 2014).
- **Lesson:** a vibration = *spectral envelope + noise* is a perceptually adequate representation
  for sliding.
- Our data has no force or speed, so the simple version is **one AR or PSD model per recording**.
  The model's job then becomes *audio → spectral envelope*.

### 6.2 Joolee & Uddin: "A multimodal multitask deep learning framework for vibrotactile feedback and sound rendering", *Sci. Rep.* 2024 [R]

- **Input:** speed, force and direction, plus the recent history of acceleration and sound.
- **Output:** the next sample of both. Transformer encoders.
- **Data:** own recordings of 6 textures with a hand-held tool **guided to target speed and force
  grids**, so close to controlled.
- **User study:** 15 participants; 0–100 similarity to the real texture; identification of the
  matching real texture among six:
  - 52.2 % with vibration only;
  - 41.1 % with sound only;
  - **67.7 % with both** (chance ≈ 16.7 %).
- **Relevance:** the protocol. *Identification among N real materials* is a strong, interpretable
  perceptual test.

### 6.3 Objective perceptual metrics for vibration signals [A]

| Metric | What it is | Notes |
|---|---|---|
| **ST-SIM** (Hassen & Steinbach, *IEEE ToH* 13(1):25–37, 2020) [R] | full-reference: perceptually weighted spectral similarity × temporal similarity (on MSCN-normalised frames), combined as a weighted geometric mean | validated with two subjective tests, 44 subjects, 147 compressed signals from 21 references; correlates with ratings much better than PSNR; built for **codec distortion of the same signal**, so it assumes sample alignment |
| **SPQI** and **VibroMAF** (Noll, Hofbauer, Muschter, Li, Steinbach, 2022) | a spectral perceptual quality index, and a fusion of several metrics | open-source Python package `vibromaf` (`pip install vibromaf`) implements ST-SIM, SPQI and MAF |
| **Log-spectral distance (LSD)** on the PSD | dB difference of power spectra, restricted to 20–1000 Hz | alignment-free; the standard in speech and audio |
| Band-energy error | error in energy per band (e.g. RA 5–50 Hz, PC 40–1000 Hz) | interpretable, perceptually motivated |

**Important for us:** ST-SIM/SPQI were built for "the same signal before and after compression",
which assumes time alignment. Our generated and real vibrations are *different realisations* of a
texture. So:
- use the **spectral** parts and alignment-free metrics (LSD, band energies, spectral centroid,
  roughness proxies) as primary metrics;
- report ST-SIM only as a secondary metric, computed on taps after onset alignment.

---

## 7. What this means for us: proposed baseline and metric specification (draft, needs your decision)

### 7.1 Where we can make a defensible contribution

From the gaps above, a WHC paper could claim:

1. **The first reproducible benchmark for audio → vibrotactile texture generation on a public
   database (LMT-184)**, with a **material-level split** (unseen materials), the data traps from
   Step 1 handled, and code released.
2. **A modality ablation**: audio vs image vs audio + image → vibration. It has not been done
   (Section 5).
3. **Perceptual validation against recorded ground truth** on a voice-coil actuator, which the
   HCI line (no ground truth) and the image line (no or tiny user studies) both lack.
4. **A phase-free, spectral formulation**, justified by the measured lack of synchronisation in
   the data. We can show that waveform losses are ill-posed here, which is a useful negative
   result in itself.

### 7.2 Baselines to implement (all on the same split, all with the same metrics)

| ID | Baseline | Why it must be there | Effort |
|---|---|---|---|
| **B0** | **Rule-based**: frequency-shift and envelope-on-carrier conversion of the contact audio (Sound2Hap §4.2 methods) | the no-learning floor; the community default | ½ day |
| **B1** | **Material-mean**: the average vibration spectrum of *all training materials*, played as filtered noise | shows whether a model learns anything material-specific | 1 h |
| **B2** | **Nearest-neighbour retrieval**: embed the test audio (e.g. a frozen pretrained audio encoder), find the closest *training* recording, output its real vibration | very strong on unseen materials (Heravi et al. needed exactly this); a generator must beat it to justify itself | ½ day |
| **B3** | **Spectral regression**: audio features → vibration PSD / spectral envelope (small CNN or MLP), synthesised as filtered noise (Culbertson-style) | the simplest learned model that respects the data's lack of sync | 1 day |
| **B4** | **Re-implementation of Zhan et al. 2024**: log-Mel → Residual U-Net (2 down, 9 residual blocks, 2 up), L2 loss → inverse Mel + Griffin-Lim | the only published audio→texture-vibration model, fully specified; re-run on a material-level split it becomes our "prior work" row | 1–2 days |
| *Ref.* | **Real–real ceiling**: a different real recording of the same material (other instance, distinct after dedup) vs the test recording | tells us how close "perfect" can get, given natural variability | 1 h |
| *Ref.* | **Wrong-material floor**: real vibration of a random other material | the chance level of every metric | 1 h |

Phase 2 adds the image branch to the best of B3/B4: image-only, audio-only, audio + image.

### 7.3 Objective metrics to freeze (proposal)

Sliding, computed on 20–1000 Hz, after resampling everything to 3 kHz:

1. **Log-spectral distance (dB)** between generated and real PSDs (Welch). **Primary.**
2. **Band-energy error (dB)** in the RA (5–50 Hz) and PC (40–1000 Hz) bands.
3. **Spectral centroid error (Hz)**, as a proxy for perceived "pitch" or roughness.
4. **RMS level error (dB)**, for intensity.
5. **Material retrieval accuracy**: does the generated vibration's spectrum retrieve the correct
   test material among all test materials (top-1 / top-5)? This replaces the "classifier accuracy
   on seen classes" of the image papers with something that works on unseen materials.
6. Secondary: SPQI / ST-SIM from `vibromaf`, for comparability with the TUM codec literature.

Every number is reported **normalised between the wrong-material floor and the real–real
ceiling**, so "how close to real" has a meaning.

Taps (if we include them): onset-aligned window; peak-frequency error, decay-time (T60-like)
error, spectral LSD; ST-SIM is valid here, after alignment.

**Not used as primary metrics:** waveform PCC, SNR, sample-wise MSE. Step 1 showed these are
ill-posed for non-synchronised data.

### 7.4 Perceptual experiment protocol (proposal, based on Sections 3.1, 4.1, 6.2)

| Part | Task | What it tests | Analysis |
|---|---|---|---|
| P1 | **Audio–vibration match**: hear the contact sound, feel the vibration, rate 0–100 (Sound2Hap style). Conditions: real, B0, best baseline, our model | does the generated vibration fit the sound? | repeated-measures ANOVA / Friedman, Holm post-hoc, effect sizes |
| P2 | **Similarity to real**: feel the real vibration (reference), then a test vibration; rate 1–7 (Heravi style) | closeness to ground truth | same |
| P3 | **Discrimination**: real vs generated of the same material, "which is generated?" (Ujitoko style), or a 3-interval oddity test | indistinguishability | binomial test **and an equivalence test** (TOST), not just "not significant" |
| P4 (optional) | **Identification**: feel a vibration, pick the material from 4–6 candidates (Joolee style) | material information carried | accuracy vs chance; confusion compared with the 108 similarity data only if we use 108 materials |

- **Participants:** 16–20, within-subject, counterbalanced, white-noise headphones for the
  vibration-only parts.
- **Materials:** 8–12 *test* materials (unseen in training), spanning the classes.
- **Target effect sizes**, to state before the experiment:
  - P1/P2: our model beats B0 with a medium-to-large effect (Cohen's d ≥ 0.5, or a matching
    rank-biserial value);
  - P3: discrimination accuracy within 50 ± 10 % (equivalence margin).
- **Actuator:** whichever is chosen; equalise its frequency response and calibrate the level.
  Real and generated signals get identical processing.

### 7.5 Dataset choice (proposal)

- **Primary: LMT-184, official 184 materials, bare-finger sliding** (`accelDFT` + `sound`).
  - It has the most materials, which matters for an unseen-material split, and the photos for
    phase 2.
  - Split by material, e.g. 70/15/15, stratified by class. Brass and bronze go together. Sliding
    instances are deduplicated (including sign-flipped copies).
- **Secondary (optional, time permitting):** LMT-108 for a cross-dataset check. It has longer
  clips (4.8 s), but its sound and vibration are only material-paired.
- **Steel-tip channels:** a possible second condition or augmentation, decided later.

### 7.6 New option from draft 2: the LMT-69 database (needs your decision)

Zhan et al. state that in the LMT-69 **testing set**, sound and vibration come from **the same
strokes**, with only a recording delay, which they remove with CCA. If true, LMT-69 is the only
public LMT version with **truly paired sound and vibration**. That is exactly what audio →
vibration needs, and what neither our 108 nor our 184 provides.

| | LMT-184 (current plan) | LMT-69 testing set |
|---|---|---|
| Sound ↔ vibration | different scans or windows; material-level pairing only | same stroke, with delay (per Zhan; **unverified by us**). Note: our 184 bare-finger data is also alignable (docs/04 §1.2). |
| Materials | 184 | 69 |
| Recordings per material | 5 instances × 1 s (with copies) | 10 × ≈ 5–7 s, by 10 different people |
| Images for phase 2 | 3 high-resolution photos per instance | per-material photos (to be checked) |
| Prior work on it | Song 2023 (friction) | **Zhan 2024: direct comparison possible** |
| Cost | on disk | download `LMT_TextureDB_1.4.zip`, 6.9 GB, public TUM site; ½ day to verify with our Step 1 scripts |

**Suggestion:**
1. Download LMT-69.
2. Run our sync check on its testing set (envelope cross-correlation and CCA lag per pair).
3. Then decide.
   - If the pairs really are synchronised, LMT-69 becomes the primary audio → vibration dataset,
     and 184 the dataset for the audio + image ablation.
   - If not, we keep the plan in 7.5.

This costs half a day but could change what our model can learn: waveform-level detail versus
only spectral statistics.

---

## 8. Honest assessment of the timeline

Today is 2026-12-13, and software is due on **2026-12-20**: 7 days. A realistic plan:

| Days | Work |
|---|---|
| 1 | Freeze the split + metrics (Section 7), write the data loader with dedup, run the reference bounds (ceiling and floor) |
| 2 | B0, B1, B2 |
| 3–4 | B3 (spectral regression) and B4 (spectrogram U-Net); pick the better |
| 5 | Image branch + the audio / image / audio + image ablation |
| 6 | Playback tool for the experiment (actuator EQ, calibration, trial randomiser, response logging) |
| 7 | Buffer, cleanup, final numbers |

What to leave out: diffusion models, EnCodec fine-tuning, taps (unless time remains). A clean
spectral model with strong baselines and a careful perceptual test is more defensible, and more
publishable, than a large generator that cannot beat nearest-neighbour retrieval.

**About the existing code** (your decision, as agreed): the `main` / `controlled-*` branches
implement a Sound2Hap-style waveform model with waveform losses. Section 3.1 explains why that
formulation does not fit our data. Some utilities (DFT321, loading) may be reusable after
testing. My recommendation is a **fresh, small pipeline on a new branch from `main`**, built
around the spectral formulation and the frozen split.

---

## 9. Papers to download (IITJ access needed; put them in `context/`)

**Read in full (in `context/` or online):** Sound2Hap, HapticGen, HapticLLaMA, VibNet, Ujitoko &
Ban 2018, Cai et al. 2021, Heravi et al. 2024, Joolee & Uddin 2024, **Zhan et al. 2024, Song et
al. 2023, Hassen & Steinbach 2020, Culbertson et al. 2014**.

**Still missing** (you could not download them):
1. **Zhang, Wang, Wu, Fu**, "Semantically guided audio-to-vibrotactile rendering…", *Displays*
   2026, doi 10.1016/j.displa.2026.103488. Elsevier; IITJ may not subscribe to *Displays*. Options:
   ask the library for an inter-library copy, or e-mail the authors for a preprint.
2. **Song et al.**, "Multi-dimensional texture haptic cross-modal generation and display method
   based on Bi-Mamba network", *IEEE TIM* 2025, doi 10.1109/TIM.2025.3619260. It may still be in
   "early access" on IEEE Xplore.

Neither changes the plan. Zhang (2026) is the more important one, because it is a second
audio→vibration competitor. Until we read it, we cite only its abstract and do not compare
numbers.

---

## Sources

- Sound2Hap: [arXiv 2601.12245](https://arxiv.org/abs/2601.12245) (also `context/Sound2Hap.pdf`)
- HapticGen: `context/HapticGen.pdf` (CHI 2025, doi 10.1145/3706598.3713609); HapticLDM: [arXiv 2605.09971](https://arxiv.org/pdf/2605.09971)
- Zhan et al. 2024: [IEEE Xplore 10330031](https://ieeexplore.ieee.org/document/10330031/) (`context/Method_for_Audio-to-Tactile_…pdf`)
- Song, Sun, Liu 2023: `context/Cross-Modal_Generation_of_Tactile_Friction_Coefficient_…pdf` (doi 10.1109/TIM.2023.3311071)
- Hassen & Steinbach 2020: `context/Subjective_Evaluation_of_the_Spectral_Temporal_SIMilarity_…pdf`
- Culbertson et al. 2014: `context/Modeling_and_Rendering_Realistic_Textures_…pdf` (doi 10.1109/TOH.2014.2316797)
- Zhang et al. 2026: [ScienceDirect S0141938226001514](https://www.sciencedirect.com/science/article/abs/pii/S0141938226001514)
- Ujitoko & Ban 2018: [arXiv 1902.07480](https://arxiv.org/abs/1902.07480)
- Cai et al. 2021: [arXiv 2107.05468](https://arxiv.org/abs/2107.05468)
- Neshov et al. 2026: [Sensors 26(2):426](https://www.mdpi.com/1424-8220/26/2/426)
- Li et al. 2021: [Cognitive Computation and Systems](https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/ccs2.12008)
- Heravi et al.: [arXiv 2212.13332](https://arxiv.org/abs/2212.13332)
- Vis2Hap: [arXiv 2301.06826](https://arxiv.org/abs/2301.06826)
- Joolee & Uddin 2024: [Sci. Rep. 14:13335](https://www.nature.com/articles/s41598-024-64376-y)
- Song, Sun, Liu 2023, via [Transformer in Touch survey, arXiv 2405.12779](https://arxiv.org/pdf/2405.12779)
- LMT108-CAP: [arXiv 2603.26804](https://arxiv.org/pdf/2603.26804)
- ST-SIM: [PubMed 31880560](https://www.pubmed.gov/31880560/); VibroMAF docs: [hofbi.github.io/vibromaf](https://hofbi.github.io/vibromaf/metrics/stsim)
- Review used for orientation: Stefani et al., "Signal Processing for Haptic Surface Modeling: a Review", [arXiv 2409.20142](https://arxiv.org/pdf/2409.20142)
- VibNet: `context/Can a Machine feel Vibrations.pdf` (*IEEE ToH* 18(3), 2025)
