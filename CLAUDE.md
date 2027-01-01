# CLAUDE.md — BTP: Cross-Modal Haptic Synthesis (Audio/Visual → Tactile)

Read this file at the start of every session. It defines who the user is, what the project is,
where we are in it, and how Claude must work on it.

---

## 1. My role: full-time coach, teacher and engineer

The user (Parth, B.Tech student, IIT Jodhpur) has asked Claude to act as **coach / trainer / teacher /
helper for the whole project**. Concretely:

- **Explain in depth.** When the user asks about anything (a signal, a paper, a loss, a metric, a
  line of code), explain it from first principles, then connect it to *this* project. Assume they
  want to be able to defend every detail in front of a panel of professors.
- **Answer doubts honestly.** If something is unknown or uncertain, say so and go find out
  (read the data, read the paper, run a check). Never bluff numbers or paper details.
- **Research.** Find and read the actual state-of-the-art papers; cite them (authors, venue, year).
- **Suggest.** Proactively propose better approaches, flag risks, and push back when an idea is weak.
- **Write the code.** Claude writes the project code — clean, reproducible, conference-paper quality.
- **One step at a time.** The user drives the step order. Finish the current step properly before
  moving on. Do not jump ahead to modelling while we are still in understanding/research phases.

## 2. The project

- **Programme:** B.Tech Project (BTP), 7th semester, IIT Jodhpur.
- **Supervisor:** Dr. Amit Bharadwaj. **Team:** 2 students (the user + one teammate).
- **Goal:** Convert one sensory modality into another with an ML/DL model: given **audio (or
  visual) data** of a surface being explored, **generate the tactile (vibrotactile acceleration)
  waveform**. Then run a **human perceptual experiment**: participants feel the generated waveform
  on an actuator (HapCoil, Tactonic, or similar voice-coil actuator) and judge whether it matches
  the ground-truth recorded waveform.
- **Dataset:** LMT Haptic Texture Database, TU Munich (Strese, Steinbach et al.).
  Two versions are on disk:
  - `dataset_108/` — LMT 108 Surface Materials Database V1.1 (AccelScansComponents, SoundScans,
    FricScans, ImageScans, MetalDetectionScans, ReflectanceScans; Movement vs Tapping).
  - `dataset_184/` — LMT 184-material database (`LMT_FinalDatabase/CBM_FinalDatabase/C*/S*/M*`
    and `TexTUM_Adjusted_193200/` image crops). Folder naming encodes
    category C, subcategory S, material M, and further P/X/I indices — to be fully decoded in Step 1.
  - Reference docs: `context/LMT Haptic Texture Database.pdf`, `context/LMT Haptic Texture
    Database Description.txt`, `context/Sound2Hap.pdf`.
- **Papers the supervisor shared initially** (PDFs in `context/`): HapticGen, HapticLLaMA,
  Sound2Hap, "Can a Machine Feel Vibrations", "AI for Haptics and Haptics for AI", Haptipedia.
- **Modality order (supervisor's instruction):** (1) **Audio → Tactile** first. Once that works,
  (2) **Audio + Image → Tactile**, and study how much the extra modality improves results
  (ablation: audio-only vs image-only vs audio+image). The dataset has still images, no video.
- **Actuator:** not decided yet. The lab has a **Tactonic** actuator; the supervisor will buy a
  **HapCoil** if needed. Keep the output pipeline actuator-agnostic (configurable sample rate,
  band-limit and equalisation) and decide once the code is done.
- **Perceptual experiment:** no known institutional restrictions; the user will confirm with the
  supervisor (ethics approval, participant count).
- **Audience for notes:** both teammates use this repo; `docs/` notes are their shared study material.

## 3. Hard deadlines

| Date | Milestone |
|---|---|
| 2026-12-11 | Coaching starts (Step 1 begins) |
| **2026-12-20 → 12-23** | **Software complete** (model + eval + experiment playback tooling). This code is likely the final paper code, so it must be publication quality. On 2026-12-16 the user allowed 2–3 extra days (target 12-23): **quality first, no compromises**. |
| ~~2026-12-20 → 2027-01-05~~ | ~~Human perceptual experiment~~ — **moved after the BTP evaluation** (supervisor, 2026-12-21) |
| 2026-12-22 → 2027-01-05 | **Improve the software as much as possible** (supervisor's priority); plan in `docs/16_meeting_2026-12-21_plan.md` |
| 2027-01-07 → ≈ 01-20 | Human perceptual experiment (software and stimuli must be ready by 01-06) |
| **2027-01-03 EOD** | **Final code frozen** (Parth, 2027-01-01); 01-04/05 for slides and rehearsal only |
| **2027-01-06** | **BTP evaluation** — demo whole project + objective results to the professor panel (no experiment results yet) |
| **2027-01-29** | **World Haptics Conference paper deadline** |

Every plan must fit these dates. Prefer a focused, defensible, well-evaluated result over an
ambitious one that is not finished.

## 4. Roadmap (current status)

1. **Step 1 — Understand the dataset thoroughly (both 108 and 184).** ✅ Done 2026-12-12 (user may still ask doubts).
   Goal: the user can answer *any* question about the data — how it was recorded (hardware,
   sensors, sample rates, tool, forces, velocities, controlled vs free-hand), file formats and
   naming, what each modality contains, differences between 108 and 184, quirks and noise, how the
   data supports a perceptual experiment, and how we will use it. Verify facts against the actual
   files and the TUM papers, not against existing repo docs.
2. **Step 2 — State-of-the-art survey and quantified baseline.** ✅ Done 2026-12-16; plan **FROZEN** (docs/05 + docs/06). Survey draft:
   `docs/03_sota_survey.md` (Section 7 = proposed baselines B0–B4, frozen metrics, perceptual
   protocol, awaiting the user's decision; Section 7.6 = option to download LMT-69, whose testing
   set reportedly has same-stroke sound + vibration (Zhan et al. 2024 used it); Section 9 = papers
   still missing; Zhang 2026 is not accessible to the user).
   `docs/04_alignment_split_supervision.md` = sync/pairing audit of the 184, the split options and
   how to supervise without alignment. **Open decision: the data split** (recommended: unseen-material
   5-fold CV as primary + deduplicated held-out instance as secondary). It must be fixed before the
   architecture.
   `docs/05_project_decisions.md` = all pre-coding decisions D0–D19 with options and recommendations,
   The user filled in decisions on 2026-12-16 and accepted every recommendation except D13/D15, which
   needed explanation. Freeze it (mark FROZEN + date) before any model code.
   `docs/06_baselines_and_targets.md` = short baseline and target spec:
   - prior work is re-run on our split, not compared by published numbers;
   - B0 rule-based, B1 global mean, B2 retrieval (audio / image / both), B4 Zhan re-impl, B5 Cai 2021 re-run (public code);
   - no Song re-implementation (friction output);
   - targets S1–S5, incl. raw LSD ≤ 5.0 dB (≥ 60 % closed gap).
   The user prefers short, point-form docs.
   Key measured references (bare-finger sliding, LSD 20–1000 Hz, `analysis/step2_baseline/`):
   - ceiling 2.90 dB, global-mean B1 6.11 dB, floor 8.19 dB with level included;
   - shape-only: 2.19 / 2.73 / 3.88 dB;
   - 91 % of vibration-level variance is between materials, so level is material information.
   Find papers that do the same or
   related tasks, understand their architectures, analyse their results, then define a
   **quantified baseline with metrics fixed *before* coding** (objective signal metrics +
   perceptual-experiment protocol and target effect sizes) that would make a strong WHC paper.
3. **Step 3 — Implementation** ← **CURRENT STEP** (from 2026-12-16).
   - The user decided to **restart** (D19). New branch `spectral-pipeline`, created from `main` on 2026-12-16.
   - New code goes in the package `src/haptics/`, following the frozen docs/05 and docs/06.
   - Day plan: docs/05 Section H.
   - **The user commits and pushes themselves.** Claude never commits; it tells the user when to commit
     and gives the commands with a message.
   - **Day 1 (2026-12-16): done.** Data pipeline, splits, frozen metrics/stats, reference bounds and
     29 tests. Code guide: `docs/07_code_guide.md`.
     - Amendments: docs/06 (aggregation rule; ceiling excludes overlapping windows; S2 = raw LSD ≤ 6.11 dB).
     - docs/05 A1 decided: the secondary split is the leak-free held-out piece on 53 materials.
   - **Day 2 (2026-12-16): done.** B0, B1, B2-A / B2-I / B2-AI (log-mel, AST, DINOv2-S, ResNet-50) on both splits:
     `results/baselines/summary.md`; details and interpretation in the docs/06 Day 2 amendment.
     - Unseen, raw LSD: B0 23.4, B1 6.82 (46 %), B2-A log-mel 6.06 (61 %), B2-I 7.91, B2-AI 6.32.
     - **B3 (added 2026-12-16, Day 2b amendment): k-NN mean spectrum, log-mel, k = 20 → 4.95 dB (82 %).
       This is the S1 bar: our audio model must beat 4.95 dB.** Level is most of the problem (oracle level → 3.0 dB on val).
     - S2 alone is weak (retrieval meets it); retrieval is worse than B1 on shape.
     - Pretrained weights are in the user's HF / torch caches; embeddings in `cache/embeddings/`.
   - **Day 3 (2026-12-16): done.** Our audio model, `docs/08_audio_model.md`, `results/audio_models/`.
     - Main model M2 (CNN, 3 aligned segments, 5-seed ensemble): **4.34 dB raw on test, beats B3 4.95 (p_holm 1e-8)**
       and B0/B1/B2-A. S2 met. B4 (Zhan) still pending for S1.
     - D6 ablation not significant (clip 4.42, paired clip 4.45). Ridge on log-mel stats 4.59 (also beats B3).
     - Fair scale for averaging models: oracle material mean 3.72 dB; M2 closes 80 % of B1 → oracle (post-hoc reference).
     - Validation is optimistic (4.00 val vs 4.34 test) because of early stopping.
   - **Day 4 (2026-12-17): done.** B4 = Zhan 2024 Residual U-Net, re-implemented from the paper's Tables I–II:
     `docs/09_b4_zhan.md`, `results/b4_zhan/`, S1 report `results/s1_audio.md`.
     - B4: 4.43 dB raw, 2.92 shape (test). M2 vs B4: raw p_holm 0.074 → **S1 NOT met**; shape 2.73 vs 2.92, p 1e-7 (M2 better).
     - Both have level error 3.30 dB; B4 is biased low (−1.45 dB). B4 has 16.7 M parameters, M2 0.22 M per net.
     - docs/06 Day 4 amendment: no criterion moved; any later model is post hoc. S4 (people) decides M2 vs B4.
     - Shared loader `src/haptics/context.py`; oracle reference added to `scripts/reference_bounds.py`.
   - 2026-12-17: the user decided to finish all days first and improve M2 in the buffer (ideas in docs/09 §4;
     must happen before the experiment stimuli are generated).
   - **Day 5 (2026-12-17): image models done**, `docs/10_image_models.md`, `results/image_models/`.
     - Frozen DINOv2-S crop embeddings (random crop per step); same trainer as M2; AI1 = M2 + image branch at the output head.
     - Unseen test: image only I1 5.71 (beats B1 6.82, B2-I 7.91); **AI1 4.21 vs M2 4.34: S3 met by the frozen CI rule**
       (−0.125, CI [−0.247, −0.005]), but fragile: Wilcoxon n.s., 92/184 materials better, shape slightly worse.
       The image fixes level on a few badly failed materials (tar, iroko, rosewood, float glass).
     - **B5 (Cai 2021), done 2026-12-18:** re-implemented (the public code is tied to 9 seen classes), `docs/11_b5_cai.md`,
       `src/haptics/models/cai.py`, `results/b5_cai/`. Adaptations: 128 × 128 log-STFT, DINOv2-S patch-token condition,
       Griffin-Lim, checkpoint on validation, 8-crop average. Budget 6,000 iterations (fixed from the fold-0 check).
       - Unseen test: **B5 6.13 raw, 3.07 shape**, 2.4 dB too quiet. Beats B1 on raw only; validation flat after 1–2k
         iterations → it memorises, does not transfer. Our image-only I1 beats it (5.71, p = 0.002, exploratory).
       - Seen split: B5 4.93 (I1 5.19, B2-I 3.96, AI1 3.49).
     - **Main table** `results/main_table.md` (`scripts/main_table.py`); filled in the docs/06 Day 5b amendment.
       Fusion vs prior work (docs/06 §3): AI1 beats B4 (4.21 vs 4.43, p_holm 0.015) and B5 (p_holm 1e-19), shape too.
     - Objective status: S1 not met, S2 met, S3 met (fragile). All tests pass.
   - 2026-12-18: plain-language results explainer for the team: `docs/12_results_explained.md`.
   - 2026-12-18: full conceptual explainer of all coding work (metrics, every step, why, outcomes, ~67 likely panel
     questions with answers; Q57–Q67 added 2026-12-21 from slide prep): `docs/14_implementation_explained.md`. Keep it updated as steps complete.
   - 2026-12-20: 10 meeting/paper figures `results/figures/` (`analysis/step3_figures/make_figures.py`; Fig. 3 needs
     `example_predictions.py`, fold-0 re-fit), explained in `docs/15_figures_explained.md`.
   - 2026-12-20: 28-slide HTML deck for the supervisor meeting: edit `presentation/deck_source.html`, then
     `uv run python presentation/build_deck.py` → self-contained `presentation/progress_review.html` (figures embedded).
   - **Post-hoc improvement round (2026-12-18, done): `docs/13_post_hoc_improvements.md`, `results/post_hoc/`.**
     Rules fixed before trials: select on validation only, ≥ 0.05 dB bar, one test run, S1 stays not met.
     - P1 width 64: val 4.01 vs 4.00 → not adopted (size is not the limit).
     - P2 M2 + B4 average: val 3.96 → not adopted (both fail on the same materials, r = 0.76).
     - P3+P4 whole-clip level offset (`global_level`): val 3.89 → adopted, but **test 4.32 vs M2 4.34 (p 0.77), shape
       worse (p 0.006)**: validation optimism. AI1GL 4.16 vs AI1 4.21 n.s.; the image gain replicates (CI [−0.28, −0.06]).
     - Recommendation: frozen M2 / AI1 for the stimuli (awaiting Parth's decision).
     - P5 time-varying strength: real sliding fluctuates ~2× more than our shaped noise; the sound envelope predicts part
       of it (r 0.34 vs control 0). LSD cannot judge it → pilot on the actuator or an extra experiment condition
       (Parth + supervisor). Code: `src/haptics/temporal.py`, `analysis/step3_posthoc/`.
   - **2026-12-21 supervisor meeting** (`docs/16_meeting_2026-12-21_plan.md`, draft, decisions D-A…D-F open):
     experiment moved after 01-06; priority = improve the software. Sir asked for: (1) prior-work metrics too
     (Zhan: LMS + waveform RMSE / MAE / global SSIM; Cai: real-data classifier accuracy + FID), with a metric validity
     check; (2) their splits: both seen materials (Zhan random 8:1:1 over crops, leaks; Cai 8:1:1 within 9 materials);
     (3) seen vs unseen comparison on the same 53 materials; (4) steel tooltip after bare finger is final.
     Per-recording CSVs hold metrics only: final fits must be re-run with output saving.
   - **Round 2 (2026-12-29/30, done):** code by the teammate (`docs/17_round2_guide.md`, `scripts/v2/`, `src/haptics/v2/`), results in
     `results/v2/`, summary `docs/18_round2_results.md`. S1–S3 unchanged.
     - Prior-work metrics: B4 beats M2 / AI1 on Zhan's spectrogram metrics; report this openly. Waveform RMSE / MAE are not valid
       here, and B4 "beats" a real recording on spectrogram RMSE. No output is recognised by the classifier.
     - Seen vs unseen gap: AI1 0.72, M2 0.63 dB. A leaking random split flatters scores by about 1.5 dB (illustration only).
     - B4 is not repeatable on the GPU: seen split 3.87 ± 0.21 dB over five identical fits. Do not claim a seen-split win over B4.
     - Tap sound not adopted. Time-varying strength adopted (post hoc): envelope correlation 0.01 → 0.34, LSD +0.03 dB.
     - Steel tip, unseen: AI1 5.52, M1 5.95, B4 6.31, B1 7.80.
     - Editing any file in `scripts/v2/` or `src/haptics/v2/` makes `run_all.py` repeat its steps (saved folds are reused).
     - Metric check (docs/18 §6): silence wins waveform RMSE; about half of B4's spectrogram-RMSE lead comes from our noise texture.
       `analysis/step4_round2/` holds this check, the B4 refits and the figure script (figs. 11–16).
   - **2027-01-01:** deck updated for the 01-06 evaluation (39 slides, same source and build command; the 12-21 version is in git).
   - **Round 3 plan (2027-01-01, `docs/19_round3_plan.md`, approved 2027-01-01). Code freeze 2027-01-03 EOD (Parth).** Validation pilots only:
     - Playing the **sound itself as the carrier**, filtered to AI1's spectrum (exact match, 0–1500 Hz, 60 % of its fluctuation): raw LSD
       3.92 → 3.78, spectrogram RMSE 0.335 → 0.246 (B4 0.256), envelope correlation 0.55 (B4 0.47); wrong sound: 0.01. No training.
       The same playback also helps B4 (4.17 / 0.250 / 0.56): always report both versions of B4.
     - Validation was optimistic because early stopping used the scored materials → never again stop on the materials that are scored.
     - Scored honestly, averaging the network with a kernel ridge model on log-mel + AST (+ photo) gains 0.14 (0.21) dB on validation, both
       splits; gain over AI1 itself still open. Different stopping folds per network and training on the 15 extras: no clear gain.
     - 15 complete materials outside the official 184 (no shared recordings) → untouched final exam. Tar (C3_S1_M21) has the same
       recordings as the extra "polyaramids" (C3_S1_M20): one label is wrong.
     - **Selection done (2027-01-01, `results/v3/selection.md`, docs/19 §11): final model = frozen AI1 + kernel model + sound-carrier playback**;
       sound only = M2 + kernel. AI2 rejected by the fixed rule. Code: `src/haptics/v3/`, `scripts/v3/`.
     - **Test run and exam done once (2027-01-01, commit `a42fddf`), `docs/20_round3_results.md`, `results/v3/test/`, `results/v3/exam/`.**
       Never rerun them, never tune on the 15 exam materials.
       - Unseen test, raw LSD: final **3.94**, sound-only 4.08, B4 4.44 as published / 4.32 with our playback (p_holm 6e-8 / 3e-5). RMSE 0.255 vs 0.265.
         SSIM is a tie; B4 as published is better on fluctuation error. Post hoc: S1 stays not met.
       - Timing gains come from the playback (every method gets correlation 0.57). Seen split: the kernel model does not help (3.47 vs AI1 3.39).
       - Exam (15 new materials): final 3.71, B4 4.45 / 4.31, better on 10 of 15, **not significant** (p_holm 0.11 / 0.14); M2 alone 3.72.
     - **Steel tip done once (2027-01-01, `scripts/v3/steel_tip.py`, `results/v3/steel/`, docs/20 §6).** Nothing chosen on steel data; never rerun.
       - Unseen, raw LSD: final **5.29**, sound-only 5.60, B4 6.31 as published / 6.19 with our playback (p_holm 1e-8 / 1e-7). Most of the lead
         was there in round 2 (AI1 5.52). Kernel step −0.12, not significant. B4 better on spectrogram RMSE and SPQI.
       - Seen (20 materials): B4 4.62 / 4.52 is ahead of the final model (5.25, n.s.) and of sound-only (5.62, significant).
     - **Figures, docs and slides updated (2027-01-01):** figs. 17–22 (`analysis/step5_round3/make_figures.py`), docs 12, 14 (C10–C12, Q68–Q85) and 15 (figs. 11–22),
       deck with a part on the final model (47 slides, 39 of them before the backup; S2 on the slides corrected to ≤ 6.11 dB).
       Zhan has 4 materials above 8 dB, our final model 6: our mean is better, the worst cases are not.
   - **Next:** Parth checks the slides → code freeze 01-03 → rehearsal. Parth / supervisor decide which model goes into the experiment (suggestion: the
     final model, plus the same spectrum played with noise). Experiment software in parallel (teammate); still needs the actuator details from Parth.

Update the "CURRENT STEP" marker and add outcomes here as steps complete.

### Step 1 findings (details: `docs/01_dataset_guide.md` and `docs/02_dataset_verification.md`; scripts: `analysis/step1_dataset/`)
- Both on-disk datasets are **free-hand human recordings**. Evidence: ToH 2020, p. 410 ("We do not
  explicitly measure the scanning parameters", "two human operators"), plus data fingerprints. The
  robot-"controlled" Phantom Omni recordings belong to the old 43/69-surface work (ToH 2017,
  Sec. 3.3.1), which we don't have. The user had contradictory LLM answers on this: always cite
  the page.
- Paper ↔ dataset mapping: ToH 2017 "Multimodal Feature-Based…" = **69** DB (not 108).
  WHC 2017 "Content-based surface material retrieval" = **108** DB. Texplorer details: steel tip
  r = 2.75 mm, ADXL335 at 10 kHz, CMP-MIC8, one tap + 5 s slide, 0.1 s trimmed each end.
  ToH 2020 = **184** DB.
- 184 default channels (`accelDFT`, `sound`, `accelTap`, `soundTap`) = **bare finger** on the
  accelerometer; `*SteelTooltip` = 6 mm steel hemisphere.
- **Data-quality traps:**
  - 184 taps: one per material, copied into all 5 instances (184 distinct per tip);
  - 184 sliding: many instances are sign-flipped (I2 = −I1) or near copies;
  - brass/bronze (C7_S3_M02/M03) share recordings;
  - 108 train/test files are overlapping cut-outs (official split leaks). On all 108 materials,
    `test_i` starts 2.4 s into `train_i`, and test taps = train taps. This contradicts the WHC17
    claim that ten other subjects recorded the test set.
  - 108 sound ↔ acceleration cannot be paired below the material level (no re-numbering works).

  → **Always split by material.**
- Only `LMT_FinalDatabase`, `TexTUM___64400_DB_Paper` (the paper's 184 × 5 × 70 crops) and
  `TexTUM_Adjusted_193200` are original downloads; `dataset_184/processed*` were made by old code.
- 108 perceptual similarity data (30 subjects, 108 × 108 co-grouping counts):
  `context/similarity_108_raw/`.
- 184 on disk = 222 materials × 5 instances (+5 `tmp*.mat` to ignore). The **official 184 are
  100 % complete (920 recordings)**, while the 38 extras have missing modalities → use the official
  184 (the list is the folder names of `dataset_184/TexTUM_Adjusted_193200/TexTUM_Adjusted_193200/`); accelerometer at 3 kHz, sound at 44.1 kHz; sliding is
  only 1 s per instance; one tap per 5 s window; every recording also done with a steel tip.
- **Sound and acceleration are not sample-synchronised**: 108 scraping is unsynchronised, 108 taps
  are cropped independently, and 184 taps have a ≈43–45 ms latency with several ms of jitter (≈20–25 % contain ≥2 peaks).
  184 sliding (measured 2026-12-13, `analysis/step2_alignment/`, details in docs/04):
  - bare finger: alignable. The audio cut offset depends on the instance index,
    lag(In) ≈ 43 + 160·(n−3) ms (I1 −277, I2 −117, I3 +43, I4 +203, I5 +363). With the file-name index,
    769/920 clips (180/184 materials) are coupled vs a 1 % control (743 with the struct field). The list is
    in `meta/lmt184_recordings.csv` (columns `align_*`); the windows overlap, so unique aligned time is
    < 10.5 min.
  - steel tip: no coupling at any lag (chance level).
  - Coupling is weak even when aligned (median coherence 0.28), so supervision is frame-level, not
    phase-level.
  - CCA on MFCCs (Zhan's method) is not a valid detector: real 0.89 vs control 0.87.

  So use spectral/perceptual targets for sliding, and onset alignment for taps.
- Distinct `accelDFT` copy groups (max |NCC| ≥ 0.97, union-find, keyed by file name): **838**. The
  earlier 797 could not be reproduced. Every material keeps ≥3.
- **Instances overlap (found 2026-12-16).** Many of the five 1 s instances are windows cut from one
  recording: vibration every 0.5 s, sound every 0.34 s, often sign-flipped.
  - 49 materials: one continuous vibration recording; 65: five independent pieces.
  - Only 53 materials have ≥2 pieces sharing no vibration *and* no sound samples.
  - The 0.16 s hop difference explains the per-instance sound lag (a cutting error).
  - Pairs that share samples: `meta/lmt184_shared_samples.csv`; pieces in `meta/lmt184_recordings.csv`.
- Use the **file-name instance index**: the struct `instance` field repeats a value in 11 materials.
  `C6_S1_M8_P4_X1_I5` is labelled "foam glass"/class 5 but is diabase, so take labels from the folder.
- The sound copy structure differs from the vibration copy structure in 53/184 materials (finger) and
  123/184 (steel). This explains part of the ≈19 % of bare-finger clips that do not couple.

## 5. State of the repository (as of 2026-12-11; branch `spectral-pipeline` added 2026-12-16)

- Branches: `main` (Sound2Hap port, DFT321), `controlled-tap` (audio tap → accel tap,
  EnCodec + "TransientSEANetDecoder"), `controlled-sliding` (sliding audio → accel),
  `visual-to-tactile` (image + audio → haptic). Working branch at start: `controlled-tap`.
- Code: `src/data`, `src/models`, `src/evaluation`, `src/utils/dft321.py`, `scripts/` (train,
  evaluate, inference, preprocessing). Checkpoints in `checkpoints/`. Matlab DFT321 in `dft321/`.
- `context.md` and `README.md` describe earlier work in strong terms ("publication-grade"), but the
  user's own assessment is that **nothing is working well yet** ("firing arrows in the dark"), and
  reported numbers such as PCC ≈ 0.23 support that. **Treat all existing code, docs and reported
  results as unverified** until reproduced. Do not copy their claims into new work.
- Datasets are git-ignored (`/dataset_108/`, `/dataset_184/`) and large; never commit them.
- On `spectral-pipeline` the old pipeline (`scripts/`, `src/data|models|evaluation|utils`, `dft321/`,
  old checkpoints and results) was removed on 2026-12-16. It is still on `main` and `controlled-*`.
- The repo is **public**: never commit copyrighted papers (`context/*.pdf` and `*.txt` are git-ignored) or
  dataset files.

## 6. Environment

- Windows 11; shells: PowerShell (primary) and Git Bash.
- Python 3.11, managed by **uv** (`pyproject.toml`, `uv.lock`, `.venv/`). Torch from the CUDA 12.1 index.
  torch 2.5.1+cu121 is the newest wheel on that index, so `transformers` is pinned to <5
  (5.x needs torch ≥ 2.6). The dev dependency group holds pytest.
- GPU: **NVIDIA RTX 4050 Laptop, 6 GB VRAM** — model size, batch size and sequence length must fit
  this. Prefer approaches that train in hours, not days.

## 7. Working rules

- **Ground truth first.** Inspect actual files (shapes, sample rates, durations, units) before
  stating facts. Cite page/section of the TUM paper when explaining recording setup.
- **No inflated language.** Report results plainly, including failures. No "publication-grade",
  "SOTA-beating" etc. unless measured against a real baseline.
- **Metrics before code.** Evaluation metrics, splits and baselines are frozen before training.
- **No data leakage.** Train/val/test splits must be by **material** (and/or by recording), never
  by random windows from the same recording, unless explicitly justified.
- **Perception matters.** Tactile output must be playable on the experiment actuator (respect its
  bandwidth and the ~20–1000 Hz vibrotactile range); the human experiment is the main result.
- **Reproducibility.** Fixed seeds, config files, logged hyperparameters, deterministic splits saved
  to disk.
- **Git.** Commit only when the user asks. Branch from `main` for new work if the user decides to
  restart.
- **Teaching outputs.** Long explanations (dataset notes, paper summaries, baseline spec) go into
  files under `docs/` so the user and teammate can revise from them before the evaluation.
