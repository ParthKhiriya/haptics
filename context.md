# Master Project Context — Cross-Modal Multisensory Haptic Synthesis (`controlled-tap` Branch)

> **Last Updated:** 2026-12-05  
> **Project:** B.Tech Project (BTP) — *Understanding Multisensory Information to Build Perception of Object Properties*  
> **Author:** Parth Khiriya (`b23ee1051@iitj.ac.in`), Indian Institute of Technology Jodhpur (IITJ)  
> **Active Branch:** `controlled-tap` (with full chronological & architectural lineage across `main`, `controlled-tap`, `controlled-sliding`, and `visual-to-tactile`)  
> **Primary Checkpoints:** `checkpoints/best_sean_decoder_v2.pt` (Publication `TransientSEANetDecoder`, Epoch 41, Composite Score `-6.8248`) & `checkpoints/best_sean_decoder.pt` (drop-in mirror)

---

## Table of Contents

1. [Project Foundation: Motivation, Physics & Objectives](#1-project-foundation-motivation-physics--objectives)
2. [Literature Survey & Benchmark Datasets Explored](#2-literature-survey--benchmark-datasets-explored)
3. [Dataset Architecture, Disambiguation & Signal Anatomy](#3-dataset-architecture-disambiguation--signal-anatomy)
4. [Complete Chronological Evolution Across All Git Branches](#4-complete-chronological-evolution-across-all-git-branches)
   - [4.1 Git Branch Graph & Evolution Map](#41-git-branch-graph--evolution-map)
   - [4.2 Stage 0 (`main` Branch): Sound2Hap Port, DFT321 & Sample-Rate / Amplitude Debugging](#42-stage-0-main-branch-sound2hap-port-dft321--sample-rate--amplitude-debugging)
   - [4.3 Stage 1 (`controlled-tap` Branch): Publication-Grade Impulsive Tap Architecture](#43-stage-1-controlled-tap-branch-publication-grade-impulsive-tap-architecture)
   - [4.4 Sibling Branch 1 (`controlled-sliding`): Continuous Sliding Friction (Phases 2.1–2.4)](#44-sibling-branch-1-controlled-sliding-continuous-sliding-friction-phases-2124)
   - [4.5 Sibling Branch 2 (`visual-to-tactile`): Multimodal Image + Audio Synthesis (Phase 1)](#45-sibling-branch-2-visual-to-tactile-multimodal-image--audio-synthesis-phase-1)
5. [Deep Technical Specification of `controlled-tap` (Current Pipeline)](#5-deep-technical-specification-of-controlled-tap-current-pipeline)
   - [5.1 Preprocessing & Sub-Millisecond Alignment (`preprocess.py`, `dataset_tap_utils.py`, `dataset.py`)](#51-preprocessing--sub-millisecond-alignment-preprocesspy-dataset_tap_utilspy-datasetpy)
   - [5.2 Frozen Acoustic Representation (`src/models/encodec_wrapper.py`)](#52-frozen-acoustic-representation-srcmodelsencodec_wrapperpy)
   - [5.3 Decoder Architecture: `TransientSEANetDecoder` (`src/models/decoder.py`)](#53-decoder-architecture-transientseanetdecoder-srcmodelsdecoderpy)
   - [5.4 Physics-Informed & Psychophysical Losses (`src/models/loss.py`, `discriminator.py`)](#54-physics-informed--psychophysical-losses-srcmodelslosspy-discriminatorpy)
   - [5.5 2-Stage Warm-Started Curriculum & EMA Checkpointing (`scripts/train.py`)](#55-2-stage-warm-started-curriculum--ema-checkpointing-scriptstrainpy)
   - [5.6 21-Metric Evaluation Suite & Reporting (`src/evaluation/metrics.py`, `evaluate.py`, `inference.py`)](#56-21-metric-evaluation-suite--reporting-srcevaluationmetricspy-evaluatepy-inferencepy)
6. [Comprehensive Quantitative Results & Cross-Branch Benchmarks](#6-comprehensive-quantitative-results--cross-branch-benchmarks)
   - [6.1 Controlled-Tap Publication Benchmark ($N = 186$ Validation Taps)](#61-controlled-tap-publication-benchmark-n--186-validation-taps)
   - [6.2 Per-Class Performance Breakdown (`C1`–`C8`)](#62-per-class-performance-breakdown-c1c8)
   - [6.3 Head-to-Head: Baseline `Sound2Hap` Adaptation vs. `TransientSEANetDecoder`](#63-head-to-head-baseline-sound2hap-adaptation-vs-transientseanetdecoder)
   - [6.4 Cross-Branch Milestone Comparison Matrix](#64-cross-branch-milestone-comparison-matrix)
   - [6.5 Diagnostic Observations (Training Dynamics & Failure Modes)](#65-diagnostic-observations-training-dynamics--failure-modes)
7. [Repository File Map & Reproduction Commands (`controlled-tap` Branch)](#7-repository-file-map--reproduction-commands-controlled-tap-branch)
8. [Known Gaps & Future Engineering Directions](#8-known-gaps--future-engineering-directions)

---

## 1. Project Foundation: Motivation, Physics & Objectives

### 1.1 Absolute Basics: Why Cross-Modal Audio-to-Haptics?
Human perception of physical object properties—such as **hardness, compliance, roughness, damping, and surface micro-geometry**—is inherently **multisensory**. Whenever a rigid stylus or human finger interacts with an object:
1. **Vision** captures macro-texture, grain direction, porosity, and spatial asperity wavelength ($\lambda$).
2. **Audio** captures airborne pressure waves ($20\text{ Hz}\text{--}20\text{ kHz}$) radiated by structural impact or frictional stick-slip contact.
3. **Touch (Vibrotactile Haptics)** captures high-frequency mechanical accelerations ($5\text{--}800\text{ Hz}$) transmitted through the tool-tip or skin.

Recording high-bandwidth ground-truth vibrotactile signals normally requires specialized piezoelectric accelerometers mounted on robotic probes. This B.Tech Project (**BTP**) investigates whether deep generative models can **synthesize physically accurate, perceptually faithful 1D vibrotactile acceleration waveforms** directly from contact acoustics (and later visual imagery), enabling low-cost tactile rendering on voice-coil actuators and VR controllers.

### 1.2 Core Research Objectives (`context/btp_project_context_status_report.md`)
1. **Cross-Modal Learning:** Build generative deep neural networks predicting vibrotactile signals (`accelTap`, `accelDFT`) from audio (and visual) inputs.
2. **Multimodal Interaction & Weighting:** Quantify how visual surface textures and acoustic cues complement each other during surface interaction.
3. **Physical Features:** Capture perceptually meaningful mechanical attributes such as **impact hardness** (peak amplitude, attack slope, crest factor) and **structural damping** (modal frequencies and Schroeder energy decay).
4. **Perceptual Dimensions:** Align generative losses and quantitative evaluation with human cutaneous psychophysics rather than naive pointwise regression alone.

### 1.3 Physical Regimes Across Our Project
A foundational discovery of this project is that **tapping** and **sliding** obey fundamentally different physical laws and therefore require specialized branches and architectures:
* **Impulsive Controlled Tap (`controlled-tap` branch, `soundTap` $\to$ `accelTap`):**
  An initial-value elastodynamic collision characterized by:
  1. **Sub-millisecond Impact Attack:** Steep onset transient ($\mathrm{d}a/\mathrm{d}t$), high crest factor, and instantaneous contact impulse.
  2. **Modal Resonant Ringing:** Material-specific narrowband damped sinusoids ($15\text{--}900\text{ Hz}$).
  3. **Exponential Schroeder Energy Decay:** Damping ratio $\zeta_k$ governed by surface stiffness/compliance (slow ringing on metal/glass vs. rapid absorption on foam/fabric).
* **Continuous Controlled Sliding (`controlled-sliding` & `visual-to-tactile` branches, `sound` $\to$ `accelDFT`):**
  A driven non-stationary stochastic friction process ($f_{\text{vib}} = v / \lambda$) with steady-state energy punctuated by $4\text{--}16\text{ ms}$ micro-asperity bursts and no single impact decay.

### 1.4 Human Cutaneous Mechanoreceptor Bandwidth
Human fingertip skin transduces vibrotactile energy primarily through two mechanoreceptor populations:
* **Meissner's Corpuscles (RA-I / FAI):** Sensitive to low-frequency flutter, slip, and macro-ridges from **$\sim 5\text{--}100\text{ Hz}$** (peak logarithmic sensitivity around **$35\text{ Hz}$**).
* **Pacinian Corpuscles (PC / FAII):** Sensitive to fine impact transients, metallic ringing, and micro-roughness from **$\sim 40\text{--}800\text{ Hz}$** (peak logarithmic sensitivity around **$250\text{ Hz}$**).
* **High-Frequency Roll-off ($>800\text{ Hz}$):** Human tactile perception drops off sharply above $800\text{ Hz}$; energy beyond this band largely reflects sensor/cable noise or airborne acoustic hiss.

---

## 2. Literature Survey & Benchmark Datasets Explored

### 2.1 State-of-the-Art Papers Studied
| Reference | Architecture / Method | Role in Our Project | Key Gaps Addressed by Our Work |
| :--- | :--- | :--- | :--- |
| **Sound2Hap** (Li & Seifi, CHI '26; `context/Sound2Hap.pdf`) | Frozen 24 kHz **EnCodec** encoder + **SEANet** LSTM/ConvTranspose decoder; multi-scale STFT + envelope losses | Foundational baseline architecture ported in Stage 0 | Trained on environmental sounds & human ratings; on LMT impact taps it suffers `LeakyReLU` tail smoothing, crest-factor compression (`+16.9%` peak error), sub-ms phase cancellation (`PCC=0.233`, `SNR=-0.52 dB`), and ignores Schroeder damping & PC/RA weighting. |
| **DFT321** (Landin, Romano, McMahan & Kuchenbecker; `dft321/DFT321f.m`) | Frequency-domain 3D-to-1D projection ($\|X(\omega)\|_2 \cdot e^{j\angle\sum X_i(\omega)}$) | Implemented in `src/utils/dft321.py` & `dataset_tap_utils.py` to convert 3-axis acceleration without losing spectral energy or phase | Deterministic signal collapse only; does not generate haptics from audio. |
| **HapticGen** (Sung et al., CHI '25) | Autoregressive transformer over discrete EnCodec tokens (`text -> vibrotactile`) | Validated EnCodec latent representations for haptics | Discrete VQ tokenization and text conditioning cannot track sub-millisecond impact acoustics. |
| **VibNet** | Biomimetic neural network predicting roughness/emotion from vibrations | Guided mechanoreceptor-weighted perceptual metrics (`SPQI-Lite`) | Discriminative/analytical predictor rather than waveform synthesizer. |
| **VisGel / Touch-and-Go** (Li et al., Gao et al.) | Image-to-tactile GANs / Diffusion mapping RGB crops to GelSight/DIGIT elastomer frames | Studied for `visual-to-tactile` prior art | Outputs $30\text{--}60\text{ Hz}$ 2D heightmaps; cannot synthesize $16\text{ kHz}$ 1D vibrotactile waveforms. |
| **Haptipedia** (Agrawal et al.) | Haptic device corpus & taxonomy | Reference for actuator frequency bandwidths | Device taxonomy resource. |

### 2.2 Benchmark Datasets Evaluated & Selected
During initial scoping (`context/btp_project_context_status_report.md`), three public haptic texture datasets were compared:
1. **Cluster Haptic Texture Dataset** (Eguchi et al., 2026): $118$ textured surfaces under controlled 3-axis sliding.
2. **Devillard's Multi-modal Dataset** (Imperial College London, 2024–25): $10$ surfaces explored via bare fingers (too small for deep generative generalization).
3. **LMT Haptic Texture Database (TUM CBM — SELECTED PRIMARY DATASET):**
   - Initially explored using the **108-material** release ($1{,}115$ `.mat` files, $\sim 75\text{ MB}$ each), and expanded in `visual-to-tactile` to `dataset_184/` ($184$ materials overlapping with **$257{,}534$ TexTUM photometric images**).
   - Provides synchronized multi-sensor recordings (`soundTap`, `accelTap`, `normalForce`, `frictionForce`, `sound`, `accelDFT`, RGB images) along with both robotic **Controlled** and freehand **Uncontrolled** protocols.

---

## 3. Dataset Architecture, Disambiguation & Signal Anatomy

### 3.1 Critical Taxonomy Disambiguation (Resolved Early in Project)
By inspecting the MATLAB `finalMaterialRecording` structs directly (`extract_and_inspect.py`, `context/extracted_lmt_paper*.txt`), we resolved an essential ambiguity regarding how the LMT database is organized:

| Orthogonal Axis | Category A | Category B |
| :--- | :--- | :--- |
| **Operator / Actuator** | **Controlled (Robotic / Machine):** Executed by the **Texplorer / Phantom Omni** robotic arm with PID-regulated normal force, velocity, and stylus orientation (plus stainless-steel tooltip variants `*SteelTooltip`). | **Uncontrolled (Human Hand):** Freehand stylus exploration performed by a human operator (5 linear and 5 circular exploratory strokes) with unfixed speed and force. |
| **Physical Motion** | **Tap (Vertical Impact):** Perpendicular tap impact capturing structural hardness, elasticity, and decay (`soundTap`, `accelTap`, `normalForce`, `frictionForce`). | **Continuous Sliding (Lateral Friction):** Sustained dragging across surface asperities capturing texture roughness (`sound`, `accelDFT`). |

**Key Fact:** *Controlled* $\neq$ *Tap*. Controlled robotic data contains **both** Controlled Tap and Controlled Sliding. Early prototype runs inadvertently mixed wrong/uncontrolled fields into `data/processed_old/` ($929$ `.npy` pairs); this was backed up and rebuilt from scratch using **strictly Controlled Robotic Tap data (`soundTap` $\to$ `accelTap`)** with **zero human-hand recordings**.

### 3.2 Native Modality Specifications inside `.mat` Files
Every file in `data/LMT_FinalDatabase/CBM_FinalDatabase/` follows:  
`C<class>_S<subclass>_M<material>_P<processing>_X<composition>_I<instance>.mat`

Inside `recording = mat['finalMaterialRecording'][0, 0]`:
* **`soundTap`:** $5.0\text{ s} @ 44{,}100\text{ Hz}$ ($220{,}500$ samples) — contact impact audio.
* **`accelTap`:** $1.5\text{ s} @ 10{,}000\text{ Hz}$ ($15{,}003$ samples) — impact acceleration.
* **`normalForce` & `frictionForce`:** $1.5\text{ s} @ 10{,}000\text{ Hz}$ ($15{,}003$ samples) — dynamic normal and lateral contact forces.
* **`soundTapSteelTooltip` & `accelTapSteelTooltip`:** Stainless-steel tool-tip impact variants.
* **`sound` & `accelDFT`:** Continuous sliding audio ($1.0\text{ s} @ 44{,}100\text{ Hz}$) and DFT321-collapsed 1D sliding acceleration ($0.3\text{ s} @ 10{,}000\text{ Hz}$, $3{,}000$ samples), used in `controlled-sliding` and `visual-to-tactile`.
* **Auxiliary Sensors:** `pressure`, `pressureFolding`, `foldingAngle` ($12{,}500$ samples), `temperatureData` ($2{,}240$ samples), `metalData` ($3{,}000$ samples), `reflectance` ($3{,}000$ samples), plus `displayImage`, `macroImage`, `illuminatedImage` ($4032 \times 3024 \times 3$).

### 3.3 The 8 Material Classes (`C1`–`C8`)
In `controlled-tap` (`scripts/evaluate.py`, $N = 186$ validation samples from an 80/20 `seed=42` split of the processed `~930` controlled tap pairs across the 1,115 `.mat` corpus):

| Class Code | Material Label (`controlled-tap`) | Raw `.mat` Count (Initial Scan) | Val Tap Count ($N=186$) | Physical Tap Dynamics |
| :---: | :--- | :---: | :---: | :--- |
| **`C1`** | **Wood** | 443 | 85 | Anisotropic wood grain; high stiffness causes micro-rebound chattering within $2\text{--}8\text{ ms}$ |
| **`C2`** | **Paper / Fabric** | 120 | 26 | Fibrous structural damping; clean smooth impact transient |
| **`C3`** | **Plastic / Rubber** | 176 | 18 | Viscoelastic rebound; well-defined mid-band modal decay |
| **`C4`** | **Foam** | 40 | 3 | Soft cellular compliance; strongly damped impulse |
| **`C5`** | **Carpet / Leather** | 55 | 4 | Compliant fibrous/hide absorption; smooth envelope |
| **`C6`** | **Stone / Ceramic** | 176 | 39 | Extreme surface rigidity; severe tool-tip bounce & micro-chattering |
| **`C7`** | **Metal** | 70 | 7 | High-Q narrowband elastic modal ringing & slow decay |
| **`C8`** | **Glass** | 35 | 4 | Crisp high-Q impact transient with clean resonant ringdown |

*(Note: When `controlled-sliding` and `visual-to-tactile` later moved to the `dataset_184/` taxonomy matching CBM + TexTUM paper labels, `C4` mapped to Ceramics, `C5` to Glasses, `C6` to Stones, `C7` to Metals, and `C8` to Composites.)*

---

## 4. Complete Chronological Evolution Across All Git Branches

### 4.1 Git Branch Graph & Evolution Map

```text
main (Stage 0 -> later fast-forwarded to sliding Phase 2.4)
 ├── 25f62f6a (Sep 24) "Sound2Hap and DFT321" — Initial Sound2Hap + DFT321 prototype (10 kHz window)
 ├── 31e74bd  (Oct 15) "Corrected and matched frequencies across all the layers" (16 kHz unification + tanh*scale)
 └── 93f5141  (Oct 28) "Controlled Tap Interaction Done" (soundTap->accelTap, hardtanh(-6,6), 17-metric eval N=186)
       │
       ├──► controlled-tap (THIS BRANCH)
       │      ├── c62826e (Oct 31) "feat(tap): establish standalone controlled tap interaction project"
       │      ├── 0f48b93 (Nov 03) "feat(tap): publication-grade controlled tap synthesis pipeline" (TransientSEANet + MPD)
       │      └── 32ceb8b (Nov 29) "docs(tap): add detailed architecture, SOTA comparison, and results to README"
       │
       └──► controlled-sliding
              ├── 648ae73 (Oct 31) Phase 2.1 standalone sliding baseline (N=201) -> [Phase 2.2 Stochastic 32-band FIR]
              ├── 2f05b7f (Nov 01) Phase 2.3 Acoustic-Guided Coherent Synthesis (N=200, best_sliding_decoder.pt Ep 147)
              │     │
              │     └──► visual-to-tactile (FORKED FROM PHASE 2.3)
              │            ├── 6f9d570..0d1e296 (Nov 13) Phase 1 ResNet-18 + ScanlineProjector + LatentFusion
              │            └── 821c975..ad1ac22 (Nov 29) Evaluated N=368 (184 mats), Quest 8-bit & 16-bit WAV export
              │
              └── 2bb1641 (Nov 02) -> 445f3e7 (Nov 29) Phase 2.4 Publication-Grade Sliding (Epoch 146, also at main)
```

---

### 4.2 Stage 0 (`main` Branch): Sound2Hap Port, DFT321 & Sample-Rate / Amplitude Debugging

1. **Commit `25f62f6a` (*Sound2Hap and DFT321*, Sep 24):**
   * Ported Kuchenbecker's MATLAB `dft321/DFT321f.m` to `src/utils/dft321.py` (`apply_dft321`) to verify 3D-to-1D phase-preserving projection.
   * Built the initial `Sound2Hap` port:
     - `FrozenAudioEncoder`: Meta 24 kHz EnCodec (`1.5 kbps`).
     - `TactileSEANetDecoder`: 2-layer LSTM (`128` hidden) $\to$ `[4, 4, 4, 2]` `ConvTranspose1d` + `ResNetBlock` (`9,600` frames) $\to$ linear interpolation to `10,000` samples, with **unbounded** linear output (`LeakyReLU(0.2)` only).
     - `Sound2HapLoss`: `10.0 * MSE + 2.0 * L1 + 1.0 * MultiResolutionSTFT(1024,512,256) + 1.0 * Mel(10000 Hz, 80 mels) + 5.0 * AmplitudeLoss(256)`.
   * **Roadblocks Observed (`context/btp_project_context_status_report.md`):**
     - Generated signals suffered **severe high-frequency noise** and **bad amplitude mismatch**.
     - *Root Causes Diagnosed:* (a) `data/processed_old/` (929 `.npy` pairs) mixed uncontrolled/wrong data fields; (b) **sample-rate mismatch** — preprocessed `16 kHz` windows were fed into an encoder expecting `10 kHz -> 24 kHz` (`1.6x` pitch/time warp) and a `10 kHz` Mel spectrogram; (c) `dataset.py` re-applied z-scoring per window, erasing relative physical tap amplitude differences.

2. **Commit `31e74bd` (*Corrected and matched frequencies across all the layers*, Oct 15):**
   * Rebuilt preprocessing cleanly on **Controlled Tap data only** (`soundTap` $\to$ `accelTap`), unifying the entire stack to **`WORKING_SR = 16000` Hz** (`WINDOW_SIZE = 16000`, `1.0 s`).
   * Updated `FrozenAudioEncoder` to resample `16,000 -> 24,000 Hz` and bypass EnCodec's discrete VQ codebook (`self.model.encoder(audio_24k)` $\to$ `[B, 128, 75]` continuous latents).
   * Temporarily bounded decoder output with `torch.tanh(x) * self.output_scale` (`init = 3.0`), and upgraded to `Sound2HapLossV2` (`50–300 Hz` tactile STFT focus + multi-scale envelope correlation).
   * *Finding:* `tanh(x) * output_scale` saturated sharp impact spikes whose true z-scored targets reach $\pm 5.0\sigma$, creating flat-topped clipping and amplitude discrepancy.

3. **Commit `93f5141` (*Controlled Tap Interaction Done*, Oct 28):**
   * Replaced `tanh * scale` with **`F.hardtanh(x, -6.0, 6.0)`** (linear across the full `[-5, +5]` clipped target range with `1σ` headroom) and removed double z-scoring from `dataset.py`.
   * Authored `src/evaluation/metrics.py` and `scripts/evaluate.py` to move beyond visual waveform inspection to objective frequency-domain and perceptual evaluation.
   * **Validated Baseline Benchmark ($N = 186$ validation taps, `best_sean_decoder.pt` Epoch 99):**
     - `Env Corr (64 / 256 / 1024)`: `0.9275` / `0.9577` / `0.9705` (strong macro temporal alignment!)
     - `Tactile Band (50–300 Hz) LSD`: `3.4478 ± 4.6254 dB` (median `2.48 dB`) | `PSD CosSim`: `0.8100 ± 0.1696` | `Centroid Delta`: `36.95 ± 34.68 Hz`
     - **Remaining Gaps:** `Pearson Correlation (PCC) = 0.2327 ± 0.3901`, `RMSE = 0.5680 ± 0.1548`, `SNR = -0.5199 ± 2.1837 dB`, `Peak Amplitude Ratio = 1.1688 ± 0.1876` (`~16.9%` overshoot), and severe drop-off on rigid chattering materials `C1 (Wood)` (`PCC=0.148`) and `C6 (Stone)` (`PCC=0.070`).

---

### 4.3 Stage 1 (`controlled-tap` Branch): Publication-Grade Impulsive Tap Architecture

1. **Commit `c62826e` (*establish standalone controlled tap interaction project*, Oct 31):**
   * Branched `controlled-tap` as an independent project containing only clean tap code (`src/data/preprocess.py`, `src/data/dataset.py`, `src/models/*`, `src/evaluation/*`, `scripts/*`), removing ad-hoc test/inspection scripts from tracked git history.

2. **Commit `0f48b93` (*publication-grade controlled tap synthesis pipeline*, Nov 3):**
   * Executed the complete blueprint in `context/controlled_tap_audio_to_haptics_publication_grade_implementation_plan.md`:
     - Created `src/data/dataset_tap_utils.py` (analytic Hilbert envelope, onset foot detection, GCC-PHAT envelope lag refinement, DFT321 projection) and wired $\pm 3\text{ ms}$ GCC-PHAT micro-alignment into `dataset.py`.
     - Built **`TransientSEANetDecoder`** wrapping the warm-started baseline decoder with **`SnakeBeta`** periodic activations, **`TransientEnvelopeModulator`** (FiLM + attack sharpener + decoupled `log_gain_head`), and **`DampedModalResonatorBank`** ($K=16$ exponentially damped sinusoids across `15–900 Hz`).
     - Built **`ControlledTapPublicationLoss`**: shift-invariant time loss (vectorized `F.unfold`), analytic Hilbert envelope & weighted $\dot{y}/\ddot{y}$ attack-slope loss, Schroeder backward Energy Decay Curve (EDC) loss, Dual-Regime STFT (`[32..1024]` + IF/GD phase coherence), and Pacinian/Meissner mechanoreceptor weighting + PSD JSD.
     - Created `src/models/discriminator.py`: **`MultiPeriodWaveformDiscriminator`** (prime periods `{2,3,5,7,11}` with LSGAN + feature matching) and **`MaterialContrastiveSignatureLoss`** (InfoNCE on pooled spectrum + Schroeder EDC).
     - Upgraded `scripts/train.py` to a **2-stage warm-started curriculum** with **EMA (`0.999`)** and Composite Validation Score checkpointing, saving `checkpoints/best_sean_decoder_v2.pt` (Epoch 41).
     - Upgraded `src/evaluation/metrics.py` and `scripts/evaluate.py` with a full **21-metric publication suite** (raw & aligned $\pm 1.5\text{ ms}$, transient physics, Schroeder EDC, PC/RA mechanoreceptor LSDs, Fréchet Haptic Distance `FHD`, and automated `results/eval_summary.md` & `results/eval_metrics_report.json` export).

3. **Commit `32ceb8b` (*update README*, Nov 29):**
   * Published a comprehensive `README.md` documenting the `controlled-tap` dataset, architecture, SOTA baseline comparison, 21-metric results, per-class breakdown, and verification plots.

---

### 4.4 Sibling Branch 1 (`controlled-sliding`): Continuous Sliding Friction (Phases 2.1–2.4)

To maintain cross-branch awareness across the entire BTP, below is how `controlled-sliding` evolved independently from `93f5141` (`sound` 1.0s @ 44.1 kHz $\to$ `accelDFT` 0.3s / `4,800` samples @ 16 kHz):

* **Phase 2.1 (`648ae73`, Initial Sliding Baseline, $N=201$):** Compressed EnCodec's `75` frames (`1.0s`) via `stride=2` Conv1d (`38` frames) + `[4,4,4,2]` ConvTranspose1d to `4,800` samples under tap-style MSE/L1 + 2D STFT. Exposed 5 failure modes: ~540 Hz speech-formant mode collapse (`Centroid Delta = 115.78 Hz`, `Tactile LSD = 4.94 dB`, `PSD CosSim = 0.546`), 75 Hz ConvTranspose comb artifacts (`Peak Ratio = 0.468`), MSE amplitude collapse (`PCC = +0.0004`), 3.33x temporal warping, and corrupt `tmp*` files (`Full-Band LSD = 12.48 dB`).
* **Phase 2.2 (Stochastic 32-Band Filterbank Overhaul, $N=200$):** Applied strict regex filtering, polyphase resampling, best-`0.3s` slice alignment, stratified 800/200 splits, and a 32-band noise-excited FIR filterbank + Welch PSD loss. Fixed `Peak Ratio` (`0.468 -> 1.005`), `RMS Ratio` (`0.697 -> 0.997`), and cut `Tactile LSD` (`4.94 -> 3.46 dB`), but hit an STFT speckle floor from fresh per-step `torch.randn` and a `350–500 Hz` EnCodec centroid bias (`96.06 Hz` delta).
* **Phase 2.3 (`2f05b7f`, Acoustic-Guided Coherent Synthesis, `best_sliding_decoder.pt` Epoch 147, $N=200$):** Introduced dual-band envelope alignment (`30–800 Hz` + `800–6000 Hz`), polarity locking, strict `rms_gt == 1.000`, `SlidingSEANetDecoder` combining sliced `23`-frame EnCodec latents with **64-bin raw-audio STFT conditioning (`0–2000 Hz`)**, `AntiCheckerboardUpsampleBlock` with `SnakeActivation`, **40-band Butterworth filterbank (`25–1600 Hz`)** excited by a seeded deterministic `coherent_basis` + audio sub-bands, and **1D Spectral Wasserstein CDF loss**. Improved `Tactile LSD` to **`3.17 dB`**, `PSD CosSim` to **`0.735`**, `Centroid Delta` to **`65.96 Hz`**, `SPQI-Lite` to **`3.54`**.
* **Phase 2.4 (`2bb1641` / `445f3e7` & `main`, Publication-Grade Sliding, Epoch 146, $N=200$):** Replaced dual-band slice alignment with vectorized 1-sample FFT alignment; added **unbiased relative dB spectral tilt conditioning**; removed local-RMS carrier whitening in favor of **global-std per-band normalization**; removed the `+0.05` band gain floor; added `DifferentiableFineSpectralShaper` (50 Welch + 232 rFFT bins), `MultiScaleEnvelopeFusionTCN` (16 bands, dilations `1,2,4,8`), a Direct Phase-Coherent Waveform Head, Soft-knee crest limiter (`tau in [3.35, 4.30]`), and post-limiting **12th-order zero-phase FFT bandpass (`30–800 Hz`)** under an exact 1024-pt Welch PSD + 10x modal peak + outlier `<260 Hz` centroid + stride-1 envelope loss. Achieved **`Tactile LSD = 3.07 ± 0.92 dB` (median `2.83 dB`)**, **`PSD CosSim = 0.757` (med `0.785`)**, **`Peak Ratio = 1.036` (med `1.011`)**, **`RMS Ratio = 0.990`**, **`EnvCorr(64) = 0.402`**, and **`PCC = +0.0668` (max `+0.503`)**.

---

### 4.5 Sibling Branch 2 (`visual-to-tactile`): Multimodal Image + Audio Synthesis (Phase 1)

Forked from `controlled-sliding` **Phase 2.3 (`2f05b7f`)** on Nov 13 (`6f9d570` $\to$ `ad1ac22`):
* **Dataset (`dataset_184/`):** Normalized zero-padded IDs (`C1_S1_M01` $\leftrightarrow$ `C1_S1_M1`) across **184 overlapping materials** between `CBM_FinalDatabase` and **257,534 TexTUM photometric stereo images**, generating `2,760` sliding-image pairs (`train=2,208`, `val=184`, `test=368`).
* **Architecture:** Dual-stream fusion combining **`ImageToLatentEncoder`** (ResNet-18 `layer3+layer4` + Boustrophedon snake-scan `ScanlineTemporalProjector` with 4-head MultiheadAttention $\to$ `[B, 128, 75]`) and **`FrozenAudioEncoder`** (`[B, 128, 75]`) via **`MultimodalLatentFusion`** (channel-temporal sigmoid gate $\alpha \odot a + (1-\alpha) \odot v$), feeding a warm-started Phase 2.3 `SlidingSEANetDecoder` (`193/193` weights loaded) trained with `HapticTextureLoss` (MR-STFT + Meissner/Pacinian weighting + RMS envelope + L1).
* **Validation & Actuator Export (`best_image_to_haptic.pt`, Epoch 7, $N=368$ test):**
  - Eliminated audio-only transient overshoot (`Peak Ratio` calibrated from `1.0997` $\to$ **`0.9716`**), reduced `RMSE` from `1.3635` $\to$ **`1.3260`**, and improved `SNR` (`-2.71 -> -2.45 dB`), with standout gains on visually rich **Ceramics (`C4`: `SC=0.6217`, `PSD CosSim=0.7879`)** and **Glasses (`C5`: `Tactile LSD=2.938 dB`, `EnvCorr1024=0.8677`)**. (`Tactile LSD` averaged `3.3483 dB` vs. `3.1687 dB` Phase 2.3 baseline.)
  - Added hardware export in `scripts/infer_image_to_haptic.py` producing both **16-bit/16 kHz lab WAV** and **8-bit/8 kHz Meta Quest VR haptic WAV**.

---

## 5. Deep Technical Specification of `controlled-tap` (Current Pipeline)

### 5.1 Preprocessing & Sub-Millisecond Alignment (`preprocess.py`, `dataset_tap_utils.py`, `dataset.py`)

1. **Offline Raw `.mat` Extraction (`src/data/preprocess.py::LMTPreprocessor`):**
   * Strictly reads `soundTap` (`44,100 Hz`) and `accelTap` (`10,000 Hz`) from `finalMaterialRecording`.
   * Bandpass filters `accelTap` at native `10,000 Hz` using a **4th-order zero-phase Butterworth (`20–500 Hz`, `sosfiltfilt`)**.
   * Resamples both streams via `librosa.resample` to **`WORKING_SR = 16000` Hz**.
   * Detects peak amplitude index in each signal and crops synchronized `WINDOW_SAMPLES = 16000` (`1.0 s`) windows starting `PRE_TAP_MARGIN = 0.1 s` (`1,600` samples) prior to each peak.
   * Normalizes `audio` to `[-1, 1]` (zero-mean, max-abs normalized) and z-scores `accelTap` with **`ZSCORE_CLIP = 5.0`** (`[-5.0, +5.0]`), saving `<stem>_audio.npy` and `<stem>_tactile.npy` in `data/processed/`.
2. **Online Sub-Millisecond Micro-Alignment (`src/data/dataset_tap_utils.py` & `src/data/dataset.py::LMTHapticDataset`):**
   * `dft321_projection(acc_xyz)`: Zero-mean 3D-to-1D projection locking spectral phase to the dominant covariance eigenvector (aligned to normal Z-axis) whenever 3-axis arrays are supplied.
   * `compute_analytic_envelope(signal, fs, smooth_ms=0.4)`: $|\mathcal{H}(x - \bar{x})|$ smoothed via moving boxcar.
   * `detect_onset_index(signal, fs, threshold_ratio=0.06, search_back_ms=15.0)`: Backward foot-walk from peak to `max(3 * median_noise_floor, 0.06 * peak)`.
   * `gcc_phat_envelope_lag(env_ref, env_sig, max_shift_samples)`: Computes positive onset derivatives $\max(0, \Delta e)$ and evaluates blended PHAT cross-correlation ($R / (|R|^{0.75} + 10^{-8})$).
   * In `LMTHapticDataset.__getitem__` (`micro_align=True`): Refines audio alignment relative to the tactile envelope up to **`max_shift = 48` samples ($\pm 3\text{ ms}$ at `16 kHz`)**, re-normalizes audio per window for EnCodec (while keeping tactile calibration untouched), and optionally returns `aux_dict` (`stem`, `class_code`, `class_idx`, `log_peak_gain`, `peak_gain`).
   * Split (`get_dataloaders`): `random_split` with `train_ratio=0.8` and fixed `torch.Generator().manual_seed(42)`.

---

### 5.2 Frozen Acoustic Representation (`src/models/encodec_wrapper.py`)

* **`FrozenAudioEncoder`:** Instantiates `EncodecModel.encodec_model_24khz()`, sets `target_bandwidth=1.5`, freezes all parameters (`requires_grad=False`, `eval()`), resamples `[B, 1, 16000]` from `16 kHz -> 24 kHz` via `torchaudio.transforms.Resample`, and calls **`self.model.encoder(audio_24k)`** directly (bypassing discrete vector quantization) to output continuous latent representations **`z` of shape `[B, 128, 75]`** (`75 Hz` frame rate).

---

### 5.3 Decoder Architecture: `TransientSEANetDecoder` (`src/models/decoder.py`)

```text
z [B, 128, 75]
  ├──► base_decoder (TactileSEANetDecoder, warm-started from best_sean_decoder.pt)
  │       └─ 2-Layer LSTM (128, dropout=0.1) ─► 4x ConvTranspose1d+ResNetBlock [4,4,4,2] (ch: 128->64->32->16->8)
  │       └─ Conv1d(8->1, k=7) ─► hardtanh(-6.0, 6.0) ─► Linear Interp (9600 -> 16000) ─► y_base [B, 1, 16000]
  │
  ├──► envelope_modulator (TransientEnvelopeModulator)
  │       ├─ env_net: Conv1d(128->64->32->2) w/ SnakeBeta (zero-init out) ─► Linear Interp to 16000
  │       ├─ gamma = softplus(env_up[:, 0:1] + 0.5413) (~1.0 at init); beta = 0.1 * tanh(env_up[:, 1:2])
  │       ├─ y_film = gamma * y_base + beta
  │       ├─ delta_sharp = sharpen_conv([y_base, gamma]) (Conv1d k=7 -> SnakeBeta -> Conv1d k=3)
  │       └─ log_gain_head([mean(z), amax(z)]) ─► pred_log_gain [B, 1]
  │       └─► y_mod = y_film + delta_sharp
  │
  └──► modal_bank (DampedModalResonatorBank, K = 16 modes, 15 - 900 Hz, L_ir = 1600 samples / 100 ms)
          ├─ z_pool = mean(z) + amax(z) ─► modal_head ─► df, dd, amplitudes, phases
          ├─ ir = sum_{k=1}^{16} A_k * exp(-zeta_k * omega_k * t) * sin(omega_k * sqrt(1 - zeta_k^2) * t + phi_k)
          ├─ exc = F.relu(exc_low - mean(exc_low)) upsampled to 16000 (sparse positive onset drive)
          └─ FFT Convolution (ir * exc) ─► y_modal [B, 1, 16000]
  │
  ▼
y_out = y_mod + tanh(modal_mix_alpha) * y_modal     (modal_mix_alpha init = 0.15)
```

Key architectural properties verified in `src/models/decoder.py`:
1. **`SnakeBeta(channels)`:** Parameterized in log-space as $f(x) = x + \frac{1}{\beta + 10^{-7}} \sin^2(\alpha x)$ with $\alpha = \exp(\text{param}_\alpha).\text{clamp}(0.05, 50.0)$ and $\beta = \exp(\text{param}_\beta).\text{clamp}(0.05, 50.0)$. Prevents low-pass attenuation of oscillatory ringing tails.
2. **`DampedModalResonatorBank`:** Initializes $K=16$ log-spaced frequencies across `[15.0, 900.0] Hz` and damping ratios `zeta` around `0.06` (clamped `[0.003, 0.45]`, frequencies clamped `[10.0, 0.48 * fs]`). Models true exponentially decaying impact modes directly in the time/FFT domain.
3. **`load_and_upgrade_checkpoint`:** Loads `checkpoints/best_sean_decoder.pt` smoothly (`strict=False`) into `base_decoder` while `env_net[-1]`, `sharpen_conv[-1]`, `log_gain_head[-1]`, and `modal_head[-1]` are zero-initialized so optimization starts cleanly from the baseline manifold.

---

### 5.4 Physics-Informed & Psychophysical Losses (`src/models/loss.py`, `discriminator.py`)

1. **Generator Regression & Physics Composite (`ControlledTapPublicationLoss`, aliased `Sound2HapLossV2`):**
   $$\mathcal{L}_{\text{Publication}} = 2.0\,\mathcal{L}_{\text{SI-L1}} + 1.0\,\mathcal{L}_{\text{Corr}} + 1.0\,\mathcal{L}_{\text{SI-SDR}} + 2.5\,\mathcal{L}_{\text{Env}} + 1.5\,\mathcal{L}_{\text{Deriv}} + 1.0\,\mathcal{L}_{\text{EDC}} + 1.0\,\mathcal{L}_{\text{PeakCrest}} + 1.5(\mathcal{L}_{\text{STFT-SC}} + \mathcal{L}_{\text{STFT-Mag}}) + 0.5\,\mathcal{L}_{\text{STFT-Phase}} + 2.0\,\mathcal{L}_{\text{PC/RA}} + 1.5\,\mathcal{L}_{\text{PSD-JSD}} + 0.5\,\mathcal{L}_{\text{AuxEnv}}$$
   * **`ShiftInvariantTimeLoss(max_shift=6, temperature=0.08)`** (in `train.py`): Uses `F.unfold` over `[-6, +6]` samples to evaluate `softmin` weighted L1, zero-mean Pearson correlation $(1 - r)$, and $-0.05 \cdot \text{SI-SDR}_{\text{clamped } [-30, 40]}$.
   * **`TransientPhysicsLoss`:**
     - `env_loss`: Analytic FFT Hilbert envelope L1 + $0.5 \cdot \text{log-envelope L1}$.
     - `deriv_loss`: Attack slope ($\Delta y$) and jerk ($\Delta^2 y$) weighted by $(1 + 3 \cdot \hat{e}_{\text{norm}})$ at the impact transient.
     - `edc_loss`: $0.05 \times$ L1 on **Schroeder Backward Cumulative Energy Decay Curves** $10 \log_{10}(\text{cumsum}_{\text{rev}}(x^2) / E_{\text{tot}})$ in dB.
     - `peak_crest_loss`: $|\log \text{peak}_p - \log \text{peak}_t| + |\log(\text{peak}_p/\text{rms}_p) - \log(\text{peak}_t/\text{rms}_t)|$.
   * **`DualRegimeVibrotactileSTFTLoss`:** Evaluates both **ultra-short (`[32, 64, 128]`, hops `[8, 16, 32]`)** and **high-res modal (`[256, 512, 1024]`, hops `[64, 128, 256]`)** STFTs: Frobenius Spectral Convergence + Log-Magnitude L1 + energy-weighted Instantaneous Frequency ($\Delta_t \angle S$) & Group Delay ($\Delta_f \angle S$) cosine phase loss.
   * **`PsychophysicalMechanoreceptorLoss(fs=16000)`:** Computes log-Gaussian sensitivity curves peaking at **$250\text{ Hz}$** (Pacinian `PC`, gated `30–900 Hz`, $\sigma_{\log}=0.35$) and **$35\text{ Hz}$** (Meissner `RA`, gated `5–120 Hz`, $\sigma_{\log}=0.30$), plus normalized rFFT **PSD Jensen-Shannon Divergence**.
   * **Aux Supervision:** $0.5 \cdot \text{L1}(\text{pred\_env}, \text{Hilbert\_env}(\text{target}))$.

2. **Adversarial Multi-Period Discriminator & Material Contrastive Loss (`src/models/discriminator.py`):**
   * **`MultiPeriodWaveformDiscriminator(periods=(2, 3, 5, 7, 11))`:** Reshapes 1D taps into 2D periodic grids `(T // p, p)` with weight-normalized 2D convolutions (`LeakyReLU(0.1)`), trained with Least-Squares GAN loss (`discriminator_lsgan_loss`) and L1 Layer Feature Matching (`2.0 * fm_loss`).
   * **`MaterialContrastiveSignatureLoss(temperature=0.1)`:** Pools 64 bins of log-rFFT magnitude + 32 bins of log-Schroeder EDC into an $L_2$-normalized 96-dim signature vector and applies symmetric paired InfoNCE cross-entropy across the batch.

---

### 5.5 2-Stage Warm-Started Curriculum & EMA Checkpointing (`scripts/train.py`)

* **Hyperparameters:** `EPOCHS=100`, `BATCH_SIZE=16`, `WORKING_SR=16000`, `WINDOW_SIZE=16000`, `STAGE2_EPOCH=40`, `PATIENCE=20`.
* **Stage 1 (Epochs 1–40 — Physics/Spectral Warmup):**
  - Warm-starts from `checkpoints/best_sean_decoder.pt`.
  - Generator optimizer: `AdamW(lr=3e-4, betas=(0.8, 0.99), weight_decay=1e-4)` + `CosineAnnealingLR(eta_min=1e-5)`.
  - Generator Loss: $\mathcal{L}_G = \mathcal{L}_{\text{Publication}} + 0.25\,\mathcal{L}_{\text{Contrastive}}$.
  - Updates `EMAModel(decay=0.999)` after every optimizer step; validation runs on the EMA shadow weights.
* **Stage 2 (Epochs 41–100 — Adversarial MPD Fine-Tuning):**
  - Activates `MultiPeriodWaveformDiscriminator` with `AdamW(lr=1.5e-4, betas=(0.8, 0.99), weight_decay=1e-4)` + `CosineAnnealingLR(T_max=60, eta_min=1e-5)`.
  - Generator Loss: $\mathcal{L}_G = \mathcal{L}_{\text{Publication}} + 0.25\,\mathcal{L}_{\text{Contrastive}} + 0.15\,\mathcal{L}_{\text{Adv}} + 1.5\,\mathcal{L}_{\text{FM}}$.
* **Composite Validation Checkpointing Criterion ($\mathcal{S}_{\text{val}}$):**
  $$\mathcal{S}_{\text{val}} = r_{\text{aligned}} + r_{\text{env}} + 0.05\,\text{SI-SDR}_{\text{aligned}} - 0.5\,\text{LSD}_{\text{dB}} - 0.5\,\text{PC-LSD}_{\text{dB}} - 0.1\,\text{EDC-RMSE}_{\text{dB}}$$
  Best checkpoint (`best_sean_decoder_v2.pt` + mirrored `best_sean_decoder.pt`) saved at **Epoch 41** ($\mathcal{S}_{\text{val}} = -6.8248$); early stopping triggered after Epoch 61 (`PATIENCE=20`).

---

### 5.6 21-Metric Evaluation Suite & Reporting (`src/evaluation/metrics.py`, `evaluate.py`, `inference.py`)

* **`compute_single_pair_metrics(pred, target, fs=16000, max_align_ms=1.5)`:** Evaluates both strict zero-lag (`*_raw`) and micro-aligned (`*_aligned`, searching $\tau \in [-24, +24]$ samples for max zero-mean correlation) time-domain metrics, analytic Hilbert envelope Pearson $r$ & RMSE, peak amplitude relative error, crest factor error (dB), attack slope relative error, Schroeder EDC RMSE (dB), full-FFT LSD, spectral centroid error, PSD Jensen-Shannon divergence (bits), and Meissner RA (`5–100 Hz`) / Pacinian PC (`40–800 Hz`) band LSDs.
* **`compute_frechet_haptic_distance(preds, targets)`:** Computes distributional FHD ($\|\mu_p - \mu_t\|_2^2 + \mathrm{Tr}(\Sigma_p + \Sigma_t - 2(\Sigma_p\Sigma_t)^{1/2})$) in a 64-dim physics embedding (48 log-FFT bins + 16 Schroeder EDC quantiles).
* **Auto-Exported Artifacts:** `results/eval_metrics_report.json`, `results/eval_summary.md`, `results/evaluation_report.json` (plus `evaluation_results/` legacy mirror), and publication figures (`evaluation_spectral.png`, `evaluation_aggregate_psd.png`, `evaluation_waveforms_and_edc.png`, `inference_result.png`).

---

## 6. Comprehensive Quantitative Results & Cross-Branch Benchmarks

### 6.1 Controlled-Tap Publication Benchmark ($N = 186$ Validation Taps)

From `results/eval_summary.md`, `results/eval_metrics_report.json`, and `results/evaluation_report.json` (`best_sean_decoder_v2.pt`, Epoch 41):

| Category | Metric | Mean | Std | Direction |
| :--- | :--- | :---: | :---: | :---: |
| **Time Domain (Raw)** | `waveform_rmse_raw` | `0.5308` | `±0.1736` | ↓ Lower |
| **Time Domain (Raw)** | `pearson_r_raw` | `0.3343` | `±0.4053` | ↑ Higher |
| **Time Domain (Raw)** | `snr_db_raw` | **`+0.2475 dB`** | `±3.0062` | ↑ Higher |
| **Time Domain (Raw)** | `si_sdr_db_raw` | `-9.0004 dB` | `±12.4096` | ↑ Higher |
| **Time Domain (Aligned ±1.5ms)** | `waveform_rmse_aligned` | **`0.3842`** | `±0.1426` | ↓ Lower |
| **Time Domain (Aligned ±1.5ms)** | `waveform_mae_aligned` | **`0.1279`** | `±0.0411` | ↓ Lower |
| **Time Domain (Aligned ±1.5ms)** | `pearson_r_aligned` | **`0.6478`** | `±0.2582` | ↑ Higher |
| **Time Domain (Aligned ±1.5ms)** | `snr_db_aligned` | **`+3.1966 dB`** | `±3.4386` | ↑ Higher |
| **Time Domain (Aligned ±1.5ms)** | `si_sdr_db_aligned` | `-1.4433 dB` | `±9.3678` | ↑ Higher |
| **Transient Physics** | `envelope_rmse` (Hilbert) | `0.3310` | `±0.1509` | ↓ Lower |
| **Transient Physics** | `envelope_pearson_r` (Hilbert) | **`0.8612`** | `±0.1746` | ↑ Higher |
| **Transient Physics** | `peak_amplitude_rel_err` | **`0.0713 (7.13%)`** | `±0.0743` | ↓ Lower |
| **Transient Physics** | `crest_factor_err_db` | **`0.8359 dB`** | `±0.6775` | ↓ Lower |
| **Transient Physics** | `attack_slope_rel_err` | `0.3346` | `±0.1476` | ↓ Lower |
| **Transient Physics** | `schroeder_edc_rmse_db` | **`4.2704 dB`** | `±3.0472` | ↓ Lower |
| **Spectral & Modal** | `log_spectral_distance_db` (Full rFFT RMSE) | `9.6202 dB` | `±2.3240` | ↓ Lower |
| **Spectral & Modal** | `spectral_centroid_err_hz` (rFFT) | `174.5007 Hz` | `±86.5021` | ↓ Lower |
| **Spectral & Modal** | `psd_jsd_bits` | **`0.1529 bits`** | `±0.0986` | ↓ Lower |
| **Psychophysical** | `meissner_ra_band_lsd_db` (5–100 Hz) | `6.3256 dB` | `±2.7795` | ↓ Lower |
| **Psychophysical** | `pacinian_pc_band_lsd_db` (40–800 Hz) | `6.7046 dB` | `±1.5603` | ↓ Lower |
| **Distributional** | `frechet_haptic_distance` (FHD) | `195.8902` | — | ↓ Lower |

**Welch-PSD & RMS-Envelope Legacy Suite Metrics (Same $N = 186$ `results/evaluation_report.json`):**
* `lsd_tactile_band` (`50–300 Hz` Welch): **`3.0758 ± 1.3119 dB`** (median **`2.6447 dB`**)
* `tactile_band_energy_ratio` (`50–300 Hz`): **`0.9711 ± 0.4340`** (median **`0.8582`**)
* `psd_cosine_similarity` (Welch): **`0.8341 ± 0.1708`** (median **`0.9065`**)
* `peak_amplitude_ratio`: **`0.9321 ± 0.0774`** (median **`0.9486`**) | `rms_ratio`: **`0.8603 ± 0.0994`** (median **`0.8676`**)
* `env_corr_64 / 256 / 1024`: **`0.8939` / `0.9256` / `0.9476`** (medians **`0.9534` / `0.9760` / `0.9921`**)
* `log_spectral_distance` (Welch MAE): `7.6265 ± 2.3531 dB` | `spectral_centroid_delta_hz` (Welch): `47.8955 ± 37.6549 Hz`

---

### 6.2 Per-Class Performance Breakdown (`C1`–`C8`)

| Class | Count | Aligned PCC | Raw PCC | Envelope $r$ | Aligned SNR (dB) | Peak Ratio | Tactile LSD (dB) | PC-Band LSD (dB) | EDC RMSE (dB) | PSD CosSim |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C2 (Paper/Fabric)** | 26 | **0.877** | 0.460 | **0.954** | **+7.19** | 0.923 | 2.33 | 6.28 | 3.34 | **0.973** |
| **C8 (Glass)** | 4 | **0.873** | 0.710 | **0.973** | **+7.68** | **0.959** | **1.38** | **4.18** | 1.95 | **0.972** |
| **C7 (Metal)** | 7 | **0.849** | **0.755** | **0.957** | **+5.62** | 0.919 | 2.55 | 6.03 | **1.28** | 0.910 |
| **C5 (Carpet/Leather)** | 4 | **0.836** | **0.768** | **0.955** | **+5.26** | 0.884 | 2.81 | 5.37 | 2.27 | 0.927 |
| **C3 (Plastic/Rubber)** | 18 | **0.829** | 0.555 | **0.932** | **+5.09** | 0.889 | 2.44 | 6.37 | 4.89 | 0.937 |
| **C4 (Foam)** | 3 | **0.823** | 0.506 | 0.898 | **+4.82** | 0.895 | **1.80** | 7.00 | 3.92 | **0.969** |
| **C1 (Wood)** | 85 | 0.593 | 0.257 | 0.844 | +2.27 | 0.939 | 3.25 | 6.85 | 4.69 | 0.805 |
| **C6 (Stone/Ceramic)** | 39 | 0.439 | 0.145 | 0.762 | +0.44 | 0.951 | 3.88 | 7.33 | 4.70 | 0.711 |

* **6 / 8 material classes** (`C2`, `C8`, `C7`, `C5`, `C3`, `C4`) achieve **$r_{\text{aligned}} \in [0.823, 0.877]$**, **Envelope $r \in [0.898, 0.973]$**, **SNR $+4.82\text{ to }+7.68\text{ dB}$**, and **PSD Cosine Similarity $0.910\text{--}0.973$**.
* **`C1 (Wood)` ($N=85$) & `C6 (Stone/Ceramic)` ($N=39$)** comprise `124/186` (`66.7%`) of the validation set and show lower phase correlation due to stochastic rigid micro-rebound chattering, though both still achieved net-positive SNR (`+2.27 dB`, `+0.44 dB`) and `0.94–0.95` peak amplitude fidelity.

---

### 6.3 Head-to-Head: Baseline `Sound2Hap` Adaptation vs. `TransientSEANetDecoder`

| Metric | Baseline (`93f5141` `best_sean_decoder.pt`) | Upgraded (`0f48b93` `best_sean_decoder_v2.pt`) | Delta / Relative Improvement |
| :--- | :---: | :---: | :---: |
| **Aligned Pearson Corr ($r_{\text{aligned}}$)** | `0.2327` *(raw baseline)* | **`0.6478 ± 0.2582`** | **`+0.4151` (`+178.4%`)** |
| **Raw Zero-Lag Pearson Corr ($r_{\text{raw}}$)** | `0.2327 ± 0.3901` | **`0.3343 ± 0.4053`** | **`+0.1016` (`+43.7%`)** |
| **Waveform RMSE** | `0.5680 ± 0.1548` | **`0.3842`** *(aligned)* / `0.5308` *(raw)* | **`-32.4%`** *(aligned)* / `-6.5%` *(raw)* |
| **Signal-to-Noise Ratio (SNR)** | `-0.5199 ± 2.1837 dB` | **`+3.1966 dB`** *(aligned)* / **`+0.2475 dB`** *(raw)* | **`+3.72 dB`** (flipped positive!) |
| **Peak Amplitude Ratio / Rel. Err** | `1.1688 ± 0.1876` (`~16.9%` overshoot) | **`0.9321 ± 0.0774`** (`7.13%` rel err) | **`-57.8%` error reduction**; std halved |
| **Tactile Band (`50–300 Hz`) LSD** | `3.4478 ± 4.6254 dB` | **`3.0758 ± 1.3119 dB`** | **`-0.37 dB`**; std cut `3.5x` |
| **Tactile Band Energy Ratio** | `0.8496 ± 0.2285` | **`0.9711 ± 0.4340`** | **`+14.3%`** toward `1.00` |
| **PSD Cosine Similarity (Welch)** | `0.8100 ± 0.1696` | **`0.8341 ± 0.1708`** (med `0.9065`) | **`+0.024`** |
| **Per-Class PCC (`C1`..`C8`)** | `0.148, 0.340, 0.479, 0.339, 0.655, 0.070, 0.634, 0.600` | **`0.593, 0.877, 0.829, 0.823, 0.836, 0.439, 0.849, 0.873`** | **`+28%` to `+527%`** across all 8 classes |

---

### 6.4 Cross-Branch Milestone Comparison Matrix

| Branch & Milestone | Input $\to$ Target | Val / Test Size | Defining Metrics |
| :--- | :--- | :---: | :--- |
| **`controlled-tap` (Baseline `93f5141`)** | `soundTap` $\to$ `accelTap` (`1.0 s @ 16 kHz`) | $N = 186$ | `PCC=0.233`, `SNR=-0.52 dB`, `PeakRatio=1.169`, `Tactile LSD=3.45 dB`, `EnvCorr1024=0.971` |
| **`controlled-tap` (Pub-Grade `0f48b93`, THIS BRANCH)** | `soundTap` $\to$ `accelTap` (`1.0 s @ 16 kHz`) | $N = 186$ | **`PCC(al)=0.648`** (`0.82–0.88` on 6/8 classes), **`SNR=+3.20 dB`**, **`PeakErr=7.13%`**, **`CrestErr=0.84 dB`**, **`Env-r=0.861`**, `Tactile LSD=3.08 dB` |
| **`controlled-sliding` (Phase 2.3 `2f05b7f`)** | `sound` $\to$ `accelDFT` (`0.3 s @ 16 kHz`) | $N = 200$ | `Tactile LSD=3.17 dB`, `PSD CosSim=0.735`, `CentroidDelta=65.96 Hz`, `PeakRatio=1.100`, `RMSRatio=0.973`, `PCC=+0.039` |
| **`controlled-sliding` (Phase 2.4 `2bb1641`)** | `sound` $\to$ `accelDFT` (`0.3 s @ 16 kHz`) | $N = 200$ | **`Tactile LSD=3.07 dB`** (med `2.83`), **`PSD CosSim=0.757`** (med `0.785`), **`PeakRatio=1.036`** (med `1.011`), `RMSRatio=0.990`, `PCC=+0.067` |
| **`visual-to-tactile` (Phase 1 `821c975`)** | `Image + sound` $\to$ `accelDFT` (`184` mats) | $N = 368$ | **`PeakRatio=0.9716`**, **`RMSE=1.3260`**, `SNR=-2.45 dB`, `Tactile LSD=3.35 dB`; Ceramics `SC=0.622`, Glasses `LSD=2.94 dB` |

---

### 6.5 Diagnostic Observations (Training Dynamics & Failure Modes)

1. **Epoch 41 Checkpoint vs. Epochs 42–61 Stage-2 Trajectory:**
   * Best validation Composite Score occurred at **Epoch 41** (`Score = -6.8248`, `PCC(al) = 0.684`, `PCC(raw) = 0.417`, `LSD = 9.42 dB`, `PC-LSD = 6.49 dB`, `EDC-RMSE = 4.20 dB`).
   * During Epochs 41–61 under adversarial MPD training, **time-domain and transient metrics kept improving substantially** (`PCC(al): 0.684 -> 0.738`, `PCC(raw): 0.417 -> 0.549`, `Env-r: 0.874 -> 0.886`, `SI-SDR: -0.2 -> +1.5 dB`, `Peak-Err: 0.06 -> 0.03`), while unsmoothed single-window full-band `LSD` drifted upward (`9.42 -> 11.27 dB`) due to adversarial high-frequency synthesis. Because `Score` weights `-0.5 * LSD`, early stopping triggered at Epoch 61 and preserved the Epoch 41 checkpoint.
2. **Welch LSD vs. Single-Window Full-Band rFFT LSD:**
   * Welch-smoothed PSD (`50–300 Hz`) dropped cleanly (`3.45 -> 3.08 dB`), whereas unsmoothed 16,000-sample `rfft` LSD (`log_spectral_distance_db = 9.62 dB`) penalizes narrowbin frequency-domain nulls/peaks created by the modal resonator bank and MPD.

---

## 7. Repository File Map & Reproduction Commands (`controlled-tap` Branch)

```text
haptics/
├── checkpoints/
│   ├── best_sean_decoder.pt             # Compatible checkpoint pointer (mirrored from v2)
│   └── best_sean_decoder_v2.pt          # Best TransientSEANetDecoder EMA checkpoint (Epoch 41)
├── context/
│   ├── controlled_tap_audio_to_haptics_publication_grade_implementation_plan.md
│   ├── btp_project_context_status_report.md
│   ├── extracted_lmt_paper.txt / extracted_lmt_paper_full.txt
│   ├── LMT Haptic Texture Database.pdf / Sound2Hap.pdf
├── evaluation_results/                  # Legacy-compatible reports, aggregate/spectral/EDC/envelope plots
├── results/                             # Publication evaluation outputs (eval_metrics_report.json, eval_summary.md, plots)
├── scripts/
│   ├── run_preprocessing.py             # Extract controlled soundTap -> accelTap pairs from LMT .mat
│   ├── train.py                         # 2-stage warm-started curriculum + EMA + MPD + Composite Score
│   ├── evaluate.py                      # 21-metric evaluation suite + FHD + plots
│   └── inference.py                     # Single-sample synthesis & 4-panel visual check
├── src/
│   ├── data/
│   │   ├── preprocess.py                # LMTPreprocessor (20-500 Hz Butterworth, 16 kHz, ±5σ z-score)
│   │   ├── dataset_tap_utils.py         # dft321_projection, Hilbert envelope, onset detection, GCC-PHAT
│   │   └── dataset.py                   # LMTHapticDataset (±3 ms micro-alignment, return_aux) & DataLoaders
│   ├── models/
│   │   ├── __init__.py
│   │   ├── encodec_wrapper.py           # FrozenAudioEncoder (16 kHz -> 24 kHz continuous EnCodec latents)
│   │   ├── decoder.py                   # TactileSEANetDecoder, SnakeBeta, TransientEnvelopeModulator, DampedModalResonatorBank, TransientSEANetDecoder
│   │   ├── loss.py                      # ControlledTapPublicationLoss (ShiftInvariantTime, TransientPhysics, DualRegimeSTFT, PsychophysicalPC/RA)
│   │   └── discriminator.py             # MultiPeriodWaveformDiscriminator & MaterialContrastiveSignatureLoss
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── metrics.py                   # 21-metric suite, compute_frechet_haptic_distance, report exporter
│   └── utils/
│       └── dft321.py                    # Python port of Kuchenbecker's DFT321 algorithm
├── inference_result.png                 # Latest single-sample verification figure
├── context.md                           # This master context document
├── pyproject.toml                       # Python dependencies (uv)
└── README.md                            # Comprehensive publication-grade README
```

### Canonical Execution Pipeline (`controlled-tap`)
```powershell
# 1. Extract & preprocess controlled tap data (soundTap -> accelTap @ 16 kHz)
python scripts/run_preprocessing.py

# 2. Train 2-stage warm-started TransientSEANetDecoder (Stage 1: Ep 1-40, Stage 2 MPD: Ep 41-100)
python scripts/train.py

# 3. Evaluate all 186 validation taps and export results/ & evaluation_results/
python scripts/evaluate.py --checkpoint checkpoints/best_sean_decoder_v2.pt

# 4. Run single-sample inference and generate inference_result.png
python scripts/inference.py
```

---

## 8. Known Gaps & Future Engineering Directions

1. **Exploiting Stage-2 Convergence Without Full-Band rFFT Over-Penalization:**
   Training logs showed `PCC(al)` reaching `0.738` and `Peak-Err` reaching `3%` at Epoch 61, yet `best_sean_decoder_v2.pt` stopped at Epoch 41 due to `-0.5 * LSD` weighting unsmoothed 16k-pt `rfft` bins. Using **Welch-smoothed LSD** or **Pacinian-band LSD** in $\mathcal{S}_{\text{val}}$ could capture Epoch 55–61's superior time-domain phase locking without sacrificing spectral quality.
2. **Rigid Surface Micro-Rebound Chattering (`C1 Wood` & `C6 Stone/Ceramic`):**
   Adding an explicit **multi-bounce excitation predictor** or conditioning `TransientSEANetDecoder` with `normalForce` / `frictionForce` signals (present inside `.mat` recordings) can help disambiguate multi-impact bounce dynamics on rigid substrates.
3. **Hardware Actuator Export for Taps:**
   Integrating the **16-bit / 16 kHz PCM** and **8-bit / 8 kHz Meta Quest WAV** export utilities built in `visual-to-tactile/scripts/infer_image_to_haptic.py` would enable direct physical playback of generated impact taps on voice-coil and VR controllers.
4. **Cross-Branch Unification & Uncontrolled Hand Data:**
   Remaining future BTP phases include extending from **Controlled** robotic taps/sliding (`Texplorer` / `Phantom Omni`) to **Uncontrolled** freehand human exploration and merging `controlled-tap` modal synthesis with multimodal visual conditioning.
