# Master Project Context — Cross-Modal Multisensory Haptic Synthesis (`controlled-sliding` Branch)

> **Last Updated:** 2026-12-05  
> **Project:** B.Tech Project (BTP) — *Understanding Multisensory Information to Build Perception of Object Properties*  
> **Author:** Parth Khiriya (`b23ee1051@iitj.ac.in`), Department of Electrical Engineering, Indian Institute of Technology Jodhpur (IITJ)  
> **Active Branch:** `controlled-sliding` (with complete chronological & architectural lineage across `main`, `controlled-tap`, `controlled-sliding`, and `visual-to-tactile`)  
> **Primary Checkpoint:** `checkpoints/best_sliding_decoder.pt` (Phase 2.4 `SlidingSEANetDecoder`, `2,928,518` trainable parameters / `3,153,637` total tensor elements including fixed buffers, Epoch `146`, Val Loss `26.1696`)

---

## Table of Contents

1. [Project Foundation: Absolute Basics, Motivation, Physics & Objectives](#1-project-foundation-absolute-basics-motivation-physics--objectives)
2. [Literature Survey & Benchmark Datasets Explored](#2-literature-survey--benchmark-datasets-explored)
3. [Dataset Architecture, Taxonomy Disambiguation & Signal Anatomy](#3-dataset-architecture-taxonomy-disambiguation--signal-anatomy)
4. [Complete Chronological Evolution Across All Git Branches](#4-complete-chronological-evolution-across-all-git-branches)
   - [4.1 Git Branch Graph & Lineage Map](#41-git-branch-graph--lineage-map)
   - [4.2 Stage 0 (`main` Branch): Sound2Hap Port, DFT321 & Foundational Debugging](#42-stage-0-main-branch-sound2hap-port-dft321--foundational-debugging)
   - [4.3 Controlled Sliding Evolution (`controlled-sliding` Branch — Phases 2.1 to 2.4)](#43-controlled-sliding-evolution-controlled-sliding-branch--phases-21-to-24)
   - [4.4 Sibling Branch 1 (`controlled-tap`): Discrete Impulsive Tap Synthesis](#44-sibling-branch-1-controlled-tap-discrete-impulsive-tap-synthesis)
   - [4.5 Sibling Branch 2 (`visual-to-tactile`): Multimodal Image + Audio Synthesis (Phase 1)](#45-sibling-branch-2-visual-to-tactile-multimodal-image--audio-synthesis-phase-1)
5. [Deep Technical Specification of `controlled-sliding` (Current Phase 2.4 Pipeline)](#5-deep-technical-specification-of-controlled-sliding-current-phase-24-pipeline)
   - [5.1 Preprocessing & Vectorized 1-Sample FFT Alignment (`src/data/preprocess_sliding.py`)](#51-preprocessing--vectorized-1-sample-fft-alignment-srcdatapreprocess_slidingpy)
   - [5.2 Stratified Dataset & JND-Safe Co-Augmentation (`src/data/dataset_sliding.py`)](#52-stratified-dataset--jnd-safe-co-augmentation-srcdatadataset_slidingpy)
   - [5.3 Frozen Acoustic Latent Encoder (`src/models/encodec_wrapper.py`)](#53-frozen-acoustic-latent-encoder-srcmodelsencodec_wrapperpy)
   - [5.4 Dual-Stream Neural Decoder: `SlidingSEANetDecoder` (`src/models/decoder_sliding.py`)](#54-dual-stream-neural-decoder-slidingseanetdecoder-srcmodelsdecoder_slidingpy)
   - [5.5 Exact Welch PSD & Multi-Domain Loss: `SlidingTextureLoss` (`src/models/loss_sliding.py`)](#55-exact-welch-psd--multi-domain-loss-slidingtextureloss-srcmodelsloss_slidingpy)
   - [5.6 Training, Evaluation & Inference Scripts (`scripts/*_sliding.py`, `src/evaluation/metrics.py`)](#56-training-evaluation--inference-scripts-scripts_slidingpy-srcevaluationmetricspy)
6. [Comprehensive Quantitative Results & Cross-Branch Benchmarks](#6-comprehensive-quantitative-results--cross-branch-benchmarks)
   - [6.1 Controlled Sliding Progression Across Phases 2.1–2.4 ($N = 200$ / $N = 201$)](#61-controlled-sliding-progression-across-phases-2124-n--200--n--201)
   - [6.2 Phase 2.4 Per-Class Material Breakdown (`C1`–`C8`) & Best Validation Samples](#62-phase-24-per-class-material-breakdown-c1c8--best-validation-samples)
   - [6.3 Forensic Metric Analysis: Why `lsd_tactile_band` Improved While `spqi_lite` & `log_spectral_distance` Rose](#63-forensic-metric-analysis-why-lsd_tactile_band-improved-while-spqi_lite--log_spectral_distance-rose)
   - [6.4 Cross-Branch Milestone Comparison Matrix (`controlled-tap` vs. `controlled-sliding` vs. `visual-to-tactile`)](#64-cross-branch-milestone-comparison-matrix-controlled-tap-vs-controlled-sliding-vs-visual-to-tactile)
7. [Repository File Map & Reproduction Commands (`controlled-sliding` Branch)](#7-repository-file-map--reproduction-commands-controlled-sliding-branch)
8. [Known Gaps, Engineering Trade-offs & Future Directions](#8-known-gaps-engineering-trade-offs--future-directions)

---

## 1. Project Foundation: Absolute Basics, Motivation, Physics & Objectives

### 1.1 Absolute Basics: What We Wanted to Do
Human perception of physical object properties—such as **hardness, compliance, roughness, damping, and surface micro-geometry**—is inherently **multisensory**. Whenever a rigid stylus or human finger interacts with a textured object:
1. **Vision** captures macro-texture, grain direction, porosity, specular finish, and spatial asperity wavelength ($\lambda$).
2. **Sound (Acoustics)** captures airborne pressure waves ($20\text{ Hz}\text{--}20\text{ kHz}$) radiated by structural impact or continuous frictional stick-slip contact.
3. **Touch (Vibrotactile Haptics)** captures high-frequency mechanical accelerations felt by skin mechanoreceptors at the contact point.

The core BTP research objectives (`context/btp_project_context_status_report.md`) are:
1. **Cross-Modal Learning:** Designing generative AI models that synthesize perceptually authentic 1D vibrotactile waveforms (`accelTap`, `accelDFT`) directly from acoustic (and later visual) inputs.
2. **Multimodal Interaction:** Investigating relative modality weighting when combining sound, touch, and surface imagery.
3. **Physical Features:** Studying physically grounded features corresponding to perceptual hardness (impulsive impact) and roughness (sliding friction).
4. **Perceptual Dimensions:** Characterizing the perceptual space of textured surfaces during tool-mediated interactions.

### 1.2 Continuous Sliding Physics vs. Impulsive Tapping Physics
A central finding of this BTP is that **Controlled Tap** and **Controlled Sliding** obey completely different physical laws and therefore cannot share the same signal processing or neural architecture:

* **Discrete Controlled Tap (`soundTap` $\to$ `accelTap`):**
  An initial-value normal impact / collision problem. Momentum transfer creates an impulsive Dirac-like onset spike ($0\text{--}15\text{ ms}$) followed by exponentially decaying structural free modes ($h_k(t) = e^{-\zeta_k \omega_k t}\sin(\omega_k t + \phi_k)$). Perception is dominated by **hardness** and **damping**.
* **Continuous Controlled Sliding (`sound` $\to$ `accelDFT`):**
  A driven, non-stationary stochastic friction process caused by a rigid tool-tip traversing surface micro-asperities under controlled normal force $F_N$ and sliding velocity $v$. The fundamental vibrational frequency scales with velocity and spatial asperity wavelength $\lambda$:
  $$f_{\text{vib}} = \frac{v}{\lambda}$$
  Because there is no single global impact onset or monotonic exponential ringdown, continuous sliding maintains **quasi-stationary RMS energy** across $0.3\text{ s}$ (`4,800` samples @ `16 kHz`), punctuated by rapid $4\text{--}16\text{ ms}$ micro-asperity friction bursts and material modal resonances. Perceptual **roughness** is encoded primarily in the **Power Spectral Density (PSD) shape, spectral centroid/tilt, crest factor, and short-time RMS envelopes** rather than sub-millisecond sample phase.

### 1.3 Psychophysical Bandwidth: The `30–800 Hz` Vibrotactile Window
Human glabrous fingertip skin perceives mechanical vibration through two primary rapidly adapting mechanoreceptor channels:
1. **Meissner's Corpuscles (FAI):** Sensitive to low-frequency flutter and micro-slip vibrations in **`~5–100 Hz`** (peaking around `~35–60 Hz`).
2. **Pacinian Corpuscles (FAII):** Extremely sensitive to high-frequency acceleration vibrations in **`~40–800 Hz`**, peaking sharply around **`220–300 Hz`**.
3. **The `800 Hz` Perceptual Ceiling:** Above `800 Hz`, human tactile sensitivity drops off rapidly. High-frequency energy (`>1,000 Hz`) in contact microphones is dominated by airborne friction hiss, and in accelerometer channels reflects non-tactile sensor cable/hardware noise floor.

---

## 2. Literature Survey & Benchmark Datasets Explored

### 2.1 State-of-the-Art Papers & Methods Studied

| Reference | Architecture / Method | Role in Our Project | Limitations on LMT Texture Haptics Addressed by Our Work |
| :--- | :--- | :--- | :--- |
| **Sound2Hap** (Li & Seifi, CHI '26; `context/Sound2Hap.pdf`) | Frozen 24 kHz **EnCodec** audio encoder + **SEANet** LSTM/ConvTranspose decoder; multi-scale STFT + envelope losses | Foundation baseline ported in Stage 0 (`main` branch) and adapted to sliding in Phase 2.1 | Trained on general environmental sounds; relies exclusively on speech/music-trained EnCodec latents (causing `~380–540 Hz` speech-formant centroid bias), uses `ConvTranspose1d` (creating `75 Hz` periodic comb notches), uses pointwise MSE (collapsing sliding amplitude to `0.47x`), and lacks `30–800 Hz` filterbanks or exact Welch PSD objectives. |
| **DFT321** (Landin, Romano, McMahan & Kuchenbecker; `dft321/DFT321f.m`) | Frequency-domain 3D-to-1D projection ($|Y(\omega)| = \sqrt{\sum_{i=1}^3 |X_i(\omega)|^2}$, $\angle Y(\omega) = \angle \sum X_i(\omega)$) | Ported to Python in `src/utils/dft321.py::apply_dft321` to verify phase- and energy-preserving 3-axis collapse | Pure deterministic dimensionality reduction; performs no audio-to-haptic synthesis. |
| **HapticGen** (Sung et al., CHI '25) | Autoregressive transformer over discrete EnCodec tokens (`text -> vibrotactile`) | Validated EnCodec latent spaces for vibrotactile rendering | Discrete VQ tokenization and text conditioning cannot preserve fine raw-audio spectral tilt or sub-second burst envelopes. |
| **VibNet** | Biomimetic neural network predicting roughness/emotion from vibrations | Informed mechanoreceptor frequency weighting (`tactile_sensitivity_weighting` in `metrics.py`) | Analytical/discriminative predictor rather than a waveform generator. |
| **VisGel / Touch-and-Go** (Li et al., Gao et al.) | Image-to-tactile GANs/Diffusion mapping RGB patches to GelSight/DIGIT frames | Studied for sibling branch `visual-to-tactile` | Generates 30–60 Hz 2D elastomer heightmaps rather than 16 kHz 1D vibrotactile waveforms. |
| **Haptipedia** (Agrawal et al.) | Haptic device corpus & taxonomy | Reference for actuator frequency response ranges | Hardware design taxonomy resource. |

### 2.2 Benchmark Datasets Evaluated & Selected
From initial scoping (`context/btp_project_context_status_report.md`):
1. **Cluster Haptic Texture Dataset** (Eguchi et al., 2026): 118 textured surfaces with controlled 3-axis sliding.
2. **Devillard's Multi-Modal Dataset** (Imperial College London, 2024–25): 10 bare-finger surfaces (too small for deep generative generalization).
3. **LMT Haptic Texture Database (TUM CBM — Selected Primary Benchmark):**
   - Core release covers **108 materials** (`1,115` raw `.mat` files, `~75 MB` each), later expanded with the paired **TexTUM** photometric stereo image corpus (`184` overlapping materials / `257,534` images) in `visual-to-tactile`.
   - Captures synchronized multi-axis acceleration, contact sound, normal/friction force, bending compliance, temperature, reflectance, and RGB surface imagery across both **Controlled** robotic and **Uncontrolled** human interactions.

---

## 3. Dataset Architecture, Taxonomy Disambiguation & Signal Anatomy

### 3.1 Critical Taxonomy Disambiguation (Resolved in Stage 0)
Inspecting raw MATLAB `finalMaterialRecording` structs via `extract_and_inspect.py` and the LMT documentation (`context/extracted_lmt_paper.txt`, `context/extracted_lmt_paper_full.txt`) resolved a critical structural misconception:

| Orthogonal Axis | Category A | Category B |
| :--- | :--- | :--- |
| **Actuator / Operator** | **Controlled (Robotic / Machine):** Executed by a computer-controlled gantry (**Texplorer / Phantom Omni**) under regulated normal force, velocity, and probe orientation (including stainless-steel tooltip variants `*SteelTooltip`). | **Uncontrolled (Human Hand):** Freehand human exploratory strokes (5 linear + 5 circular) with unfixed hand speed and pressure. |
| **Motion Regime** | **Tap (Vertical Impact):** Perpendicular normal collision (`soundTap` $\to$ `accelTap`). | **Continuous Sliding (Lateral Friction):** Steady lateral dragging (`sound` $\to$ `accelDFT`). |

**Critical Fact:** *Controlled* $\neq$ *Tap*. Controlled robotic data contains **both** Controlled Tap and Controlled Sliding. Early prototype directories (`data/processed_old/`, `929` pairs) inadvertently mixed uncontrolled/mismatched fields; isolating **Controlled Tap** (`controlled-tap` branch) and **Controlled Sliding** (`controlled-sliding` branch) into dedicated pipelines resolved cross-regime interference.

### 3.2 Native `.mat` Signal Specifications (`finalMaterialRecording`)
Every raw file follows the naming grammar:  
`C<class>_S<subclass>_M<material>_P<processing>_X<composition>_I<instance>.mat`

Inside `mat['finalMaterialRecording']` (top-level or struct):
* **`sound` / `soundSteelTooltip`:** `1.0 s @ 44,100 Hz` (`44,100` samples) — contact sliding audio (used in `controlled-sliding`).
* **`accelDFT` / `accelDFTSteelTooltip`:** `0.3 s @ 10,000 Hz` (`3,000` samples) — 3D tool-tip acceleration collapsed into 1D via TUM's `DFT321` algorithm (`dft321/DFT321f.m`, used in `controlled-sliding`).
* **`soundTap` / `soundTapSteelTooltip`:** `5.0 s @ 44,100 Hz` (`220,500` samples) — impact audio (`controlled-tap`).
* **`accelTap` / `accelTapSteelTooltip`:** `1.5 s @ 10,000 Hz` (`15,003` samples) — impact acceleration (`controlled-tap`).
* **Other recorded fields:** `normalForce`, `frictionForce` (`15,003` samples @ `10 kHz`), `pressure`, `pressureFolding`, `foldingAngle` (`12,500` samples), `temperatureData` (`2,240` samples), `metalData` (`3,000` samples), `reflectance` (`3,000` samples), and `displayImage`/`macroImage`/`illuminatedImage`.

### 3.3 Dataset Filtering & The 8 Material Classes (`controlled-sliding`)
In `controlled-sliding` (`src/data/preprocess_sliding.py` & `src/data/dataset_sliding.py`):
* Strict regex matching `^C[1-8]_S\d+_M\d+_P\d+_X\d+_I\d+$` filters out any temporary or malformed `.mat` / `tmp*` artifacts from the `1,115` raw files, yielding **exactly `1,000` valid paired recordings** (`800` train / `200` deterministic class-stratified validation samples with `seed=42`).
* Class distribution across the `N = 200` stratified validation split (`CLASS_MAP` in `scripts/evaluate_sliding.py`):

| Class Code | Label in `evaluate_sliding.py` | Raw LMT Category Note | Val Count ($N=200$) | Typical Physical Sliding Characteristics |
| :---: | :--- | :--- | :---: | :--- |
| **`C1`** | **Wood** | Softwood, Hardwood, Cork/Barks, Celluloids, Crafted Wood | **88** | Broad frequency span with anisotropic wood-grain periodic ridges & wide centroid range |
| **`C2`** | **Paper / Fabric** | Natural fibers, Fur, Animal skin & Leather, Paper/Cardboard | **24** | Rapid `4–16 ms` micro-asperity texture bursts, compliant weave damping, strong audio-haptic phase coupling |
| **`C3`** | **Plastic / Rubber** | Thermoplasts, Thermosets, Elastomers, Carbon fibers, Composites | **28** | Viscoelastic stick-slip friction; low-frequency smooth plastics (`<250 Hz`) up to ribbed polymers |
| **`C4`** | **Foam** | Earthenware, Stoneware, High-tech Ceramics & Sponges/Foam | **7** | Cellular/porous friction attenuation |
| **`C5`** | **Carpet / Leather** | Crafted & Natural textured finishes / plush | **4** | Prominent broadband textured micro-asperities |
| **`C6`** | **Stone / Ceramic** | Igneous, Sedimentary, Metamorphic Stones, Cement, Minerals | **31** | High-grit stochastic micro-asperity broadband vibration |
| **`C7`** | **Metal** | Ferrous, Non-ferrous, Alloys, Metal fibers (incl. perforated/mesh) | **12** | Sharp narrowband structural resonances (`15.625 Hz` Welch modal spikes) |
| **`C8`** | **Glass** | Smooth, frosted, corrugated, ornamented Glass / Composites | **6** | Ultra-low-centroid smooth surfaces mixed with ribbed glass gratings |

*(Note: When `visual-to-tactile` later expanded to `dataset_184/`, `CLASS_MAP` mapped `C1=Wood, C2=Biodegradable/Fabric, C3=Polymers/Rubber, C4=Ceramics, C5=Glasses, C6=Stones, C7=Metals, C8=Composites` directly from the TUM LMT taxonomy in `context/extracted_lmt_paper.txt`.)*

---

## 4. Complete Chronological Evolution Across All Git Branches

### 4.1 Git Branch Graph & Lineage Map

```text
main (Stage 0 foundation -> later fast-forwarded to 2bb1641)
 ├── 25f62f6a (Sep 24) "Sound2Hap and DFT321" — Initial Sound2Hap + DFT321 prototype
 ├── 31e74bd  (Oct 15) "Corrected and matched frequencies across all the layers" (16 kHz unification)
 └── 93f5141  (Oct 28) "Controlled Tap Interaction Done" (soundTap -> accelTap baseline, N=186)
       │
       ├──► controlled-tap (Discrete Impulsive Impact Branch)
       │      ├── c62826e (Oct 31) Standalone controlled-tap project
       │      ├── 0f48b93 (Nov 03) Publication-grade TransientSEANetDecoder + MPD + Physics Loss (N=186)
       │      ├── 32ceb8b (Nov 29) Comprehensive tap README
       │      └── fda9d95 (Dec 05) Master project context update
       │
       └──► controlled-sliding (THIS BRANCH — Continuous Sliding Branch)
              ├── 648ae73 (Oct 31) Phase 2.1: Initial standalone controlled sliding baseline (N=201)
              ├── [Phase 2.2]      Phase 2.2: Stochastic 32-band FIR filterbank overhaul (N=200, Val Loss 10.0467 @ Ep 34)
              ├── 2f05b7f (Nov 01) Phase 2.3: Acoustic-Guided Coherent Synthesis (N=200, Val Loss 8.4029 @ Ep 147)
              │     │
              │     └──► visual-to-tactile (FORKED FROM PHASE 2.3)
              │            ├── 6f9d570 (Nov 13) Phase 1 Multimodal Image+Audio -> Haptic pipeline
              │            ├── fdd6461..821c975 (Nov 13–29) ResNet-18 + ScanlineProjector + Evaluation (N=368)
              │            └── f71174f..ad1ac22 (Nov 29–Dec 05) README + Master Context
              │
              └── 2bb1641 (Nov 02) -> 83f12d1 -> 445f3e7 (Nov 29): Phase 2.4 Publication-Grade Sliding (Epoch 146, N=200)
```

---

### 4.2 Stage 0 (`main` Branch): Sound2Hap Port, DFT321 & Foundational Debugging

1. **Initial Prototype (`25f62f6a`, Sep 24 — *Sound2Hap and DFT321*):**
   * Translated MATLAB `dft321/DFT321f.m` into Python (`src/utils/dft321.py::apply_dft321`) to verify exact phase- and energy-preserving 3D-to-1D accelerometer reduction.
   * Built the initial `Sound2Hap` reproduction:
     * `FrozenAudioEncoder`: 24 kHz EnCodec (`target_bandwidth=1.5`).
     * `TactileSEANetDecoder`: 2-layer LSTM (`128` hidden) $\to$ `[4, 4, 4, 2]` `ConvTranspose1d` + `ResNetBlock`s (`9,600` frames) $\to$ linear interpolation to `10,000` samples, unbounded `LeakyReLU(0.2)` activations.
     * `Sound2HapLoss`: `10.0*MSE + 2.0*L1 + 1.0*MultiResolutionSTFT(1024,512,256) + 1.0*Mel(sr=10000, n_mels=80) + 5.0*AmplitudeLoss(256)`.
   * **Roadblocks Identified (`context/btp_project_context_status_report.md`):** Severe high-frequency noise and severe amplitude mismatch. Three root causes were isolated:
     1. *Mixed Data Field Hygiene:* Early `data/processed_old/` (`929` pairs) mixed wrong/uncontrolled channels.
     2. *Multi-Layer Sample-Rate Mismatch:* Preprocessed `16 kHz` audio was passed into an encoder expecting `10 kHz -> 24 kHz` (`1.6x` pitch/time warp), while `MelSpectrogram` ran at `10 kHz`.
     3. *Double Z-Scoring:* Per-window z-scoring inside dataset loading erased inter-material physical hardness scaling.

2. **Frequency Unification & Bounds Tuning (`31e74bd`, Oct 15):**
   * Rebuilt preprocessing cleanly for Controlled Tap (`soundTap` $\to$ `accelTap`), unifying all pipeline stages to **`WORKING_SR = 16000 Hz`** (`FrozenAudioEncoder` resamples `16 kHz -> 24 kHz` and bypasses EnCodec's discrete quantizer via `self.model.encoder(audio_24k)`).
   * Temporarily bounded output with `torch.tanh(x) * self.output_scale` (`init=3.0`) and introduced `Sound2HapLossV2` with `50–300 Hz` tactile STFT focus + multi-scale envelope correlation.
   * *Finding:* `tanh * output_scale` saturated sharp spikes whose z-scored targets span `[-5.0, +5.0]`, distorting peak amplitudes.

3. **First Validated Baseline (`93f5141`, Oct 28 — *Controlled Tap Interaction Done*):**
   * Replaced `tanh * scale` with `F.hardtanh(x, -6.0, 6.0)` (preserving linearity across `[-5, 5]` with `1σ` headroom) and removed double z-scoring.
   * Built `src/evaluation/metrics.py` (17 metrics across time, Welch PSD, and psychophysical `SPQI-Lite`) and evaluated `N=186` validation taps (`EnvCorr 1024 = 0.9705`, `Tactile LSD = 3.45 dB`, `PSD CosSim = 0.8100`, `PCC = 0.2327`, `PeakRatio = 1.169`).
   * At `93f5141`, the project forked into **two independent interaction branches**: `controlled-tap` (`c62826e`) and `controlled-sliding` (`648ae73`).

---

### 4.3 Controlled Sliding Evolution (`controlled-sliding` Branch — Phases 2.1 to 2.4)

Continuous controlled sliding (`sound` 1.0s @ 44.1 kHz $\to$ `accelDFT` 0.3s @ 10 kHz $\to$ `4,800` samples @ 16 kHz) underwent **four complete engineering phases** documented in `context/phase_2_2_sliding_overhaul_plan_and_context.md`, `context/phase_2_3.md`, and commits `648ae73` $\to$ `2f05b7f` $\to$ `2bb1641`:

#### Phase 2.1: Initial Tap-Adapted Sliding Baseline (`648ae73`, Oct 31, $N=201$)
* **Implementation:**
  * `LMTSlidingPreprocessor`: Read `sound` (`44.1 kHz`) and `accelDFT` (`10 kHz`), filtered `accelDFT` with `20–1000 Hz` Butterworth bandpass, used `librosa.resample` to `16 kHz`, **center-cropped** (`_trim_or_pad`) independently to `16,000` (`1.0 s`) and `4,800` (`0.3 s`), and z-scored `accelDFT` (`±5σ`).
  * `SlidingTactileDecoder`: Fed `75`-frame EnCodec latents (`1.0 s`) through 2-layer LSTM $\to$ `Conv1d(stride=2)` compressing `75 -> 38` frames $\to$ `[4, 4, 4, 2]` `ConvTranspose1d` + `ResNetBlock`s (`LeakyReLU(0.2)`) $\to$ `F.hardtanh(-6, 6)` $\to$ interpolate to `4,800` samples.
  * `SlidingHapticLoss`: `1.0*MSE + 1.0*L1 + 1.0*STFT_full + 4.0*STFT_band(30-800Hz) + 2.0*Mel(20-4000Hz) + 6.0*MultiScaleEnvelope(32,128,512)`.
* **Forensic Diagnosis — 5 Compounding Failure Modes:**
  1. **`~540 Hz` Spectral Mode Collapse:** Predicted centroids locked tightly in `535–552 Hz` regardless of material (`Centroid Delta = 115.78 Hz`, `Tactile LSD = 4.94 dB`, `PSD CosSim = 0.546`).
  2. **`75 Hz` Comb-Notch Artifacts:** Deterministic `ConvTranspose1d` generated periodic `~540 Hz` wave packets amplitude-modulated at EnCodec's `75 Hz` latent frame rate (`Peak Ratio = 0.468`, half of true amplitude!).
  3. **Destructive Time-Domain MSE/L1 Conflict:** Because `sound` (`1.0 s`) and `accelDFT` (`0.3 s`) were not sample-aligned, MSE/L1 shrunk predictions toward zero (`PCC = +0.0004`, `RMSE = 1.187`, `SNR = -1.71 dB`).
  4. **$3.33\times$ Temporal Squishing & Boundary Spikes:** Compressing `1.0 s` into `0.3 s` warped envelopes, and unpadded FFT resampling flared edges at `t=0.0s` and `t=0.3s`.
  5. **Data Hygiene & Stopband Blowup:** Stray `tmpC1_...` files leaked into validation (`N=201` instead of `200`, `Full-Band LSD = 12.48 dB`).

#### Phase 2.2: Stochastic 32-Band Filterbank Overhaul (documented in `context/phase_2_2_sliding_overhaul_plan_and_context.md`, $N=200$)
* **Architectural & Loss Upgrades:**
  * **Preprocessing:** Enforced strict regex `^C[1-8]_S\d+_M\d+_P\d+_X\d+_I\d+$` (eliminating `tmp*`, yielding exact `1,000` valid pairs), switched to `scipy.signal.resample_poly`, applied `30–800 Hz` `sosfiltfilt` with `4%` Tukey boundary taper, normalized `accelDFT` toward unit-RMS with `5.0 * tanh(h / 5.0)`, and introduced **1:1 `0.3 s` window alignment** via RMS envelope cross-correlation (`win=256`, `stride=160` / `10 ms` over `0.10 s–0.65 s`), storing the aligned `4,800`-sample slice in `audio[:4800]`.
  * **Dataset:** Added deterministic class-stratified `800 / 200` splitting (`seed=42`) and JND-safe co-augmentation (`polarity flip p=0.5`, scale `U(0.92, 1.08)`).
  * **Decoder (`SlidingSEANetDecoder`):** Sliced aligned latents `latents[:, :, :23]`, stripped static EnCodec channel offset via `InstanceNorm1d` + `SEChannelAttention` + global FiLM, replaced `ConvTranspose1d` with `AntiCheckerboardUpsampleBlock` (Linear Interp + `ReflectionPad1d` + `SnakeActivation` + Dilated ResBlocks), and introduced a hybrid deterministic head + **32-band noise-excited FIR `DifferentiableTactileFilterbank` (`30–800 Hz`)**.
  * **Loss (`SlidingTextureLoss`):** **Zeroed out pointwise time-domain MSE/L1 (`w_time = 0.0`)** and switched to tactile Welch-like PSD LSD/CosSim + Differentiable Centroid/Spread + MR-STFT (`20–1000 Hz`) + Multi-scale Envelope L1/Corr + Crest/RMS/peak99 stats + Batch Spectral Diversity (`cdist`).
* **Quantitative Wins & New Bottlenecks (`context/phase_2_3.md`):**
  * *Solved:* `Peak Ratio` fixed (`0.468 -> 1.005`), `RMS Ratio` fixed (`0.697 -> 0.997`), comb notches vanished, and `Tactile LSD` dropped by 30% (`4.94 -> 3.46 dB`).
  * *Plateau at Epoch 34 (early stop Epoch 59, `val_loss = 10.0467`):* (1) Fresh per-step `torch.randn` created random STFT speckle variance creating an irreducible gradient floor and dropping `Env Corr (64)` (`0.387 -> 0.277`); (2) Relying solely on frozen EnCodec latents left a speech-formant bottleneck restricting predicted centroids to `310–515 Hz` (`Centroid Delta = 96.06 Hz`); (3) Strict `800 Hz` filterbank cutoff created a `-115 dB/Hz` cliff (`Full-Band LSD = 5.58 dB`); (4) `min(1/rms, 5/peak)` left spiky targets with `rms_gt = 0.57–0.85`; (5) Full-band `20–7800 Hz` alignment drifted onto `>2 kHz` air hiss.

#### Phase 2.3: Acoustic-Guided Coherent Synthesis (`2f05b7f`, Nov 01, Epoch 147, `val_loss=8.4029`, $N=200$)
* **Architectural & Loss Upgrades (`context/phase_2_3.md`):**
  * **Dual-Band Alignment & Strict Unit RMS (`preprocess_sliding.py`):** Combined `0.65 * zscore(30-800 Hz) + 0.35 * zscore(800-6000 Hz)` envelopes at `win=64, 256` with `stride=32` (`2 ms`), aligned waveform polarity via `np.sum(aligned_low * haptic_03s) < 0`, soft-clipped with `4.2 * tanh(x/4.2)` followed by strict RMS renormalization so **`rms_gt == 1.000`** everywhere.
  * **Raw-Audio Guided Coherent Decoder (`decoder_sliding.py`):** Fed aligned `audio` directly into `SlidingSEANetDecoder.forward(latents, audio=audio)`; extracted **64-bin z-scored STFT log-power (`0–2000 Hz`)**; upgraded `DifferentiableTactileFilterbank` to **40 log-spaced FIR bands (`25–1600 Hz`)** with a 4th-order Butterworth `800 Hz` roll-off gain (`butter_rolloff`); replaced fresh `torch.randn` with a seeded deterministic `coherent_basis` (`seed=2026`) mixed with bandpass audio excitation (`audio_bands_norm`); fused learned envelopes with 2 raw acoustic sub-band envelopes (`env_fusion`) over local-RMS carrier whitening (`kernel=257`).
  * **Speckle-Free Loss (`loss_sliding.py`):** Replaced noisy 2D frame-by-frame STFT differences with **Multi-Resolution Welch PSD (`256, 512, 1024, 2048`)** + wideband roll-off (`20–2000 Hz`) + **1D Spectral Wasserstein (CDF) Distance** + Centroid/Spread + Multi-scale Envelope (`64..1024`) + Batch Diversity.
* **Quantitative Wins & 6 Remaining Bottlenecks:**
  * *Wins:* Broke the Epoch 34 stall and trained smoothly to **Epoch 147/150 (`val_loss = 8.4029`)**; `Tactile LSD` dropped to `3.17 dB`, `Full-Band LSD` to `3.59 dB`, `SPQI-Lite` by `42%` (`6.11 -> 3.54`), `PSD CosSim` to `0.735` (med `0.766`), `Centroid Delta` to `65.96 Hz` (med `50.61 Hz`, predicted span `179–686 Hz`), and `PCC` turned positive (`+0.0386`, max `+0.5034`).
  * *6 Bottlenecks Identified for Phase 2.4:*
    1. `env` loss plateau (`~0.64`) & smoothed 4–16 ms envelopes (`Env Corr 64 = 0.365`) caused by local-RMS (`257`) carrier whitening erasing rapid friction micro-bursts and aligning on raw air hiss.
    2. `<250 Hz` centroid over-prediction around `380–460 Hz` due to the additive `+0.05` (`-26 dB`) floor in `band_gain_predictor` and z-score removal of raw spectral tilt.
    3. `9.1%` out-of-band energy leakage above `800 Hz` (`Tactile Band Energy Ratio = 0.909`) from `25–1600 Hz` bands and post-filter `Hardtanh`.
    4. Narrow `15.625 Hz` Welch modal peak blurring from 40-band FIR filters.
    5. Low time-domain phase coherence (`PCC = +0.0386`, `SNR = -2.71 dB`).
    6. `Hardtanh(-6, 6)` peak clipping spikes on `~15%` of samples (`Peak Ratio = 1.100`).

#### Phase 2.4: Publication-Grade Hybrid Coherent Overhaul (`2bb1641` $\to$ `445f3e7`, Active State on `controlled-sliding`, Epoch 146, $N=200$)
* Resolved all 6 bottlenecks via vectorized 1-sample FFT alignment with phase/polarity locking, unbiased spectral tilt conditioning, global-std carrier normalization (removing local whitening), `-80 dB` tilt-gated 40-band filterbank (`28–800 Hz`), `DifferentiableFineSpectralShaper` (`50` Welch + `232` rFFT bins), `MultiScaleEnvelopeFusionTCN` (`16` acoustic envelope channels), Direct Phase-Coherent Waveform Stream, soft-knee `tanh` crest limiter applied **before** a 12th-order zero-phase `30–800 Hz` FFT bandpass, and exact 1024-pt Welch PSD + 10x modal peak + outlier `<260 Hz` centroid + stride-1 envelope + scale-invariant phase losses. Achieved **`Tactile LSD = 3.07 dB` (median `2.83 dB`)**, **`PSD CosSim = 0.757` (median `0.785`)**, **`Peak Ratio = 1.036` (median `1.011`)**, **`RMS Ratio = 0.990`**, **`Tactile Energy Ratio = 1.048`**, **`Env Corr (64) = 0.402`**, and **`PCC = +0.0668` (`+73%`, max `+0.4749`)**. Detailed completely in Section 5.

---

### 4.4 Sibling Branch 1 (`controlled-tap`): Discrete Impulsive Tap Synthesis

Maintained independently from `c62826e` $\to$ `0f48b93` $\to$ `32ceb8b` $\to$ `fda9d95` (`soundTap` 5.0s $\to$ `accelTap` 1.0s / `16,000` samples @ `16 kHz`):
* **Preprocessing (`src/data/preprocess.py` & `dataset_tap_utils.py`):** 20–500 Hz 4th-order Butterworth on `accelTap`, `0.1 s` pre-peak crop, z-score clipped to `±5σ`, plus online `±3 ms` (`48`-sample) GCC-PHAT onset envelope micro-alignment and `dft321_projection` support.
* **Decoder (`src/models/decoder.py::TransientSEANetDecoder`):** Warm-started baseline `TactileSEANetDecoder` wrapped with:
  * **`SnakeBeta`:** $f(x) = x + \frac{1}{\exp(\beta)+10^{-7}}\sin^2(\exp(\alpha)x)$ to preserve high-frequency ringing tails.
  * **`TransientEnvelopeModulator`:** FiLM conditioning ($\gamma(t), \beta(t)$), attack sharpener conv, and decoupled `log_gain_head` for hardness intensity.
  * **`DampedModalResonatorBank`:** $K=16$ log-spaced damped sinusoids (`15–900 Hz`) synthesized via FFT convolution with a learned positive onset trigger.
* **Losses & Training (`src/models/loss.py`, `discriminator.py`, `scripts/train.py`):** `ControlledTapPublicationLoss` (`ShiftInvariantTimeLoss` over `±6` samples, Hilbert envelope & attack $\dot{y}/\ddot{y}$, Schroeder backward Energy Decay Curve `EDC`, Dual-Regime STFT `[32..1024]` with IF/GD phase coherence, Pacinian `250 Hz` & Meissner `35 Hz` weighting, PSD JSD) + `MultiPeriodWaveformDiscriminator` (`periods=(2,3,5,7,11)`) + `MaterialContrastiveSignatureLoss` (InfoNCE). Trained via 2-stage curriculum (Stage 1 physics warmup Ep 1–40, Stage 2 MPD fine-tuning Ep 41–100) with EMA (`0.999`), best checkpoint `best_sean_decoder_v2.pt` at Epoch 41 (`S_val = -6.8248`).
* **Final `controlled-tap` Benchmark ($N = 186$):**
  * Aligned PCC (`±1.5 ms`): **`0.6478 ± 0.2582`** (up from `0.2327` baseline; `0.823–0.877` across 6/8 classes; `C1 Wood = 0.593`, `C6 Stone = 0.439`), Raw PCC `0.3343`
  * Aligned SNR: **`+3.1966 dB`** (Raw `+0.2475 dB`), Aligned RMSE **`0.3842`**
  * Envelope Pearson $r$ (Hilbert): **`0.8612`** (RMS env corr `64/256/1024`: `0.8939 / 0.9256 / 0.9476`)
  * `Peak Amplitude Rel Err`: **`7.13%`** (`Peak Ratio = 0.9321`), `Crest Err = 0.8359 dB`, `Schroeder EDC RMSE = 4.2704 dB`
  * `Welch Tactile Band LSD (50–300 Hz)`: **`3.0758 dB`** (median `2.6447 dB`), `PSD CosSim = 0.8341` (med `0.9065`), `FHD = 195.89` (and raw rFFT full-band LSD `9.62 dB`).

---

### 4.5 Sibling Branch 2 (`visual-to-tactile`): Multimodal Image + Audio Synthesis (Phase 1)

Forked directly from **`controlled-sliding` Phase 2.3 (`2f05b7f`)** (`6f9d570` $\to$ `ad1ac22`):
* **Dataset (`dataset_184/`):** Paired **257,534 TexTUM photometric stereo images** across **184 overlapping materials** in `CBM_FinalDatabase` (`canonicalize_material_id` mapping `C1_S1_M01` $\leftrightarrow$ `C1_S1_M1`), producing `2,760` sliding-image pairs (`train=2,208`, `val=184`, `test=368`) preprocessed with Phase 2.3 `SlidingPreprocessor` (`0.3 s @ 16 kHz`).
* **Architecture (`src/models/image_encoder.py`, `image_to_haptic.py`):**
  * **`ImageToLatentEncoder`:** ResNet-18 (`layer3` `[B,256,14,14]` + upsampled `layer4` `[B,512,14,14]`) + Boustrophedon snake-scan `ScanlineTemporalProjector` + learnable positional embeddings + 4-head `MultiheadAttention` $\to$ `[B, 128, 75]`.
  * **`MultimodalLatentFusion`:** Channel-temporal sigmoid gate blending EnCodec audio latents and visual latents ($\alpha \odot a + (1-\alpha) \odot v$), plus residual refinement, supporting `multimodal`, `image_only`, and `audio_only` modes.
  * **Decoder:** Warm-started Phase 2.3 `SlidingSEANetDecoder` (`193/193` tensors loaded from `best_sliding_decoder.pt`).
  * **Loss (`losses.py::HapticTextureLoss`):** Phase-invariant `1.0*MR-STFT + 0.8*Bio(Meissner/Pacinian) + 0.5*RMS_Env + 0.2*L1`, trained with AdamW (`lr_image=2e-5`, `lr_decoder=2e-4`), converging at Epoch 7 (`val_loss = 2.5353`, `checkpoints/best_image_to_haptic.pt`).
* **Validation ($N=368$ test) & Deployment:**
  * Regularized audio-only transient overshoot (`Peak Ratio`: `1.0997` Phase 2.3 $\to$ **`0.9716`**), improved `RMSE` (`1.3635 -> 1.3260`) and `SNR` (`-2.71 -> -2.45 dB`), with standout gains on **Ceramics (`C4`: `PSD CosSim=0.7879`, `SC=0.6217`)** and **Glasses (`C5`: `Tactile LSD=2.938 dB`, `EnvCorr1024=0.8677`)**, alongside `Tactile LSD = 3.3483 dB`.
  * Added Meta Quest VR `8-bit / 8 kHz` and lab `16-bit / 16 kHz` WAV actuator exporters (`scripts/infer_image_to_haptic.py`).
  * *(Note: `visual-to-tactile` still uses the Phase 2.3 `SlidingSEANetDecoder` baseline rather than Phase 2.4.)*

---

## 5. Deep Technical Specification of `controlled-sliding` (Current Phase 2.4 Pipeline)

### 5.1 Preprocessing & Vectorized 1-Sample FFT Alignment (`src/data/preprocess_sliding.py`)

`SlidingPreprocessor` (`aliased LMTSlidingPreprocessor`) transforms raw `.mat` files in `data/LMT_FinalDatabase/CBM_FinalDatabase/` into aligned `.npy` pairs in `data/processed_sliding/`:

1. **Discovery & Extraction (`VALID_MAT_PATTERN`, `_extract_struct_array`):**
   * Matches stems strictly against `^C[1-8]_S\d+_M\d+_P\d+_X\d+_I\d+$` and purges any `tmp*` artifacts.
   * Extracts `("sound", "soundSteelTooltip")` (`44,100 Hz`, `1.0 s`) and `("accelDFT", "accelDFTSteelTooltip")` (`10,000 Hz`, `0.3 s`) from top-level or `finalMaterialRecording`. Out of `1,115` raw `.mat` files, **`1,000` valid sliding pairs** pass verification (`115` skipped).
2. **Polyphase Resampling & Zero-Phase Filtering (`WORKING_SR = 16000 Hz`):**
   * **Audio (`16,000` samples):** Constant detrend $\to$ `resample_poly(..., up=160, down=441)` $\to$ exact `16,000`-sample length $\to$ 4th-order Butterworth bandpass (`25–7600 Hz`, `sosfiltfilt`) $\to$ `99.8`th-percentile clip normalization to `[-1.0, 1.0]`.
   * **Haptic `accelDFT` (`4,800` samples):** Linear detrend + zero-mean $\to$ `4%` Tukey edge taper $\to$ `resample_poly(..., up=8, down=5)` $\to$ `4,800` samples $\to$ 4th-order Butterworth tactile bandpass **`[30.0, 800.0 Hz]`** (`sosfiltfilt`) $\to$ `3%` Tukey edge taper $\to$ zero-mean.
   * **Strict Unit-RMS Ground Truth:** Normalizes by RMS, applies soft outlier compression $4.2 \cdot \tanh(h / 4.2)$ (preventing isolated `>3.5σ` spikes from crushing steady-state texture energy), subtracts mean, and divides by post-compression RMS (`rms_gt == 1.000`, clipped `[-5.0, 5.0]`).
3. **Band-Matched Vectorized 1-Sample FFT Alignment & Polarity Locking (`_align_audio_window`):**
   * Strips high-frequency air hiss by filtering audio into the tactile band **`30–800 Hz`** (`a_tac`) and macro-roughness band **`30–350 Hz`** (`a_low`, matched against `h_low`).
   * Forms a physically weighted power track: $p_a = 0.75\,\hat{a}_{\text{tac}}^2 + 0.25\,\hat{a}_{\text{full}}^2$.
   * `_fast_sliding_pcc` uses FFT cross-correlation (`scipy.signal.correlate(..., mode='valid', method='fft')`) plus cumulative sums (`cumsum`) to evaluate the exact Pearson correlation at **every single 1-sample offset** $s \in [960, 10560]$ (`0.06 s` to `0.66 s`) simultaneously in $\mathcal{O}(N \log N)$ across:
     * `64`-sample (`4 ms`), `256`-sample (`16 ms`), and `1024`-sample (`64 ms`) RMS envelopes (`c_env64`, `c_env256`, `c_env1024`),
     * Multi-band waveform correlation `c_wave = 0.55 * c_wave_low + 0.45 * c_wave_tac`.
   * **Joint Alignment & Polarity Objective:**
     $$\text{Score}(s) = 0.32\,c_{\text{env64}}(s) + 0.30\,c_{\text{env256}}(s) + 0.14\,c_{\text{env1024}}(s) + 0.24\,|c_{\text{wave}}(s)|$$
     Selects $s^* = \arg\max_s \text{Score}(s)$ and **locks accelerometer polarity** (`polarity = +1.0` if `c_wave[best_idx] >= 0` else `-1.0`) directly onto `haptic_final`.
   * Places the exact aligned `0.3 s` (`4,800`-sample) segment at `audio_aligned[:4800]` (packing the remaining `0.7 s` context in `audio_aligned[4800:]` for exact `[16000]` tensor backward compatibility) and writes `*_sliding_audio.npy`, `*_sliding_haptic.npy`, and `*_sliding_tactile.npy`.

---

### 5.2 Stratified Dataset & JND-Safe Co-Augmentation (`src/data/dataset_sliding.py`)

* **`discover_sliding_pairs`:** Strictly validates filenames via `^C[1-8]_S\d+_M\d+_P\d+_X\d+_I\d+$` and excludes any `tmp*` leftovers (`1,000` total pairs).
* **`get_stratified_split_indices(train_ratio=0.8, seed=42)`:** Shuffles indices independently per class (`C1`–`C8`) using `np.random.RandomState(42)` so every material category matches an exact `80/20` ratio (**`800` training / `200` validation samples**).
* **`LMTSlidingDataset.__getitem__`:**
  * Enforces `audio_length = 16000` and `haptic_length = 4800`, then zero-means and max-abs peak-normalizes `audio` per window (leaving `tactile` RMS strictly calibrated).
  * **Synchronous JND-Safe Training Co-Augmentation (`is_train=True`):**
    1. Random polarity inversion ($p = 0.5$) applied **identically** to both `audio` and `tactile` (preserving the 1-sample phase/polarity lock from preprocessing!).
    2. Subtle amplitude jitter $s \sim \mathcal{U}(0.95, 1.05)$ (within human Vibrotactile Just-Noticeable Difference) applied identically to both `audio` (`clip[-1, 1]`) and `tactile`.

---

### 5.3 Frozen Acoustic Latent Encoder (`src/models/encodec_wrapper.py`)

* **`FrozenAudioEncoder`:** Instantiates Meta's pre-trained `EncodecModel.encodec_model_24khz()` (`target_bandwidth=1.5`), freezes all weights (`requires_grad=False`, `eval()`), resamples `[B, 1, 16000]` from `16 kHz -> 24 kHz` via `torchaudio.transforms.Resample`, and calls **`self.model.encoder(audio_24k)`** directly (bypassing discrete RVQ quantization to avoid bit-rate collapse) to output `[B, 128, 75]` continuous latent frames (`75 Hz` latent rate).

---

### 5.4 Dual-Stream Neural Decoder: `SlidingSEANetDecoder` (`src/models/decoder_sliding.py`)

`SlidingSEANetDecoder` (`2,928,518` trainable parameters; `3,153,637` elements with buffers) operates on `latents[:, :, :23]` (the aligned `0.3 s` slice of the `[B, 128, 75]` EnCodec latents) paired with `audio[:, :4800]` (`0.3 s` aligned audio):

```text
Inputs: latents [B,128,75] (sliced [:23])   +   audio [B,1,16000] (aligned 0.3s slice audio_03s [B,4800])
   │                                                │
   ├─► Hjorth Stats [B,512] & Frame Energy [B,4,23] ├─► _extract_acoustic_spectrum [B,102]:
   │                                                │     40 z-scored + 40 rel-dB tilt (28-800Hz)
   │                                                │     + 16 hi-freq (0.8-6kHz) + 6 summary moments
   └────────────────────────┬───────────────────────┴─► global_cond [B,614]
                            ▼
   [Sequence Backbone] InstanceNorm1d + SEChannelAttention + cat(frame_energy) -> interp(30)
                       -> FiLM(global_cond) -> 2-Layer BiLSTM (256) -> 4-Head Self-Attention
                       -> 4x AntiCheckerboardUpsampleBlock (scales 5,4,4,2; SnakeActivation + DilatedRes(1,3,9))
                       -> backbone features x [B, 32, 4800] -> pooled x_pool [B,32] -> full_cond [B,646]
                            │
       ┌────────────────────┼──────────────────────────────┐
       ▼                    ▼                              ▼
[Stream 1: Filterbank]  [Envelope TCN Core]        [Stream 2: Coherent Head]
• band_gain_predictor   • _extract_multiband_      • Input: [x(32), band_audio_norm(4),
  + tilt_head (slope,     acoustic_envelopes:        tactile_audio_03s(1)] -> [B,37,4800]
  curv, temp) -> -80dB    4 FIR bands x (64,       • Conv1d + 3 DilatedResBlocks (1,2,4)
  floor (no +0.05!)       256,1024) + onset flux     + SnakeActivation -> y_coh [B,1,4800]
• 40-Band FIR [28-800]    = 16 channels
  0.75*tac_audio +      • MultiScaleEnvelope-
  0.25*latent_carrier     FusionTCN (dil 1,2,4,8)
  + seeded noise(2026)    + direct_env_skip +
• Global-Std Carrier      tactile_anchor ->
  Norm (no local RMS!)    band_envs [B,40,4800]
• FineSpectralShaper      & master_env [B,1,4800]
  (50 Welch + 232 rFFT)
       │                    │                              │
       └──────────┬─────────┴──────────────┬───────────────┘
                  ▼                        ▼
      Softmax Stream Gate: (w_fb * y_fb + w_coh * y_coh) * master_env -> unit-RMS y_raw
                  │
                  ▼
      1. Soft-Knee Crest Limiter FIRST: y_lim = clip_tau * tanh(y_raw / clip_tau), tau in [3.35, 4.30]
      2. 12th-Order Zero-Phase rFFT Butterworth Bandpass [30-800 Hz] + 4% Tukey Taper
      3. Mean-Removal & Linear RMS Calibration Head (target_rms in [0.96, 1.04]) -> out [B, 1, 4800]
```

Key verified sub-modules in `src/models/decoder_sliding.py`:
1. **`_extract_acoustic_spectrum(audio_03s)` (`[B, 102]`):** Computes an $L=4800$ Hann-windowed rFFT power spectrum and extracts:
   * `40` log-spaced tactile bands (`28–800 Hz`) represented **both** as z-scored spectral contrast (`tac_z`) **and** as unnormalized relative dB tilt anchored to peak band `0 dB` (`tac_rel_tilt = clamp(tac_log - max, -60)/40`),
   * `16` upper-frequency context bands (`800–6000 Hz`, `hi_rel`),
   * `6` explicit summary moments (`r_low` `<180 Hz`, `r_mid` `180–450 Hz`, `r_high` `450–800 Hz`, `slope_low_high`, `ac_centroid_norm`, `ac_spread_norm`).
   * *Why:* Solves the `<250 Hz` centroid pile-up where per-sample z-scoring previously erased true steep negative spectral slopes.
2. **Band Gain Predictor & Tilt Gate (`-80 dB` Floor):** Uses `raw_logits` (`[B, 40]`) plus `tilt_head` (`slope` $\in [-2.8, +2.8]$, `curv` $\in [-1.6, +1.6]$, `temp` $\in [1.0, 1.8]$) across normalized log-frequency coordinates `log_f_coord` $\in [-1, 1]$, passing through `F.softplus(z) * exp(0.55 * tanh(z)) + 1e-4` (removing the `-26 dB` `+0.05` floor cleanly down to `-80 dB`) and RMS-normalizing across bands.
3. **40-Band FIR Filterbank (`28–800 Hz`, `filter_len=513`) with Global-Std Normalization:** Combines `0.75 * tactile_audio_03s` (`30–800 Hz` bandpass) + `0.25 * latent_carrier` with seeded `fixed_noise` (`seed=2026`; mixed with `0.5 * randn` during training) via learnable `carrier_noise_mix` (`sigmoid(-1.4) ~ 0.20`). Filters depthwise (`groups=40`) and divides by **global per-band `std(dim=-1)`** instead of local sliding RMS (`257`), preserving `4–16 ms` micro-asperity bursts.
4. **`DifferentiableFineSpectralShaper`:** Applies dual-resolution rFFT spectral gain across `50` Welch bins (`df = 15.625 Hz`, linearly upsampled) + `232` fine rFFT passband bins (`df = 3.33 Hz`) inside `[28, 800 Hz]` with learnable `sharpness`, sharpening narrow material modal spikes.
5. **`MultiScaleEnvelopeFusionTCN`:** Extracts `16` high-resolution acoustic envelopes (4 physical FIR bands `(30-220, 220-800, 30-800, 800-3500 Hz)` $\times$ 3 stride-1 windows `(64, 256, 1024)` + fast 64-sample onset derivative), fuses them with `backbone_feat` (`32` ch) through a 4-stage `DilatedResBlock` TCN (`dilations=1, 2, 4, 8`, `hidden_ch=48`), and outputs per-band `band_envs` (`[B, 40, 4800]`) plus unit-RMS `master_env` (`[B, 1, 4800]`) anchored directly to `0.40*env64 + 0.35*env256 + 0.25*env1024`.
6. **Direct Coherent Stream (`coherent_wave_head`) & Post-Limiting Bandpass:** Synthesizes `y_coh` from `[x(32), band_audio_norm(4), tactile_audio_03s(1)]`, blends with `y_fb` via softmax `stream_gate`, modulates by `master_env`, applies **`clip_tau * tanh(y_raw / clip_tau)`** ($\tau \in [3.35, 4.30]$) **before** the **12th-order zero-phase rFFT Butterworth bandpass mask `[30–800 Hz]`** and `4%` Tukey taper, stripping 100% of `>800 Hz` `tanh` harmonics before locking final RMS to `target_rms` $\in [0.96, 1.04]$.

---

### 5.5 Exact Welch PSD & Multi-Domain Loss: `SlidingTextureLoss` (`src/models/loss_sliding.py`)

Verified exact weights and terms in `SlidingTextureLoss` (`aliased SlidingHapticLoss`):
$$\mathcal{L}_{\text{total}} = 5.0\,\mathcal{L}_{\text{psd}} + 4.0\,\mathcal{L}_{\text{centroid}} + 2.0\,\mathcal{L}_{\text{stft}} + 5.0\,\mathcal{L}_{\text{env}} + 2.5\,\mathcal{L}_{\text{stat}} + 2.0\,\mathcal{L}_{\text{phase}} + 1.2\,\mathcal{L}_{\text{div}}$$

1. **`psd_loss` (`w_psd = 5.0`, Exact Welch `nperseg=1024, hop=512`):** Matches `scipy.signal.welch` exact Hann scaling + per-segment mean subtraction (`50` tactile bins in `30–800 Hz`, `-60 dB` floor):
   $$\mathcal{L}_{\text{psd}} = \text{LSD}_{30-800} + 0.5\,\text{LSD}_{0-8000} + 1.8\,(1 - \cos(p_{\text{tac}}, t_{\text{tac}})) + (1 - \cos(p_{\text{norm}}, t_{\text{norm}})) + 12.0\,\text{Mean}(w_{\text{peak}} |p_{\text{norm}} - t_{\text{norm}}|) + 2.5\,\bar{r}_{\text{stop}}$$
   where $w_{\text{peak}} = 1 + 9 \cdot \frac{t_{\text{norm}}}{\max(t_{\text{norm}})}$ assigns up to **$10\times$ penalty on resonant modal peaks**, and $\bar{r}_{\text{stop}}$ penalizes out-of-band energy.
2. **`centroid_loss` (`w_centroid = 4.0`, Outlier-Weighted Dual-Domain Centroid, Spread & Tilt):** Evaluates moments on **both** 1024-pt Welch PSD and full 4800-pt rFFT magnitude, weighting surfaces with `cent_t < 260 Hz` by **`2.2x`** and matching 3 sub-band energy tilt ratios (`30–180 Hz`, `180–400 Hz`, `400–800 Hz`).
3. **`stft_loss` (`w_stft = 2.0`):** Multi-resolution STFT (`256, 512, 1024, 2048`, 25% hop) Frobenius Spectral Convergence + log-magnitude L1 restricted to `25–850 Hz`.
4. **`env_loss` (`w_env = 5.0`) & `stat_loss` (`w_stat = 2.5`):** Computes local RMS envelopes across `env_windows = (32, 64, 128, 256, 512, 1024)` with **exact `stride=1` pooling** on `(64, 256, 1024)`, weighting `(64, 256)` by **`2.2x`** and `1024` by **`1.5x`**, combining `L1_env + 1.5*mod_depth_loss + 1.0*diff_env_loss + 1.4*(1 - corr)`. `stat_loss` enforces `1.5*rms_loss + peak99_loss + peak_max_loss + 0.6*crest_loss`.
5. **`phase_loss` (`w_phase = 2.0`, Multi-Band Scale-Invariant PCC):** Minimizes $0.55(1 - \text{PCC}_{\text{full}}) + 0.45(1 - \text{PCC}_{30-320\text{ Hz}})$ using zero-phase rFFT band masking.
6. **`div_loss` (`w_div = 1.2`, Batch Spectral Diversity):** Matches pairwise batch PSD L1 distance matrices (`torch.cdist`) and batch centroid standard deviation (`cent.std() / 800`), preventing cross-sample mode collapse.

---

### 5.6 Training, Evaluation & Inference Scripts (`scripts/*_sliding.py`, `src/evaluation/metrics.py`)

* **`scripts/train_sliding.py`:** `EPOCHS=150`, `BATCH_SIZE=16`, `LEARNING_RATE=3e-4`, `WEIGHT_DECAY=1e-4`, `AdamW` + `CosineAnnealingLR(eta_min=1e-5)`, `clip_grad_norm_(max_norm=2.0)`, `PATIENCE=40`. Saves best validation loss checkpoint to `checkpoints/best_sliding_decoder.pt` (**Epoch 146, Val Loss `26.1696`**).
* **`src/evaluation/metrics.py`:** Evaluates **17 metrics** across time domain (`PCC`, `RMSE`, `SNR`, `peak_amplitude_ratio`, `rms_ratio`, `env_corr_{64, 256, 1024}`), Welch PSD (`nperseg=1024`, `512` overlap; `log_spectral_distance`, `lsd_tactile_band`, `tactile_band_energy_ratio`, `spectral_convergence`, `spectral_centroid_delta_hz`, `spectral_flatness_delta`, `psd_cosine_similarity`), and perceptual (`frequency_weighted_mse`, `spqi_lite`).
* **`scripts/evaluate_sliding.py`:** Evaluates all `N=200` stratified validation pairs using `tactile_low=30.0, tactile_high=800.0`, exports `evaluation_results_sliding/evaluation_report.json` (`nperseg=512` for plot PSD arrays), and saves `evaluation_spectral.png`, `evaluation_aggregate_psd.png`, and `evaluation_envelopes.png`.
* **`scripts/inference_sliding.py`:** Runs single-sample validation inference, computes raw and post-filtered (`2nd-order butter 30–800 Hz`) metrics, and renders the 4-panel figure `inference_sliding_result.png`.
* **Canonical Wrappers:** `scripts/run_preprocessing.py`, `scripts/train.py`, `scripts/evaluate.py`, `scripts/inference.py`, `src/data/preprocess.py`, `src/data/dataset.py`, `src/models/decoder.py`, and `src/models/loss.py` wrap/re-export the `_sliding` implementations so generic repo commands also execute Phase 2.4 directly.

---

## 6. Comprehensive Quantitative Results & Cross-Branch Benchmarks

### 6.1 Controlled Sliding Progression Across Phases 2.1–2.4 ($N = 200$ / $N = 201$)

All figures verified against `evaluation_results_sliding/evaluation_report.json` and `context/phase_2_3.md`:

| Metric | Phase 2.1 (`648ae73`, $N=201$) | Phase 2.2 (Stochastic, $N=200$) | Phase 2.3 (`2f05b7f`, $N=200$) | **Phase 2.4 (`2bb1641`, $N=200$)** | Ideal |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Tactile Band (30–800 Hz) LSD** | $4.937 \pm 0.847\text{ dB}$ | $3.456 \pm 1.061\text{ dB}$ | $3.169 \pm 0.832\text{ dB}$ (med $3.049$) | **$3.071 \pm 0.922\text{ dB}$ (med $2.834\text{ dB}$)** | $\to 0.0$ |
| **PSD Cosine Similarity** | $0.5456 \pm 0.1345$ | $0.6533 \pm 0.1274$ | $0.7348 \pm 0.1266$ (med $0.766$) | **$0.7570 \pm 0.1294$ (med $0.7850$)** | $\to 1.0$ |
| **Peak Amplitude Ratio** | $0.4685 \pm 0.1466$ | $1.0050 \pm 0.1925$ | $1.0997 \pm 0.1983$ (med $1.070$) | **$1.0356 \pm 0.1685$ (med $1.0110$)** | $\to 1.0$ |
| **RMS Energy Ratio** | $0.6968 \pm 0.0692$ | $0.9972 \pm 0.0978$ | $0.9727 \pm 0.0160$ (med $0.973$) | **$0.9898 \pm 0.0153$ (med $0.9873$)** | $\to 1.0$ |
| **Tactile Band Energy Ratio** | $0.6627 \pm 1.0295$ | $0.8412 \pm 0.2012$ | $0.9089 \pm 0.0862$ (med $0.904$) | **$1.0478 \pm 0.0848$ (med $1.0386$)** | $\to 1.0$ |
| **Envelope Corr (64 / 4 ms)** | $0.3873 \pm 0.2605$ | $0.277 \pm 0.138$ | $0.3647 \pm 0.1333$ (med $0.350$) | **$0.4017 \pm 0.1514$ (med $0.3848$)** | $\to 1.0$ |
| **Envelope Corr (256 / 16 ms)** | $0.5298 \pm 0.3226$ | $0.473 \pm 0.190$ | $0.5326 \pm 0.1923$ (med $0.543$) | **$0.5043 \pm 0.2161$ (med $0.5104$)** | $\to 1.0$ |
| **Envelope Corr (1024 / 64 ms)** | $0.620 \pm 0.391$ | $0.617 \pm 0.288$ | $0.6340 \pm 0.2953$ (med $0.710$) | **$0.6351 \pm 0.2883$ (med $0.7126$)** | $\to 1.0$ |
| **Pearson Correlation (PCC)** | $+0.0004 \pm 0.0646$ | $-0.0038 \pm 0.0394$ | $+0.0386 \pm 0.0707$ (max $+0.5034$) | **$+0.0668 \pm 0.0879$ (med $+0.0531$, max $+0.4749$)** | $\to 1.0$ |
| **RMSE / SNR (dB)** | $1.187$ / $-1.71\text{ dB}$ | $1.373$ / $-3.01\text{ dB}$ | $1.363 \pm 0.058$ / $-2.71 \pm 0.36\text{ dB}$ | **$1.354 \pm 0.071$ / $-2.64 \pm 0.44\text{ dB}$** | — |
| **Spectral Centroid Delta** | $115.78 \pm 89.95\text{ Hz}$ | $96.06 \pm 62.60\text{ Hz}$ | $65.96 \pm 55.15\text{ Hz}$ (med $50.61$) | **$71.67 \pm 58.03\text{ Hz}$ (med $60.74\text{ Hz}$)** | $\to 0.0$ |
| **Spectral Convergence** | $0.8387 \pm 0.0704$ | $0.782 \pm 0.152$ | $0.6796 \pm 0.1439$ (med $0.663$) | **$0.6826 \pm 0.1861$ (med $0.6718$)** | $\to 0.0$ |
| **Spectral Flatness Delta** | $0.0005 \pm 0.0013$ | — | $1.22 \times 10^{-4}$ (med $2.04 \times 10^{-6}$) | **$1.27 \times 10^{-4}$ (med $4.34 \times 10^{-6}$)** | $\to 0.0$ |
| **Full-Band LSD (0–8 kHz)** | $12.479 \pm 13.255\text{ dB}$ | $5.581 \pm 1.648\text{ dB}$ | $3.586 \pm 1.767\text{ dB}$ | $5.296 \pm 1.936\text{ dB}$ *(see §6.3)* | $\to 0.0$ |
| **SPQI-Lite (Weighted LSD)** | $6.108 \pm 1.146$ | $5.870 \pm 1.041$ | $3.541 \pm 0.746$ | $5.677 \pm 0.901$ *(see §6.3)* | $\to 0.0$ |

* **Dynamic Spectral Span (Phase 2.4):** Ground-truth spectral centroids span `125.81–654.51 Hz` (median `463.95 Hz`); predicted centroids span **`167.01–616.36 Hz` (median `435.60 Hz`)**, eliminating Phase 2.1's `540 Hz` collapse and Phase 2.3's `<250 Hz` outlier floor.

---

### 6.2 Phase 2.4 Per-Class Material Breakdown (`C1`–`C8`) & Best Validation Samples

From `evaluation_results_sliding/evaluation_report.json` (`best_sliding_decoder.pt`, Epoch 146, $N=200$):

| Class | Count | PCC | RMSE | SNR (dB) | Peak Ratio | Tactile LSD (dB) | PSD CosSim | SPQI-Lite |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C1 (Wood)** | 88 | +0.0527 | 1.3646 | -2.72 | **1.0118** | 3.1337 | 0.7456 | 5.685 |
| **C2 (Paper / Fabric)** | 24 | **+0.1104** | **1.3137** | **-2.38** | 1.1185 | 3.2746 | 0.7262 | 5.645 |
| **C3 (Plastic / Rubber)** | 28 | +0.0858 | 1.3426 | -2.55 | 1.0928 | 3.2031 | 0.7496 | 5.482 |
| **C4 (Foam)** | 7 | +0.0616 | 1.3643 | -2.70 | **0.9867** | 3.0386 | 0.7723 | 6.089 |
| **C5 (Carpet / Leather)** | 4 | +0.0752 | 1.3516 | -2.60 | 1.0581 | **2.4415** | **0.8458** | **4.854** |
| **C6 (Stone / Ceramic)** | 31 | +0.0558 | 1.3663 | -2.71 | **0.9764** | **2.7710** | 0.7820 | 5.769 |
| **C7 (Metal)** | 12 | +0.0812 | 1.3410 | -2.57 | 1.0760 | 3.1785 | 0.7824 | 5.764 |
| **C8 (Glass)** | 6 | +0.0397 | 1.3735 | -2.78 | 1.0544 | **2.5005** | **0.8251** | 6.006 |

* **Top Individual Validation Samples (Phase 2.4):**
  * Best Phase Coherence: `C2_S3_M6_P1_X1_I1` (`PCC = +0.4749`, `Tactile LSD = 1.537 dB`, `PSD CosSim = 0.973`); `C2_S3_M4_P1_X1_I3` (`PCC = +0.4393`, `PSD CosSim = 0.9767`).
  * Lowest Spectral Error: `C2_S1_M4_P1_X1_I1` (**`Tactile LSD = 1.378 dB`**, `PSD CosSim = 0.944`, `Centroid Delta = 13.8 Hz`); `C3_S1_M13_P1_X1_I3` (`Tactile LSD = 1.506 dB`).

---

### 6.3 Forensic Metric Analysis: Why `lsd_tactile_band` Improved While `spqi_lite` & `log_spectral_distance` Rose

A critical technical insight verified directly from `src/evaluation/metrics.py` explains why **in-band (`30–800 Hz`) spectral accuracy improved** to an all-time best (`3.071 dB` mean / `2.834 dB` median, `PSD CosSim = 0.757` / `0.785` med) while **full-spectrum `log_spectral_distance` (`3.59 -> 5.30 dB`) and `spqi_lite` (`3.54 -> 5.68`) increased** in Phase 2.4 relative to Phase 2.3:
1. Ground-truth targets in `preprocess_sliding.py` are filtered at `800 Hz` using a **4th-order Butterworth bandpass** (`-80 dB/decade` roll-off), leaving measurable roll-off energy between `800–1,600 Hz`.
2. In Phase 2.4, `SlidingSEANetDecoder` applies a **12th-order (`-240 dB/decade`) zero-phase FFT bandpass (`zero_phase_bp`) at `800 Hz`** *after* the soft-knee limiter. This steeply drives predicted PSD above `800 Hz` down to the `-60 dB` floor (`-1e-6 * peak`).
3. Crucially, `tactile_sensitivity_weighting(freqs)` in `src/evaluation/metrics.py` computes a smooth log-Gaussian curve centered at `220 Hz` ($\sigma_{\log} = \ln 2.3$) across the **entire `0–8,000 Hz` Nyquist grid** rather than cutting off at `800 Hz` — so **`23.43%` of total `SPQI-Lite` weight falls above `800 Hz`**. Thus, matching the `800–1,600 Hz` ground-truth 4th-order filter slope (Phase 2.3 `butter_rolloff`) scored better on `log_spectral_distance` and `spqi_lite`, whereas hard brick-wall attenuation above `800 Hz` maximized pure `30–800 Hz` tactile-band fidelity (`3.071 dB`).

---

### 6.4 Cross-Branch Milestone Comparison Matrix (`controlled-tap` vs. `controlled-sliding` vs. `visual-to-tactile`)

| Branch & Milestone | Modality & Target Shape | Eval Split | Headline Quantitative Performance |
| :--- | :--- | :---: | :--- |
| **`controlled-tap`** (Stage 0 Baseline `93f5141`) | `soundTap` $\to$ `accelTap` (`1.0 s @ 16 kHz`) | $N=186$ | `EnvCorr(1024)=0.971`, `Tactile LSD=3.45 dB`, `PSD CosSim=0.810`, `PCC=0.233`, `PeakRatio=1.169` |
| **`controlled-tap`** (Pub-Grade `0f48b93`) | `soundTap` $\to$ `accelTap` (`1.0 s @ 16 kHz`) | $N=186$ | **`PCC(aligned)=0.648`** (`0.82–0.88` on 6/8 classes), **`SNR=+3.20 dB`**, **`PeakErr=7.13%`**, **`CrestErr=0.84 dB`**, `Env-r=0.861`, `Welch LSD=3.08 dB` |
| **`controlled-sliding`** (Phase 2.1 `648ae73`) | `sound` $\to$ `accelDFT` (`0.3 s @ 16 kHz`) | $N=201$ | `Tactile LSD=4.94 dB`, `PSD CosSim=0.546`, `PeakRatio=0.469`, `RMSRatio=0.697`, `CentroidDelta=115.78 Hz`, `PCC=+0.0004` |
| **`controlled-sliding`** (Phase 2.3 `2f05b7f`) | `sound` $\to$ `accelDFT` (`0.3 s @ 16 kHz`) | $N=200$ | `Tactile LSD=3.17 dB`, `Full-Band LSD=3.59 dB`, `SPQI-Lite=3.54`, `PSD CosSim=0.735`, `CentroidDelta=65.96 Hz`, `PeakRatio=1.100` |
| **`controlled-sliding`** (**Phase 2.4 `2bb1641`, THIS BRANCH**) | `sound` $\to$ `accelDFT` (`0.3 s @ 16 kHz`) | $N=200$ | **`Tactile LSD=3.07 dB`** (med `2.83`), **`PSD CosSim=0.757`** (med `0.785`), **`PeakRatio=1.036`** (med `1.011`), **`RMSRatio=0.990`**, **`EnvCorr64=0.402`**, `PCC=+0.067` |
| **`visual-to-tactile`** (Phase 1 `821c975`, forked from Phase 2.3) | `Image + sound` $\to$ `accelDFT` (`184` mats) | $N=368$ | **`PeakRatio=0.9716`**, **`RMSE=1.3260`**, `SNR=-2.45 dB`, `Tactile LSD=3.35 dB`; Ceramics `CosSim=0.788`, Glasses `LSD=2.94 dB` |

---

## 7. Repository File Map & Reproduction Commands (`controlled-sliding` Branch)

```text
haptics/
├── checkpoints/
│   └── best_sliding_decoder.pt                 # Phase 2.4 SlidingSEANetDecoder (Epoch 146, Val Loss 26.1696, 2.93M trainable params)
├── context/
│   ├── phase_2_2_sliding_overhaul_plan_and_context.md  # Forensic diagnosis of Phase 2.1 & Phase 2.2 design
│   ├── phase_2_3.md                            # Phase 2.3 root-cause diagnosis & specifications
│   ├── btp_project_context_status_report.md    # Early project problem statement & Stage 0 debugging log
│   ├── extracted_lmt_paper.txt / extracted_lmt_paper_full.txt
│   └── LMT Haptic Texture Database.pdf / Sound2Hap.pdf
├── dft321/DFT321f.m                            # Reference MATLAB DFT321 3D-to-1D projection script
├── evaluation_results_sliding/
│   ├── evaluation_report.json                  # Full N=200 metrics, per-class breakdown, & per-sample array
│   ├── evaluation_aggregate_psd.png            # Dataset-wide Welch PSD plot (GT vs. Predicted)
│   ├── evaluation_spectral.png                 # 6-sample spectral profile & centroid plot
│   └── evaluation_envelopes.png                # 6-sample multi-scale RMS envelope tracking (64, 256)
├── scripts/
│   ├── run_preprocessing_sliding.py            # Vectorized 1-sample FFT alignment & unit-RMS preprocessing
│   ├── train_sliding.py                        # Phase 2.4 training loop (150 epochs, AdamW, CosineAnnealing)
│   ├── evaluate_sliding.py                     # N=200 stratified evaluation & plot generation
│   ├── inference_sliding.py                    # Single-sample synthesis & 4-panel waveform verifier
│   └── run_preprocessing.py / train.py / evaluate.py / inference.py  # Direct wrappers routing to *_sliding.py
├── src/
│   ├── data/
│   │   ├── preprocess_sliding.py               # SlidingPreprocessor (30-800/30-350 Hz FFT align, polarity lock, unit-RMS)
│   │   ├── dataset_sliding.py                  # LMTSlidingDataset (stratified 800/200 split, JND co-augmentation)
│   │   └── preprocess.py / dataset.py          # Re-export wrappers for *_sliding modules
│   ├── models/
│   │   ├── decoder_sliding.py                  # SlidingSEANetDecoder, MultiScaleEnvelopeFusionTCN, DifferentiableFineSpectralShaper
│   │   ├── loss_sliding.py                     # SlidingTextureLoss (exact Welch PSD, peak weights, outlier centroid, stride-1 env)
│   │   ├── encodec_wrapper.py                  # FrozenAudioEncoder (24 kHz continuous EnCodec latents)
│   │   └── decoder.py / loss.py                # Re-export wrappers for *_sliding modules
│   ├── evaluation/metrics.py                   # 17-metric evaluation module (time, Welch PSD, SPQI-Lite)
│   └── utils/dft321.py                         # Python port of DFT321f.m
├── inference_sliding_result.png                # 4-panel verification waveform output
├── pyproject.toml / uv.lock                    # Locked Python 3.11 + CUDA 12.1 dependencies
├── context.md                                  # This master project context file
└── README.md                                   # Publication-grade controlled-sliding README & SOTA comparison
```

### Canonical 4-Step Execution Pipeline (`controlled-sliding`)
```powershell
# Step 1: Preprocess raw LMT .mat sliding recordings -> data/processed_sliding/ (1,000 valid pairs)
uv run python scripts/run_preprocessing_sliding.py

# Step 2: Train Phase 2.4 SlidingSEANetDecoder (150 epochs, Patience 40) -> checkpoints/best_sliding_decoder.pt
uv run python scripts/train_sliding.py

# Step 3: Evaluate all 200 stratified validation samples -> evaluation_results_sliding/
uv run python scripts/evaluate_sliding.py

# Step 4: Run single-sample inference & plot 4-panel diagnostic -> inference_sliding_result.png
uv run python scripts/inference_sliding.py
```

---

## 8. Known Gaps, Engineering Trade-offs & Future Directions

1. **Matching the Ground-Truth 4th-Order `800 Hz` Roll-Off Shoulder (`>800 Hz` Trade-off):**
   Switching the final `zero_phase_bp` filter order in `SlidingSEANetDecoder` from **12th-order (`-240 dB/dec`)** to **4th-order (`-80 dB/dec`, matching `preprocess_sliding.py`'s `sos_haptic`)** or shaping the `800–1,600 Hz` transition shoulder should retain Phase 2.4's record `3.07 dB` tactile LSD while recovering Phase 2.3's `~3.54 SPQI-Lite` and `~3.59 dB` full-band LSD.
2. **Macro-Time Envelope Correlation (`Env Corr 256` & Low-Centroid Outliers):**
   While `Env Corr (64)` rose to a record `0.4017` and `Centroid` range widened properly (`167–616 Hz`), `Env Corr (256)` moved `0.5326 -> 0.5043` and `Spectral Centroid Delta` moved `65.96 -> 71.67 Hz` relative to Phase 2.3; tuning `w_env`, `w_centroid`, and `master_env` smoothing depth can align both `4 ms` and `16 ms` envelopes simultaneously.
3. **Standalone Steel-Tooltip Experimentation (`soundSteelTooltip` $\to$ `accelDFTSteelTooltip`):**
   Currently `SlidingPreprocessor._extract_struct_array` prioritizes `"sound"` / `"accelDFT"` and falls back to `"soundSteelTooltip"` / `"accelDFTSteelTooltip"` when primary fields are absent; isolating a dedicated steel-tooltip training/evaluation pass remains planned.
4. **Propagating Phase 2.4 Upgrades into `visual-to-tactile` & Uncontrolled Data:**
   Porting Phase 2.4's `SlidingSEANetDecoder` (global-std carrier, unbiased spectral tilt conditioning, `-80 dB` gain floor, fine spectral shaper) into `visual-to-tactile` (currently based on Phase 2.3), running `--mode image_only` ablations, adding Quest 8-bit/16-bit WAV hardware export to `inference_sliding.py`, and extending to **Uncontrolled** human freehand sliding remain the primary next milestones.
