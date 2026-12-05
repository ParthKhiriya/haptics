# Master Project Context — Cross-Modal Multisensory Haptic Synthesis (`visual-to-tactile` Branch)

> **Last Updated:** 2026-12-05  
> **Project:** B.Tech Project (BTP) — *Understanding Multisensory Information to Build Perception of Object Properties*  
> **Author:** Parth Khiriya (`b23ee1051@iitj.ac.in`), Department of Electrical Engineering, IIT Jodhpur  
> **Active Branch:** `visual-to-tactile` (with full architectural & experimental lineage from `main`, `controlled-tap`, and `controlled-sliding`)  
> **Primary Checkpoints:** `checkpoints/best_image_to_haptic.pt` (Multimodal Phase 1, Epoch 7), `checkpoints/best_image_decoder.pt`, `checkpoints/best_sliding_decoder.pt` (Sliding Phase 2.3, Epoch 147)

---

## Table of Contents

1. [Project Foundation: Motivation, Physics & Objectives](#1-project-foundation-motivation-physics--objectives)
2. [Literature Survey & Benchmark Datasets Explored](#2-literature-survey--benchmark-datasets-explored)
3. [Dataset Architecture, Disambiguation & Multi-Modal Pairing](#3-dataset-architecture-disambiguation--multi-modal-pairing)
4. [Complete Chronological Evolution Across All Git Branches](#4-complete-chronological-evolution-across-all-git-branches)
   - [4.1 Git Branch Graph & Evolution Map](#41-git-branch-graph--evolution-map)
   - [4.2 Stage 0 (`main` Branch): Sound2Hap Port, DFT321 & Debugging Foundations](#42-stage-0-main-branch-sound2hap-port-dft321--debugging-foundations)
   - [4.3 Stage 1 (`controlled-tap` Branch): Impulsive Robotic Tap Synthesis (`soundTap` -> `accelTap`)](#43-stage-1-controlled-tap-branch-impulsive-robotic-tap-synthesis-soundtap---acceltap)
   - [4.4 Stage 2 (`controlled-sliding` Branch): Continuous Sliding Friction (`sound` -> `accelDFT`)](#44-stage-2-controlled-sliding-branch-continuous-sliding-friction-sound---acceldft)
   - [4.5 Stage 3 (`visual-to-tactile` Branch): Multimodal Image + Audio to Haptic Synthesis](#45-stage-3-visual-to-tactile-branch-multimodal-image--audio-to-haptic-synthesis)
5. [Deep Technical Specification of `visual-to-tactile` (Phase 1)](#5-deep-technical-specification-of-visual-to-tactile-phase-1)
   - [5.1 Environment & Hardware Engineering Fixes](#51-environment--hardware-engineering-fixes)
   - [5.2 Preprocessing & Canonical Key Normalization (`src/data/preprocess_image_haptic.py`)](#52-preprocessing--canonical-key-normalization-srcdatapreprocess_image_hapticpy)
   - [5.3 Dataset Pipeline & Co-Augmentation (`src/data/image_haptic_dataset.py`)](#53-dataset-pipeline--co-augmentation-srcdataimage_haptic_datasetpy)
   - [5.4 Dual-Stream Neural Architecture (`image_encoder.py` & `image_to_haptic.py`)](#54-dual-stream-neural-architecture-image_encoderpy--image_to_hapticpy)
   - [5.5 Composite Loss Function (`src/models/losses.py`)](#55-composite-loss-function-srcmodelslossespy)
   - [5.6 Training Protocol & Verification (`train_image_to_haptic.py`, `test_image_pipeline.py`)](#56-training-protocol--verification-train_image_to_hapticpy-test_image_pipelinepy)
   - [5.7 Inference & Actuator Export (`scripts/infer_image_to_haptic.py`)](#57-inference--actuator-export-scriptsinfer_image_to_hapticpy)
6. [Comprehensive Quantitative Results & Cross-Modal Analysis](#6-comprehensive-quantitative-results--cross-modal-analysis)
   - [6.1 Controlled-Sliding (Audio-Only) vs. Multimodal Visual-to-Tactile ($N = 368$ Test)](#61-controlled-sliding-audio-only-vs-multimodal-visual-to-tactile-n--368-test)
   - [6.2 Per-Class Performance Breakdown (`evaluation_results_visual/evaluation_report.json`)](#62-per-class-performance-breakdown-evaluation_results_visualevaluation_reportjson)
   - [6.3 Cross-Interaction Milestone Summary (`tap` vs. `sliding` vs. `visual-to-tactile`)](#63-cross-interaction-milestone-summary-tap-vs-sliding-vs-visual-to-tactile)
   - [6.4 Diagnostic Interpretation of Visual Conditioning Effects](#64-diagnostic-interpretation-of-visual-conditioning-effects)
7. [Repository File Map & Script Reference (`visual-to-tactile` Branch)](#7-repository-file-map--script-reference-visual-to-tactile-branch)
8. [Known Gaps, Architectural Notes & Phase 2 Roadmap](#8-known-gaps-architectural-notes--phase-2-roadmap)

---

## 1. Project Foundation: Motivation, Physics & Objectives

### 1.1 Core Problem Statement
Human perception of object material properties (such as **roughness**, **hardness**, **compliance**, and **surface micro-geometry**) is inherently **multisensory**. When a person or robotic probe explores a surface, three tightly coupled physical modalities emerge:
1. **Vision:** Surface macro-structure, grain orientation, porosity, specular finish, and asperity spatial wavelength ($\lambda$).
2. **Sound (Acoustics):** Airborne pressure waves ($20\text{ Hz}\text{--}20\text{ kHz}$) radiating from impact or frictional stick-slip contact.
3. **Touch (Vibrotactile Haptics):** Mechanical skin-normal and shear acceleration vibrations ($5\text{--}800\text{ Hz}$) transmitted through a fingertip or stylus.

Traditional haptic rendering relies on either expensive physical texture scanning with accelerometers or manual artist-authored vibration effects. Our **B.Tech Project (BTP)** investigates whether deep generative models can **synthesize perceptually faithful 1D vibrotactile acceleration waveforms** from **audio alone**, and subsequently from **surface images + audio** (and pure images), for downstream rendering on voice-coil actuators and VR controllers (e.g., Meta Quest Touch controllers).

### 1.2 Research Objectives
From the project inception (`context/btp_project_context_status_report.md`), the BTP set four core goals:
1. **Cross-Modal Learning:** Design generative deep neural networks to predict 1D vibrotactile waveforms (`accelTap`, `accelDFT`) from contact audio and visual surface textures.
2. **Multimodal Interaction & Weighting:** Quantify whether adding visual texture cues alongside audio improves tactile waveform fidelity compared to audio-only baselines.
3. **Physics-Informed Signal Modeling:** Align loss functions and decoders with mechanical contact physics (impulsive tap ringdown vs. continuous sliding friction $f_{\text{vib}} = v / \lambda$) rather than naive waveform regression.
4. **Human Psychophysical Alignment:** Ground synthesis and evaluation metrics in human cutaneous mechanoreceptor sensitivity curves.

### 1.3 Human Vibrotactile Psychophysics (The 10–800 Hz Operating Window)
Human glabrous skin detects high-frequency texture vibrations through two primary mechanoreceptor channels:
* **Meissner's Corpuscles (RA-I / FAI):** Tuned to roughly **10–100 Hz** (peak sensitivity around ~35–60 Hz). Responsible for sensing low-frequency flutter, macro-grain ridges, and slip.
* **Pacinian Corpuscles (PC / FAII):** Tuned to roughly **40–800 Hz** (peak logarithmic sensitivity around **200–250/300 Hz**). Responsible for perceiving fine surface roughness, micro-grit, and metallic ringing.
* **The ~800 Hz Perceptual Ceiling:** Above ~800 Hz (and strictly above 1,000 Hz), human cutaneous sensitivity drops sharply. Raw piezoelectric accelerometer traces often contain >800 Hz hardware resonance or cable/airborne noise; a physically grounded haptic synthesizer must therefore prioritize spectral accuracy within **10–800 Hz** while attenuating out-of-band noise.

---

## 2. Literature Survey & Benchmark Datasets Explored

### 2.1 Research Papers Studied
| Paper / Reference | Core Architecture / Method | Relevance to This Project | Identified Limitation / Gap |
| :--- | :--- | :--- | :--- |
| **Sound2Hap** (Li & Seifi, CHI '26; `context/Sound2Hap.pdf`) | Frozen 24 kHz **EnCodec** encoder + **SEANet** convolutional/LSTM decoder; multi-scale STFT + envelope losses | Foundation baseline for audio-to-vibrotactile synthesis | Designed for general environmental sounds & human ratings; on physical LMT textures it exhibits sample-rate bugs if misconfigured, tanh clipping, ~540 Hz sliding mode collapse, and `+10%`–`+17%` peak amplitude overshoot |
| **DFT321** (Landin, Romano, McMahan & Kuchenbecker; `dft321/DFT321f.m`) | Frequency-domain 3D-to-1D accelerometer collapse (`absY = L2(Fx,Fy,Fz)`, `angle = angle(Fx+Fy+Fz)`) | Preserves spectral magnitude & temporal energy across all 3 spatial axes in a single 1D actuator waveform (`src/utils/dft321.py`) | Purely a dimensionality-reduction transform; performs no cross-modal generation |
| **HapticGen** (Sung et al., CHI '25) | Autoregressive transformer over discrete EnCodec tokens | Demonstrates EnCodec utility for vibrotactile generation (`text -> haptics`) | Discrete token quantization and semantic conditioning do not preserve fine sliding/impact acoustic phase or amplitude |
| **VibNet** | Biomimetic deep learning for perceptual roughness/emotion prediction | Informed psychophysical mechanoreceptor weighting | Analytical predictor rather than waveform generator |
| **VisGel / Touch-and-Go** (Li et al., Gao et al.) | Image-to-tactile GANs / Diffusion mapping RGB images to GelSight / DIGIT frames | Prior art for optical-to-tactile translation | Outputs quasi-static 2D elastomer heightmaps at 30–60 Hz; incapable of generating 16 kHz high-bandwidth 1D vibrotactile waveforms |
| **Cluster Haptic Texture Dataset** (Eguchi et al., 2026) | 118 textured surfaces with 3-axis sliding | Evaluated during dataset selection | — |
| **Devillard's Dataset** (Imperial College, 2024–25) | 10 bare-finger multimodal surfaces | Evaluated during dataset selection | Too small (only 10 surfaces) for deep generalization |
| **LMT Haptic Texture Database** (TUM CBM; `context/LMT Haptic Texture Database.pdf`) | Comprehensive multimodal texture recordings (`.mat` + TexTUM images) | **Selected Primary Benchmark** (`108` initial / **`184` full materials** with controlled + uncontrolled + image data) | Key naming disparity (`C1_S1_M1` vs `C1_S1_M01`), duration mismatch (`1.0s` audio vs `0.3s` sliding `accelDFT`), and unaligned sensor streams |

---

## 3. Dataset Architecture, Disambiguation & Multi-Modal Pairing

### 3.1 Critical Taxonomy Disambiguation (Discovered During Investigation)
Early in the project (`context.md`, Commit `93f5141`), careful `.mat` inspection (`finalMaterialRecording` struct) resolved a crucial misconception about the TUM LMT dataset:
* **Actuator Axis (Controlled vs. Uncontrolled):**
  * **Controlled** = Executed by the **Texplorer / Phantom Omni robotic arm** under PID-regulated normal force, traverse velocity, and stylus angle (`steelTooltip` variants exist too).
  * **Uncontrolled** = Executed by **freehand human exploration** (5 linear + 5 circular strokes). Notice *Controlled* is NOT synonymous with *Tap*: Controlled data includes **both Controlled Tap and Controlled Sliding**.
* **Motion Axis (Tap vs. Sliding):**
  * **Controlled Tap (`soundTap`, `accelTap`):** Perpendicular robotic impact. Audio recorded for `5.0 s @ 44,100 Hz` (`220,500` samples); accelerometer recorded for `1.5 s @ 10,000 Hz` (`15,003` samples).
  * **Controlled Sliding (`sound` / `soundSteelTooltip`, `accelDFT` / `accelDFTSteelTooltip`):** Lateral robotic texture dragging. Audio recorded for `1.0 s @ 44,100 Hz` (`44,100` samples); 1D `DFT321`-collapsed accelerometer recorded for **`0.3 s @ 10,000 Hz` (`3,000` samples)**.
* **Additional Sensors Present in `.mat` Files:** `normalForce`, `frictionForce`, `pressure`, `pressureFolding`, `foldingAngle`, `temperatureData`, etc.

### 3.2 File Naming & 8 Canonical Material Classes (`C1`–`C8`)
LMT `.mat` files follow:  
`C<class>_S<subclass>_M<material>_P<processing>_X<composition>_I<instance>.mat`

**Note on Dataset Versions (`108` vs `184` / `222` Materials):**
* `controlled-tap` and `controlled-sliding` initially ran on the `108`-material LMT release (`1,115` raw `.mat` files, yielding `1,000` valid sliding pairs and `~930` tap pairs -> `186` val taps / `200` stratified val slides).
* For `visual-to-tactile`, we moved to the expanded **`dataset_184/`** workspace combining:
  * **`CBM_FinalDatabase`:** Contains `.mat` haptic/audio files spanning up to 222 materials (including 38 extra C3 polymers lacking visual scans).
  * **TexTUM Image Corpus:** `TexTUM___64400_DB_Paper` (`64,400` crops) and `TexTUM_Adjusted_193200` (`193,200` crops) totaling **`257,534` indexed images across 184 materials** (photometric stereo with 4 LED illumination directions and 6 rotation orientations $0^\circ$–$150^\circ$).
  * **Exact Cross-Modal Overlap:** `CBM_FinalDatabase` $\cap$ `TexTUM` = **184 overlapping materials** across **8 canonical classes**:

| Class | Category | Physical Characteristics (Sliding & Visual) | Test Evaluation Slices (`N=368`) |
| :---: | :--- | :--- | :---: |
| **C1** | **Wood** | Anisotropic longitudinal grain ridges; micro-bounce chattering | 176 (47.8%) |
| **C2** | **Paper / Fabric / Biodegradable** | Fibrous damping; visually rich weave / fiber structure; low acoustic radiation | 48 (13.0%) |
| **C3** | **Polymers / Plastics / Rubber** | Viscoelastic stick-slip friction; smooth surface finishes | 36 (9.8%) |
| **C4** | **Ceramics / Foam** | Fine surface porosity & high modal clarity | 8 (2.2%) |
| **C5** | **Glasses** | Minimal airborne friction sound; subtle frosted/ribbed optical relief | 8 (2.2%) |
| **C6** | **Stones** | Micro-grain grit (granite, sandstone, marble); broadband stochastic spectrum | 56 (15.2%) |
| **C7** | **Metals** | Specular optical reflections; high-Q acoustic ringing conflicts with smooth appearance | 24 (6.5%) |
| **C8** | **Composites** | Orthogonal carbon/fiberglass weaves; directional anisotropy | 12 (3.3%) |

*(Note: Between early `108`-material tap labels and `dataset_184` image/sliding taxonomy, class naming in scripts evolved slightly—e.g., in `controlled-tap` `C4=Foam, C5=Carpet/Leather, C6=Stone/Ceramic, C7=Metal, C8=Glass`, whereas in `evaluate_visual_to_tactile.py`'s `CLASS_MAP` on `dataset_184` `C2=Biodegradable/Fabric, C3=Polymers/Rubber, C4=Ceramics, C5=Glasses, C6=Stones, C7=Metals, C8=Composites`.)*

---

## 4. Complete Chronological Evolution Across All Git Branches

### 4.1 Git Branch Graph & Evolution Map
```text
main
 ├── 25f62f6a  (Sep 24) Initial Sound2Hap + DFT321 prototype
 ├── 31e74bd   (Oct 15) Fixed sample-rate mismatches (10k/16k/24k) + Sound2HapLossV2
 └── 93f5141   (Oct 28) "Controlled Tap Interaction Done" (hardtanh, eval suite, N=186 baseline)
       │
       ├──► controlled-tap branch
       │      ├── c62826e (Oct 31) Standalone controlled-tap project
       │      ├── 0f48b93 (Nov 03) Publication-grade TransientSEANet + MPD + Physics Loss
       │      └── 32ceb8b (Nov 29) Comprehensive tap README
       │
       └──► controlled-sliding branch
              ├── 648ae73 (Oct 31) Phase 2.1 standalone controlled-sliding baseline (N=201)
              │     └── [Phase 2.2 Stochastic 32-band filterbank overhaul (N=200)]
              ├── 2f05b7f (Nov 01) Phase 2.3 Acoustic-Guided Coherent Synthesis (N=200, best_sliding_decoder.pt)
              │     │
              │     └──► visual-to-tactile branch (FORKED HERE)
              │            ├── 6f9d570 (Nov 13) Phase 1 Multimodal Image+Audio -> Haptic pipeline
              │            ├── fdd6461 (Nov 13) Early stopping & patience
              │            ├── 0d1e296 (Nov 13) Comparative evaluation script
              │            ├── 821c975 (Nov 29) Trained checkpoint, evaluation_results_visual/, Quest WAVs
              │            └── f71174f (Nov 29) Comprehensive visual-to-tactile README
              │
              └── 2bb1641 (Nov 02) -> 445f3e7 (Nov 29) Phase 2.4 Publication-Grade Sliding (on controlled-sliding only)
```

> [!IMPORTANT]
> **Critical Architectural Boundary:** `visual-to-tactile` was branched directly off **`controlled-sliding` Phase 2.3 (`2f05b7f`)**. Therefore, `src/models/decoder_sliding.py`, `src/models/loss_sliding.py`, and `src/data/preprocess_sliding.py` inside `visual-to-tactile`, as well as `checkpoints/best_sliding_decoder.pt` (Epoch 147, `val_loss=8.4029`), belong to **Phase 2.3**, NOT Phase 2.4 (`2bb1641` on `controlled-sliding`). All baseline comparisons in `evaluation_results_visual/` compare against `evaluation_results_sliding/evaluation_report.json` (Phase 2.3).

---

### 4.2 Stage 0 (`main` Branch): Sound2Hap Port, DFT321 & Debugging Foundations
* **Commit `25f62f6a` (`Sound2Hap and DFT321`):**
  * Ported Kuchenbecker's `dft321/DFT321f.m` into Python (`src/utils/dft321.py::apply_dft321`).
  * Built initial `Sound2Hap` port: `FrozenAudioEncoder` (`encodec_wrapper.py`), `TactileSEANetDecoder` (`decoder.py`: 2-layer LSTM + `[4,4,4,2]` ConvTranspose1d + ResNet blocks, output interpolated to `10,000` samples), and `Sound2HapLoss` (`mse`, `l1`, `MultiResolutionSTFTLoss`, `MelSpectrogram`, `AmplitudeLoss`).
  * **Bugs Discovered:** Outputs had **severe high-frequency noise** and **bad amplitude mismatch** (`context/btp_project_context_status_report.md`). Three root causes were isolated:
    1. **Sample-Rate Mismatch:** Preprocessing output `16 kHz` signals (`16,000` samples) in parts of the flow while `FrozenAudioEncoder` resampled assuming `10 kHz -> 24 kHz`, warping acoustic time/pitch by $1.6\times$, and `MelSpectrogram` ran at `sample_rate=10000` up to Nyquist `5000 Hz`.
    2. **Activation & Scaling Distortion:** Adding `torch.tanh(x) * output_scale` in `31e74bd` saturated sharp impact spikes, while double z-score normalization in dataset loading distorted physical amplitude ratios.
    3. **Generic Broadband Losses:** Standard MSE/L1/broadband STFT neglected the human **50–300 Hz / 20–500 Hz** vibrotactile focus.
* **Commits `31e74bd` & `93f5141` (`Controlled Tap Interaction Done`):**
  * Unified the entire pipeline to **`WORKING_SR = 16000` Hz** (`FrozenAudioEncoder` resamples `16000 -> 24000` and bypasses the discrete VQ codebook via `self.model.encoder(audio_24k)` to obtain continuous `[B, 128, 75]` latents without quantizer collapse).
  * Bandpassed `accelTap` at native `10 kHz` (`20–500 Hz`, 4th-order `sosfiltfilt`), peak-aligned with `0.1 s` pre-tap margin, z-scored with `ZSCORE_CLIP = 5.0` (removed dataset double z-scoring).
  * Replaced `tanh * scale` with `F.hardtanh(x, -6.0, 6.0)` (preserving linearity in `[-5, 5]` with `1σ` headroom).
  * Created `Sound2HapLossV2` (`TactileBandSTFTLoss`, `MultiScaleEnvelopeLoss` with correlation at `[64, 256, 1024]`, 64-bin Log-Mel `20–2000 Hz`).
  * Created `src/evaluation/metrics.py` + `scripts/evaluate.py` and benchmarked **`N = 186` validation taps**:
    * `Env Corr (64/256/1024)`: `0.9275` / `0.9577` / `0.9705`
    * `Tactile Band (50–300 Hz) LSD`: `3.4478 dB` (median `2.48 dB`), `PSD CosSim`: `0.8100`, `Centroid Delta`: `36.95 Hz`
    * **Remaining Baseline Bottlenecks:** `PCC = 0.2327`, `RMSE = 0.5680`, `SNR = -0.52 dB`, `Peak Ratio = 1.1688` (16.9% overshoot), plus weak performance on rigid chattering classes `C1 (Wood)` (`PCC=0.148`) and `C6 (Stone)` (`PCC=0.070`).

---

### 4.3 Stage 1 (`controlled-tap` Branch): Impulsive Robotic Tap Synthesis (`soundTap` -> `accelTap`)
* **Branch Commits:** `c62826e` -> `0f48b93` -> `32ceb8b`.
* **Upgrades Introduced for Publication Grade:**
  1. **Sub-ms Alignment & Analytic Envelopes (`src/data/dataset_tap_utils.py`):** Added onset detection and GCC-PHAT envelope lag alignment within $\pm 1.5\text{ ms}$, extracting `log_peak_gain` metadata.
  2. **Physics-Informed `TransientSEANetDecoder` (`src/models/decoder.py`):**
     * Warm-started `base_decoder` from `checkpoints/best_sean_decoder.pt`.
     * **`SnakeBeta` Activation:** Learnable periodic activation $f(x) = x + \frac{1}{\exp(\beta)+\epsilon}\sin^2(\exp(\alpha)x)$ to prevent `LeakyReLU` from low-passing oscillatory tap ringing tails.
     * **`TransientEnvelopeModulator`:** FiLM conditioning ($\gamma(t), \beta(t)$) + `SnakeBeta` spike sharpener + decoupled `log_gain_head` predicting impact hardness.
     * **`DampedModalResonatorBank` ($K=16$ modes, `15–900 Hz`):** Synthesizes $h_k(t) = \exp(-\zeta_k \omega_k t)\sin(\omega_k t + \phi_k)$ via FFT convolution with a learned onset trigger.
  3. **`ControlledTapPublicationLoss` (`src/models/loss.py`) & Discriminator (`src/models/discriminator.py`):**
     * `ShiftInvariantTimeLoss` (vectorized `F.unfold` over $\tau \in [-6, +6]$ samples, Pearson $r$, SI-SDR).
     * `TransientPhysicsLoss` (Hilbert envelope L1 + log-envelope, weighted 1st/2nd derivatives $\dot{y}, \ddot{y}$, **Schroeder backward Energy Decay Curve (EDC)** in dB, log-peak/crest consistency).
     * `DualRegimeVibrotactileSTFTLoss` (ultra-short `{32, 64, 128}` FFTs for attack + `{256, 512, 1024}` FFTs for modal tails + IF/GD phase coherence).
     * `PsychophysicalMechanoreceptorLoss` (Pacinian PC `40–800 Hz` & Meissner RA `5–100 Hz` weighting + PSD JSD).
     * `MultiPeriodWaveformDiscriminator` (prime periods `2, 3, 5, 7, 11`, LSGAN + feature matching) + `MaterialContrastiveSignatureLoss` (InfoNCE).
  4. **2-Stage Warm-Started Curriculum + EMA (`decay=0.999`):** Stage 1 physics warmup (Epochs 1–40), Stage 2 MPD adversarial refinement (Epochs 41–100), checkpointed by Composite Score at **Epoch 41** (`checkpoints/best_sean_decoder_v2.pt`).
* **Validated Results ($N = 186$, `results/eval_summary.md` & `results/eval_metrics_report.json`):**
  * **Aligned PCC (`±1.5 ms`):** jumped from `0.2327` -> **`0.6478 ± 0.2582`** (`+178.4%`); Raw PCC `0.3343 ± 0.4053` (`+43.7%`).
  * **SNR (Aligned / Raw):** **`+3.1966 dB`** / **`+0.2475 dB`** (flipped from `-0.52 dB` negative SNR to net positive!).
  * **Waveform RMSE (Aligned / Raw):** **`0.3842`** / `0.5308` (down from `0.5680`).
  * **Transient Physics:** `envelope_pearson_r = 0.8612`, `peak_amplitude_rel_err = 0.0713` (7.13%, down from 16.88%), `crest_factor_err_db = 0.8359 dB`, `schroeder_edc_rmse_db = 4.2704 dB`, `psd_jsd_bits = 0.1529`, `frechet_haptic_distance = 195.8902`.
  * **Per-Class Breakthrough:** 6 of 8 classes achieved $r_{\text{aligned}} \in [0.823, 0.877]$ and Envelope $r \in [0.898, 0.973]$ (`C2 Paper/Fabric: 0.877`, `C8 Glass: 0.873`, `C7 Metal: 0.849`, `C5 Carpet/Leather: 0.836`, `C3 Plastic/Rubber: 0.829`, `C4 Foam: 0.823`); `C1 Wood` jumped `0.148 -> 0.593`, `C6 Stone` jumped `0.070 -> 0.439`. *(Trade-off: full-band LSD rose `7.40 -> 9.62 dB` because modal peaks and MPD synthesize sharp high-frequency ringings instead of smooth low-pass averages.)*

---

### 4.4 Stage 2 (`controlled-sliding` Branch): Continuous Sliding Friction (`sound` -> `accelDFT`)
Moving from discrete impulsive taps to continuous sliding (`sound` 1.0s @ 44.1 kHz -> `accelDFT` 0.3s @ 10 kHz, 4,800 samples @ 16 kHz) turned out to require a **completely different physics formulation**: continuous sliding is a driven, non-stationary stochastic process ($f_{\text{vib}} = v / \lambda$) with no single tap onset or decay. Across 4 iterative phases, the pipeline evolved dramatically:

1. **Phase 2.1 (`648ae73`, Initial Sliding Baseline, $N=201$):**
   * `SlidingTactileDecoder` compressed EnCodec's `75` frames (`1.0 s`) to `38` frames via strided Conv1d (`stride=2`), then ran `[4, 4, 4, 2]` `ConvTranspose1d` to `4,800` samples, trained with tap-style pointwise MSE/L1 + 2D STFT losses.
   * **5 Compounding Failure Modes Exposed (`context/phase_2_2_sliding_overhaul_plan_and_context.md`):**
     1. *~540 Hz Spectral Mode Collapse:* Centroid locked around `535–552 Hz` (`Centroid Delta = 115.78 Hz`, `Tactile LSD = 4.94 dB`, `PSD CosSim = 0.546`).
     2. *75 Hz Periodic Comb Artifacts:* Deterministic ConvTranspose upsampling produced sinusoidal carriers modulated at EnCodec's 75 Hz frame rate (`Peak Ratio = 0.468`, half of real amplitude!).
     3. *Destructive MSE/L1 Loss Conflict:* Because audio and `accelDFT` are not sample-locked, MSE shrunk waveforms toward zero (`PCC = +0.0004`, `SNR = -1.71 dB`).
     4. *$3.33\times$ Temporal Compression & FFT Edge Spikes:* Squishing 1.0s audio into 0.3s warped envelopes and created U-shaped boundary flares.
     5. *Data Hygiene & Stopband Blowup:* Corrupt `tmpC1_...` files entered training (`Full-Band LSD = 12.48 dB`).

2. **Phase 2.2 (Stochastic Filterbank Overhaul, $N=200$):**
   * Filtered out `tmp*` via regex (`^C[1-8]_S\d+_M\d+_P\d+_X\d+_I\d+$`), switched to polyphase resampling + Tukey edge tapers, aligned the best `0.3 s` (`4800`-sample) audio slice inside `audio[:4800]`, enforced stratified 800/200 splitting, and introduced a 32-band stochastic FIR filterbank + Welch PSD loss.
   * **Results:** Fixed `Peak Ratio` (`0.468 -> 1.005`), fixed `RMS Ratio` (`0.697 -> 0.997`), eliminated comb notches, and cut `Tactile LSD` from `4.94 -> 3.46 dB`.
   * **Remaining Bottlenecks (`context/phase_2_3.md`):** Stalled at Epoch 34 (early stop Epoch 59, `val_loss = 10.0467`) due to: (a) fresh per-step `torch.randn` creating an irreducible STFT speckle gradient floor; (b) EnCodec speech-formant bottleneck (`350–500 Hz` centroid bias, `Centroid Delta = 96.06 Hz`); (c) `>800 Hz` vertical PSD cliff (`Full-Band LSD = 5.58 dB`); (d) `rms_gt` variance (`0.57–0.85` outliers).

3. **Phase 2.3 (`2f05b7f`, Acoustic-Guided Coherent Synthesis — ACTIVE PARENT OF `visual-to-tactile`):**
   * **`src/data/preprocess_sliding.py`:** Physics-informed dual-band envelope alignment (`0.65 * zscore(30-800 Hz) + 0.35 * zscore(800-6000 Hz)` at win=`256` & `64`, `stride=32` / `2 ms`), polarity inversion check (`np.sum(aligned_low * haptic_03s) < 0`), `4.2 * np.tanh(h / 4.2)` outlier compression, and **strict `rms_gt == 1.000`**.
   * **`src/models/decoder_sliding.py` (`SlidingSEANetDecoder`):**
     * Cuts EnCodec latents to aligned `0.3s` slice (`latents[:, :, :23]`), interpolates to 30 frames, adds **64-bin log-power STFT conditioning (`0–2000 Hz`)** directly from raw `0.3s` audio (`_extract_acoustic_spectrum`), applies FiLM + BiLSTM + `AntiCheckerboardUpsampleBlock` (`(5, 4, 4, 2)` linear interp + dilated ResBlocks with `SnakeActivation`).
     * **`DifferentiableTactileFilterbank`:** **40 log-spaced FIR bands (`25–1600 Hz`)** with a 4th-order Butterworth `800 Hz` roll-off gain (`butter_rolloff`), seeded deterministic `coherent_basis` mixed with bandpass-filtered raw audio sub-bands (`audio_bands_norm`), blended with deterministic head `det_head`, whitened via local RMS (`257`), modulated by acoustic-guided `env_fusion`, RMS-calibrated (`calib_head`), and clamped with `hardtanh(-6, 6)`.
   * **`src/models/loss_sliding.py` (`SlidingTextureLoss`):** Multi-Resolution Welch PSD (`256, 512, 1024, 2048`), wideband roll-off LSD (`20–2000 Hz`), **1D Wasserstein CDF distance**, Centroid/Spread loss, Multi-scale envelope L1 + Pearson (`64, 128, 256, 512, 1024`), RMS/peak995/max/crest stats, and Batch Spectral Diversity (`cdist`).
   * **Training & Results (`best_sliding_decoder.pt`, Epoch 147, `val_loss = 8.4029`, $N=200$):**
     * `Tactile Band LSD`: **`3.1687 dB`** (med `3.0487 dB`); `Full-Band LSD`: **`3.5863 dB`**; `SPQI-Lite`: **`3.5414`**; `PSD CosSim`: **`0.7348`** (med `0.7660`); `Spectral Convergence`: **`0.6796`**; `Centroid Delta`: **`65.96 Hz`** (med `50.61 Hz`); `Peak Ratio`: `1.0997`; `RMS Ratio`: `0.9727`; `Env Corr (64/256/1024)`: `0.3647 / 0.5326 / 0.6340`; `PCC`: `+0.0386`.
     * *Remaining Phase 2.3 flaws:* Fine `env` loss plateau (`Env Corr 64=0.365`), `+0.05` floor in `band_gain_predictor` lifting `<250 Hz` centroids to `~380–450 Hz`, and ~15% validation samples hitting `6.0` hardtanh clipping (`Peak Ratio = 1.10`).

4. **Phase 2.4 (`2bb1641` -> `445f3e7` on `controlled-sliding` branch only):**
   * Upgraded `controlled-sliding` (after `visual-to-tactile` had branched off) with: vectorized 1-sample FFT alignment, unbiased spectral tilt conditioning, 40-band filterbank strictly in `[28, 800 Hz]` with **Global-Std carrier normalization** (removing local-RMS whitening), removing the `+0.05` floor via a learned spectral tilt gate, `DifferentiableFineSpectralShaper` (50 Welch + 232 rFFT bins), `MultiScaleEnvelopeFusionTCN` (16 acoustic bands + dilations `1,2,4,8`), Direct Phase-Coherent Waveform Head, Soft-knee crest limiter (`tau in [3.35, 4.30]`) + post-limiting **12th-order zero-phase FFT bandpass (`30–800 Hz`)**, exact 1024-pt Welch loss with 10x modal peak weighting & 2.2x `<260 Hz` centroid weighting (`Epoch 146`).
   * Achieved `Tactile LSD = 3.07 dB` (med `2.83`), `PSD CosSim = 0.757` (med `0.785`), `Peak Ratio = 1.036` (med `1.011`), `RMS Ratio = 0.990`, `Env Corr (64) = 0.402`, `PCC = +0.0668` (max `+0.503`).

---

### 4.5 Stage 3 (`visual-to-tactile` Branch): Multimodal Image + Audio to Haptic Synthesis
* **Why Multimodal First (Phase 1)?**
  While exploring `dataset_184/` (Section 3.2), two physical facts shaped our design:
  1. Static TexTUM photos of a material patch do **not** encode interaction kinematics (probe velocity $v$, normal force $F_N$, or the stochastic phase of a 0.3s friction trajectory).
  2. Combining **TexTUM Surface Images + Contact Sliding Audio (`sound` -> `accelDFT`)** lets us test directly whether visual micro-topography improves tactile synthesis over our validated `controlled-sliding` audio-only Phase 2.3 baseline, while keeping `--mode image_only` supported for future ablation.
* **Commits on `visual-to-tactile`:**
  * `6f9d570` (Nov 13): Implemented preprocessing, dataset, `ImageToLatentEncoder`, `MultimodalLatentFusion`, `ImageToHapticModel`, `HapticTextureLoss`, `train_image_to_haptic.py`, `infer_image_to_haptic.py`.
  * `fdd6461` (Nov 13): Added `--patience` and early stopping to `train_image_to_haptic.py`.
  * `0d1e296` (Nov 13): Added comprehensive 17-metric evaluation & baseline comparison suite (`scripts/evaluate_visual_to_tactile.py`).
  * `821c975` (Nov 29): Trained full multimodal model (`resnet18`, converged best checkpoint at Epoch 7), ran $N=368$ test evaluation (`evaluation_results_visual/`), exported 16-bit & Meta Quest 8-bit WAVs (`outputs/image_to_haptic/`).
  * `f71174f` (Nov 29): Updated `README.md` with full visual-to-tactile architecture, SOTA comparison, and results.

---

## 5. Deep Technical Specification of `visual-to-tactile` (Phase 1)

### 5.1 Environment & Hardware Engineering Fixes
* **Dependency & CUDA Stack (`pyproject.toml` & `uv.lock`):** Added `torchvision` (pinned to `pytorch-cu121` index) and `pillow>=10.0.0` alongside `torch 2.5.1+cu121`, `torchaudio`, `encodec>=0.1.1`, `scipy>=1.17.1`, `librosa>=0.11.0`, `matplotlib>=3.11.1`.
* **Windows Execution Fixes Resolved During Build:**
  1. Replaced broken WindowsApps Python 3.11 store alias with standalone `uv`-managed `cpython-3.11.15-windows-x86_64-none`.
  2. Pre-cached `ResNet50` and `ResNet18` ImageNet weights locally in `C:\Users\khiri\.cache\torch\hub\checkpoints\` for offline training stability.
  3. Set `MPLCONFIGDIR` locally to `.matplotlib_cache/` in inference/plot scripts; updated `.gitignore` for `dataset_184/`, `dataset_108/`, `.matplotlib_cache/`, and `checkpoints/best_image_to_haptic.pt` (149 MB; tracked locally while `best_image_decoder.pt` at 8.7 MB and `best_sliding_decoder.pt` at 24.5 MB are committed in git).
* **Training Hardware:** NVIDIA RTX 4050 Laptop GPU (6 GB VRAM).

### 5.2 Preprocessing & Canonical Key Normalization (`src/data/preprocess_image_haptic.py`)
`LMTImageHapticPreprocessor` builds the unified pairing manifest:
1. **Canonical ID Parser (`canonicalize_material_id`):** Regex `[Cc](\d+)[_/\\][Ss](\d+)[_/\\][Mm]0*(\d+)` normalizes both TexTUM zero-padded folders (`C1_S1_M01`) and LMT filenames (`C1_S1_M1_P1_X1_I1`) to `C1_S1_M1`. Also parses trial ID `I#` (`extract_trial_id`).
2. **TexTUM Indexing (`index_images`):** Recursively scans `dataset_184/TexTUM___64400_DB_Paper/TexTUM_Adjusted_64400` and `dataset_184/TexTUM_Adjusted_193200/TexTUM_Adjusted_193200`, indexing **257,534 images** across **184 materials**.
3. **Trajectory & Signal Pairing:** Pairs images against `dataset_184/processed_sliding/*_sliding_audio.npy` & `_sliding_tactile.npy` (generated via Phase 2.3 `SlidingPreprocessor`, ensuring exact compatibility with `best_sliding_decoder.pt`; also supports raw `.mat` fallback with `dft321_fusion` and priority keys `accelDFT > accelDFTSteelTooltip > accelTap ...` and `sound > soundSteelTooltip ...`). Up to 3 representative images are evenly sampled per recording trial (matching `trial_id` when available).
4. **Deterministic Material-Level Split (`dataset_184/processed_image_haptic/manifest.json`):**
   * **Total Materials Matched:** `184`
   * **Total Pairs:** `2,760` (`target_sr = 16000`, `audio_samples = 16000`, `tactile_samples = 4800`)
   * **Splits:** **`train`: `2,208`** (80%) | **`val`: `184`** (~7%, 1 per material where small) | **`test`: `368`** (~13%, 2 per material; `C1=176, C6=56, C2=48, C3=36, C7=24, C8=12, C4=8, C5=8`).

### 5.3 Dataset Pipeline & Co-Augmentation (`src/data/image_haptic_dataset.py`)
* **Image Transforms (`get_image_transforms`):**
  * *Train:* `Resize(256)` $\to$ `RandomCrop(224)` $\to$ `RandomHorizontalFlip(0.5)` $\to$ `RandomVerticalFlip(0.5)` $\to$ `ColorJitter(brightness=0.08, contrast=0.08)` $\to$ ImageNet normalization ($\mu=[0.485,0.456,0.406], \sigma=[0.229,0.224,0.225]$).
  * *Val / Test:* `Resize(224)` $\to$ ImageNet normalization.
* **Waveform & Audio Loading:**
  * Tactile `[1, 4800]` (0.3s @ 16 kHz, unit-RMS); Audio `[1, 16000]` (1.0s @ 16 kHz, zero-mean, peak-normalized to $[-1, 1]$ per window).
  * *Train Co-Augmentation:* Synchronized polarity flip ($p=0.5$ to both audio and tactile) + small amplitude jitter $\mathcal{U}(0.95, 1.05)$ clamped to $[-5.0, 5.0]$.

### 5.4 Dual-Stream Neural Architecture (`image_encoder.py` & `image_to_haptic.py`)
1. **Visual Encoder (`ImageToLatentEncoder`, `src/models/image_encoder.py`):**
   * Supports `resnet50` (`C3=1024, C4=2048`) or **`resnet18` (`C3=256, C4=512`, used in active trained checkpoint `best_image_to_haptic.pt`)**.
   * Freezes early generic edge stages (`stem`, `layer1`, `layer2`) when `freeze_early_backbone=True`; fine-tunes `layer3` (`[B, 256, 14, 14]`, micro-grain) and `layer4` (`[B, 512, 7, 7]`, macro-structure).
   * Upsamples `layer4` bilinearly to `14x14` and concatenates with `layer3` $\to$ `[B, 768, 14, 14]` (for ResNet-18). Also builds an optional 256-dim `global_proj` embedding.
2. **Spatial-to-Temporal Bridge (`ScanlineTemporalProjector`):**
   * **Boustrophedon Snake-Scan (`_snake_flatten`):** Flattens the $14 \times 14$ grid into `[B, C, 196]` by reversing alternate rows (`r % 2 == 1`) so an imaginary virtual probe sweeps continuously across adjacent spatial patches without row-end teleportation discontinuities.
   * `Conv1d(768 -> 128, k=1)` + `BatchNorm1d` + `LeakyReLU(0.2)`, linearly interpolated to **`75` temporal frames** (`[B, 128, 75]`).
   * Adds learnable `pos_embedding` (`[1, 128, 75]`), applies `LayerNorm` + **4-head `MultiheadAttention`** (`batch_first=True`, `dropout=0.1`) to capture periodic texture spacing, then refines with residual `Conv1d(k=5) -> Conv1d(k=3)`.
3. **Frozen Audio Encoder (`FrozenAudioEncoder`, `src/models/encodec_wrapper.py`):**
   * Resamples `16 kHz -> 24 kHz`, extracts continuous EnCodec embeddings (`target_bandwidth=1.5` config, bypassing quantizer) of exact shape **`[B, 128, 75]`**.
4. **Adaptive Cross-Modal Fusion (`MultimodalLatentFusion`, `src/models/image_to_haptic.py`):**
   * Concatenates aligned `[a, v]` along channels (`[B, 256, min_len]`), computes elementwise sigmoid channel-temporal gate $\alpha \in (0, 1)^{B \times 128 \times 75}$ (`Conv1d(256->128) -> BN -> GELU -> Conv1d -> Sigmoid`).
   * Blends: $\text{fused} = \alpha \odot a + (1 - \alpha) \odot v$, followed by residual refinement: $\text{out} = \text{fused} + 0.2 \cdot \text{refine}(\text{fused})$.
   * Forward pass seamlessly handles **Multimodal** (both `images` & `audio`), **Image-Only** (`audio=None`), or **Audio-Only** (`images=None`).
5. **Warm-Started Tactile Decoder (`build_decoder` -> `SlidingSEANetDecoder`):**
   * Instantiates `SlidingSEANetDecoder(latent_dim=128, hidden_dim=256, target_length=4800, num_tactile_bands=40, output_dim=1)`.
   * `load_pretrained_sliding_decoder("checkpoints/best_sliding_decoder.pt")` loads **193 / 193 compatible parameter tensors** before multimodal training begins.
   * Note on Phase 1 bottleneck: During `decoder(latent, audio=audio)`, `SlidingSEANetDecoder` internally slices `latents[:, :, :23]` to match the aligned `0.3s` audio segment and still uses raw `audio` directly in its 64-bin STFT conditioner, coherent filterbank excitation, and `env_fusion` gate; thus vision currently injects priors through the fused `[B, 128, 75]` latent sequence rather than directly conditioning `band_gain_predictor`.

### 5.5 Composite Loss Function (`src/models/losses.py`)
`HapticTextureLoss` is phase-invariant (critical so static visual texture crops do not suffer phase-cancellation collapse):
$$\mathcal{L}_{\text{total}} = 1.0\,\mathcal{L}_{\text{MR-STFT}} + 0.8\,\mathcal{L}_{\text{Bio}} + 0.5\,\mathcal{L}_{\text{Env}} + 0.2\,\mathcal{L}_{\text{L1}}$$
* **`MultiResolutionSTFTLoss`:** Spectral convergence + Log-STFT Magnitude L1 averaged over FFT sizes `(256, 512, 1024, 2048)` with 25% hops.
* **`BiomimeticMechanoreceptorLoss`:** Weighted Log-rFFT ($N_{\text{fft}} = 2048$) L1: **Meissner `10–100 Hz` (`w=1.5`)**, **Pacinian `100–500 Hz` (`w=2.5`)**, **Upper tactile `500–800 Hz` (`w=1.0`)**, **Sub-10 Hz & >800 Hz suppression (`w=0.2`)**.
* **`L_RMS_Envelope`:** 10 ms (`160`-sample) moving RMS envelope L1 + global mean envelope L1.
* **`L_Time_L1`:** Mild time-domain amplitude regularization.

### 5.6 Training Protocol & Verification (`train_image_to_haptic.py`, `test_image_pipeline.py`)
* `scripts/test_image_pipeline.py`: Verified end-to-end tensor flow (`[2,3,224,224]` + `[2,1,16000]` -> `[2,128,75]` -> `[2,1,4800]`), image-only mode, warm-start compatibility, and backward gradient flow.
* **Training Hyperparameters (`scripts/train_image_to_haptic.py`):**
  * Mode: `multimodal` (`--backbone resnet18`, batch size `16`, gradient clipping `2.0`, `AdamW` with `weight_decay=1e-4`, `CosineAnnealingLR` to `1e-6`).
  * **Differential Learning Rates:** `2e-5` for ResNet `layer3`/`layer4`; `2e-4` for `ScanlineTemporalProjector`, `MultimodalLatentFusion`, and `SlidingSEANetDecoder`.
  * **Convergence:** Trained with early stopping; best validation checkpoint saved at **Epoch 7** (`checkpoints/best_image_to_haptic.pt` and `checkpoints/best_image_decoder.pt`) with exact validation metrics:
    * `loss_total = 2.5353` | `loss_stft = 1.9571` | `loss_bio = 0.2892` | `loss_env = 0.2770` | `loss_l1 = 1.0417`.

### 5.7 Inference & Actuator Export (`scripts/infer_image_to_haptic.py`)
* Exports two physical deployment formats + visual diagnostics (verified on `C1_S1_M1_I1_1` in `outputs/image_to_haptic/`):
  1. `*_16000hz_16bit.wav`: Zero-mean, `0.98` peak-normalized 16-bit signed PCM WAV @ `16 kHz` (laboratory DAQ / voice-coil actuators).
  2. `*_8khz_8bit_quest.wav`: Resampled to `8 kHz`, unsigned 8-bit PCM (`[0, 255]`) WAV formatted for Meta Quest Touch controller buffered haptics.
  3. `*_analysis.png`: 3-panel plot showing `224x224` surface image, 1D acceleration waveform (`16 kHz`), and `0–1000 Hz` tactile spectrogram.

---

## 6. Quantitative Results & Cross-Modal Analysis

### 6.1 Controlled-Sliding (Audio-Only) vs. Multimodal Visual-to-Tactile ($N = 368$ Test)
Evaluated via `scripts/evaluate_visual_to_tactile.py` (`checkpoint: best_image_to_haptic.pt`, `mode: multimodal`, `split: test`, `368` test samples) compared against `evaluation_results_sliding/evaluation_report.json` (`best_sliding_decoder.pt`, Phase 2.3, `N = 200` samples):

| Metric | Controlled-Sliding (Audio-Only, $N=200$) | Multimodal (Image + Audio, $N=368$) | Ideal / Direction | Observed Mean $\pm$ Std (Median) [Visual] |
| :--- | :---: | :---: | :---: | :--- |
| **Peak Amplitude Ratio** | $1.0997$ | **$0.9716$** *(Better)* | $\to 1.0$ | $0.9716 \pm 0.2292$ (med $0.9330$) |
| **RMSE** | $1.3635$ | **$1.3260$** *(Better)* | $\downarrow$ Lower | $1.3260 \pm 0.0477$ (med $1.3275$) |
| **SNR (dB)** | $-2.7072$ | **$-2.4489$** *(Better)* | $\uparrow$ Higher | $-2.4489 \pm 0.3134$ (med $-2.4607$) |
| **Tactile Band LSD (dB, 30–800 Hz)** | $3.1687$ | $3.3483$ *(+$0.18\text{ dB}$)* | $\downarrow$ Lower | $3.3483 \pm 0.9355$ (med $3.1110$) |
| **Log Spectral Distance (Full, dB)** | $3.5863$ | $3.9698$ *(+$0.38\text{ dB}$)* | $\downarrow$ Lower | $3.9698 \pm 1.4913$ (med $3.7862$) |
| **Spectral Convergence** | $0.6796$ | $0.7109$ | $\downarrow$ Lower | $0.7109 \pm 0.1215$ (med $0.6938$) |
| **PSD Cosine Similarity** | $0.7348$ | $0.6900$ | $\uparrow$ Higher | $0.6900 \pm 0.1426$ (med $0.7336$) |
| **Spectral Centroid Delta (Hz)** | $65.9553$ | $74.8387$ *(+$8.88\text{ Hz}$)* | $\downarrow$ Lower | $74.8387 \pm 65.8124$ (med $56.6810$) |
| **Envelope Corr (`win=64`)** | $0.3647$ | $0.3402$ | $\uparrow$ Higher | $0.3402 \pm 0.1044$ (med $0.3410$) |
| **Envelope Corr (`win=256`)** | $0.5326$ | $0.4798$ | $\uparrow$ Higher | $0.4798 \pm 0.1755$ (med $0.5015$) |
| **Envelope Corr (`win=1024`)** | $0.6340$ | $0.6212$ | $\uparrow$ Higher | $0.6212 \pm 0.2698$ (med $0.6901$) |
| **RMS Ratio** | $0.9727$ | $0.9101$ | $\to 1.0$ | $0.9101 \pm 0.0256$ (med $0.9125$) |
| **Perceptual SPQI-Lite** | $3.5414$ | $3.9641$ | $\downarrow$ Lower | $3.9641 \pm 0.8786$ (med $3.8056$) |
| **Pearson Correlation (PCC)** | $0.0386$ | $0.0373$ | $\uparrow$ Higher | $0.0373 \pm 0.0573$ (med $0.0344$) |
| **Tactile Band Energy Ratio** | $0.9089$ | $0.8590$ | $\to 1.0$ | $0.8590 \pm 0.0831$ (med $0.8560$) |
| **Spectral Flatness Delta** | $1.22 \times 10^{-4}$ | **$1.78 \times 10^{-5}$** *(Better)* | $\downarrow$ Lower | $1.78\times 10^{-5} \pm 1.33\times 10^{-4}$ |
| **Frequency-Weighted MSE** | $5.63 \times 10^{-8}$ | $5.93 \times 10^{-8}$ | $\downarrow$ Lower | $5.93\times 10^{-8} \pm 6.97\times 10^{-8}$ |

### 6.2 Per-Class Performance Breakdown (`evaluation_results_visual/evaluation_report.json`)
| Class | Count | RMSE | Peak Ratio | RMS Ratio | EnvCorr 64 / 256 / 1024 | Tactile LSD (dB) | Spectral Conv. | PSD CosSim | Centroid $\Delta$ (Hz) | SPQI-Lite | Tactile Energy Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C1 (Wood)** | 176 | 1.3342 | 0.9308 | **0.9156** | 0.343 / 0.453 / 0.616 | 3.2301 | 0.7139 | 0.6923 | 68.64 | 3.8886 | **0.8803** |
| **C2 (Paper/Fabric)** | 48 | **1.3050** | **1.0165** | 0.8908 | 0.361 / 0.524 / 0.659 | 3.6840 | 0.7421 | 0.6549 | 97.79 | 4.2979 | 0.8277 |
| **C3 (Polymers/Rubber)** | 36 | 1.3201 | 0.9383 | 0.9100 | 0.290 / 0.502 / 0.583 | 3.7262 | 0.7625 | 0.6139 | 108.89 | 3.9411 | 0.8675 |
| **C4 (Ceramics)** | 8 | 1.3116 | 0.9479 | 0.9114 | 0.362 / **0.602** / 0.760 | 3.1325 | **0.6217** | **0.7879** | 32.81 | 3.7252 | 0.8067 |
| **C5 (Glasses)** | 8 | 1.3418 | 0.9317 | 0.9010 | 0.285 / 0.526 / **0.868** | **2.9383** | 0.6345 | 0.7746 | **28.43** | **3.4820** | 0.8108 |
| **C6 (Stones)** | 56 | 1.3239 | 0.9511 | 0.9108 | 0.328 / 0.457 / 0.516 | 3.1817 | 0.6609 | 0.7447 | 59.23 | 3.9958 | 0.8415 |
| **C7 (Metals)** | 24 | 1.3255 | 1.1446 | **0.9160** | 0.351 / 0.498 / 0.713 | 3.6130 | 0.7560 | 0.6304 | 92.65 | 3.9367 | 0.8477 |
| **C8 (Composites)** | 12 | 1.3191 | 1.2823 | 0.8976 | **0.423** / 0.592 / 0.714 | 3.2719 | 0.6406 | 0.7680 | 68.02 | 4.1949 | 0.8170 |

### 6.3 Cross-Interaction Milestone Summary (`tap` vs. `sliding` vs. `visual-to-tactile`)
| Interaction Task & Branch | Modality & Target | Evaluation Size | Key Strengths & Headline Numbers |
| :--- | :--- | :---: | :--- |
| **`controlled-tap`** (Baseline `93f5141`) | Audio $\to$ `accelTap` (`1.0 s @ 16 kHz`) | $N = 186$ | `EnvCorr(1024)=0.971`, `Tactile LSD=3.45 dB`, `PCC=0.233`, `Peak Ratio=1.169` |
| **`controlled-tap`** (Pub-Grade `0f48b93`) | Audio $\to$ `accelTap` (`1.0 s @ 16 kHz`) | $N = 186$ | `PCC(aligned)=0.648` (**0.82–0.88 on 6/8 classes**), `SNR=+3.20 dB`, `Env r=0.861`, `Crest Err=0.84 dB`, `Peak Err=7.13%` |
| **`controlled-sliding`** (Phase 2.3 `2f05b7f`) | Audio $\to$ `accelDFT` (`0.3 s @ 16 kHz`) | $N = 200$ | `Tactile LSD=3.17 dB`, `PSD CosSim=0.735`, `Centroid Delta=65.96 Hz`, `Peak Ratio=1.100`, `RMS Ratio=0.973` |
| **`controlled-sliding`** (Phase 2.4 `2bb1641`) | Audio $\to$ `accelDFT` (`0.3 s @ 16 kHz`) | $N = 200$ | `Tactile LSD=3.07 dB` (med `2.83`), `PSD CosSim=0.757` (med `0.785`), `Peak Ratio=1.036` (med `1.011`), `RMS Ratio=0.990` |
| **`visual-to-tactile`** (Phase 1 `821c975`) | **Image + Audio** $\to$ `accelDFT` (`0.3 s`, 184 mats) | **$N = 368$** | **`Peak Ratio=0.9716`** (fixes overshoot), **`RMSE=1.3260`** (`-2.8%`), **`SNR=-2.45 dB`**, `Tactile LSD=3.35 dB`; Ceramics `SC=0.622`, Glasses `LSD=2.94 dB` |

*(Note: Tap waveforms have impulsive energy with deterministic decay where aligned PCC reaches ~0.65–0.88; continuous sliding waveforms are quasi-stationary stochastic textures where spectral/PSD and envelope correlations are the primary physical fidelity indicators.)*

### 6.4 Diagnostic Interpretation of Visual Conditioning Effects
1. **Amplitude Regularization & Peak Overshoot Removal:** The audio-only baseline inflated transient peaks (`Peak Ratio = 1.0997`) due to reverberant acoustic spikes. Visual priors calibrated `Peak Ratio` down to **`0.9716`** (within 2.8% of ideal `1.0`), cut **RMSE from `1.3635` to `1.3260`**, improved **SNR from `-2.71 dB` to `-2.45 dB`**, and improved `C2 (Paper/Fabric)` peak ratio to **`1.0165`** (with lowest class RMSE `1.3050`).
2. **Standout Texture-Rich Material Synergy:** On **C4 (Ceramics)** (`SC = 0.6217`, `PSD CosSim = 0.7879`, `Centroid Delta = 32.81 Hz`) and **C5 (Glasses)** (`Tactile LSD = 2.938 dB`, `EnvCorr1024 = 0.8677`, `Centroid Delta = 28.43 Hz`), visual cues **outperformed** the global audio-only baseline because visual surface porosity/relief disambiguated quiet/smooth acoustics.
3. **Why Global Spectral Distance Increased Slightly (`+0.18 dB` Tactile LSD):**
   * Visual embeddings currently fuse only at the latent bottleneck `[B, 128, 75]` (before `SlidingSEANetDecoder` slices `[:23]` frames), while `band_gain_predictor` still relies primarily on raw acoustic STFT (`ac_spec`).
   * On **C7 (Metals)** (`Peak Ratio = 1.145`) and **C8 (Composites)** (`Peak Ratio = 1.282`), specular metallic surfaces or anisotropic weaves lack simple visual roughness correlation with lateral tool-tip acoustic ringing.
   * **C1 (Wood)** accounts for `176 / 368` (`47.8%`) test samples; macro wood grain orientation relative to arbitrary scanlines adds variance in global metrics while keeping tactile-band energy ratio highest at **`88.03%`**.

---

## 7. Repository File Map & Script Reference (`visual-to-tactile` Branch)

```text
haptics/
├── checkpoints/
│   ├── best_image_to_haptic.pt          # Best Multimodal ResNet-18 checkpoint (Epoch 7, gitignored 149 MB)
│   ├── best_image_decoder.pt            # Extracted decoder state_dict (8.7 MB)
│   └── best_sliding_decoder.pt          # Warm-start Phase 2.3 baseline decoder (Epoch 147, 24.5 MB)
├── context/
│   ├── visual-to-tactile/Phase 1.md     # Original Phase 1 implementation blueprint
│   ├── phase_2_2_sliding_overhaul_plan_and_context.md
│   ├── phase_2_3.md
│   ├── btp_project_context_status_report.md
│   └── LMT Haptic Texture Database.pdf / Sound2Hap.pdf
├── dataset_184/                         # Gitignored 184-material multimodal data & processed_image_haptic/manifest.json
├── evaluation_results_sliding/          # Phase 2.3 controlled-sliding baseline evaluation (N=200)
├── evaluation_results_visual/           # Multimodal evaluation outputs (N=368)
│   ├── evaluation_report.json
│   ├── evaluation_aggregate_psd.png
│   └── evaluation_qualitative_samples.png
├── outputs/image_to_haptic/             # Exported 16-bit/16kHz WAV, 8-bit/8kHz Quest WAV, 3-panel plot
├── src/
│   ├── data/
│   │   ├── preprocess_image_haptic.py   # [Visual] LMTImageHapticPreprocessor, canonicalize_material_id, dft321_fusion
│   │   ├── image_haptic_dataset.py      # [Visual] ImageToHapticDataset & train/val/test DataLoaders
│   │   ├── preprocess_sliding.py        # [Phase 2.3 Sliding] Dual-band aligned preprocessor
│   │   ├── dataset_sliding.py           # [Phase 2.3 Sliding] Stratified audio-only sliding DataLoader
│   │   ├── preprocess.py & dataset.py   # Legacy base modules
│   ├── models/
│   │   ├── image_encoder.py             # [Visual] ImageToLatentEncoder (ResNet) + ScanlineTemporalProjector
│   │   ├── image_to_haptic.py           # [Visual] ImageToHapticModel & MultimodalLatentFusion
│   │   ├── losses.py                    # [Visual] HapticTextureLoss (MR-STFT + Meissner/Pacinian + Env + L1)
│   │   ├── decoder_sliding.py           # [Phase 2.3 Sliding] SlidingSEANetDecoder (40-band filterbank)
│   │   ├── loss_sliding.py              # [Phase 2.3 Sliding] SlidingTextureLoss
│   │   ├── encodec_wrapper.py           # Frozen 24 kHz EnCodec wrapper
│   │   └── decoder.py / loss.py         # Legacy base modules
│   ├── evaluation/metrics.py            # Time, Welch PSD, SPQI-Lite evaluation suite
│   └── utils/dft321.py                  # Python DFT321 3D->1D accelerometer fusion
└── scripts/
    ├── run_image_preprocessing.py       # Build dataset_184/processed_image_haptic/manifest.json
    ├── test_image_pipeline.py           # Tensor shape, warm-start, and gradient verification
    ├── train_image_to_haptic.py         # Multimodal / image-only training loop
    ├── evaluate_visual_to_tactile.py    # Test-set metrics + Controlled-Sliding comparison + plots
    ├── infer_image_to_haptic.py         # Inference + Meta Quest 8-bit & 16-bit WAV exporter
    └── *_sliding.py / evaluate.py / train.py / inference.py
```

---

## 8. Known Gaps, Architectural Notes & Phase 2 Roadmap

1. **Pure Image-Only Ablation (`--mode image_only`):**
   * The codebase already supports `--mode image_only` in both `train_image_to_haptic.py` and `evaluate_visual_to_tactile.py`, as well as `audio=None` inference, **but Phase 1 has only been trained and evaluated in `multimodal` mode**. Running an `image_only` training + evaluation pass is essential for the complete 3-way ablation table (**Audio-Only** vs. **Image-Only** vs. **Image + Audio**).
2. **Direct Visual Conditioning Inside Filterbank Gains (FiLM):**
   * Currently `ImageToLatentEncoder.forward(..., return_global=True)` produces a `[B, 256]` global material embedding that is not yet wired into `SlidingSEANetDecoder.band_gain_predictor`. Feeding visual global + spectral cues directly into `band_gain_predictor` via FiLM is a direct path to lowering global LSD below the `3.17 dB` audio baseline.
3. **Syncing Phase 2.4 Sliding Upgrades into `visual-to-tactile`:**
   * `controlled-sliding` Phase 2.4 (`2bb1641`) solved fine `4–16 ms` envelope loss, removed local-RMS carrier whitening, removed the `+0.05` band gain floor, and added a post-limiter 12th-order zero-phase bandpass (`30–800 Hz`). Porting Phase 2.4's `SlidingSEANetDecoder` (or merging carefully) and evaluating against Phase 2.4 checkpoints would directly benefit multimodal fine-envelope tracking and spectral tilt.
4. **Multi-View Photometric Stereo & Stronger Vision Backbones:**
   * TexTUM provides 4 lighting angles + 6 rotation orientations per surface; encoding photometric pairs/normal cues and benchmarking self-supervised backbones (**DINOv2** / **CLIP** / **ResNet-50**) can improve surface micro-roughness extraction, especially on specular Metals (`C7`) and anisotropic Composites (`C8`).
5. **Uncontrolled Sliding Integration:**
   * Once freehand human exploratory sliding (`uncontrolled`) models are finalized externally, integrating visual surface invariance may help disambiguate variable human hand speeds $v(t)$.
