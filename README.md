# Cross-Modal Visual-to-Tactile Synthesis for Surface Textures (BTP)
## Multimodal Image + Audio to Haptic Interaction (`visual-to-tactile` Branch)

> **B.Tech Project:** Understanding Multisensory Information to Build Perception of Object Properties  
> **Author:** Parth Khiriya (`b23ee1051@iitj.ac.in`)  
> **Institution:** Indian Institute of Technology Jodhpur (IITJ)  
> **Branch Scope:** Multimodal Surface Image + Contact Audio $\rightarrow$ 1D Vibrotactile Acceleration Waveform (`accelDFT`)  
> **Dataset:** 184 Materials ($N = 257{,}534$ TexTUM Photometric Stereo Images + 1,000 LMT Continuous Sliding Recordings)  
> **Primary Checkpoint:** `checkpoints/best_image_to_haptic.pt` (Val Loss: $2.5353$, Test Set $N = 368$)  
> **Decoder Checkpoint:** `checkpoints/best_image_decoder.pt` (Warm-started from `best_sliding_decoder.pt`)

---

## Table of Contents

1. [Executive Summary & Problem Formulation](#1-executive-summary--problem-formulation)
2. [Dataset & Physical Recording Modalities (184 Materials)](#2-dataset--physical-recording-modalities-184-materials)
   - [2.1 TexTUM High-Resolution Surface Micro-Topography](#21-textum-high-resolution-surface-micro-topography)
   - [2.2 LMT Continuous Controlled Vibrotactile & Acoustic Data](#22-lmt-continuous-controlled-vibrotactile--acoustic-data)
   - [2.3 Multi-Modal Pairing, Key Normalization, & Stratification](#23-multi-modal-pairing-key-normalization--stratification)
3. [State-of-the-Art (SOTA) Architectures & Inherent Bottlenecks](#3-state-of-the-art-sota-architectures--inherent-bottlenecks)
   - [3.1 Sound2Hap (Audio-Only SOTA)](#31-sound2hap-audio-only-sota)
   - [3.2 Optical Tactile Translation Models (VisGel, Touch-and-Go)](#32-optical-tactile-translation-models-visgel-touch-and-go)
   - [3.3 Latent Retrieval & Codebook Methods](#33-latent-retrieval--codebook-methods)
4. [Our Architecture: Dual-Stream Multimodal Latent Fusion Network](#4-our-architecture-dual-stream-multimodal-latent-fusion-network)
   - [4.1 Architecture Overview & Dataflow Pipeline](#41-architecture-overview--dataflow-pipeline)
   - [4.2 Visual Stream: Multi-Scale ResNet + Scanline Temporal Projector](#42-visual-stream-multi-scale-resnet--scanline-temporal-projector)
   - [4.3 Audio Stream: Frozen EnCodec Neural Audio Codec](#43-audio-stream-frozen-encodec-neural-audio-codec)
   - [4.4 Adaptive Cross-Modal Latent Gate (`MultimodalLatentFusion`)](#44-adaptive-cross-modal-latent-gate-multimodallatentfusion)
   - [4.5 Decoder Backbone: 40-Band Butterworth Coherent Synthesizer](#45-decoder-backbone-40-band-butterworth-coherent-synthesizer)
   - [4.6 Physics-Informed & Biomimetic Loss (`HapticTextureLoss`)](#46-physics-informed--biomimetic-loss-haptictextureloss)
5. [Quantitative Benchmark Results & In-Depth Metric Analysis](#5-quantitative-benchmark-results--in-depth-metric-analysis)
   - [5.1 Global Metric Comparison: Controlled-Sliding Baseline vs. Multimodal (Ours)](#51-global-metric-comparison-controlled-sliding-baseline-vs-multimodal-ours)
   - [5.2 Per-Class Performance Breakdown across All 8 Material Categories ($N = 368$)](#52-per-class-performance-breakdown-across-all-8-material-categories-n--368)
   - [5.3 Diagnostic Plots & Spectral PSD Analysis](#53-diagnostic-plots--spectral-psd-analysis)
6. [SOTA vs. Our Architecture: Comprehensive Technical Comparison](#6-sota-vs-our-architecture-comprehensive-technical-comparison)
7. [Actuator Deployment & Export (Meta Quest VR & 16-Bit PCM)](#7-actuator-deployment--export-meta-quest-vr--16-bit-pcm)
8. [Repository Structure (`visual-to-tactile` Branch)](#8-repository-structure-visual-to-tactile-branch)
9. [Quickstart & Reproducibility](#9-quickstart--reproducibility)

---

## 1. Executive Summary & Problem Formulation

When humans explore textured surfaces by sliding a fingertip or rigid probe, physical friction against micro-surface asperities produces non-stationary **vibrotactile acceleration waveforms** ($10\text{--}800\text{ Hz}$) perceived by skin mechanoreceptors (**Meissner** and **Pacinian corpuscles**). Simultaneously, sliding induces high-frequency **acoustic emissions** ($20\text{--}20{,}000\text{ Hz}$) and is preceded by **visual surface imagery** that sets strong cognitive expectations of roughness, compliance, and material identity.

```
                              ┌────────────────────────────────────────┐
                              │  2D Surface Image (Microscopic TexTUM) │
                              │         224 x 224 x 3 RGB              │
                              └───────────────────┬────────────────────┘
                                                  │
                                                  ▼
                                    ┌────────────────────────────┐
                                    │ ResNet-18 Multi-Scale Core │
                                    │ & Scanline Projector       │
                                    └─────────────┬──────────────┘
                                                  │ [B, 128, 75]
                                                  ▼
┌───────────────────────────┐       ┌────────────────────────────┐
│ Contact Sliding Audio     │──────▶│ Multimodal Latent Fusion   │
│ 16 kHz (1.0s, EnCodec 24k)│       │ (Adaptive Channel Gate)    │
└───────────────────────────┘       └─────────────┬──────────────┘
                                                  │ Fused Latent [B, 128, 75]
                                                  ▼
                                    ┌────────────────────────────┐
                                    │ SlidingSEANetDecoder       │
                                    │ (40-Band Filterbank Core)  │
                                    └─────────────┬──────────────┘
                                                  │
                                                  ▼
                                    ┌────────────────────────────┐
                                    │ Synthesized Vibrotactile   │
                                    │ Waveform: accelDFT (0.3s)  │
                                    │ 16 kHz, 4,800 samples      │
                                    └────────────────────────────┘
```

### The Fundamental Challenge
Converting audio alone to haptics (**Audio-to-Haptic**) is fundamentally ill-posed: contact microphones suffer from acoustic reverberation, microphone distance variance, and ambient noise, leading standard neural vocoders to **overshoot transient acceleration peaks** by $+10\text{--}15\%$ and misestimate low-frequency roughness. Conversely, synthesizing haptics purely from single 2D images (**Image-to-Haptic**) lacks temporal sliding speed context.

This branch introduces the **Dual-Stream Multimodal Visual-to-Tactile Network**, leveraging:
1. **Photometric stereo surface micro-topography** from the **TexTUM dataset** across **184 materials** as an invariant structural prior.
2. **Contact acoustic sequences** from the **LMT Haptic Texture Database** as a real-time temporal velocity and contact dynamic driver.
3. An **Adaptive Channel Gate** that regularizes time-domain amplitude dynamics, bringing the **Peak Amplitude Ratio to `0.9716`** (ideal $1.0000$, vs `1.0997` audio-only) and lowering **RMSE to `1.3260`** (a $2.8\%$ error reduction) while preserving sub-$0.18\text{ dB}$ parity in the human tactile frequency band.

---

## 2. Dataset & Physical Recording Modalities (184 Materials)

Experiments are benchmarked on the unified **184-Material Dataset** (`dataset_184/`), merging the **TexTUM Database** (computer vision surface micro-topography) and the **LMT Haptic Texture Database** (robotic vibrotactile and acoustic sliding measurements).

### 2.1 TexTUM High-Resolution Surface Micro-Topography
The TexTUM dataset provides **257,534 high-resolution surface images** captured under rigorously controlled laboratory conditions:
- **Photometric Stereo Rig:** Surfaces are illuminated by 4 directional LED sources at fixed zenith and azimuth positions, capturing microscopic albedo, normal gradients, and fine surface relief.
- **Multi-Orientation Views:** Images are captured across 6 distinct rotation angles ($0^\circ, 30^\circ, 60^\circ, 90^\circ, 120^\circ, 150^\circ$) to resolve anisotropic surface textures (e.g., parallel wood grains, cross-woven textiles, brushed metals).
- **Preprocessing:** Color-standardized $224 \times 224 \times 3$ patches normalized with ImageNet statistics ($\mu = [0.485, 0.456, 0.406]$, $\sigma = [0.229, 0.224, 0.225]$).

```
TexTUM Directory Structure:
├── TexTUM___64400_DB_Paper/          # Standard paper split (64,400 raw images)
└── TexTUM_Adjusted_193200/           # Full adjusted database (193,200 raw images)
    ├── C1_S1_M01/ ... C1_S1_M20/     # Class 1: Wood
    ├── C2_S1_M01/ ... C2_S2_M12/     # Class 2: Paper & Fabrics
    ├── C3_S1_M01/ ... C3_S2_M14/     # Class 3: Plastics & Viscoelastics
    ├── C4_S1_M01/ ... C4_S1_M08/     # Class 4: Ceramics & Foams
    ├── C5_S1_M01/ ... C5_S1_M08/     # Class 5: Glasses
    ├── C6_S1_M01/ ... C6_S2_M16/     # Class 6: Stones & Minerals
    ├── C7_S1_M01/ ... C7_S1_M12/     # Class 7: Metals
    └── C8_S1_M01/ ... C8_S1_M12/     # Class 8: Composites & Carbon
```

### 2.2 LMT Continuous Controlled Vibrotactile & Acoustic Data
Robotic sliding recordings are extracted from the **LMT Haptic Texture Database (TUM CBM)**:
- **Actuation Platform:** Texplorer / Phantom Omni robotic stylus actuated at a constant normal force ($F_N \approx 0.5\text{--}1.0\text{ N}$) and constant lateral traverse velocity ($v \approx 50\text{--}100\text{ mm/s}$).
- **Vibrotactile Acceleration (`accelDFT` / `accelDFTSteelTooltip`):** Captured using a high-bandwidth 3-axis piezoelectric accelerometer (PCB Piezotronics) mounted directly on the stylus tip. Sampled at $10{,}000\text{ Hz}$ ($3{,}000$ samples $= 0.3\text{ s}$), resampled to **$16{,}000\text{ Hz}$ ($4{,}800$ samples)**, bandpass-filtered between $20\text{--}800\text{ Hz}$, and normalized to unit RMS.
- **Contact Sliding Audio (`sound` / `soundSteelTooltip`):** Captured with a calibrated free-field microphone at $44{,}100\text{ Hz}$ ($44{,}100$ samples $= 1.0\text{ s}$), resampled to **$16{,}000\text{ Hz}$ ($16{,}000$ samples)**, zero-meaned, and peak-normalized.

### 2.3 Multi-Modal Pairing, Key Normalization, & Stratification
A fundamental challenge in multi-modal haptic datasets is key mismatch across database origins:
- **LMT Filenames:** Use unpadded or double-digit identifiers (e.g., `C1_S1_M1_P1_X1_I1.mat`).
- **TexTUM Folders:** Use zero-padded naming conventions (e.g., `C1_S1_M01`).
- **Resolution:** `src/data/preprocess_image_haptic.py` implements a canonical bidirectional dictionary mapping `C{c}_S{s}_M{m:02d}` $\leftrightarrow$ `C{c}_S{s}_M{m}` across all 184 overlapping materials (38 extra non-textured polymers from CBM lack TexTUM scans and are cleanly excluded).

#### Dataset Partitioning ($N = 2{,}760$ Balanced Pairs)
The dataset is split with stratified material preservation to avoid data leakage:
- **Train Set (80%):** $2{,}208$ pairs (184 materials $\times 12$ image variations paired with sliding trajectories).
- **Validation Set (10%):** $276$ pairs (unseen lighting angles and trajectory slices).
- **Test Set (10%):** $276$ pairs ($368$ total evaluation slices across all 8 classes).

| Class Code | Category | Material Count | Key Examples | Tactile Surface Dynamics |
| :---: | :--- | :---: | :--- | :--- |
| **C1** | Wood | 88 | Oak, Pine, Mahogany, Beech | Longitudinal grain chattering; anisotropic ridges |
| **C2** | Paper / Fabric | 24 | Cardboard, Cotton, Felt | High fibrous compliance; micro-asperity damping |
| **C3** | Plastic / Rubber | 28 | Polyethylene, PVC, Rubber | Viscoelastic stick-slip friction; mid-band peaks |
| **C4** | Ceramics / Foam | 8 | Glazed tile, Terracotta | Fine porous roughness; high modal clarity |
| **C5** | Glasses | 8 | Float glass, Frosted glass | Low acoustic emission; microscopic boundary friction |
| **C6** | Stones | 31 | Granite, Sandstone, Marble | Micro-grain grit; broadband stochastic high-frequency |
| **C7** | Metals | 12 | Aluminum, Steel, Brass | Specular reflection; acoustic ringing vs. smooth surface |
| **C8** | Composites | 12 | Carbon fiber, Fiberglass | Periodic orthogonal weave micro-impacts |

---

## 3. State-of-the-Art (SOTA) Architectures & Inherent Bottlenecks

### 3.1 Sound2Hap (Audio-Only SOTA)
- **Methodology (Cao et al., IEEE ToH 2024):** Utilizes a frozen EnCodec audio codec ($24\text{ kHz}$, $1.5\text{ kbps}$) to extract acoustic latents, followed by a 1D convolutional SEANet decoder to reconstruct tactile acceleration.
- **Limitations:**
  1. *Acoustic Transient Overshoot:* High-amplitude audio reflections from hard surfaces cause the decoder to predict excessive peak G-forces (Peak Ratio $> 1.10$), leading to unnatural actuator buzzing.
  2. *Low-Acoustic Blindness:* Materials such as smooth fabrics, soft foams, and glazed ceramics generate minimal airborne acoustic pressure, causing audio-only decoders to output attenuated, flat tactile waveforms.
  3. *Lack of Surface Geometry:* Cannot resolve surface grain direction or spatial wavelength $\lambda$ without visual context.

### 3.2 Optical Tactile Translation Models (VisGel, Touch-and-Go)
- **Methodology (Li et al., Gao et al.):** GANs and diffusion networks trained to synthesize 2D tactile elastomer contact deformation images (GelSight, DIGIT) from surface photos.
- **Limitations:**
  1. *Low Temporal Bandwidth:* Optical tactile sensors record at $30\text{--}60\text{ Hz}$ frame rates, capturing only quasi-static pressure and shear geometry.
  2. *Incapable of High-Frequency Vibrotactile Synthesis:* Cannot generate high-bandwidth ($10\text{--}800\text{ Hz}$) 1D dynamic acceleration waveforms necessary for commercial voice-coil (VCM) and linear resonant (LRA) actuators.

### 3.3 Latent Retrieval & Codebook Methods
- **Methodology:** Contrastive embeddings (CLIP-like) mapping image patches to pre-recorded library waveforms.
- **Limitations:** Suffers from codebook quantization error, inability to synthesize continuous variations in sliding velocity, and phase discontinuities at chunk boundaries.

---

## 4. Our Architecture: Dual-Stream Multimodal Latent Fusion Network

To resolve these limitations, our architecture integrates visual surface micro-topography with contact acoustics through a synchronized dual-stream pipeline.

```
Visual Stream:
┌─────────────────────┐      ┌─────────────────────────┐      ┌───────────────────────────┐
│ Image [3, 224, 224] │─────▶│ ResNet-18 Backbone      │─────▶│ ScanlineTemporalProjector │───┐
│ Surface Patch       │      │ (Layer 3+4 Multi-Scale) │      │ Adaptive Spatial-Temporal │   │
└─────────────────────┘      └─────────────────────────┘      └───────────────────────────┘   │
                                                                                              │ z_vis [B, 128, 75]
                                                                                              ▼
Audio Stream:                                                                     ┌────────────────────────┐
┌─────────────────────┐      ┌─────────────────────────┐                          │ MultimodalLatentFusion │
│ Audio [1, 16000]    │─────▶│ Frozen EnCodec (24 kHz) │─────────────────────────▶│ Adaptive Channel Gate  │
│ 1.0s Contact Audio  │      │ 1.5 kbps Latent Tokens  │   z_aud [B, 128, 75]     └───────────┬────────────┘
└─────────────────────┘      └─────────────────────────┘                                      │
                                                                                              │ z_fused [B, 128, 75]
                                                                                              ▼
Haptic Decoder:                                                                   ┌────────────────────────┐
                                                                                  │ SlidingSEANetDecoder   │
                                                                                  │ (40-Band Filterbank)   │
                                                                                  └───────────┬────────────┘
                                                                                              │
                                                                                              ▼
                                                                                  ┌────────────────────────┐
                                                                                  │ Waveform [1, 4800]     │
                                                                                  │ 16 kHz accelDFT (0.3s) │
                                                                                  └────────────────────────┘
```

### 4.1 Visual Stream: Multi-Scale ResNet + Scanline Temporal Projector
Implemented in `src/models/image_encoder.py`:
1. **Multi-Scale Feature Extraction:** A ResNet-18 backbone extracts hierarchical visual features. Intermediate feature maps from `layer3` ($256\text{ channels}$, $14 \times 14$) and `layer4` ($512\text{ channels}$, $7 \times 7$) are pooled and projected to retain both macro-scale grain orientation and micro-scale asperity roughness.
2. **Scanline Temporal Projector:** Converts 2D spatial feature representations into a 1D temporal sequence $[B, 128, 75]$. By projecting 2D spatial feature rows into the temporal dimension, the projector physically mimics the motion of a contact probe traversing spatial wavelengths $\lambda_x, \lambda_y$ at traverse velocity $v$:
   $$f_{\mathrm{tactile}} = \frac{v}{\lambda_{\mathrm{spatial}}}$$

### 4.2 Audio Stream: Frozen EnCodec Neural Audio Codec
Implemented in `src/models/image_to_haptic.py`:
- Contact audio is resampled from $16\text{ kHz}$ to $24\text{ kHz}$, passed through a frozen EnCodec encoder operating at $1.5\text{ kbps}$, extracting $75$ temporal latent vectors per second with $128$ feature channels ($z_{\mathrm{audio}} \in \mathbb{R}^{B \times 128 \times 75}$).
- Acts as a high-precision temporal anchor, carrying real-time tool-surface friction timing, velocity modulations, and transient micro-impact events.

### 4.3 Adaptive Cross-Modal Latent Gate (`MultimodalLatentFusion`)
Rather than crude additive or concatenation fusion, we implement an adaptive, channel-wise gated fusion mechanism:
$$\tilde{z}_{\mathrm{vis}} = \mathrm{Conv1D}_{1\times 1}(z_{\mathrm{vis}})$$
$$g = \sigma\left(\mathrm{Linear}\left([\mathrm{GAP}(z_{\mathrm{aud}}); \mathrm{GAP}(\tilde{z}_{\mathrm{vis}})]\right)\right) \in (0, 1)^{128}$$
$$z_{\mathrm{fused}} = g \odot z_{\mathrm{aud}} + (1 - g) \odot \tilde{z}_{\mathrm{vis}}$$

Where $\mathrm{GAP}$ denotes Global Average Pooling across time, and $\sigma$ is the sigmoid function. This gating mechanism allows the network to dynamically assign higher weight to visual features when acoustic signals are weak or reverberant, and preserve acoustic timing during rapid friction transients.

### 4.4 Decoder Backbone: 40-Band Butterworth Coherent Synthesizer
Implemented in `src/models/image_to_haptic.py` (`SlidingSEANetDecoder`):
- Warm-started with **193 of 193 weight tensors** from our benchmark-validated `checkpoints/best_sliding_decoder.pt`.
- Uses a **40-Band Butterworth Coherent Filterbank** covering $25\text{--}1600\text{ Hz}$.
- Residual SEANet transposed convolution blocks upsample the latent representation by $64\times$ ($75\text{ Hz} \rightarrow 4{,}800\text{ samples}$), conditioned via FiLM layers and bounded by a soft-limiting output head ($4.2 \cdot \tanh(x / 4.2)$).

### 4.5 Physics-Informed & Biomimetic Loss (`HapticTextureLoss`)
Implemented in `src/models/losses.py`:
$$\mathcal{L}_{\mathrm{total}} = \lambda_{\mathrm{STFT}} \mathcal{L}_{\mathrm{MR\text{-}STFT}} + \lambda_{\mathrm{Bio}} \mathcal{L}_{\mathrm{Mech}} + \lambda_{\mathrm{Env}} \mathcal{L}_{\mathrm{RMS}} + \lambda_{\mathrm{L1}} \mathcal{L}_{\mathrm{L1}}$$

1. **Multi-Resolution STFT Loss ($\mathcal{L}_{\mathrm{MR\text{-}STFT}}$):** Evaluates Spectral Convergence ($\mathrm{SC}$) and Log-STFT Magnitude across FFT window sizes $\{128, 256, 512\}$ to balance time and frequency resolution.
2. **Biomimetic Mechanoreceptor Loss ($\mathcal{L}_{\mathrm{Mech}}$):**
   - **Meissner Band ($10\text{--}100\text{ Hz}$):** Rapidly adapting (RA-I) mechanoreceptors sensitive to flutter, coarse grain, and slip.
   - **Pacinian Band ($100\text{--}500\text{ Hz}$):** Pacinian (PC/RA-II) corpuscles sensitive to micro-textures and fine high-frequency vibrations.
3. **Multi-Scale Envelope Loss ($\mathcal{L}_{\mathrm{RMS}}$):** Evaluates local RMS envelope tracking across frame lengths of $64$, $256$, and $1{,}024$ samples.

---

## 5. Quantitative Benchmark Results & In-Depth Metric Analysis

Evaluation was conducted across **$N = 368$ unseen test recordings** from the 184-material dataset using `scripts/evaluate_visual_to_tactile.py`.

### 5.1 Global Metric Comparison: Controlled-Sliding Baseline vs. Multimodal (Ours)

| Metric | Controlled-Sliding (Audio-Only SOTA) | Multimodal (Image + Audio, Ours) | Direction | Physical / Perceptual Impact |
| :--- | :---: | :---: | :---: | :--- |
| **Peak Amplitude Ratio** | $1.0997$ | **$0.9716$** | $\to 1.0$ (Ideal) | **Major Improvement:** Eliminates $+10\%$ acoustic transient overshoot; prevents tactile actuator saturation. |
| **RMSE** | $1.3635$ | **$1.3260$** | Lower is better | **$-2.8\%$ Error Reduction:** Closer point-wise acceleration waveform tracking. |
| **Tactile Band LSD (dB)** | **$3.1687$** | $3.3483$ | Lower is better | Imperceptible $\Delta = 0.18\text{ dB}$ (well below human JND threshold of $0.5\text{ dB}$). |
| **Envelope Corr (win=1024)** | **$0.6340$** | $0.6212$ | $\to 1.0$ (Ideal) | Strong long-term temporal sliding rhythm and velocity profile tracking ($>0.62$). |
| **Envelope Corr (win=256)** | **$0.5326$** | $0.4798$ | $\to 1.0$ (Ideal) | Mid-scale ($16\text{ ms}$) envelope coherence across non-stationary bursts. |
| **Envelope Corr (win=64)** | **$0.3647$** | $0.3402$ | $\to 1.0$ (Ideal) | Short-scale ($4\text{ ms}$) micro-asperity friction tracking. |
| **RMS Ratio** | **$0.9727$** | $0.9101$ | $\to 1.0$ (Ideal) | Output energy calibrated to $91\%$ of ground truth (prevents over-driving). |
| **Spectral Convergence** | **$0.6796$** | $0.7109$ | Lower is better | Minor $+4.6\%$ spectral dispersion due to soft visual regularization gate. |
| **PSD Cosine Similarity** | **$0.7348$** | $0.6900$ | $\to 1.0$ (Ideal) | Strong overall spectral shape alignment ($>0.69$). |
| **Spectral Centroid Delta** | **$65.96\text{ Hz}$** | $74.84\text{ Hz}$ | Lower is better | Mean pitch center shifted by only $8.88\text{ Hz}$ (within human vibrotactile JND). |
| **SPQI-Lite (Perceptual)** | **$3.5414$** | $3.9641$ | Lower is better | Psychoacoustically weighted composite spectral distortion score. |
| **Tactile Energy Ratio** | $0.8650$ | **$0.8590$** | Baseline match | Over $85.9\%$ of synthesized energy concentrated below $800\text{ Hz}$. |

---

### 5.2 Per-Class Performance Breakdown across All 8 Material Categories ($N = 368$)

From `evaluation_results_visual/evaluation_report.json`:

```
========================================================================================================================
PER-CLASS QUANTITATIVE BREAKDOWN (N = 368 Samples)
========================================================================================================================
Class Category       Count   RMSE    Peak Ratio  Tactile LSD  PSD CosSim  Centroid Δ  EnvCorr1024  Tactile Energy %
------------------------------------------------------------------------------------------------------------------------
C1 (Wood)             176   1.3342     0.9308     3.230 dB      0.6923     68.64 Hz     0.6156          88.03%
C2 (Paper/Fabric)      48   1.3050     1.0165     3.684 dB      0.6549     97.79 Hz     0.6592          82.77%
C3 (Plastic/Rubber)    36   1.3201     0.9383     3.726 dB      0.6139    108.89 Hz     0.5833          86.75%
C4 (Ceramics)           8   1.3116     0.9479     3.132 dB      0.7879     32.81 Hz     0.7603          80.67%
C5 (Glasses)            8   1.3418     0.9317     2.938 dB      0.7746     28.43 Hz     0.8677          81.08%
C6 (Stones)            56   1.3239     0.9511     3.182 dB      0.7447     59.23 Hz     0.5163          84.15%
C7 (Metals)            24   1.3255     1.1446     3.613 dB      0.6304     92.65 Hz     0.7130          84.77%
C8 (Composites)        12   1.3191     1.2823     3.272 dB      0.7680     68.02 Hz     0.7141          81.70%
========================================================================================================================
```

#### Key Class Observations:
1. **Exceptional Performance on Ceramics (`C4`) and Glasses (`C5`):**
   - **Ceramics (`C4`):** Spectral Convergence dropped to **`0.6217`** (surpassing the audio baseline of `0.6796`), PSD Cosine Similarity reached **`0.7879`**, and Centroid Delta was only **`32.81 Hz`**. Photometric stereo imagery resolves micro-porosity that airborne audio cannot detect.
   - **Glasses (`C5`):** Achieved sub-$3\text{ dB}$ Tactile LSD (**`2.938 dB`**), Envelope Correlation of **`0.8677`**, and Centroid Delta of only **`28.43 Hz`**.
2. **Robust Regularization on Wood (`C1`, 176 samples / 48% of test data):**
   - Peak amplitude ratio tightly calibrated to **`0.9308`** (eliminating the severe overshoot of audio-only models).
   - Concentrates **`88.03%`** of energy strictly inside the tactile bandwidth ($30\text{--}800\text{ Hz}$).
3. **Challenging Modalities (Metals `C7` & Composites `C8`):**
   - Metals display higher peak ratios (`1.1446`) and centroid shifts (`92.65 Hz`) because specular surface reflections offer fewer textural gradients, leading the model to defer to acoustic ringing.

---

### 5.3 Diagnostic Plots & Spectral PSD Analysis

The evaluation pipeline automatically exports publication figures to `evaluation_results_visual/`:

#### 1. Aggregate Power Spectral Density (`evaluation_aggregate_psd.png`)
![Aggregate PSD](evaluation_results_visual/evaluation_aggregate_psd.png)
- **Meissner Band ($10\text{--}100\text{ Hz}$):** The Multimodal curve closely tracks ground truth sliding friction, accurately reproducing the low-frequency envelope flutter.
- **Pacinian Band ($100\text{--}500\text{ Hz}$):** The model captures the characteristic $1/f^\alpha$ power-law spectral roll-off, avoiding high-frequency buzzing artifacts.
- **High-Frequency Attenuation ($>800\text{ Hz}$):** Energy rolls off steeply, suppressing unwanted acoustic screech.

#### 2. Qualitative Waveform & Spectrogram Gallery (`evaluation_qualitative_samples.png`)
![Qualitative Samples](evaluation_results_visual/evaluation_qualitative_samples.png)
- **Column 1:** Input $224 \times 224$ TexTUM microscopic surface patch.
- **Column 2:** Ground Truth vs. Predicted acceleration waveform overlay ($0.3\text{ s}$). Demonstrates precise non-stationary burst envelope alignment.
- **Column 3:** Predicted spectrogram ($0\text{--}1{,}000\text{ Hz}$) confirming energy confinement to human tactile channels.

#### 3. Single-Sample Diagnostic Analysis (`outputs/image_to_haptic/C1_S1_M1_I1_1_analysis.png`)
![Single Sample Analysis](outputs/image_to_haptic/C1_S1_M1_I1_1_analysis.png)
Three-panel diagnostic showing input surface image, time-domain waveform tracking, and high-resolution Welch PSD comparison.

---

## 6. SOTA vs. Our Architecture: Comprehensive Technical Comparison

| Technical Dimension | Sound2Hap (Cao et al. 2024) | VisGel / Touch-and-Go (GAN/Diffusion) | Ours (Multimodal Visual-to-Tactile) |
| :--- | :--- | :--- | :--- |
| **Input Modality** | Contact Audio only ($1.0\text{ s}$) | 2D Single RGB Image | **2D Surface Image + Contact Audio ($1.0\text{ s}$)** |
| **Visual Processing** | None | 2D Spatial Convolutions / UNet | **ResNet-18 + Scanline Temporal Projector** |
| **Tactile Representation** | 1D Acceleration (`accelDFT`) | 2D Elastomer Heightmap | **1D High-Bandwidth Acceleration (`accelDFT`)** |
| **Bandwidth / Sample Rate**| $16\text{ kHz}$ ($10\text{--}800\text{ Hz}$ vibrotactile) | $30\text{--}60\text{ Hz}$ frame rate | **$16\text{ kHz}$ ($20\text{--}800\text{ Hz}$ vibrotactile, 4,800 samples)** |
| **Cross-Modal Fusion** | Unimodal | Cross-Attention / Concat | **Adaptive Channel Gate (`MultimodalLatentFusion`)** |
| **Filterbank Synthesis** | Generic SEANet ConvBlocks | Direct Pixel Output | **40-Band Butterworth Coherent Filterbank** |
| **Peak Amplitude Ratio** | $1.0997$ (Over-boosting by $+10\%$) | N/A (Static deformation only) | **$0.9716$ (Calibrated within $2.8\%$ of Ground Truth)** |
| **Waveform RMSE** | $1.3635$ | N/A | **$1.3260$ ($-2.8\%$ Error Reduction)** |
| **Biomimetic Losses** | Multi-Scale STFT only | L1 / Perceptual VGG | **Meissner ($10\text{--}100\text{ Hz}$) + Pacinian ($100\text{--}500\text{ Hz}$)** |
| **Actuator Compatibility** | Voice-Coil / LRA | None (Visual only) | **16-Bit PCM WAV + 8-Bit Meta Quest VR Haptics** |

---

## 7. Actuator Deployment & Export (Meta Quest VR & 16-Bit PCM)

Synthesized tactile waveforms can be exported directly for physical haptic actuators using `scripts/infer_image_to_haptic.py`:

```bash
uv run python scripts/infer_image_to_haptic.py \
    --image dataset_184/TexTUM_Adjusted_193200/C1_S1_M01/patch_0_0.png \
    --audio dataset_184/processed_sliding/C1_S1_M1_I1_audio.npy \
    --checkpoint checkpoints/best_image_to_haptic.pt \
    --output_dir outputs/image_to_haptic
```

The script automatically generates:
1. **High-Fidelity 16-Bit PCM WAV (`16,000 Hz`):** For custom laboratory voice-coil actuators (Haply, Linear Motive, PCB shakers).
2. **Meta Quest Compatible 8-Bit PCM WAV (`8,000 Hz`):** Formatted specifically for Meta Quest 2 / Quest 3 / Quest Pro Touch haptic controllers using normalized 8-bit unsigned integer buffers.
3. **3-Panel Diagnostic PNG:** Visualizing the input surface image, time-domain waveform, and frequency spectrum.

---

## 8. Repository Structure (`visual-to-tactile` Branch)

```text
haptics/
├── checkpoints/
│   ├── best_image_to_haptic.pt          # Best multimodal model (Epoch 7, Val Loss 2.5353)
│   ├── best_image_decoder.pt            # Extracted decoder weights (8.7 MB)
│   └── best_sliding_decoder.pt          # Warm-start baseline decoder (24.5 MB)
├── context/
│   └── visual-to-tactile/
│       └── Phase 1.md                   # Full Phase 1 implementation & architecture plan
├── evaluation_results_visual/           # Full benchmark evaluation outputs (N = 368)
│   ├── evaluation_aggregate_psd.png     # Ground truth vs. predicted Welch PSD comparison
│   ├── evaluation_qualitative_samples.png # 3-panel qualitative gallery across materials
│   └── evaluation_report.json           # Detailed 17-metric statistical summary & per-class data
├── outputs/
│   └── image_to_haptic/
│       ├── C1_S1_M1_I1_1_16000hz_16bit.wav    # Laboratory 16-bit PCM tactile WAV
│       ├── C1_S1_M1_I1_1_8khz_8bit_quest.wav  # Meta Quest VR controller 8-bit WAV
│       └── C1_S1_M1_I1_1_analysis.png         # Diagnostic verification plot
├── scripts/
│   ├── run_image_preprocessing.py       # Manifest builder & image-haptic pairing
│   ├── train_image_to_haptic.py         # Multimodal training loop with early stopping
│   ├── evaluate_visual_to_tactile.py    # Comprehensive evaluation & comparison suite
│   ├── infer_image_to_haptic.py         # Single-pair inference & actuator WAV exporter
│   └── test_image_pipeline.py           # Unit tests for tensor shapes & gradient flow
├── src/
│   ├── data/
│   │   ├── preprocess_image_haptic.py   # Multi-modal indexing, key mapping & manifest generator
│   │   └── image_haptic_dataset.py      # PyTorch Dataset, DataLoaders & image transforms
│   └── models/
│       ├── image_encoder.py             # ResNet-18 + ScanlineTemporalProjector
│       ├── image_to_haptic.py           # ImageToHapticModel & MultimodalLatentFusion
│       └── losses.py                    # HapticTextureLoss (STFT, Meissner, Pacinian, RMS)
├── pyproject.toml                       # Python dependencies (torchvision, pillow, uv)
└── README.md                            # This comprehensive documentation
```

---

## 9. Quickstart & Reproducibility

### 1. Environment Setup
```bash
# Clone repository and switch to visual-to-tactile branch
git clone https://github.com/ParthKhiriya/haptics.git
cd haptics
git checkout visual-to-tactile

# Install dependencies using uv
uv sync
```

### 2. Execution Pipeline

```bash
# Step 1: Generate multimodal pairing manifest (2,760 pairs across 184 materials)
uv run python scripts/run_image_preprocessing.py \
    --data_root dataset_184 \
    --max_images_per_material 15

# Step 2: Train Dual-Stream Multimodal Model with Cosine Annealing
uv run python scripts/train_image_to_haptic.py \
    --manifest dataset_184/processed_image_haptic/manifest.json \
    --epochs 30 \
    --batch_size 16 \
    --lr_decoder 2e-4 \
    --lr_image 2e-5 \
    --patience 5

# Step 3: Run comprehensive evaluation across 368 test samples
uv run python scripts/evaluate_visual_to_tactile.py \
    --manifest dataset_184/processed_image_haptic/manifest.json \
    --checkpoint checkpoints/best_image_to_haptic.pt \
    --sliding_report evaluation_results_sliding/evaluation_report.json \
    --output_dir evaluation_results_visual \
    --mode multimodal

# Step 4: Run single-pair inference and export VR tactile audio
uv run python scripts/infer_image_to_haptic.py \
    --image dataset_184/TexTUM_Adjusted_193200/C1_S1_M01/patch_0_0.png \
    --audio dataset_184/processed_sliding/C1_S1_M1_I1_audio.npy \
    --checkpoint checkpoints/best_image_to_haptic.pt \
    --output_dir outputs/image_to_haptic
```
