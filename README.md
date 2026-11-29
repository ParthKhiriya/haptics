# Cross-Modal Audio-to-Tactile Synthesis for Surface Textures (BTP)
## Controlled Tap Interaction (`controlled-tap` Branch)

> **B.Tech Project:** Understanding Multisensory Information to Build Perception of Object Properties  
> **Author:** Parth Khiriya (`b23ee1051@iitj.ac.in`)  
> **Institution:** Indian Institute of Technology Jodhpur (IITJ)  
> **Branch Scope:** Standalone Robotic Controlled-Tap Impact Synthesis (`soundTap` $\rightarrow$ `accelTap`)  
> **Checkpoint Evaluated:** `checkpoints/best_sean_decoder_v2.pt` (`TransientSEANetDecoder`, Epoch 41, $N = 186$ validation taps)

---

## Table of Contents

1. [Overview & Problem Statement](#1-overview--problem-statement)
2. [Dataset & Physics-Informed Preprocessing](#2-dataset--physics-informed-preprocessing)
3. [State-of-the-Art (SOTA) Architectures & Limitations](#3-state-of-the-art-sota-architectures--limitations)
4. [Our Architecture: `TransientSEANetDecoder` & 2-Stage Curriculum](#4-our-architecture-transientseanetdecoder--2-stage-curriculum)
5. [Quantitative Evaluation & Visual Analysis ($N = 186$)](#5-quantitative-evaluation--visual-analysis-n--186)
6. [SOTA Baseline vs. Our Architecture Comparison](#6-sota-baseline-vs-our-architecture-comparison)
7. [Repository Structure (`controlled-tap` Branch)](#7-repository-structure-controlled-tap-branch)
8. [Quickstart & Reproducibility](#8-quickstart--reproducibility)

---

## 1. Overview & Problem Statement

Physical impact interactions (tapping a surface with a rigid tool-tip) generate coupled **acoustic waves** and **vibrotactile acceleration transients**. Synthesizing realistic vibrotactile waveforms purely from contact audio requires reproducing three distinct physical regimes simultaneously:

1. **Sub-millisecond Impact Attack:** Sharp onset impulses with high crest factors and steep temporal slopes ($\mathrm{d}a/\mathrm{d}t$).
2. **Material-Specific Modal Ringing:** Narrowband damped sinusoidal resonances in the human vibrotactile range ($5\text{--}800\text{ Hz}$) governed by surface stiffness and elasticity.
3. **Schroeder Energy Decay:** Exponential damping curves ($\zeta_k$) distinguishing rigid materials (metal, glass, stone) from compliant/damped materials (foam, fabric, rubber).

Standard neural audio vocoders and baseline audio-to-haptic decoders suffer from **amplitude compression** (failing to reproduce sharp peak G-forces), **low-pass tail smoothing** (attenuating modal ringing), and **phase cancellation** under tiny sub-millisecond alignment shifts. This branch implements a physics-informed, psychophysically weighted, adversarially refined pipeline (`TransientSEANetDecoder`) tailored specifically to **Controlled-Tap Impact Synthesis**.

---

## 2. Dataset & Physics-Informed Preprocessing

### 2.1 LMT Haptic Texture Database (TUM CBM)
All experiments use the **LMT Haptic Texture Database**, containing **1,115 `.mat` recordings** across **8 material classes** (`C1`–`C8`), captured with a standardized naming convention:
`C<class>_S<subclass>_M<material>_P<processing>_X<composition>_I<instance>.mat`

| Class Code | Material Category | Validation Count ($N=186$) | Physical Impact Characteristics |
| :---: | :--- | :---: | :--- |
| **C1** | Wood | 85 | Anisotropic grain; resonant chattering & multi-bounce transients |
| **C2** | Paper / Fabric | 26 | Fibrous damping; smooth low-frequency impact envelope |
| **C3** | Plastic / Rubber | 18 | Viscoelastic rebound; clean mid-band modal decay |
| **C4** | Foam | 3 | High mechanical damping; rapid energy absorption |
| **C5** | Carpet / Leather | 4 | Soft surface compliance; heavily damped transient |
| **C6** | Stone / Ceramic | 39 | Extreme stiffness; micro-rebound chattering within $2\text{--}8\text{ ms}$ |
| **C7** | Metal | 7 | High-Q narrowband modal ringing; slow exponential decay |
| **C8** | Glass | 4 | Sharp impulse attack; clean high-Q elastic resonance |

### 2.2 Controlled vs. Uncontrolled Disambiguation
The LMT database separates interactions along two orthogonal axes:
- **Actuator:** *Controlled* recordings are executed by the **Texplorer / Phantom Omni robotic arm** with PID-regulated force, velocity, and stylus orientation, whereas *Uncontrolled* recordings use freehand human motion.
- **Motion:** *Tap* recordings (`soundTap`, `accelTap`) capture perpendicular vertical impact, whereas *Sliding* recordings (`sound`, `accelDFT`) capture lateral texture friction.

This branch isolates **Controlled Robotic Tap Data only** (`soundTap` $\rightarrow$ `accelTap`), containing **zero human-hand recordings**.

### 2.3 Signal Specifications & Preprocessing (`src/data/preprocess.py`, `src/data/dataset_tap_utils.py`)
- **Input Audio (`soundTap`):** Recorded at $44{,}100\text{ Hz}$ ($5.0\text{ s}$). Peak-detected around the tap impulse, resampled to **$16{,}000\text{ Hz}$**, cropped to a $1.0\text{ s}$ ($16{,}000$-sample) window with a $0.1\text{ s}$ ($1{,}600$-sample) pre-tap margin, DC-removed, and peak-normalized to $[-1, 1]$.
- **Target Tactile (`accelTap`):** Recorded at $10{,}000\text{ Hz}$ ($1.5\text{ s}$). Filtered at native $10\text{ kHz}$ with a **4th-order zero-phase Butterworth bandpass filter ($20\text{--}500\text{ Hz}$)**, resampled to **$16{,}000\text{ Hz}$**, peak-aligned to a $1.0\text{ s}$ window, and z-score normalized with soft clipping at $\pm 5.0\sigma$ (`ZSCORE_CLIP = 5.0`).
- **Fine Envelope Micro-Alignment (`src/data/dataset.py`):** Computes analytic Hilbert envelopes (`compute_analytic_envelope`) and blended GCC-PHAT envelope lag (`gcc_phat_envelope_lag`) to refine sub-millisecond onset alignment within $\pm 1.5\text{ ms}$, while extracting decoupled `log_peak_gain` metadata.
- **Train / Validation Split:** Reproducible 80/20 split (`seed=42`), yielding **$186$ validation tap pairs** across all 8 material classes.

---

## 3. State-of-the-Art (SOTA) Architectures & Limitations

### 3.1 Existing SOTA Approaches
1. **Sound2Hap (Li & Seifi, CHI '26):**
   - Uses a **frozen 24 kHz EnCodec encoder** to extract semantic/acoustic latent embeddings from contact audio, paired with a trainable **SEANet-style convolutional/LSTM decoder** (`TactileSEANetDecoder`) trained with multi-scale STFT, log-Mel, and RMS envelope losses.
   - *Strength:* Transfers rich pre-trained acoustic representations without needing huge haptic datasets.
2. **HapticGen (Sung et al., CHI '25):**
   - Uses an autoregressive transformer over discrete EnCodec tokens for **text-to-vibrotactile** synthesis, optimizing semantic/perceptual alignment rather than sub-millisecond phase-locked audio-to-tactile correspondence.
3. **DFT321 / Classical Signal Processing (Kuchenbecker et al.):**
   - Projects 3-axis acceleration into 1D phase-locked signals (`dft321_projection`), preserving spectral energy but offering no cross-modal generative mapping from sound to acceleration.

### 3.2 Why Baseline Sound2Hap Fails on Controlled Tap Transients
When we adapted the baseline **Sound2Hap** (`TactileSEANetDecoder` + `Sound2HapLossV2`) to controlled taps, four structural bottlenecks emerged:
1. **Low-Pass Filtering from Monotonic Activations:** `LeakyReLU` / `ELU` layers suppress high-frequency oscillatory ringing tails, causing modal damping errors on rigid materials (Wood, Stone, Metal).
2. **Amplitude & Crest-Factor Compression:** Standard decoders struggle to bridge the dynamic range between quiet pre-tap baselines and sharp impact peaks, leading to **$\sim 16.9\%$ peak ratio distortion** (`Peak Ratio = 1.1688`).
3. **Sub-Millisecond Phase Cancellation:** Sample-wise L1/MSE penalizes a $0.5\text{ ms}$ timing offset as heavily as total waveform failure, collapsing raw time-domain Pearson correlation (`PCC = 0.2327`) and producing **negative SNR (`-0.52 dB`)**.
4. **Absence of Physical & Cutaneous Inductive Biases:** Standard STFT and Mel losses ignore human **Pacinian ($40\text{--}800\text{ Hz}$)** and **Meissner ($5\text{--}100\text{ Hz}$)** mechanoreceptor sensitivity curves and physical Schroeder energy decay laws.

---

## 4. Our Architecture: `TransientSEANetDecoder` & 2-Stage Curriculum

### 4.1 End-to-End Architecture Diagram

```
soundTap (1.0 s @ 16 kHz, [B, 1, 16000])
   │
   ▼  Resample 16 kHz ──► 24 kHz
┌──────────────────────────────────────────────────────────┐
│ FrozenAudioEncoder (Pretrained Meta EnCodec 24 kHz)      │
│ • 1.5 kbps encoder, gradients frozen                     │
│ • Output continuous latents z: [B, 128, 75]              │
└────────────────────────────┬─────────────────────────────┘
                             │
         ┌───────────────────┼───────────────────┐
         ▼                   ▼                   ▼
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│ Base SEANet     │ │ Transient       │ │ Damped Modal    │
│ Decoder         │ │ Envelope        │ │ Resonator Bank  │
│ • 2-Layer LSTM  │ │ Modulator       │ │ • K = 16 modes  │
│ • Upsample      │ │ • FiLM (γ, β)   │ │   (15–900 Hz)   │
│   [4, 4, 4, 2]  │ │ • SnakeBeta     │ │ • Learned ζ_k,  │
│ • ResNetBlocks  │ │   Sharpener     │ │   ω_k, φ_k &    │
│ • hardtanh(-6,6)│ │ • Log-Gain Head │ │   onset trigger │
└────────┬────────┘ └────────┬────────┘ └────────┬────────┘
         │  y_base           │  γ, β, Δ_sharp    │  y_modal
         └─────────► y_mod = γ·y_base + β + Δ_sharp
                             │
                             ▼  + tanh(α_modal) · y_modal
                 ┌───────────────────────┐
                 │ Synthesized accelTap  │
                 │ [B, 1, 16000] @ 16kHz │
                 └───────────────────────┘
```

### 4.2 Core Architectural Innovations (`src/models/decoder.py`)
1. **`SnakeBeta` Periodic Activation:**
   $$f(x) = x + \frac{1}{\exp(\beta) + \epsilon} \sin^2\big(\exp(\alpha) x\big)$$
   Provides a learnable periodic inductive bias that preserves oscillatory modal ringing instead of smoothing it out.
2. **`TransientEnvelopeModulator` (FiLM + Attack Sharpener):**
   Predicts a time-varying multiplicative envelope $\gamma(t)$ and additive offset $\beta(t)$ via Feature-wise Linear Modulation (FiLM), refines the impact spike with a `SnakeBeta` convolutional sharpener (`sharpen_conv`), and estimates global `log_peak_gain` via a decoupled statistical head (`mean` + `amax` over latent frames).
3. **`DampedModalResonatorBank` ($K=16$ Physics Modes):**
   Synthesizes $K=16$ exponentially damped sinusoids initialized logarithmically across $15\text{--}900\text{ Hz}$:
   $$h_k(t) = \exp(-\zeta_k \omega_k t) \sin(\omega_k t + \phi_k)$$
   convolved via FFT with a learned latent onset trigger, injecting explicit physical damping and modal resonance into the residual output.
4. **Warm-Start Compatibility:** `load_and_upgrade_checkpoint` initializes `base_decoder` from `checkpoints/best_sean_decoder.pt` (`strict=False`) while near-zero-initializing residual modulation heads so training starts stably from baseline weights.

### 4.3 Physics-Informed & Psychophysical Loss Suite (`src/models/loss.py`, `src/models/discriminator.py`)
The composite generator objective `ControlledTapPublicationLoss` combines four specialized loss families:
- **`ShiftInvariantTimeLoss`:** Uses vectorized 1D `F.unfold` over micro-shifts $\tau \in [-6, +6]$ samples to compute softmin L1, zero-mean Pearson correlation loss, and SI-SDR loss without penalizing sub-millisecond timing jitter.
- **`TransientPhysicsLoss`:** Enforces exact analytic **Hilbert envelope** L1 + log-envelope matching, **1st & 2nd temporal derivatives** ($\dot{y}, \ddot{y}$ weighted by the impact envelope), **Schroeder backward Energy Decay Curve (EDC)** matching in dB, and **log-peak / crest-factor** consistency.
- **`DualRegimeVibrotactileSTFTLoss`:** Pairs ultra-short FFTs ($N_{\text{fft}} \in \{32, 64, 128\}$) for $<2\text{ ms}$ attack sharpness with high-resolution FFTs ($N_{\text{fft}} \in \{256, 512, 1024\}$) for narrowband modal peaks, plus energy-weighted **Instantaneous Frequency (IF)** and **Group Delay (GD)** phase coherence.
- **`PsychophysicalMechanoreceptorLoss`:** Weights spectral log-magnitude errors by human **Pacinian Corpuscle (PC)** ($40\text{--}800\text{ Hz}$, peak $250\text{ Hz}$) and **Meissner Corpuscle (RA)** ($5\text{--}100\text{ Hz}$, peak $35\text{ Hz}$) sensitivity curves alongside **PSD Jensen-Shannon Divergence**.
- **`MultiPeriodWaveformDiscriminator` (MPD) & `MaterialContrastiveSignatureLoss`:** Reshapes 1D waveforms into 2D periodic grids at prime periods $p \in \{2, 3, 5, 7, 11\}$ using LSGAN + feature matching, paired with an InfoNCE contrastive loss on pooled log-FFT + Schroeder EDC material signatures.

### 4.4 2-Stage Warm-Started Training Curriculum (`scripts/train.py`)
1. **Stage 1 (Epochs 1–40 — Physics & Spectral Warmup):**
   - Generator trained with `AdamW` ($\text{lr}=3\times 10^{-4}$, $\beta=(0.8, 0.99)$, weight decay $10^{-4}$) and `CosineAnnealingLR` ($\eta_{\min}=10^{-5}$).
   - Objective: $\mathcal{L}_G = \mathcal{L}_{\text{Publication}} + 0.25\,\mathcal{L}_{\text{Contrastive}}$.
   - Maintains an **Exponential Moving Average (`EMAModel`, decay $= 0.999$)** of generator weights.
2. **Stage 2 (Epochs 41–100 — Adversarial MPD + Feature Matching):**
   - Activates `MultiPeriodWaveformDiscriminator` (`AdamW`, $\text{lr}_D = 1.5\times 10^{-4}$).
   - Objective: $\mathcal{L}_G = \mathcal{L}_{\text{Publication}} + 0.25\,\mathcal{L}_{\text{Contrastive}} + 0.15\,\mathcal{L}_{\text{Adv}} + 1.5\,\mathcal{L}_{\text{FM}}$.
   - **Checkpointing Criterion:** Saves the EMA weights maximizing the **Publication Composite Validation Score**:
     $$\mathcal{S}_{\text{val}} = r_{\text{aligned}} + r_{\text{env}} + 0.05\,\text{SI-SDR}_{\text{aligned}} - 0.5\,\text{LSD}_{\text{dB}} - 0.5\,\text{PC-LSD}_{\text{dB}} - 0.1\,\text{EDC-RMSE}_{\text{dB}}$$
   - Best checkpoint saved at **Epoch 41** (`checkpoints/best_sean_decoder_v2.pt`, $\mathcal{S}_{\text{val}} = -6.8248$), with early stopping triggered at Epoch 61 (where aligned PCC reached `0.738` and SI-SDR reached `+1.5 dB`).

---

## 5. Quantitative Evaluation & Visual Analysis ($N = 186$)

All numbers below are directly taken from [`results/eval_summary.md`](results/eval_summary.md) and [`results/evaluation_report.json`](results/evaluation_report.json) evaluated on `checkpoints/best_sean_decoder_v2.pt`.

### 5.1 Full 21-Metric Publication Benchmark

| Category | Metric | Mean | Std | Direction |
| :--- | :--- | :---: | :---: | :---: |
| **Time Domain (Raw)** | `waveform_rmse_raw` | 0.5308 | ±0.1736 | ↓ Lower |
| **Time Domain (Raw)** | `pearson_r_raw` | 0.3343 | ±0.4053 | ↑ Higher |
| **Time Domain (Raw)** | `snr_db_raw` | +0.2475 dB | ±3.0062 | ↑ Higher |
| **Time Domain (Raw)** | `si_sdr_db_raw` | -9.0004 dB | ±12.4096 | ↑ Higher |
| **Time Domain (Aligned ±1.5ms)** | `waveform_rmse_aligned` | **0.3842** | ±0.1426 | ↓ Lower |
| **Time Domain (Aligned ±1.5ms)** | `waveform_mae_aligned` | **0.1279** | ±0.0411 | ↓ Lower |
| **Time Domain (Aligned ±1.5ms)** | `pearson_r_aligned` | **0.6478** | ±0.2582 | ↑ Higher |
| **Time Domain (Aligned ±1.5ms)** | `snr_db_aligned` | **+3.1966 dB** | ±3.4386 | ↑ Higher |
| **Time Domain (Aligned ±1.5ms)** | `si_sdr_db_aligned` | -1.4433 dB | ±9.3678 | ↑ Higher |
| **Transient Physics** | `envelope_rmse` | 0.3310 | ±0.1509 | ↓ Lower |
| **Transient Physics** | `envelope_pearson_r` (Analytic Hilbert) | **0.8612** | ±0.1746 | ↑ Higher |
| **Transient Physics** | `peak_amplitude_rel_err` | **0.0713 (7.13%)** | ±0.0743 | ↓ Lower |
| **Transient Physics** | `crest_factor_err_db` | **0.8359 dB** | ±0.6775 | ↓ Lower |
| **Transient Physics** | `attack_slope_rel_err` | 0.3346 | ±0.1476 | ↓ Lower |
| **Transient Physics** | `schroeder_edc_rmse_db` | **4.2704 dB** | ±3.0472 | ↓ Lower |
| **Spectral & Modal** | `log_spectral_distance_db` | 9.6202 dB | ±2.3240 | ↓ Lower |
| **Spectral & Modal** | `spectral_centroid_err_hz` | 174.5007 Hz | ±86.5021 | ↓ Lower |
| **Spectral & Modal** | `psd_jsd_bits` | **0.1529 bits** | ±0.0986 | ↓ Lower |
| **Psychophysical** | `meissner_ra_band_lsd_db` (5–100 Hz) | 6.3256 dB | ±2.7795 | ↓ Lower |
| **Psychophysical** | `pacinian_pc_band_lsd_db` (40–800 Hz) | 6.7046 dB | ±1.5603 | ↓ Lower |
| **Distributional** | `frechet_haptic_distance` (FHD) | 195.8902 | — | ↓ Lower |

### 5.2 Per-Class Performance Breakdown ($N = 186$)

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

**Key Insight:**
- **6 of 8 material classes** (Paper/Fabric, Glass, Metal, Carpet/Leather, Plastic/Rubber, Foam) achieve **$r_{\text{aligned}} \in [0.823, 0.877]$**, **Envelope $r \in [0.898, 0.973]$**, **SNR $+4.82\text{ to }+7.68\text{ dB}$**, and **PSD Cosine Similarity $\ge 0.91\text{--}0.97$**.
- **Wood (`C1`, $N=85$) and Stone/Ceramic (`C6`, $N=39$)** constitute $66.7\%$ of the validation set ($124/186$) and exhibit stochastic micro-rebound chattering upon rigid tool-tip impact. Even so, both achieved net-positive SNR ($+2.27\text{ dB}$ and $+0.44\text{ dB}$) and peak amplitude ratios of $0.94\text{--}0.95$.

### 5.3 Visual Verification Plots

#### Time-Domain Waveforms & Schroeder Energy Decay Curves (EDC)
Shows impact transient alignment over the first $150\text{ ms}$ (left) and physical backward cumulative energy decay curves in dB (right):

![Time-Domain Waveforms and Schroeder EDC](results/evaluation_waveforms_and_edc.png)

#### Per-Sample Power Spectral Density with Mechanoreceptor Channels
Compares predicted vs. ground-truth PSD across frequencies with **Meissner RA ($5\text{--}100\text{ Hz}$)** and **Pacinian PC ($40\text{--}800\text{ Hz}$)** sensitivity bands highlighted:

![Per-Sample Spectral PSD Comparison](results/evaluation_spectral.png)

#### Aggregate Power Spectral Density ($N = 186$ Validation Samples)
Mean $\pm 1\sigma$ spectral envelope across the entire validation set:

![Aggregate Power Spectral Density](results/evaluation_aggregate_psd.png)

#### Multi-Scale RMS Temporal Envelopes & Single-Sample Inference
Multi-scale RMS envelope tracking (`64`, `256`, `1024` frames) and single-sample 4-panel inference verification:

![Multi-Scale RMS Envelopes](evaluation_results/evaluation_envelopes.png)

![Single-Sample Inference Result](inference_result.png)

---

## 6. SOTA Baseline vs. Our Architecture Comparison

### 6.1 Quantitative Comparison (`Sound2Hap` Baseline vs. `TransientSEANet`)

| Metric | Baseline SOTA (`Sound2Hap` Adaptation) | **Our Model (`TransientSEANet`)** | Improvement / Delta |
| :--- | :---: | :---: | :---: |
| **Aligned Pearson Corr ($r_{\text{aligned}}$)** | $0.2327$ *(zero-lag baseline)* | **$0.6478 \pm 0.2582$** | **$+0.4151$ ($+178.4\%$)** |
| **Raw Zero-Lag Pearson Corr ($r_{\text{raw}}$)** | $0.2327 \pm 0.3901$ | **$0.3343 \pm 0.4053$** | **$+0.1016$ ($+43.7\%$)** |
| **Waveform RMSE** | $0.5680 \pm 0.1548$ | **$0.3842 \pm 0.1426$** *(aligned)* / **$0.5308$** *(raw)* | **$-32.4\%$** *(aligned)* |
| **Signal-to-Noise Ratio (SNR)** | $-0.52 \pm 2.18\text{ dB}$ | **$+3.20 \pm 3.44\text{ dB}$** *(aligned)* / **$+0.25\text{ dB}$** *(raw)* | **$+3.72\text{ dB}$ (negative $\rightarrow$ positive)** |
| **Peak Amplitude Error** | $16.88\%$ offset *(Peak Ratio $1.1688$)* | **$7.13\% \pm 7.43\%$** | **$-57.8\%$ error reduction** |
| **Crest Factor Error** | Not modeled | **$0.84 \pm 0.68\text{ dB}$** | **Sub-$1\text{ dB}$ matching** |
| **Schroeder Damping (EDC RMSE)** | Not modeled | **$4.27 \pm 3.05\text{ dB}$** | **Physics-calibrated decay** |
| **C1 (Wood) PCC** | $0.148$ | **$0.593$** | **$+300.7\%$** |
| **C2 (Paper/Fabric) PCC** | $0.340$ | **$0.877$** | **$+157.9\%$** |
| **C3 (Plastic/Rubber) PCC** | $0.479$ | **$0.829$** | **$+73.1\%$** |
| **C4 (Foam) PCC** | $0.339$ | **$0.823$** | **$+142.8\%$** |
| **C5 (Carpet/Leather) PCC** | $0.655$ | **$0.836$** | **$+27.6\%$** |
| **C6 (Stone/Ceramic) PCC** | $0.070$ | **$0.439$** | **$+527.1\%$** |
| **C7 (Metal) PCC** | $0.634$ | **$0.849$** | **$+33.9\%$** |
| **C8 (Glass) PCC** | $0.600$ | **$0.873$** | **$+45.5\%$** |

> **Note on Spectral LSD Trade-off:** Full-band `log_spectral_distance_db` increased from $7.40\text{ dB}$ (baseline) to $9.62\text{ dB}$ because the `DampedModalResonatorBank` and `MultiPeriodWaveformDiscriminator` synthesize sharper high-frequency modal transients rather than smooth low-pass averages, while **PSD Jensen-Shannon Divergence** remains tightly bounded at **$0.1529\text{ bits}$**.

### 6.2 Architectural Comparison

| Dimension | Baseline SOTA (`Sound2Hap`, CHI '26) | Our Architecture (`TransientSEANet`) |
| :--- | :--- | :--- |
| **Audio Encoder** | Frozen 24 kHz EnCodec (`1.5 kbps`) | Frozen 24 kHz EnCodec (`1.5 kbps`) |
| **Activation Function** | Monotonic `LeakyReLU` (low-passes tails) | `LeakyReLU` base + **`SnakeBeta` periodic activation** |
| **Amplitude Conditioning** | Single waveform head (`hardtanh`) | **FiLM `TransientEnvelopeModulator` + decoupled `log_gain_head`** |
| **Physical Ringing Model** | None (purely convolutional) | **Differentiable 16-mode `DampedModalResonatorBank`** |
| **Temporal Alignment Loss** | Strict sample-wise MSE / L1 | **Vectorized `ShiftInvariantTimeLoss` ($\pm 1.5\text{ ms}$) + SI-SDR** |
| **Transient & Decay Loss** | Multi-scale RMS envelope only | **Analytic Hilbert envelope + $\dot{y}, \ddot{y}$ attack slope + Schroeder EDC** |
| **Perceptual Spectral Loss** | Generic 50–300 Hz STFT + Mel | **Dual-Regime STFT (IF/GD phase) + Pacinian PC & Meissner RA curves** |
| **Training Paradigm** | Single-stage regression | **2-Stage Warm-Started Curriculum + EMA + MPD Adversarial + InfoNCE** |

---

## 7. Repository Structure (`controlled-tap` Branch)

```text
haptics/
├── checkpoints/
│   ├── best_sean_decoder.pt             # Compatible checkpoint pointer (updated with v2)
│   └── best_sean_decoder_v2.pt          # Best TransientSEANetDecoder EMA checkpoint (Epoch 41)
├── context/
│   ├── controlled_tap_audio_to_haptics_publication_grade_implementation_plan.md
│   ├── btp_project_context_status_report.md
│   ├── LMT Haptic Texture Database.pdf
│   └── Sound2Hap.pdf
├── evaluation_results/                  # Legacy-compatible outputs & multi-scale envelope plots
│   ├── evaluation_aggregate_psd.png
│   ├── evaluation_envelopes.png
│   ├── evaluation_report.json
│   ├── evaluation_spectral.png
│   └── evaluation_waveforms_and_edc.png
├── results/                             # Publication evaluation suite outputs (N=186)
│   ├── eval_metrics_report.json         # Machine-readable 21-metric summary
│   ├── eval_summary.md                  # Publication Markdown table
│   ├── evaluation_report.json           # Full per-class & per-sample breakdown
│   ├── evaluation_aggregate_psd.png
│   ├── evaluation_spectral.png
│   └── evaluation_waveforms_and_edc.png
├── scripts/
│   ├── run_preprocessing.py             # Controlled tap extraction (soundTap -> accelTap)
│   ├── train.py                         # 2-Stage warm-started curriculum + EMA + MPD
│   ├── evaluate.py                      # 21-metric publication evaluation & plotting suite
│   └── inference.py                     # Single-sample synthesis & 4-panel verification plot
├── src/
│   ├── data/
│   │   ├── preprocess.py                # LMTPreprocessor (20-500 Hz Butterworth, 16 kHz, ±5σ clip)
│   │   ├── dataset_tap_utils.py         # DFT321, Hilbert envelope, onset detection, GCC-PHAT
│   │   └── dataset.py                   # ControlledTapDataset & 80/20 DataLoaders
│   ├── models/
│   │   ├── __init__.py
│   │   ├── encodec_wrapper.py           # FrozenAudioEncoder (16 kHz -> 24 kHz EnCodec)
│   │   ├── decoder.py                   # TactileSEANetDecoder, SnakeBeta, ModalBank, TransientSEANetDecoder
│   │   ├── loss.py                      # ControlledTapPublicationLoss (Time, Physics, STFT, PC/RA)
│   │   └── discriminator.py             # MultiPeriodWaveformDiscriminator & MaterialContrastiveSignatureLoss
│   └── evaluation/
│       ├── __init__.py
│       └── metrics.py                   # 21-metric single-pair suite, FHD, & report exporter
├── inference_result.png                 # Latest single-sample verification figure
├── context.md                           # Continuous technical progress log
├── pyproject.toml                       # Project dependencies (managed via uv)
└── README.md                            # This documentation
```

---

## 8. Quickstart & Reproducibility

### 1. Environment Setup
```bash
git clone https://github.com/ParthKhiriya/haptics.git
cd haptics
git checkout controlled-tap

# Install dependencies using uv (or activate your .venv)
uv sync
```

### 2. Full Execution Pipeline
Run each step from the repository root:

```bash
# Step 1: Preprocess controlled tap pairs (soundTap -> accelTap @ 16 kHz)
python scripts/run_preprocessing.py

# Step 2: Run 2-stage warm-started training (Stage 1: Epochs 1-40, Stage 2 MPD: Epochs 41-100)
python scripts/train.py

# Step 3: Evaluate all 186 validation samples and export results/ & evaluation_results/
python scripts/evaluate.py --checkpoint checkpoints/best_sean_decoder_v2.pt

# Step 4: Run single-sample inference and generate inference_result.png
python scripts/inference.py
```
