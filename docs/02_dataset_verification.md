# How to verify the dataset yourself (and why the LLM answers contradicted each other)

*Written 2026-12-11. Goal: you should not have to trust me or any other LLM. Every claim below comes
with (a) the primary source, quoted with page numbers, and (b) a command you can run on your own
copy of the data and a rule for reading its output.*

---

## 1. Why you got contradictory answers

There are **three different LMT databases**, and several documents that each describe a different
one. If a source doesn't say which database it means, it is easy to mix them up:

| Source | Which database it actually describes |
|---|---|
| TUM website, section **"Old Recording Setups"** ("Controlled Recordings" with the Phantom Omni robot, then "Unconstrained Recordings … ten free hand recordings for each texture") | The **old** setups. The section sits *right after* the "Old 108 Texture Database" heading, so it reads as if it describes the 108 download. But the robot-controlled recordings come from the 43/69-surface work (see next row) and are **not in the 108 zip**. |
| Strese et al., *IEEE ToH* 2017, "Multimodal Feature-Based Surface Material Classification" (`context/Multimodal_Feature-Based_...pdf`) | The **69-surface** database (v1.4). Sec. 3.3.1: robot-controlled recordings "from our preliminary work (Phantom Omni device with PID controller)", "43 surfaces … under linearly increasing scan forces and scan velocities", used **only to design features**. Training data: "ten 25-s-long freehand signals for each surface". |
| Strese, Boeck, Steinbach, *IEEE WHC* 2017, "Content-based surface material retrieval" (doi 10.1109/WHC.2017.7989927) | The **108-material** database we have, plus the 30-subject similarity study. PDF in `context/Content-based_surface_material_retrieval.pdf`. |
| Strese et al., *IEEE ToH* 2020, "Haptic Material Analysis and Classification Inspired by Human Exploratory Procedures" (`context/Haptic_Material_Analysis_...pdf`) | The **184-material** database we have (Texplorer2). |
| `Readme.txt` on the website | The 184 database's `.mat` struct. |

The word "controlled" appears in the website's **old** section and in the **69-surface** paper. An
LLM reading those pages next to our folder names (and our own branch name `controlled-tap`) can
easily conclude that some of our data is controlled.

## 2. What "controlled" means, precisely

At TUM, "controlled" means exactly this (ToH 2017, Sec. 3.3.1, p. 229):

> a PID-controlled Phantom Omni robot arm holds the stylus on a motorised rotating plate. Either the
> scan force or the scan velocity is increased linearly over the recording, while everything else is
> held constant.

So a controlled recording has **known, machine-set force/velocity**. A freehand recording has a
human deciding the force and speed, which then vary from moment to moment.

## 3. The verdict, with the evidence

### LMT-184: freehand (human operator). Confidence: very high.

The authors' own words, ToH 2020:
- p. 404, abstract: Texplorer2 "extracts surface material properties while a human operator is
  performing exploratory procedures".
- p. 407, Sec. III-B: Texplorer2 Unit 1 "is rolled by the operator over the surface"; its three
  bearings ensure "that the influence of the applied force is mitigated".
- p. 410, Sec. III-D: "**We do not explicitly measure the scanning parameters during the device-surface
  interaction.** … The major remaining dependency is the scanning speed. Different operators may scan
  the surfaces differently fast."
- p. 410, Sec. III-C: "two human operators scanned each material (five times in total)".

So the 184 data is **hand-held, partly mechanically constrained** (bearings fix the contact geometry
and absorb heavy pressing), but **neither force nor speed is controlled or recorded** for the
vibration/audio scans.

### LMT-108: freehand. Confidence: certain (paper + data + website).
- WHC 2017, p. 352: "tool-mediated **freehand** surface exploration"; "does not require explicit
  scan force and scan velocity measurements".
- WHC 2017, p. 353: "An operator can wield the recording device using natural and unconstrained
  freehand motions". Also: "human freehand recordings, which do not follow specific scan force or
  scan velocity patterns".
- Website "Unconstrained Recordings": "ten free hand recordings for each texture … recorded by a
  single subject".
- Our data tests (Section 4) show every freehand fingerprint and no controlled fingerprint.
- The 108 zip contains no robot/rotating-plate files and no force or velocity ramp signals.

### The controlled recordings exist, but we don't have them
They are part of the old **69/43-surface** work (`LMT_TextureDB_1.4.zip`, 6.9 GB on the TUM site).
If we ever want a "controlled" condition, that is the download. It uses a different device and
different materials from both of our datasets.

## 4. Check it yourself: the four fingerprints

Run from the repo root (each takes a few minutes):

```powershell
.venv\Scripts\python.exe analysis\step1_dataset\verify_freehand.py 108 "dataset_108\LMT_108_SurfaceMaterials_Database_V1.1\LMT_108_SurfaceMaterials_Database" 25
```
```powershell
.venv\Scripts\python.exe analysis\step1_dataset\verify_freehand.py 184 "dataset_184\LMT_FinalDatabase\CBM_FinalDatabase" 30
```

Then open `analysis/step1_dataset/out/figs/freehand_108_examples.png` and `freehand_184_examples.png`.

| Fingerprint | Controlled (robot, linear ramp) would show | Freehand would show | **LMT-108 result** | **LMT-184 result** |
|---|---|---|---|---|
| A. Ramp: R² of a straight line fitted to the vibration envelope | close to 1, always the same slope sign | close to 0, slope sign random | median **0.02**; 49 % rising / 51 % falling | median **0.14**; 36 % / 64 % |
| B. Repeatability: correlation of envelope shapes between recordings of one material | high (same trajectory each time) | ≈ 0 | median **−0.003** | median **0.16**, inflated by duplicated recordings (Section 5) |
| C. Steadiness: variation (CV) of the measured force | small (PID holds it) | large | FSR CV ≈ 9 %; the force wanders and oscillates at ≈0.9 Hz (one hand stroke per second) | force during stroke: CV **17 %**; stroke length **1.1–3.3 s**; start time varies |
| D. Look at the force plot | flat line or clean ramp | wobbly, irregular strokes | wobbly ✔ | wobbly; each recording starts and ends at a different time ✔ |

How to read it: **no** recording in either dataset looks like a ramp, and the force traces look
like a hand. You can open any `.mat` file in MATLAB/Python, plot `normalForce`, and see it yourself.

## 5. Two more things these checks revealed (important for training)

### 5.1 LMT-184: copies hidden among the 5 "instances"

| Signal | What we found | Script |
|---|---|---|
| **Taps** (`accelTap`, `soundTap`, both tips) | Only **189 distinct byte patterns among 920 files**. Each material's single tap is copied into all 5 instances, which matches the readme ("only one tap per material was recorded"). Real count: **184 taps per tip**. | `duplicates_184.py` |
| **Sliding** (`accelDFT`, `sound`, both tips) | All are byte-distinct, but many are the **same signal multiplied by −1** (correlation −1.000 at zero shift) or near copies (≥ 0.97). Distinct recordings among 920: `accelDFT` **838** (corrected 2026-12-16; earlier 797), steel 770, `sound` ≈ 788, steel sound ≈ 803. Many windows overlap by 0.5 s (`docs/01`, correction box). | `near_duplicates_184.py` |
| **Across materials** | Searching all 920 × 920 pairs finds exactly **one** material pair sharing recordings: **C7_S3_M02 (brass) and C7_S3_M03 (bronze)**, in all four sliding channels. | `cross_duplicates_184.py` |
| Side channels | Friction force, reflectance, temperature and images: 10–18 materials each have some duplicated instances. The readme warns that pressure/folding values were copied for rigid materials. | `duplicates_184.py` |

The sign flip matters because a byte hash or a casual look would treat I1 and I2 as different
recordings. To a model, and to a human through an actuator, they are the same vibration.

### 5.2 LMT-108: the 20 files per material are overlapping cut-outs

High-pass at 20 Hz, then search for a 0.3 s chunk of one file inside every other file of the same
material (`overlap_108.py`, 15 materials):
- scraping acceleration: overlap in every material; **train ↔ test overlap in 11/15**;
  `train3` ↔ `train10` share 3.4 s in all of them;
- tap acceleration: `test_i` is the same tap as `train_i` (10-sample shift) in **15/15**;
- tap sound: train ↔ test overlap in **15/15**.

The control (chunks from *different* materials) stays well below the 0.97 threshold.

**Confirmed on all 108 materials** (`verify_108_paper.py`):
- sliding: the first 2.4 s of `test_i` correlate with the last 2.4 s of `train_i` at a median of
  **0.91**, and above 0.5 in 98 % of the 1,080 pairs. The control (`test_j`, j ≠ i) gives **0.00**;
- taps: `test_i` vs `train_i` gives a median NCC of **1.000**.

The paper (WHC 2017, p. 353–354) says the test set was recorded by **ten other subjects**. The
published files contradict this: the test files are cut from the training recordings. Either the
published test files are not the paper's test set, or the paper's evaluation leaked. Either way,
we do not use that split.

The same script also tries to re-pair the 108 sound files with acceleration files under any
numbering. No pairing stands out (all envelope correlations ≈0.15–0.25). So 108 sound ↔ vibration
pairs exist **only at the material level**.

### 5.3 What this means for us (rules for all future code)

1. **Split by material**, never by instance, file or window. Put brass and bronze in the same
   split, or merge them.
2. Count taps as **one per material per tip** in the 184 data.
3. Deduplicate sliding instances, sign-flipped copies included, before computing dataset sizes or
   statistics.
4. Do **not** report results on the official 108 train/test split.

## 6. Run everything yourself

All scripts are in `analysis/step1_dataset/`. Run from the repo root with `.venv\Scripts\python.exe`.

| Question | Command | Runtime |
|---|---|---|
| Is it controlled or freehand? | `verify_freehand.py 108 <108 dir> 25` / `verify_freehand.py 184 <CBM dir> 30` | 2–5 min |
| Which signals are exact copies? | `duplicates_184.py <CBM dir>` | ~15 min |
| Which are sign-flipped or near copies? | `near_duplicates_184.py <CBM dir>` | ~30 min |
| Do different materials share recordings? | `cross_duplicates_184.py <CBM dir>` | ~20 min (caches signals) |
| Does the 108 train/test overlap? | `overlap_108.py <108 dir> 15` | ~10 min |
| Is every 108 test file cut from its training file? Can sound be re-paired? | `verify_108_paper.py <108 dir> 12` | ~15 min |
| File structure, lengths, completeness | `survey_184.py <CBM dir> out.csv`, then `summarize_184.py` | ~20 min |

`<108 dir>` = `dataset_108\LMT_108_SurfaceMaterials_Database_V1.1\LMT_108_SurfaceMaterials_Database`.
`<CBM dir>` = `dataset_184\LMT_FinalDatabase\CBM_FinalDatabase`.

**Fastest sanity check, by hand (5 minutes, Python or MATLAB):**
1. Load any 184 file, e.g. `C4\S3\M1\C4_S3_M1_*_I1.mat`.
2. Plot `finalMaterialRecording.normalForce`: you will see a hand-made, wobbly slide.
3. Load I1 and I2 of `C1\S1\M10` and compute `corrcoef(accelDFT_I1, accelDFT_I2)`. You get about
   −0.99: the sign-flip copy. `sound` of the same pair gives about −1.00. Then compare `accelTap` of
   I1 and I2: they are identical, the same tap copied.
