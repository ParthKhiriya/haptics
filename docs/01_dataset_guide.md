# Step 1: The LMT Haptic Texture Database, what it actually contains

*Study guide for both BTP team members. Revision 3, 2026-12-11. It replaces revisions 1 and 2, and
every correction found so far is already built in. All three source papers have been read, and
every claim below was checked against the files on disk.*

> **Corrections 2026-12-16 (Day 1 of implementation; details in `docs/07`, numbers from `meta/`):**
> 1. **Instances are mostly overlapping windows, not separate strokes.** Many of the five 1 s sliding
>    "instances" of a material are windows cut from **one longer recording**: vibration every **0.5 s**,
>    sound every **0.34 s**, often sign-flipped. Neighbouring windows share half their samples (their
>    overlapping parts correlate at |r| = 1; unrelated pairs never exceed 0.53).
>    - Vibration: 49 materials are one continuous recording; 65 have five independent pieces.
>    - Vibration and sound together: only **53 materials** have ≥ 2 pieces that share no samples.
> 2. **Distinct `accelDFT` recordings: 838** (copy groups, max |NCC| ≥ 0.97), not 797. The 797 could not
>    be reproduced: the same 112 copy pairs give 838.
> 3. **Use the file-name index (`_I3`) as the instance.** The struct field `instance` repeats a value in
>    11 materials.
> 4. **`C6_S1_M8_P4_X1_I5` has wrong labels** ("foam glass", class 5). Its signals overlap the diabase I4
>    window, so it is diabase. Class and subclass are taken from the folder.

How far to trust each statement:

| Tag | Meaning |
|---|---|
| **[V]** | **Verified** by us on the files, with a script in `analysis/step1_dataset/` (see the Appendix) |
| **[P]** | Stated in a **paper**, with the page. *WHC17* = the 108 paper, *ToH20* = the 184 paper, *ToH17* = the 69 paper |
| **[O]** | **Official** website or the database `Readme.txt` |
| **[L]** | General **literature** / background knowledge, not specific to this database |

When a paper or readme disagrees with the files, **the files win [V]**. Each case is listed.
`docs/02_dataset_verification.md` shows how to re-check every key claim yourself.

---

## 0. Twenty facts to remember

**About both databases**

1. The database comes from the Chair of Media Technology (LMT), TU Munich: Strese, Schuwerk,
   Chaudhari, Steinbach and others. There are **three generations**: 69 materials (old), **108**
   (Texplorer pen) and **184** (Texplorer2). We have the 108 and the 184. [O]
2. **Each database has its own paper.** Mixing them up is why other answers contradicted each other.
   - 69 → *ToH17*, "Multimodal Feature-Based Surface Material Classification";
   - **108 → *WHC17*, "Content-based Surface Material Retrieval"**;
   - **184 → *ToH20*, "Haptic Material Analysis and Classification Inspired by Human Exploratory
     Procedures"**.
3. **Nothing on our disk is robot-controlled.** Both the 108 and the 184 were recorded **freehand by
   humans**, without controlling or measuring scan speed or force.
   - 108: "unconstrained … human freehand recordings, which do not follow specific scan force or
     scan velocity patterns" [P WHC17 p. 353].
   - 184: "two human operators scanned each material" and "we do not explicitly measure the
     scanning parameters" [P ToH20 p. 410].
   - The robot-controlled recordings (Phantom Omni arm, linear force/speed ramps, 43 surfaces)
     belong to the **old 69 work** [P ToH17 Sec. 3.3.1]. The data agrees: no ramps, no
     repeatability, hand-made force curves [V].
4. The two databases use **different devices, materials, sample rates and file formats**. They
   cannot simply be merged. [V]
5. **Sound and acceleration are not sample-synchronised in either database** [V]. Sliding can only
   be learned at the level of spectra and statistics. Taps can be aligned pair by pair at their
   onsets. *(Updated 2026-12-13: 184 bare-finger sliding is alignable after a per-instance shift; see `docs/04` §1.2.)*
6. **Neither database's own split can be trusted.** The files contain hidden copies, so **every
   split must be by material**. [V]

**About LMT-108**

7. 108 materials in 9 groups. Device: **Texplorer**, a 3D-printed pen with a **stainless-steel
   hemispherical tip of 2.75 mm radius**, an ADXL335 accelerometer (±3 g), a CMP-MIC8 microphone
   inside the body, two FSR 402 force sensors, an IR reflectance sensor, a metal detector and a
   webcam. [P WHC17 p. 353]
8. Signals are sampled at **10 kHz** (acceleration, forces, IR, metal) and **44.1 kHz** (sound).
   Each movement file is **4.8 s**: a 5 s recording with 0.1 s cut from each end.
   [P WHC17 p. 353][V]
9. Each file set has 10 "train" and 10 "test" files per material.
   - The paper says the first author made the 10 training recordings and **ten other people** made
     the 10 test recordings, so they should be independent [P WHC17 p. 353–354].
   - **The files do not match that description.** Test files are shifted cut-outs of the training
     recordings, and training files overlap each other (Section 3.5) [V].
10. Movement acceleration is stored as **3 separate axes** (X, Y, Z files). The paper applied DFT321;
    the files are not combined, so we must do it ourselves. Taps are stored as the **Z axis only**
    (1,601 samples, 0.16 s). [P WHC17 p. 353][V]
11. **The 30-subject similarity study belongs to the 108.** Thirty people sorted the 108 *physical*
    samples into groups by feel, using the bare finger. The co-grouping counts are on disk in
    `context/similarity_108_raw/` [P WHC17 p. 355–356][V]. This is useful perceptual ground truth
    *at the material level*.

**About LMT-184**

12. On disk: 222 material folders × 5 instances. **The official 184 are complete**: 920 recordings
    with every modality. The 38 extra materials have gaps. **Use the official 184** (list = folder
    names of `TexTUM_Adjusted_193200`). [V]
13. Device: **Texplorer2**, four hand-held units. Vibration and sound come from **Unit 1**, which the
    operator rolls over the sample on three bearings. It carries an ADXL335 (±3 g) at **3 kHz** and a
    Blusmart lavalier microphone (10 Hz–7.5 kHz) at **44.1 kHz**. [P ToH20 p. 407–408][V]
14. Every vibration scan exists twice [P ToH20 p. 408]:
    - **bare finger** (`accelDFT`, `sound`, `accelTap`, `soundTap`): the operator's index finger
      rests on the accelerometer *and* touches the surface;
    - **steel tip** (`*SteelTooltip`): a 6 mm stainless-steel hemisphere mounted on the
      accelerometer.

    The authors expect the bare-finger version to suit haptic display better.
15. Sliding is short: **1.0 s per instance**, cut from a 5 s raw scan starting at the detected
    motion onset. It is already **DFT321-combined** and band-limited to **10–1000 Hz**.
    [P ToH20 p. 408][V]
16. **Taps: only one tap per material and tip was recorded, and it is copied into all 5 instances.**
    There are 184 real taps per tip, not 920. [O readme][V]
17. **Sliding instances are often not independent.** Many I2 files are I1 multiplied by −1, and
    others are near copies. Only ≈770–800 of the 920 per channel are distinct (corrected 2026-12-13). [V]
18. **Brass and bronze (C7_S3_M02 / M03) share the same sliding recordings.** We compared all
    920 × 920 sliding pairs; this is the only pair of different materials that does. [V]
19. **Tap sound arrives ≈43–45 ms after tap acceleration, with several ms of jitter**, so a single
    shift cannot align them. [V]
20. The `normalForce`/`frictionForce` signals come from **Unit 2, in a separate slide**. They are
    *not* the force during the vibration recording. [P ToH20 p. 409]

---

## 1. The physics, in plain words

When a tool (or a finger) **taps** or **slides** on a surface, the contact makes the tool vibrate.

- **Tapping** is one **impact**: a sharp attack, then ringing at the resonant frequencies, then
  decay.
  - Hard materials (steel, glass, stone) give a sharp, high, long-ringing tap.
  - Soft ones (foam, rubber, fabric) give a dull, low, quickly damped one.
  - So taps tell you about **hardness and damping**.
- **Sliding** is a **continuous random (stochastic) process**: the tip runs over micro-bumps and
  goes through stick–slip friction.
  - A surface with spatial period λ, scanned at speed v, vibrates mainly at f ≈ v/λ.
  - Rough surfaces give strong broadband vibration; fine ones give weak, higher-frequency vibration.
  - So sliding tells you about **roughness and texture**.

The **same contact events** also radiate **sound**. That is why audio carries tactile information,
and why "audio → tactile" makes sense. But the two travel along **different paths**:
- acceleration = vibration measured *inside the tool*, band-limited to about 10–1000 Hz;
- sound = air pressure at a microphone, 10 Hz–7.5 kHz here (both papers), shaped by the room,
  microphone placement, handling noise and the hand.

So the mapping from sound to vibration is **many-to-one and noisy**, not a simple filter.

**Why 3–10 kHz is enough for touch.** The fingertip's vibration receptors are [L]:
- **Meissner corpuscles** (RA-I): about 5–50 Hz, flutter;
- **Pacinian corpuscles** (PC): about 40–1000 Hz, most sensitive near 250 Hz.

We feel almost nothing above about 1 kHz. A 3 kHz sample rate covers frequencies up to 1.5 kHz
(Nyquist), which is enough.

**DFT321** (Landin, Romano, McMahan, Kuchenbecker, EuroHaptics 2010) merges the three axes of an
accelerometer into one signal, because actuators shake along one axis. In the frequency domain:
- magnitude |A(f)| = √(|Ax(f)|² + |Ay(f)|² + |Az(f)|²): the total energy at each frequency is kept;
- phase: taken from the sum Ax + Ay + Az.

Both TUM papers use it. Code: `src/utils/dft321.py` (Python, still to be re-tested) and `dft321/`
(MATLAB).

---

## 2. The database family: which paper describes which data

| | 69 (v1.4) | **108** | **184** |
|---|---|---|---|
| Paper | ToH17 (+ HAVE 2014, WHC 2015) | **WHC17**, Strese, Boeck, Steinbach, pp. 352–357, doi:10.1109/WHC.2017.7989927 | **ToH20**, Strese, Brudermueller, Kirsch, Steinbach, *IEEE ToH* 13(2):404–424, doi:10.1109/TOH.2019.2952118 |
| Device | haptic stylus (LIS344ALH ±6 g, 10 kHz, CMP-MIC8, 2 FSRs, steel tip) | **Texplorer** pen (Section 3.1) | **Texplorer2**, 4 units (Section 4.1) |
| Who moves it | human freehand; **plus** a robot (Phantom Omni) on 43 surfaces, used only to design features | human freehand: author for train, 10 subjects for test | two human operators |
| Speed / force controlled? | robot set only | **No** | **No** |
| On our disk | no | `dataset_108/` | `dataset_184/` |
| PDF in `context/` | `Multimodal_Feature-Based_…pdf` | `Content-based_surface_material_retrieval.pdf` | `Haptic_Material_Analysis_and_Classification_…pdf` |

Why the internet and LLMs confuse this [O]:
- On the TUM download page, the "Controlled Recordings" text (PID-controlled Phantom Omni, linearly
  increasing force or speed) appears under "Old Recording Setups", directly after the 108 download
  section. It reads as if it describes the 108, but it doesn't.
- ToH17 is often cited as "the 108 paper", but it describes the 69.

---

## 3. LMT-108 in detail

Location: `dataset_108/LMT_108_SurfaceMaterials_Database_V1.1/LMT_108_SurfaceMaterials_Database/`

### 3.1 How it was recorded [P WHC17 p. 352–354]

**The Texplorer** is a free-to-wield 3D-printed pen.

| Part | Model / detail | Signal in the files |
|---|---|---|
| Tool tip | stainless-steel hemisphere, **radius 2.75 mm** (diameter 5.5 mm) | — |
| Accelerometer | **ADXL335**, 3 axes, ±3 g, inside the body; band-limited 10 Hz–1 kHz | `AccelScansComponents` |
| Data acquisition | NI DAQ SCB-68A at **10 kHz**, MATLAB Data Acquisition Toolbox, Windows 7 PC | — |
| Microphone | **CMP-MIC8**, inside the body, 10 Hz–7.5 kHz, through a Realtek sound card at **44.1 kHz**, "recorded in parallel to the acceleration signals" | `SoundScans` |
| Force | two **FSR 402** on the left and right side, measuring lateral (friction) force | `FricScans/FSR1`, `FSR2` |
| Reflectance | IR sensor Adafruit 2349 | `ReflectanceScans` |
| Metal detector | steel tip + conductive tissue as electrodes, output mapped to ±1 | `MetalDetectionScans` |
| Camera | LogiLink webcam UA-0072 (640 × 480) with extra LEDs: images with and without the light | `ImageScans/Flash`, `NoFlash` |

**Procedure:**
- *Training data*: the **first author** recorded **ten 5 s recordings per material**. Each movement
  phase was **preceded by a single tap**, which was separated out as the tapping data. **0.1 s was
  cut from the start and end** of each recording, leaving 4.8 s. Speed and force were arbitrary.
  Ten images with light and ten without were also taken.
- *Testing data*: **ten other subjects** each recorded 5 s of acceleration, sound, friction and
  reflectance, plus one image with and one without light, per material. They were not told to
  follow any speed or force pattern.
- In the paper, the acceleration is combined with **DFT321** for movement. For taps, **only the
  z-axis** is used.

### 3.2 Materials

108 materials named `G<group><Name>`, e.g. `G3AluminumPlate`. [V names; P WHC17 Fig. 1 groups]

| Group | Category | Examples |
|---|---|---|
| G1 | Meshes | FineAluminumMesh, RubberMesh, PlasticMesh |
| G2 | Stones | Brick, Marble, CrushedRock, StoneTile |
| G3 | Metals, glass, ceramics | AcrylicGlass, Brass, Copper, Glass, StainlessSteel |
| G4 | Wood | Bamboo, Beech, Cork, Teak, LaminatedWood |
| G5 | Rubbers | FineRubber, ProfiledRubberPlate |
| G6 | Fibres | Carpet, ArtificialGrass, SheepSkin, Steelwool, VelcroHooks |
| G7 | Foams | BumpyFoam, Styrofoam, EpdmFoam |
| G8 | Plastics & papers | BubbleFoil, Cardboard, GlitterPaper, Wallpaper |
| G9 | Fabrics | BlueSatin, Jeans, Leather, RedVelvet, Towel |

There is also one overview photo per material in the top folder (`G3Brass.JPG`, 3264 × 2100). [V]

### 3.3 Files and signals [V]

Every modality has `Training/` and `Testing/` subfolders with **10 files per material each**
(`_train1`…`_train10`, `_test1`…`_test10`).

| Folder | Content | Format | Samples | Rate | Duration |
|---|---|---|---|---|---|
| `AccelScansComponents/Movement` | sliding acceleration, **X, Y, Z in separate files** | `.txt`, one value per line | 48,000 | 10 kHz | 4.8 s |
| `AccelScansComponents/Tapping` | tap acceleration, **Z only** | `.txt` | 1,601 | 10 kHz | 0.16 s |
| `SoundScans/Movement` | sliding sound | `.wav` mono 16-bit | 211,611 | 44.1 kHz | 4.8 s |
| `SoundScans/Tapping` | tap sound (+ the same as `.txt`/`.mat` in `txtAndMat/`) | `.wav` mono 16-bit | 10,501 | 44.1 kHz | 0.238 s |
| `FricScans/FSR1`, `FSR2` | the two lateral force sensors | `.txt` | 48,000 | 10 kHz | 4.8 s |
| `ReflectanceScans` | IR reflectance | `.txt` | 48,000 | 10 kHz | 4.8 s |
| `MetalDetectionScans` | metal detector, ±1 | `.txt` | 48,000 | 10 kHz | 4.8 s |
| `ImageScans/Flash`, `NoFlash` | photos with / without LED light, 20 per material each (4,320 in total) | `.jpg`, **320 wide × 480 tall** | — | — | — |

Checks against the paper:
- 4.8 s × 10 kHz = 48,000 ✓;
- 5 s − 2 × 0.1 s = 4.8 s ✓;
- taps Z-only ✓;
- sliding acceleration energy falls by ≈20–30 dB above 1 kHz, consistent with the 1 kHz low-pass ✓.

The webcam is 640 × 480, but the images on disk are 320 × 480: cropped or resized before
publishing.

Value range: sliding acceleration has std ≈ 0.04–0.07 and peaks ≈ ±0.4. The units are not
documented (likely g, since the ADXL335 is ±3 g). [V]

### 3.4 Time alignment of sound and acceleration [V]

1. **Sliding: same-index sound and acceleration are not aligned.**
   - Their 10 ms energy envelopes do not correlate: median ≈ 0.00 at zero lag, best-lag ≈ 0.26,
     best lag scattered over ±1 s (50 pairs, `sync_108.py`).
   - The paper says they were "recorded in parallel", yet the files do not line up.
   - **No other numbering fixes it either.** We compared every acceleration file with every sound
     file of the same material (12 materials, 10 × 10 pairs, best lag within ±1 s,
     `verify_108_paper.py` test C). The correlations are flat at ≈0.15–0.25 everywhere, no 0.48
     maximum stands out, and the best-matching sound file changes at random.
   - **Conclusion:** in the 108, sound and vibration can be paired **only at the material level**.
2. **Taps: each file was cut around its own peak**, separately per modality:
   - the sound peak sits at sample 1,500 (34 ms) in 97 % of files;
   - the acceleration peak sits near sample 400 (40 ms; range 320–521).

   Absolute timing between the two is lost. Align each pair by onset.

### 3.5 What the 20 files per material really are [V]

The paper describes 10 independent training and 10 independent test recordings. The files show
something different.

`overlap_108.py` uses 15 materials. It high-passes at 20 Hz and searches for a 0.3 s chunk of one
file inside each other file. A match means normalised cross-correlation ≥ 0.97; chunks from
*different* materials serve as the control.

| Signal | Materials with any overlap | Materials with **train ↔ test** overlap | Pattern |
|---|---|---|---|
| Sliding acceleration | 15 / 15 | **11 / 15** at this strict threshold (all of them with the test below) | `train3` and `train10` share **3.4 s** in every material; `test_i` starts 2.4 s into `train_i` |
| Sliding sound | 15 / 15 | 2 / 15 | `train1` and `train10` overlap in every material |
| Tap acceleration | 15 / 15 | **15 / 15** | `test_i` is the **same tap** as `train_i`, shifted by 10 samples (difference ≈ 30 dB below the signal) |
| Tap sound | 15 / 15 | **15 / 15** | test taps match training taps with shifted indices |

**Confirmed on all 108 materials** (`verify_108_paper.py`, 1,080 pairs each):

| Test | Same index (`train_i` vs `test_i`) | Control (`train_i` vs `test_j`, j ≠ i) |
|---|---|---|
| Sliding acceleration: last 2.4 s of `train_i` vs first 2.4 s of `test_i`, sample by sample | correlation median **0.91** (5–95 %: 0.59–1.00); > 0.5 in **98 %** of pairs | median **0.00** (−0.06 to 0.05) |
| Tap acceleration: max normalised cross-correlation | median **1.000** (5 %: 0.998) | median 0.60 |

So **each sliding test file begins exactly 2.4 s into the training recording with the same
number**, in every material. Independent strokes by different people cannot correlate at 0.9
sample by sample, as the control shows. The correlation is below 1.0, so the test version was
probably processed slightly differently (e.g. filtered). Each **test tap is the training tap**.

What it means:
- The test taps are not new taps by other people. They are the training taps again.
- The sliding test files are not independent strokes either.
- The website calls the 108 "ten free hand recordings for each texture". The files look like
  windows cut from about ten recordings per material, **not 20 independent recordings**.
- We cannot tell whether the paper used a different test set from the published one. Either way,
  **the published train/test split leaks**.

**Rules for us:** never report results on the official 108 split; **split by material**. Count
the effective size of the 108 as about ten recordings per material.

Other small things:
- 2 of the 2,160 `NoFlash` images are byte-identical copies;
- the sound overlap pattern (`train1`↔`train10`) differs from the acceleration pattern
  (`train3`↔`train10`). Sound and acceleration files were therefore cut or numbered differently,
  which matches the missing synchronisation in 3.4.

### 3.6 The 30-subject perceptual similarity data [P WHC17 p. 355–356][V]

**What the experiment was:**
- **30 subjects** (9 female, 21 male, aged 18–30; 12 with haptics experience), none of whom recorded
  the test data.
- **Free sorting**: each subject grouped the **108 physical material samples** by bare-finger
  tactile impression. They were not blindfolded and wore no headphones. Size, form and weight were
  to be ignored.
- 25 minutes: 3 to explore, 22 to group. Subjects chose between 9 and 23 groups.
- **Similarity of two materials** = how many of the 30 subjects put them in the same group
  (weight = count / 30).

**On disk** (`context/similarity_108_raw/`, downloaded from the TUM site):
- `textureMatrix.mat`: a 108 × 108 symmetric `uint8` matrix of co-grouping counts (0–30);
- `similarityStruct.mat`: 108 entries. Each has `ownName` (e.g. `G1EpoxyRasterPlate`); `names`,
  `numbers` and `weights` (the materials it was grouped with, and how many subjects did so);
  `mostSimilar`; and `threeMostSimilar` / `fiveMostSimilar` (lists that can include ties).

**Retrieval result in the paper** (8 hand-crafted features, Euclidean-distance classifier):
classification precision **86 %**, similarity precision-at-1 **30 %** (at-2 41 %, at-3 57 %).
Note that the classification used the leaking train/test split of 3.5.

**Why it matters to us:** it is human ground truth for *which materials feel alike*. It was
measured by touching the real objects, **not** by feeling recorded vibrations. We can use it to
check whether our generated vibrations confuse perceptually similar materials, which is
forgivable, or perceptually distant ones, which is a real error.

---

## 4. LMT-184 in detail

Location: `dataset_184/`

### 4.1 How it was recorded [P ToH20 p. 404–410]

**Texplorer2** is a set of four hand-held units, used by **two human operators** following the
human "exploratory procedures" of Lederman & Klatzky.

| Unit | What it measures | Fields in the files |
|---|---|---|
| **TU1** (rolled over the surface on 3 bearings) | vibration: **ADXL335** 3-axis ±3 g at **3 kHz**; sound: **Blusmart lavalier** omni mic, 10 Hz–7.5 kHz at **44.1 kHz**, "recorded in parallel"; IR reflectance (Adafruit AF2349, fixed 7 mm height) | `accelDFT*`, `sound*`, `accelTap*`, `soundTap*`, `reflectance` |
| **TU2** | friction: FSR400 normal and tangential force, in a **separate slide with the index finger**; pressing/folding (compliance); thermal: Peltier heater + MLX90614 IR thermometer; metal detector; MAG3110 magnetometer | `normalForce`, `frictionForce`, `pressure*`, `foldingAngle`, `temperatureData`, `metalData`, `magneticData` |
| **TU3** | iPhone 8 camera: normal, macro and illuminated photos | `displayImage`, `macroImage`, `illuminatedImage` |
| **TU4** | scale + measuring jugs | `density` |

**Vibration procedure (TU1)** [P ToH20 p. 408]:
1. **Bare finger**: the operator holds TU1 between thumb and index finger. The index finger lies on
   the accelerometer and touches the surface directly. The operator taps, then slides.
2. **Steel tip**: afterwards, a 3D-printed stainless-steel hemisphere (6 mm diameter) is mounted on
   the ADXL335, and the same procedure is repeated.
3. The bearings take most of the operator's force. Speed and force are **neither controlled nor
   measured** [p. 410].
4. Processing: each raw scan is 5 s long. The motion start is detected by frame energy, and **1 s**
   from there is kept. The **audio is cut at the same indices** "due to the parallel recording
   procedure". Then the signals are band-limited to **10–1000 Hz** (to remove hand motion and
   sensor noise) and combined with **DFT321**.

The authors found that the steel tip **classifies better**, "presumably because they amplify the
tool-surface interaction". They expect the bare finger to "intuitively work better for haptic
display" (not yet proven) [p. 408].

### 4.2 The label code C_S_M_P_X_I [O]

| Letter | Meaning | Example |
|---|---|---|
| **C** | class (8) | C1 Wood · C2 Biodegradable · C3 Polymers · C4 Ceramics · C5 Glasses · C6 Stones · C7 Metals · C8 Composites |
| **S** | subclass | C1-S1 softwood, C1-S2 hardwood, C1-S3 barks … |
| **M** | material within the subclass | M1 … |
| **P** | processing / shape (meaning depends on the class) | C1: P1 veneered tangential … P6 natural sliced |
| **X** | extra: composition, moisture, colour, grit … | X1 pure/dry; C8-S4 sandpaper: X4 = P40 grit |
| **I** | **instance** (= repeated recording) | I1 … I5 |

The full P/X tables are in `context/LMT Haptic Texture Database.pdf`, pp. 2–12. The labels are also
stored as integers: `labelFinePX = 501080306` → C5 · S01 · M08 · P03 · X06.

### 4.3 What is on disk [V]

| Path | Content | Status |
|---|---|---|
| `LMT_FinalDatabase/CBM_FinalDatabase/C*/S*/M*/*.mat` | **The database.** 1,110 MATLAB v5 files of ~89 MB each (99 GB in total). One file = one instance of one material. Also 5 `tmp*.mat` leftovers (2 unreadable): ignore them. | original |
| `TexTUM___64400_DB_Paper/TexTUM_Adjusted_64400/` | **The paper's image set**: 184 materials × 5 instances × 70 crops of 500 × 500 px = **64,400** (the deep-learning experiment of ToH20, p. 406) | original |
| `TexTUM_Adjusted_193200/` | a larger crop set: 184 materials × 10 photo indices × 105 crops of 500 × 500 px = 193,200 (we count 193,134) | original |
| `processed*/` | outputs of our **old code** (resampled to 16 kHz, band-passed 30–800 Hz, RMS-normalised…) | **not source data: ignore** |

**222 vs 184.** `CBM_FinalDatabase` has 222 material folders. All 184 official materials (= the
TexTUM folder names) are among them; the **38 extras**, mostly C3, C5 and C6, are **incomplete**:
- 22 have no sliding data;
- 36 have no tap data;
- some have empty or odd-sized images.

**The official 184 are 100 % complete. Use only those.**

| Class | Name | Official 184 | Folders on disk |
|---|---|---|---|
| C1 | Wood | **88** | 88 |
| C2 | Biodegradable (fibres, fur, leather) | 24 | 24 |
| C3 | Polymers | 18 | 35 |
| C4 | Ceramics | 4 | 8 |
| C5 | Glasses | 4 | 11 |
| C6 | Stones | 28 | 35 |
| C7 | Metals | 12 | 14 |
| C8 | Composites | 6 | 7 |

The data is **heavily imbalanced**: almost half the materials are wood. Report results per class as
well as overall.

### 4.4 Fields inside each `.mat` [V, lengths checked on all files]

Each file holds one struct, `finalMaterialRecording`.

| Field | Samples | Rate | Duration | What it is |
|---|---|---|---|---|
| `accelDFT` | 3,000 | 3 kHz | 1.0 s | **sliding vibration, bare finger**, DFT321, 10–1000 Hz |
| `accelDFTSteelTooltip` | 3,000 | 3 kHz | 1.0 s | sliding vibration, steel tip |
| `sound` | 44,100 | 44.1 kHz | 1.0 s | **sliding sound, bare finger** |
| `soundSteelTooltip` | 44,100 | 44.1 kHz | 1.0 s | sliding sound, steel tip |
| `accelTap` | 15,003 | 3 kHz | 5.0 s | **tap vibration, bare finger** (one tap; **same in all 5 instances**) |
| `accelTapSteelTooltip` | 15,003 | 3 kHz | 5.0 s | tap vibration, steel tip (same in all 5) |
| `soundTap` | 220,500 | 44.1 kHz | 5.0 s | tap sound, bare finger (same in all 5) |
| `soundTapSteelTooltip` | 220,500 | 44.1 kHz | 5.0 s | tap sound, steel tip (same in all 5) |
| `normalForce`, `frictionForce` | 15,003 | 3 kHz | 5.0 s | TU2 FSR400 forces in N (eq. 1, p. 409), from a **separate** index-finger slide |
| `pressure`, `pressureFolding`, `foldingAngle` | 6,250 (≈25 % of files: 12,500) | 1.25 kHz | 5 s (10 s) | pressing / folding (compliance) |
| `temperatureData` | ≈2,010 | 200 Hz | ≈10 s | cooling after heating (warmth) |
| `metalData` | 3,000 (5 files: 30,007) | 3 kHz | 1 s | metal detector |
| `reflectance` | 3,000 (5 files: 30,007) | 3 kHz | 1 s | IR reflectance from TU1 |
| `magneticData` | ≈2,280 | ? | ? | magnetometer (not in the readme) |
| `displayImage`, `macroImage`, `illuminatedImage` | 4032 × 3024 × 3 `uint8` | — | — | normal, macro and lit photos |
| `density`, `ambientTemperature` | scalar | — | — | g/cm³, °C |
| labels | scalars / strings | — | — | `class`, `subclass`, `material`, `processing`, `extra`, `instance`, `labelCoarse/Medium/Fine/FineP/FinePX`, `materialNameEnglish`, `materialID` |

### 4.5 What the signals look like [V]

Figures: `analysis/step1_dataset/out/figs/*_overview.png`.

- **Sliding vibration**: energy from ≈50 Hz to ≈1.2 kHz, peak around 200–500 Hz, sharp drop above
  ≈1.2 kHz.
- **Sliding sound**: broadband, with low-frequency handling and room noise below ≈100 Hz.
- **Tap**: about 1 s of silence, one impact, a ringing decay of tens of ms, then silence. Steel rings
  far longer than rubber or hemp.
- **Friction force** (spruce): `normalForce` rises to ≈4.7 N, wobbles between ≈2 and 4 N, and ends
  at ≈3 s. It is clearly a human hand, not a controller. Peak normal force over all files: median
  4.9 N (5–95 %: 2.7–6.0 N).

**Amplitude (RMS, units undocumented, probably g)**

| Signal | Median | 5–95 % |
|---|---|---|
| `accelDFT` (bare finger) | 0.075 | 0.027–0.36 |
| `accelDFTSteelTooltip` | 0.135 | 0.041–0.54 |
| `sound` | 0.017 | 0.006–0.084 |

The steel tip gives about **1.8× stronger** vibration than the bare finger.

Median sliding RMS by class (bare finger): wood 0.054 · metals 0.077 · biodegradable 0.077 ·
polymers 0.081 · composites 0.108 · glasses 0.144 · stones 0.193 · ceramics 0.198. Hard, rough
surfaces vibrate most.

### 4.6 What the 5 instances really are: hidden copies [V]

| Signal | Finding | Script |
|---|---|---|
| **Taps** (all 4 tap fields) | One tap per material per tip, **copied** into all 5 instances: only 189 distinct byte patterns among 920 files. The readme says so too ("only one tap per material was recorded"). | `duplicates_184.py` |
| **Sliding** (all 4 sliding fields) | Every file is byte-distinct, but many instances are the **same signal × −1** (correlation −1.000 at zero shift) or near copies (≥ 0.97). Distinct recordings among 920: `accelDFT` **838** (corrected 2026-12-16; earlier 797), steel 770, `sound` ≈ 788, steel sound ≈ 803 (the last three not re-checked). Many "distinct" windows still **overlap by 0.5 s** (see the correction box at the top). | `near_duplicates_184.py`, `meta/lmt184_recordings.csv` |
| **Across materials** | Of all 920 × 920 pairs, only **brass (C7_S3_M02) and bronze (C7_S3_M03)** share sliding recordings: in all four sliding fields. | `cross_duplicates_184.py` |
| Side channels | Friction, reflectance, temperature and images: 10–18 materials each have some duplicated instances. The readme says pressing/folding values were copied for rigid materials (woods, stones), and that damping/relaxation were set to "extreme stiff" constants. | `duplicates_184.py` |

A sign flip changes nothing you would feel or hear. To a model, a −1 copy is the same example.

### 4.7 Time alignment in the 184 [V]

**Taps** (`tap_sync_184.py`, onset of sound minus onset of acceleration):

| | Bare finger | Steel tip |
|---|---|---|
| Files with exactly one tap detected in both channels | 671 / 920 (73 %) | 741 / 920 (81 %) |
| Files with ≥ 2 peaks (double tap or bounce) | ≈27 % | ≈19 % |
| Offset, median | **42.6 ms** | **45.4 ms** |
| Offset, 25–75 % | 34–49 ms | 41–48 ms |
| Within ±5 ms of the median | 39 % | 66 % |
| Within ±10 ms of the median | 66 % | 92 % |

These rows count each real tap about 5 times, because of the copies. The proportions are still
valid.

What the tap timing means:
- Sound reaching a microphone a few cm away takes < 1 ms. A 40+ ms delay is therefore a
  **recording-system latency** (audio buffering).
- The latency **jitters by several ms**, which is as long as a whole ringing period (1–10 ms), so a
  single fixed shift cannot align waveforms.
- Align **each pair by its own onset**, and use a rule for multi-peak files: keep the strongest tap,
  or drop the file.
- The bare-finger tap sound is weak, so part of its wider spread comes from our detector, not the
  recording.

**Sliding:** the paper cuts audio and vibration at the same indices. But if the same ≈43 ms latency
applies (very likely), the 1 s windows are offset by about that much. Envelope correlation can't
check this, because sliding is nearly stationary. **Treat 184 sliding as not sample-synchronised.**

> **Update 2026-12-13 (Step 2):** coherence, not envelope correlation, *can* check it. For the bare finger,
> the stored audio is offset by lag(I*n*) ≈ 43 + 160·(*n* − 3) ms. After undoing that shift, 743 / 920
> clips (81 %) are coupled, versus 1 % for a control. The steel-tip sound is not coupled at any lag.
> Coupling is still far from sample-exact (median coherence 0.28). Details: `docs/04` §1.2.

### 4.8 Where the readme is wrong or incomplete [V]

| Readme says | Files actually contain |
|---|---|
| sliding: all channels 15,000 samples at 3 kHz | `accelDFT` **3,000** (1 s); `sound` **44,100** (1 s at 44.1 kHz) |
| tapping: all 15,000 samples at 3 kHz | `accelTap` 15,003 (3 kHz); `soundTap` **220,500** (44.1 kHz) |
| sound at 3 kHz | 44.1 kHz (also stated in ToH20, p. 408) |
| reflectance: 6,250 samples | 3,000 |
| (not mentioned) | `magneticData`, `ambientTemperature`, `processing`, `extra` exist |
| "only one tap per material was recorded" | **correct**, and the tap is copied into all 5 instances |
| — | `materialID` sometimes ends in `.mat`: strip it when parsing |

---

## 5. 108 vs 184 side by side, and how much data there really is

| | LMT-108 | LMT-184 (official) |
|---|---|---|
| Device | Texplorer pen, steel tip r = 2.75 mm | Texplorer2 TU1 rolled on bearings; bare finger **and** 6 mm steel tip |
| Operators | first author (train) + 10 subjects (test, per the paper) | 2 operators |
| Speed / force | free, not measured | free, not measured |
| Accelerometer | ADXL335 ±3 g, **10 kHz**, 10 Hz–1 kHz | ADXL335 ±3 g, **3 kHz**, 10–1000 Hz |
| Sliding vibration in files | **3 separate axes**, 4.8 s | **DFT321 1-D**, **1 s** |
| Sliding sound | CMP-MIC8 inside the pen, 44.1 kHz, 4.8 s | lavalier on TU1, 44.1 kHz, 1 s |
| Tap vibration | Z axis, 0.16 s crop | 1-D, 5 s window with 1 tap |
| Tap sound | 0.238 s crop | 5 s window |
| Sound ↔ vibration sync | **none** (separately cut) | taps: ≈43–45 ms latency ± jitter; sliding: bare finger alignable with a per-instance offset (81 %), steel not (docs/04) |
| Images | 320 × 480 webcam, ±LED, 20 + 20 per material | 3 × 12 MP per instance + 350 (64,400 set) or 1,050 (193,200 set) crops per material |
| Other sensors | lateral FSR force, IR, metal | force/friction, compliance, thermal, metal, magnetic, IR, density |
| Perceptual data | **30-subject similarity of the 108 materials** | none |
| Files per material | 20 per modality | 5 instances × 2 tips |
| **Distinct** sliding recordings | ≈10 per material (overlapping cut-outs) | ≈4.2–4.4 per material per tip (every material keeps ≥ 3) |
| **Distinct** taps | ≈10 per material (test = train) | **1 per material per tip** |
| Sliding audio, files | 108 × 20 × 4.8 s ≈ 2.9 h | 184 × 5 × 2 × 1 s ≈ 31 min |
| Sliding audio, **distinct** | ≈1.4 h at most (≈10 × 4.8 s × 108, minus overlaps) | ≈26 min |

---

## 6. What this means for our project

These are **observations for Step 2**, not decisions yet.

1. **Sample-wise targets are badly posed for sliding.** Neither database aligns sound and vibration
   to the sample, so the *waveform* phase is simply not in the input. Pointwise metrics (PCC between
   waveforms, SNR, sample-wise L1) then measure luck. This is very likely why the earlier pipeline's
   waveform correlation stayed near 0.2.
   - What audio *can* predict for sliding is the **statistics**: PSD, band energies in the Pacinian
     and Meissner ranges, envelope and roughness-like features.
   - Texture rendering in haptics already works this way [L]: Culbertson et al.'s Penn Haptic Texture
     Toolkit renders from spectral/AR models, not from replayed waveforms.
2. **Taps allow more waveform-level prediction** once each pair is aligned at its onset: impact
   shape, ringing frequency, decay. But in the 184 there are only **184 distinct taps per tip**.
   Never count the 5 copies as 5 samples.
3. **Splits must be by material**, in both databases.
   - 184: sign-flipped copies, copied taps, and brass = bronze. Keep brass and bronze in the same
     split, or merge them.
   - 108: test files overlap training files.
   - "Seen materials, new instance" results are not meaningful in either database, because the
     instances are partly copies. The claim worth making is **unseen materials**.
4. **The data is small**: ≈26 min of distinct sliding audio in the 184, and ≈1 h+ in the 108. That
   argues for:
   - strong priors: pretrained audio encoders, low-dimensional output representations;
   - careful augmentation;
   - a compact model that fits the 6 GB GPU;
   - possibly pooling 108 + 184 for audio feature learning, keeping in mind that the devices differ.
5. **Audio + Image (phase 2):** the 184 is the better choice. It has 3 high-resolution photos per
   instance and hundreds of crops per material, while the 108 images are small and not tied to
   strokes.
6. **Bare finger vs steel tip** can be an extra condition, an augmentation, or a test of whether the
   model knows that the contact changes the vibration. The bare-finger recording is closest to what
   a fingertip feels, so it is the natural target for the perceptual experiment.

## 7. What this means for the perceptual experiment

- **Ground truth** = the recorded vibration (`accelDFT` / `accelTap`), played on the actuator. We
  compare it with the generated vibration, played the same way.
- **The units are undocumented** and every actuator has its own frequency response. Tactonic and
  HapCoil are voice-coil types with resonances around ≈50–300 Hz [L]. So:
  - equalise for the actuator;
  - calibrate the level;
  - put real and generated signals through **identical** processing.
- 1 s sliding clips are short but usable for same/different or similarity-rating trials. Use a
  seamless loop, or the 108's 4.8 s clips, to avoid clicks.
- The **108 similarity data** (Section 3.6) gives a perceptual reference at the material level.
  For example: does generated material A feel more like real A than like the materials people
  grouped with A?

## 8. Still open

- [ ] Acceleration units (g or volts) in both databases: not stated in either paper.
- [ ] Whether the published 108 test files are the same ones the paper used (Section 3.5). The data
  says the split leaks either way.
- [ ] Whether the ≈43 ms tap latency also applies to 184 sliding (it can't be tested from sliding
  alone).

Resolved since revision 1: who moved the tool (humans, both databases); 184 tip (bare finger +
steel); sensor and microphone models; which second was cut; the 38 extras (excluded); tap
copies; 108 paper details; 108 test files vs training files (overlap confirmed on all 108
materials); 108 sound ↔ acceleration re-pairing (not possible).

## 9. Panel drill: questions you should be able to answer

**Q: How was the data recorded?**
Freehand by humans, with hand-held multi-sensor devices.
- **108:** the Texplorer pen with a 2.75 mm-radius steel tip. Inside are an ADXL335 accelerometer
  at 10 kHz and a CMP-MIC8 microphone at 44.1 kHz. Each recording was one tap, then 5 s of
  sliding.
- **184:** Texplorer2 Unit 1, rolled on bearings. The ADXL335 runs at 3 kHz and a lavalier mic at
  44.1 kHz. Each material was tapped and slid once with the bare finger on the accelerometer, and
  once with a 6 mm steel tip.

Speed and force were never controlled or measured (WHC17 p. 353; ToH20 p. 410).

**Q: Is any of it robot-controlled?**
No. The Phantom Omni robot recordings belong to the old 69-material work (ToH17), and we don't use
them. The 184 authors chose a human operator on purpose: it is cheap, flexible and works on any
object.

**Q: Why 3 kHz for vibration but 44.1 kHz for audio?**
Touch is sensitive only up to about 1 kHz, so 3 kHz (Nyquist 1.5 kHz) is enough. Audio needs
44.1 kHz for hearing.

**Q: What is DFT321?**
A way to merge 3-axis acceleration into one channel while keeping the total energy at every
frequency. Actuators shake along one axis, and people are poor at sensing vibration direction at
high frequencies.

**Q: How much data do you really have?**
- 184 sliding: 920 one-second pairs per tip, of which ≈770–800 are distinct.
- 184 taps: 184 per tip.
- 108: 20 files per material, but they are overlapping cut-outs of about ten recordings.

**Q: Are audio and vibration synchronised?**
Not to the sample.
- 108: the files were cut separately.
- 184 taps: ≈43–45 ms latency with several ms of jitter, so we align each pair by onset.
- 184 sliding: bare finger alignable at frame level after a per-instance shift (docs/04); still no phase-level sync, so targets stay spectral.

**Q: How do you avoid leakage?**
We found hidden copies: copied 184 taps, sign-flipped 184 sliding instances, brass = bronze, and
108 test files cut from training recordings. So every split is **by material**, and we never use
the official 108 split.

**Q: What does the perceptual similarity data measure?**
How often 30 people put two of the 108 real materials in the same group when sorting by feel. It
measures similarity between materials, not between vibration recordings.

**Q: Tapping versus sliding?**
- Tapping → hardness and damping: impact sharpness, ringing frequency, decay.
- Sliding → roughness and texture: spectral shape, level, irregularity.

## 10. Questions we asked while studying (2026-12-12)

**Why record at 3–10 kHz if touch stops at ~1 kHz?**
The sample rate is not the highest frequency you capture. By the Nyquist theorem, a rate of fs
only represents frequencies below fs/2. Anything above fs/2 does not vanish: it **aliases** (folds
back) to a false lower frequency. For example, 2 kHz sampled at 3 kHz shows up as a fake 1 kHz.

So you must low-pass below fs/2 *before* sampling, and real filters roll off gradually. That needs
a margin:
- to keep 0–1000 Hz you need fs > 2 kHz;
- **3 kHz** (limit 1.5 kHz) leaves a 500 Hz guard band for the filter (184);
- **10 kHz** (108) is simply the rate of the shared data-acquisition card. The content is still
  low-passed at 1 kHz [P WHC17 p. 353], so we can resample the 108 vibration to 3 kHz without
  losing anything perceptible.

**Is there a third, "normal" tip in the 184?**
No. There are exactly two versions:
- fields **without** a suffix (`accelDFT`, `sound`, `accelTap`, `soundTap`) = **bare finger**;
- `*SteelTooltip` = **steel tip**.

Revision 1 called the first one the "default tip"; that was only a name for "no suffix", and it was
misleading.

**If nothing is controlled, why are there force signals?**
"Uncontrolled" means nobody *imposed* a speed or force. It does not mean nothing was measured.
- **184:** `normalForce` (pressing) and `frictionForce` (tangential) come from two FSR400 sensors
  on **Unit 2**, during a **separate** slide with the index finger. Their purpose is the friction
  dimension (friction ≈ tangential / normal force) [P ToH20 p. 409]. They describe the *material*,
  not the force during the vibration scan, where force was not measured.
- **108:** `FricScans` FSR1/FSR2 are two **lateral** force sensors on the same pen. They give a
  differential friction signal, not normal force [P WHC17 p. 353]. They were sampled on the same
  card as the acceleration; we have not verified alignment.
- **Speed** was never measured in either database.

**Did one operator do the bare-finger scans and the other the steel-tip scans?**
The paper doesn't say. It states only that "two human operators scanned each material (five times
in total)" [P ToH20 p. 410]. It doesn't say who did which instance or which tip, and the files
don't record the operator. Don't claim a split in either direction.

---

## Appendix: scripts (run from the repo root with `.venv\Scripts\python.exe`)

| Script | What it checks / produces |
|---|---|
| `verify_freehand.py` | controlled-vs-freehand fingerprints (ramp, repeatability, force steadiness) + figures |
| `survey_184.py` | `out/survey_184.csv`: per-file lengths, RMS, peaks, labels, image shapes (~20 min) |
| `summarize_184.py` | completeness, length, amplitude and tap-timing tables of Section 4 |
| `tap_sync_184.py` | `out/tap_sync_184.csv`: tap counts and sound–vibration offsets |
| `inspect_184_signals.py` | overview, force and image figures for chosen materials |
| `duplicates_184.py` | exact (byte) duplicates among the 5 instances |
| `near_duplicates_184.py` | sign-flipped and near copies among instances |
| `cross_duplicates_184.py` | all 920 × 920 sliding pairs, across materials |
| `sync_108.py` | 108 tap-crop positions and the sliding envelope sync test |
| `overlap_108.py` | overlapping cut-outs and train↔test overlap in the 108 (15 materials) |
| `verify_108_paper.py` | 108 test-vs-train overlap on **all** materials, and sound↔acceleration re-pairing |

All scripts are in `analysis/step1_dataset/`; outputs go to `analysis/step1_dataset/out/`.
