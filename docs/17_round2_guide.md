# 17 — Round 2 after the supervisor meeting: what was added and how to run it

*2026-12-29. Plan: [16_meeting_2026-12-21_plan.md](16_meeting_2026-12-21_plan.md). No result in this file: the numbers come
from the runs and are written to `results/v2/`.*

## 1. What was added, and what was not touched

The frozen pipeline (models, configs, splits, metrics, results) is **unchanged**. Everything new sits in new files:
`src/haptics/v2/`, `scripts/v2/`, `tests/*v2*` and this document. New results go to `results/v2/`, never into an
existing results folder.

| Supervisor point | Script | Output in `results/v2/` |
|---|---|---|
| 1. Metrics of the prior papers | `save_outputs.py`, `prior_metrics.py` | `rerun_check/`, `prior_metrics/` |
| 2. Which split did they use? | text in §3; `leaky_split.py` (illustration) | `leaky_split/` |
| 3. Seen vs unseen | `seen_vs_unseen.py`, `learning_curve.py` | `seen_vs_unseen/`, `learning_curve/` |
| Main priority: improve the software | `error_analysis.py`, `prepare_tap.py`, `improve.py` | `error_analysis/`, `improve/` |
| 4. Steel tooltip | `run_steel.py` | `steel/` (also `meta/steel/`, `splits/steel/`) |

Raw LSD stays the primary metric and S1–S3 do not change. M2 and AI1 stay the main, pre-registered results; everything
in `improve/` is post hoc.

## 2. The prior papers' metrics

**Agree on this list before the real run.** It is fixed before anything is computed, and every number is reported,
whichever method wins.

### 2.1 List

| Metric | From | How it is computed here |
|---|---|---|
| LMS RMSE, MAE, SSIM (global) | Zhan, Eqs. 5–7 | 128-mel log spectrogram with B4's settings, one scale to [−1, 1] from the training recordings of the fold, never per signal |
| LMS SSIM, 7 × 7 windows | usual definition | the same images |
| Waveform RMSE, MAE, SSIM (global) | Zhan | waveform scaled to [−1, 1] with one training constant |
| Classifier top-1 / top-5 | Cai | small CNN trained on real recordings; 183 material classes (brass and bronze share recordings and count as one) |
| Classifier, 8 categories, balanced | closest to Cai's 9 classes | same network, second output |
| FID, KID | Cai (FID) | Inception-v3 features of the spectrogram images |
| ST-SIM, SPQI | docs/05 D14 | package `vibromaf`, signals resampled to the 8 kHz it assumes |
| Envelope SD error, envelope correlation | docs/13 P5 | does the output fluctuate as much as, and together with, the real vibration? |

### 2.2 Time alignment

LSD ignores time; most of these metrics do not. The database cut sound and vibration at different places (−277 to
+363 ms, depending on the instance). A method that follows the sound frame by frame (B0, B4, our time-varying variants)
would be compared with the wrong moment. The main columns undo this offset and compare only the overlap, on the recordings
whose offset is known. The per-recording files also hold `*_stored` columns without the correction.

### 2.3 Details to know when reading the tables

- **Cross-fitting.** Retrieval methods play back real recordings. Three classifiers are trained, each without a third of
  the independent recordings, and a clip is judged by one that has not seen it. Materials with a single independent
  recording are left out of the accuracy.
- **FID** uses ImageNet weights from torchvision, so it can be compared inside our table only, not with Cai's 48.4. It is
  biased for small samples; read **KID** first. Its interval is a jackknife over groups of materials (the plan said
  bootstrap, but repeated clips bias a kernel estimate).
- **FID and KID judge whether the clips as a whole look like real vibrations, not whether each clip fits its material.** Real
  recordings of the wrong material score almost as well as the right ones. Rows that play back real recordings (retrieval
  and the reference rows) can have a KID slightly below 0, because the same recordings are also in the real set.
- **ST-SIM** can be undefined for unrelated noise. Those cases count as 0.

### 2.4 Validity check

Every metric is also computed for real recordings: another recording of the same material (ceiling) and one of a wrong
material (floor). A metric that does not rank ceiling above floor cannot judge fidelity on this data, and the table says
so. We expect the waveform metrics to fail, because a texture vibration is noise with an arbitrary phase. That is a
hypothesis until the run is done.

## 3. Which split did the prior work use?

**Both tested on materials that were already in training.** Neither had a test on held-out materials as its main result.

| | Zhan 2024 | Cai 2021 | Ours |
|---|---|---|---|
| Data | LMT-69, 9 materials × 10 recordings | LMT-108, 9 materials | LMT-184, 184 materials |
| Split | random 8 : 1 : 1 over 4,050 crops and masked copies | 8 : 1 : 1 inside each material | unseen: 5 folds over materials; seen: held-out recordings of 53 materials |
| Can parts of one recording be in training and test? | yes | depends on the crops | no, checked in code |
| New materials tested | 4, from the training categories, waveform metrics only | none | all 184 |

- Our **seen** split is the closest match to their setting, and it is stricter: no shared samples.
- Our **unseen** split has no counterpart in their work.
- `leaky_split.py` repeats their kind of random split on our data, to show how much it flatters each method. It is an
  **illustration, never a result**, and its output files say so.

**Seen vs unseen, fairly.** The two published columns average different materials (184 and 53). `seen_vs_unseen.py` compares
each method on the same 53 materials and the same recordings. In the seen split the models also train on more materials;
B1 ignores its input, so its gap shows the size of that effect, and one column removes it.

## 4. Improvement round 2

| Candidate | Idea |
|---|---|
| `M2+tap`, `AI1+tap` | the tap sound of the material as an extra input, through the frozen fusion network |
| `TV-env-reg`, `TV-env-sd` | the strength of the output follows the envelope of the sound (docs/13 P5) |
| `TV-frames` | use the spectrum the network already predicts for every 10 ms, instead of the average |

**Rule, fixed before any run** (`src/haptics/v2/selection.py`):

- two different validation splits; the test folds are not scored during selection;
- an accuracy candidate must improve raw LSD by at least 0.10 dB on **both**;
- a time-varying candidate must improve both envelope measures on both, at a cost of at most 0.05 dB raw LSD; if several
  variants of one model pass, the one with the smallest envelope SD error is taken;
- one test run for the adopted candidates. All candidates are reported, adopted or not. "None adopted" is a valid result.

**Open question for the supervisor:** is a tap a fair input, or must the input be the sliding sound only? If not, use
`--no-tap`.

Not done: a fine-tuned audio encoder, extra losses, and more data (I3–I5 of the plan).

## 5. Steel tooltip

The steel recordings are already in the signal cache. They get their own cache folder, metadata and splits, because their
copies and overlaps differ from the finger's. The finger's material folds are reused if they are leak-free for the steel
data; otherwise new folds are made, and the log says which.

Sound and vibration of the steel tip are not aligned at any offset (docs/04), so nothing can be trained on aligned pairs:

- our models use the material-level target of M1; hyperparameters are the frozen ones, nothing is tuned on steel data;
- B4 is trained on random pairs within a material; B5 is left out;
- paired time metrics are computed on the clips as stored and say little here.

Two extra questions are answered: does the photo help more with the tool than with the finger, and can the finger's sound
predict the tool's vibration?

## 6. How to run it

On the machine that made the committed results (Windows, RTX 4050), in the repository folder. `vibromaf` is only needed
for this run and is not added to the project.

1. Get the code and install as before:

   ```bash
   git pull
   ```
   ```bash
   uv sync
   ```

2. Trial of every step on a few materials. It writes only below `cache/`, except for `meta/steel/` and `splits/steel/`,
   which are final. **Do this first, and stop if anything fails.**

   ```bash
   uv run --with vibromaf==0.0.8 python scripts/v2/run_all.py --smoke
   ```

3. The real run, about 18 hours (estimated from the earlier runs). Turn off sleep mode first.

   ```bash
   uv run --with vibromaf==0.0.8 python scripts/v2/run_all.py
   ```

- **It can be stopped with Ctrl+C at any time.** The same command continues; finished folds are not repeated.
- `--list` shows what is done. `--only STEP` runs one step. `--skip-b5` saves about 5 hours, `--skip-steel` about 4.
- The raw dataset must be reachable for the tap sounds (`dataset_184/`, or the variable `HAPTICS_DATA_184`).
- Internet is needed once, for the Inception-v3 weights (about 100 MB). Without them FID and KID are skipped.
- Logs: `cache/logs/v2/<step>.log`. If a step fails, the steps that do not need it still run.

**If `save_...` stops with "does not reproduce the committed results":** the re-run differs from the committed scores by more
than the tolerance in `src/haptics/v2/groups.py`. M2, I1 and AI1 should repeat almost exactly on the same machine; B4 and
B5 move a little, because some of their GPU operations are not deterministic. Look for a changed package version or a
rebuilt cache before using `--accept-differences`.

## 7. After the run

1. Read `results/v2/prior_metrics/summary.md`, starting with the validity table, then the other `summary.md` files and
   `improve/selection.md`.
2. Commit `results/v2/`, `meta/steel/` and `splits/steel/`. `cache/` stays local.

   ```bash
   git add results/v2 meta/steel splits/steel
   ```

3. Then update the slides and the main documents. Nothing in this round changes the existing tables by itself.

**Tests.** `uv run pytest tests/test_v2_units.py` checks the metrics, splits and rules in seconds. `uv run pytest tests/test_v2_pipeline.py` runs the whole chain on a small synthetic database, on the CPU, with
small stand-ins for the pretrained networks (about 5 minutes).
