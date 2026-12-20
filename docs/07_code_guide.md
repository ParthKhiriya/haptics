# 07 — Code guide (branch `spectral-pipeline`)

*Started 2026-12-16 (Day 1). Short reference: what each file does and how to run it.*

## Run order

```
python scripts/prepare_lmt184.py     # 1. raw .mat -> cache (~30 min, once) + meta/lmt184_recordings.csv
python scripts/make_splits.py        # 2. splits/*.json (frozen; same seed -> same files)
python scripts/reference_bounds.py   # 3. ceiling / floor / S2 target -> results/
python scripts/compute_embeddings.py # 4. pretrained AST / DINOv2-S / ResNet-50 embeddings -> cache/ (~12 min, GPU)
python scripts/run_baselines.py      # 5. B0, B1, B2 on both splits -> results/baselines/ (~2 min)
python scripts/run_audio_models.py tune   # 6a. our audio models, validation folds only (tuning)
python scripts/run_audio_models.py final  # 6b. frozen config, val + test, both splits (~35 min, GPU)
python scripts/run_b4_zhan.py final       # 7. B4 Zhan re-implementation, both splits (~3 h, GPU)
python scripts/s1_report.py               # 8. S1 / S2 report: main model vs B0-B4 -> results/s1_audio.*
python scripts/compute_embeddings.py --only crops   # 9a. per-crop image embeddings (~7 min, GPU)
python scripts/run_image_models.py tune   # 9b. image / audio + image models, validation only
python scripts/run_image_models.py final  # 9c. frozen config, both splits, S3 ablation -> results/image_models/
python scripts/run_b5_cai.py check        # 10a. B5 Cai 2021 re-implementation, fold-0 validation (learning curve)
python scripts/run_b5_cai.py final        # 10b. both splits, 6,000 iterations (~5 h, GPU) -> results/b5_cai/
python scripts/main_table.py              # 11. the paper's main table + fusion vs prior work -> results/main_table.*
# post hoc (docs/13), validation only unless noted:
python scripts/run_audio_models.py tune --variants M3 --set width=64          # 12a. P1 (not adopted)
python scripts/run_post_hoc.py p2                                             # 12b. P2 M2 + B4 average (~2 h, not adopted)
python scripts/run_audio_models.py tune --variants M3 --set global_level=true # 12c. P3+P4 (adopted)
python scripts/run_post_hoc.py final      # 12d. adopted candidate on test, run ONCE (M2GL + AI1GL) -> results/post_hoc/
python analysis/step3_posthoc/envelope_check.py        # 12e. P5: vibration vs sound envelope on aligned clips
python analysis/step3_posthoc/envelope_modulation.py   # 12f. P5: sound-envelope modulation, envelope metrics
python analysis/step3_figures/example_predictions.py   # 13a. fold-0 re-fit for the example-spectra figure (~25 min GPU)
python analysis/step3_figures/make_figures.py          # 13b. all figures -> results/figures/ (docs/15)
python -m pytest                     # unit tests + data tests
```

Run them with the project venv: `uv run python …`, or `.venv\Scripts\python.exe …`.

## Package `src/haptics/`

| File | What it does |
|---|---|
| `config.py` | Reads `configs/data.yaml` (paths, seed). `HAPTICS_DATA_184` overrides the dataset path. |
| `data/lmt184.py` | Finds the official 184 materials, reads raw files, builds and loads the cache. **The instance index comes from the file name**, not the struct field (wrong in 11 materials). |
| `data/dedup.py` | Copy detection (max \|NCC\| ≥ 0.97) and **shared-sample detection**: overlapping windows, whose common segment correlates at \|r\| ≥ 0.95. Merged into pieces with union-find. |
| `data/alignment.py` | Per-instance sound lag rule (docs/04), coupled / not coupled against a 1 % control. |
| `data/metadata.py` | Builds `meta/lmt184_recordings.csv`: one row per recording, with copy groups, material group, alignment. `distinct_indices()` gives one recording per copy group. |
| `data/splits.py` | Unseen-material 5-fold + validation, seen-material split, leak checker. |
| `dsp.py` | Filters, resampling 44.1 → 3 kHz, coherence at a lag. |
| `metrics.py` | **Frozen** metrics: LSD raw/shape, band errors, centroid, level, closed gap, retrieval rank. |
| `stats.py` | **Frozen** aggregation and tests: per-material means, Wilcoxon + Holm, bootstrap CI. |
| `references.py` | Ceiling and floor per recording; post-hoc oracle material mean (fair upper reference for averaging models). |
| `synthesis.py` | Predicted log-PSD → waveform: white noise shaped by the spectrum (D8). Same seed per test recording for every method. |
| `features.py` | Audio log-mel (16 kHz, 64 bands, 25 ms / 10 ms) and its clip statistics. |
| `baselines.py` | B0 (frequency shift, carrier), B1 (global mean), B2 (retrieval with any embedding), B3 (k-NN average: neighbour level or neighbour spectrum). Interface `fit(ctx, train_idx)` / `predict(ctx, idx) -> (waveform, spectrum)`, which our models will follow too. |
| `embeddings.py` | Frozen pretrained embeddings: AST (audio, per recording), DINOv2-S and ResNet-50 (image, mean over a material's 350 crops). |
| `context.py` | Loads cache, metadata, real spectra and cached input features into one `Context` (used by all run scripts); `images=True` adds the image embeddings (material mean and per crop). |
| `models/zhan.py` | B4: Zhan et al. 2024 Residual U-Net (Table I), LMS features, inverse mel + Griffin-Lim (docs/09). |
| `models/audio_net.py` | Our CNN: log-mel in, a vibration spectrum per 10 ms frame out; power-mean pooling. Option `global_level` (post hoc P3+P4): one zero-initialised dB offset per clip from the time-averaged features. |
| `models/audio_methods.py` | M0 ridge, M1/M1b/M2 CNN variants (D6 ablation), training with early stopping, seed ensembles. Hooks `_make_net` / `_net_out` let the image models reuse the trainer. |
| `models/cai.py` | B5: Cai et al. 2021 residue-fusion GAN (generator, critic, WGAN-GP + VGG + feature matching), log-STFT + Griffin-Lim (docs/11). |
| `models/image_methods.py` | I1 image only and AI1 audio + image (M2 + image branch at the output head), frozen DINOv2-S crops, random crop per step (docs/10). |
| `models/ensemble.py` | `SpectralAverage`: mean of several methods' predicted log spectra (post hoc P2). |
| `temporal.py` | Frame envelopes (30 ms / 10 ms), sound ↔ vibration overlap per lag, beta fit, sound-envelope modulation of a waveform (post hoc P5). |
| `evaluation.py` | Shared harness: fits each method per fold, scores val + test distinct recordings, frozen aggregation, Wilcoxon + Holm comparisons. |

## Committed outputs

| Path | Contents |
|---|---|
| `meta/lmt184_recordings.csv` | 920 rows of derived metadata (no signals) |
| `meta/lmt184_shared_samples.csv` | every pair of windows that share samples (vibration or sound), with lag |
| `splits/unseen_material_5fold.json` | the primary split |
| `splits/seen_material_heldout_piece.json` | the secondary split (leak-free, 53 materials; docs/05 A1, decided 2026-12-16) |
| `results/reference_bounds*.{json,csv}` | ceiling, floor, S2 target |
| `configs/audio_model.yaml` | frozen CNN hyperparameters (with the tuning trials in comments) |
| `configs/image_model.yaml` | frozen image-branch settings (with the tuning trials in comments) |
| `results/image_models/` | per-recording scores, `summary.md` (modality table, S3), `tuning_log.jsonl` |
| `results/b4_zhan/` | B4 per-recording scores, training losses |
| `results/b5_cai/` | B5 per-recording scores, `summary.json` (incl. validation curve per fold), `check.json` (fold-0 check), `final_log.txt` |
| `results/main_table.{md,json}` | the paper's main table (unseen test) and fusion vs B4 / B5 |
| `results/s1_audio.{md,json}` | the S1 / S2 decision table for the audio task |
| `results/audio_models/` | per-recording scores, `summary.md`, `tuning_log.jsonl` (every validation trial) |
| `results/post_hoc/` | P2 / P3+P4 logs, `tuning_log.jsonl`, the one test run `final_summary.{md,json}` + per-recording CSVs (docs/13) |
| `results/figures/` | the 10 figures (PNG + PDF), explained in docs/15 |
| `results/baselines/` | per-recording scores per split, `summary.json`, `summary.md` (the baseline table) |

`cache/` (signals, features, B0 conversions, embeddings) is git-ignored: anyone with the dataset can rebuild it.

## Tests (`tests/`)

- **Unit tests** use synthetic signals and run anywhere: metric definitions, gain invariance, Holm,
  Wilcoxon, copy detection, the coherence lag, and split leak checks (including a test that a leak is
  caught).
- **Data tests** (`test_data.py`) check the real cache and metadata against the Step 1–2 facts:
  920 recordings, 838 distinct vibrations, brass/bronze merged, overlapping windows (53 materials with ≥ 2
  independent pieces), alignment counts, splits reproducible.
  They are skipped when the dataset is not present.

## Day 1 data findings (2026-12-16)

| Finding | Effect on the pipeline |
|---|---|
| Struct `instance` repeats a value in 11 materials | instance = file-name index |
| `C6_S1_M8_P4_X1_I5` labelled foam glass / class 5, but its signals are diabase | class and subclass from the folder; name = the material's majority label |
| Windows overlap: vibration every 0.5 s, sound every 0.34 s, from one recording | pieces in the metadata; seen split and ceiling are overlap-aware |
| 0.50 − 0.34 = 0.16 s explains the per-instance sound lag | the alignment rule is a correction of a cutting error |
| 838 distinct vibrations (not 797) | docs corrected |
