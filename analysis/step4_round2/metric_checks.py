"""What do waveform RMSE and spectrogram RMSE reward? (docs/18 section 6)

    uv run python analysis/step4_round2/metric_checks.py

Needs the outputs saved by round 2 (cache/outputs/, scripts/v2/run_all.py). Same clips, alignment, scaling and code as
results/v2/prior_metrics/. Nothing is trained. Done after the results were known: it explains the metrics, it is not a result.
Scored on the aligned unseen-material test clips, mean over materials:
  silence                all zeros
  true spectrum          the real clip's own spectrum, played our way (shaped noise): the best our synthesis could do
  M2 / M2 smooth         M2 as played now / the same prediction played by Griffin-Lim without the random noise texture
Output: results/v2/metric_checks.json
"""
import json
from collections import defaultdict

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import wilcoxon

from haptics.config import load_config
from haptics.context import load_context
from haptics.data.metadata import distinct_indices
from haptics.data.splits import fold_indices, load_split
from haptics.metrics import log_psd, lsd
from haptics.models.zhan import lms_to_waveform, vibration_lms
from haptics.synthesis import shaped_noise
from haptics.v2.prior_metrics import _paired, centred, fold_scales, in_overlap

SPLIT, M2, B4 = "unseen_material_5fold", "M2-cnn-segments-paired", "B4-zhan"
KEYS = ("lms_rmse", "lms_ssim", "wav_rmse", "lsd_raw")
DRAWS = 16                                                  # noise draws averaged for the smooth version


def saved(store, group, name):
    """{recording: (fold, waveform, spectrum)} of one method's test clips."""
    out = {}
    for p in sorted((store / group).glob(f"{SPLIT}_fold*.npz")):
        with np.load(p, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            i = meta["methods"].index(name)
            for k, w, s in zip(z[f"m{i}_test_idx"], z[f"m{i}_test_wave"], z[f"m{i}_test_spec"]):
                out[int(k)] = (meta["fold"], w, s)
    return out


def score_clip(ref, ref_db, lag, scale, seed, b4, m2, m2_spec):
    def put(wave, base="vibration"):
        r = _paired(*in_overlap(np.asarray(wave, float), ref, lag, base), scale, False)
        r["lsd_raw"] = float(lsd(log_psd(np.asarray(wave, float)[None]), ref_db[None])[0][0]) if np.any(wave) else float("nan")
        return {k: r[k] for k in KEYS}
    lms = vibration_lms(shaped_noise(m2_spec, [seed + 100 + i for i in range(DRAWS)])).mean(0)
    flat = np.repeat(lms[:, 5:-5].mean(1, keepdims=True), 101, axis=1)
    return {"silence": put(np.zeros(len(ref))), "B4": put(b4, "sound"), "M2": put(m2),
            "true spectrum": put(shaped_noise(ref_db, [seed + 1])[0]), "M2 smooth": put(lms_to_waveform(flat, seed))}


def main():
    cfg = load_config()
    ctx, split = load_context(cfg), load_split(cfg.splits_dir / f"{SPLIT}.json")
    t, accel = ctx.table, np.asarray(ctx.data.accel, float)
    real_lms = vibration_lms(centred(accel))
    scales = {f["fold"]: fold_scales(accel, real_lms, distinct_indices(t, fold_indices(t, split, f["fold"])["train"]))
              for f in split["folds"]}
    store = cfg.cache_dir / "outputs"
    b4, m2 = saved(store, "zhan", B4), saved(store, "audio", M2)
    ids = [k for k in b4 if t["align_coupled"][k]]
    rows = Parallel(n_jobs=8)(delayed(score_clip)(accel[k], ctx.accel_db[k], float(t["align_lag_ms"][k]), scales[b4[k][0]],
                                                  int(ctx.seeds([k])[0]), b4[k][1], m2[k][1], m2[k][2]) for k in ids)
    means = {}
    for n in rows[0]:
        means[n] = {}
        for key in KEYS:
            d = defaultdict(list)
            for k, r in zip(ids, rows):
                d[t["material"][k]].append(r[n][key])
            means[n][key] = np.array([np.mean(d[m]) for m in sorted(d)])
    out = dict(clips=len(ids), materials=len(means["B4"]["lms_rmse"]),
               mean={n: {k: float(v.mean()) for k, v in d.items()} for n, d in means.items()},
               lms_rmse_vs_b4_p={n: float(wilcoxon(d["lms_rmse"] - means["B4"]["lms_rmse"]).pvalue) for n, d in means.items() if n != "B4"})
    path = cfg.results_dir / "v2" / "metric_checks.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
