"""Spectra of real and generated vibrations for the example figure (docs/15, Fig. 3).

Re-fits the frozen B1, B3, M2 and B4 on one unseen-material fold (fold 0; ~25 min GPU, mostly B4) and stores,
for every distinct test recording of that fold, the real log-PSD and each method's log-PSD **as played** (Welch PSD
of the generated waveform, i.e. what is scored and felt). Nothing here changes any reported result.

    uv run python analysis/step3_figures/example_predictions.py      -> out/fold0_spectra.npz
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from haptics.baselines import GlobalMean, NeighbourLevel
from haptics.config import load_config
from haptics.context import load_context
from haptics.data.metadata import distinct_indices
from haptics.data.splits import fold_indices, load_split
from haptics.metrics import log_psd, lsd
from haptics.models.zhan import ZhanB4

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from run_post_hoc import frozen_m2  # noqa: E402  (the frozen M2 config)

FOLD = 0
OUT = Path(__file__).parent / "out" / "fold0_spectra.npz"


def main():
    cfg = load_config()
    ctx = load_context(cfg, zhan=True)
    split = load_split(cfg.splits_dir / "unseen_material_5fold.json")
    idx = fold_indices(ctx.table, split, FOLD)
    train, val = distinct_indices(ctx.table, idx["train"]), distinct_indices(ctx.table, idx["val"])
    test = distinct_indices(ctx.table, idx["test"])
    methods = {"B1": GlobalMean(), "B3": NeighbourLevel("B3", ("audio_logmel",), 20, "spectrum"),
               "M2": frozen_m2(), "B4": ZhanB4()}
    out = dict(rec_id=ctx.table["rec_id"][test], material=ctx.table["material"][test],
               real=ctx.accel_db[test])
    for key, m in methods.items():
        m.fit(ctx, train, val_idx=val)
        wave, _ = m.predict(ctx, test)
        out[key] = log_psd(wave)
        print(f"{key}: fold-0 test raw LSD (recording mean) {lsd(out[key], out['real'])[0].mean():.2f}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **out)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
