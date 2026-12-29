"""The frozen methods, built by the frozen run scripts, in groups that are fitted together.

Reproducibility: a refit on the same machine repeats M2 exactly (docs/13 P2 vs results/audio_models: every score
identical). B4 and B5 use GPU operations without a deterministic version, so single recordings move a little
(B4: mean |difference| 0.27 dB, mean 0.02 dB). ``TOLERANCE`` is the largest accepted shift of the *mean*.

B5 detail: ``CaiB5.fit`` seeds torch and then loads its frozen networks on first use, which consumes random numbers.
In the committed run that happened in fold 0 only, so on any other fold the networks are loaded beforehand.
"""
from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed

from haptics.baselines import CONVERTERS
from haptics.context import cached, load_context
from haptics.v2.common import AI1, B4, B5, I1, M2, UNSEEN, Run, frozen_params, load_script, selected_baselines

GROUPS = ("baselines", "audio", "image", "zhan", "cai")
TOLERANCE = {M2: 0.03, I1: 0.03, AI1: 0.03, B4: 0.10, B5: 0.30}    # dB; baselines: 0.005


def group_context(run: Run, group: str):
    cfg = run.cfg
    ctx = load_context(cfg, zhan=group == "zhan", images=group in ("baselines", "image", "cai"), cai=group == "cai")
    if group == "baselines":
        name = selected_baselines(cfg)["B0"].split("-", 1)[1]
        old = cfg.cache_dir / f"b0_{name}.npy"                     # written by run_baselines.py; else computed here
        path = old if old.exists() else run.feat / f"b0_{name}.npy"
        ctx.converted[name] = cached(path, lambda: np.stack(
            Parallel(n_jobs=-1)(delayed(CONVERTERS[name])(s) for s in ctx.data.sound)))
    return ctx


def group_factory(run: Run, group: str, ctx):
    """(factory, settings, before_fold hook) of one group."""
    cnn, img = frozen_params(run.smoke)
    if group == "baselines":
        build, want = load_script("run_baselines").build_methods, set(selected_baselines(run.cfg).values())

        def factory():
            keep = {k: v for k, v in ctx.converted.items()}
            full = {n: keep.get(n) for n in CONVERTERS}             # build_methods lists both converters
            ctx.converted = full
            ms = [m for m in build(ctx) if m.name in want]
            ctx.converted = keep
            missing = want - {m.name for m in ms}
            if missing:
                raise RuntimeError(f"baseline variants not available: {sorted(missing)}")
            return ms
        return factory, dict(variants=sorted(want)), None
    if group == "audio":
        build = load_script("run_audio_models").build
        return lambda: build(["M3"], cnn), dict(cnn=cnn), None       # script key "M3" = the frozen model M2
    if group == "image":
        build = load_script("run_image_models").build
        return lambda: build(["I1", "AI1"], cnn, img), dict(cnn=cnn, img=img), None
    if group == "zhan":
        from haptics.models.zhan import ZhanB4
        kw = dict(epochs=1, decay_start=0, crops_per_pair=1) if run.smoke else {}
        return lambda: [ZhanB4(**kw)], dict(zhan=kw), None
    if group == "cai":
        from haptics.models import cai
        s = load_script("run_b5_cai")
        kw = dict(iters=2, val_every=1) if run.smoke else dict(iters=s.ITERS, val_every=s.VAL_EVERY)
        shared = {}

        def factory():
            m = cai.CaiB5(**kw)
            m._frozen = shared.get("nets")
            shared["last"] = m
            return [m]

        def before(k, label):
            m = shared["last"]
            if label != UNSEEN or k != 0:                          # see the module docstring
                shared["nets"] = m.frozen()
        return factory, dict(cai=kw), before
    raise ValueError(group)
