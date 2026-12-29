"""The whole round-2 chain (docs/17) on a small synthetic database, on the CPU, with the real scripts (--smoke).

Pretrained networks (DINOv2, VGG19, Inception-v3) are replaced by small stand-ins, so nothing is downloaded.
"""
import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from haptics.v2.common import AI1, M2, SEEN, SPLITS, UNSEEN, load_script
from tests.test_cai import _VGG, _Cond
from tests.v2_synthetic import build, write_committed


class _TinyUNet(torch.nn.Module):                         # B4's network is tested in test_zhan.py; here only the chain counts
    def __init__(self):
        super().__init__()
        self.h = torch.nn.Sequential(torch.nn.Conv2d(1, 4, 5, padding=2), torch.nn.Tanh(), torch.nn.Conv2d(4, 1, 5, padding=2))

    def forward(self, y):
        return y + self.h(y)


class _TinyG(torch.nn.Module):                            # B5's networks are tested in test_cai.py
    def __init__(self):
        super().__init__()
        self.c = torch.nn.Conv2d(1, 1, 3, padding=1)

    def forward(self, img, cond):
        return torch.tanh(self.c(img) + cond.mean((1, 2, 3), keepdim=True))


class _TinyD(torch.nn.Module):                            # same interface: a list of six maps, the last one is the score
    def __init__(self):
        super().__init__()
        self.c = torch.nn.Conv2d(2, 2, 3, stride=4)

    def forward(self, img, spec):
        h = self.c(torch.cat([img, spec], 1))
        return [h, h, h, h, h, h.mean(1, keepdim=True)]


def script(name):
    return load_script(f"v2/{name}")


def features(img):                                       # stand-in for Inception-v3
    return np.concatenate([img.mean(2), img.std(2)], 1).astype(np.float64)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """Synthetic database with light stand-ins for the pretrained networks; no "committed" results yet."""
    from haptics.models import cai
    mp = pytest.MonkeyPatch()
    mp.setattr(cai, "CaiGenerator", _TinyG)
    mp.setattr(cai, "CaiDiscriminator", _TinyD)
    mp.setattr(cai.CaiB5, "frozen", lambda self: (_Cond(), _VGG()))
    mp.setattr("haptics.models.zhan.ZhanResUNet", _TinyUNet)
    mp.setattr("torch.cuda.is_available", lambda: False)
    yield build(tmp_path_factory.mktemp("syn"))
    mp.undo()


@pytest.fixture(scope="module")
def conf(data):
    """... plus "committed" results: the same frozen methods, written where the real project keeps them."""
    from haptics.v2.groups import GROUPS, group_context, group_factory
    from haptics.v2.runner import run_group
    c = script("save_outputs")
    run = c.open_run(c.parser("").parse_args(["--smoke", "--config", str(data)]))
    for g in GROUPS:
        ctx = group_context(run, g)
        factory, settings, before = group_factory(run, g, ctx)
        rows, states = {}, None
        for s in SPLITS:
            rows[s, g], st = run_group(ctx, run.split(s), factory, run.cfg.cache_dir / "reference", g, settings, states=states, before_fold=before)
            states = states or st
        write_committed(run, rows)
    return data


def call(name, conf, *args, **kw):
    return script(name).main([*args, "--smoke", "--config", str(conf)], **kw)


def results(conf):
    return conf.parent / "cache" / "smoke" / "results" / "v2"


def test_rerun_reproduces_the_committed_scores_and_resumes(conf):
    from haptics.v2.groups import GROUPS
    for g in GROUPS:
        assert call("save_outputs", conf, "--group", g) == 0
        checks = json.loads((results(conf) / "rerun_check" / f"{g}.json").read_text(encoding="utf-8"))
        assert checks and all(c["ok"] and c["mean_abs_diff_db"] < 1e-3 for c in checks), checks
    store = conf.parent / "cache" / "smoke" / "outputs"
    f = store / "audio" / f"{UNSEEN}_fold0.npz"
    before = f.stat().st_mtime_ns
    assert call("save_outputs", conf, "--group", "audio") == 0 and f.stat().st_mtime_ns == before      # reused
    f.write_bytes(b"broken")
    assert call("save_outputs", conf, "--group", "audio") == 0 and f.stat().st_size > 1000              # repaired


def test_seen_vs_unseen_and_error_analysis(conf):
    assert call("seen_vs_unseen", conf) == 0 and call("error_analysis", conf) == 0
    assert (results(conf) / "seen_vs_unseen" / "seen_vs_unseen.png").exists()
    assert "tap: impact level" in (results(conf) / "error_analysis" / "summary.md").read_text(encoding="utf-8")


def test_improvement_round(data):
    conf = data
    assert call("improve", conf, "final") == 2                      # not before the selection
    assert call("improve", conf, "select") == 0
    sel = json.loads((results(conf) / "improve" / "selection.json").read_text(encoding="utf-8"))
    assert len(sel["candidates"]) == 8 and all(len(c["scores"]) == 2 for c in sel["candidates"])
    assert call("improve", conf, "final") == 0
    fin = json.loads((results(conf) / "improve" / "final.json").read_text(encoding="utf-8"))
    assert set(fin[UNSEEN]["scores"]) == {M2, AI1, *sel["adopted"]} and SEEN in fin


def test_prior_metrics(conf):
    from haptics.v2.common import B4, B5
    for g in ("baselines", "audio", "image", "zhan", "cai"):
        assert call("save_outputs", conf, "--group", g) == 0
    assert call("prior_metrics", conf, features=features) == 0
    r = json.loads((results(conf) / "prior_metrics" / "summary.json").read_text(encoding="utf-8"))
    t = r[UNSEEN]["table"]
    assert {"REF-ceiling", "REF-floor", M2, AI1, B4, B5} <= set(t)
    assert all(np.isfinite(t[m][k]) for m in (M2, B4, B5) for k in ("lms_rmse", "lms_ssim", "wav_ssim", "env_r", "fid", "kid"))
    assert t["REF-ceiling"]["lms_rmse"] < t["REF-floor"]["lms_rmse"]
    assert r["seen_vs_unseen"]


def test_learning_curve_and_leaky_split(conf):
    assert call("learning_curve", conf) == 0
    s = json.loads((results(conf) / "learning_curve" / "summary.json").read_text(encoding="utf-8"))
    assert s["n_train"]["0.25"] < s["n_train"]["0.5"] < s["n_train"]["0.75"] < s["n_train"]["1.0"]
    assert call("leaky_split", conf) == 0
    assert "not results" in (results(conf) / "leaky_split" / "summary.md").read_text(encoding="utf-8")


def test_steel(data):
    conf = data
    for mode in ("prepare", "models", "zhan"):
        assert call("run_steel", conf, mode) == 0
    assert call("run_steel", conf, "report", features=features) == 0
    s = json.loads((results(conf) / "steel" / "summary.json").read_text(encoding="utf-8"))
    assert "M1-steel-from-finger-sound|test" in s[UNSEEN]["methods"] and "image_gain_steel_vs_finger" in s
    assert (results(conf) / "steel" / "prior_metrics" / "summary.md").exists()


def test_run_all_orchestration(conf):
    cmd = [sys.executable, "scripts/v2/run_all.py", "--smoke", "--config", str(conf), "--allow-cpu", "--only", "preflight", "seen_vs_unseen", "tap"]
    from haptics.config import REPO_ROOT
    first = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8")
    assert first.returncode == 0, first.stdout + first.stderr
    again = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8")
    assert again.returncode == 0 and again.stdout.count("already done") == 2, again.stdout + again.stderr
