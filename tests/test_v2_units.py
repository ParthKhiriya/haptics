"""Unit tests of round 2 (docs/17): metrics, splits on the real metadata, selection rule, tap reader. No GPU, no dataset."""
import json

import numpy as np
import pytest
import scipy.io as sio

from haptics.config import load_config
from haptics.data.metadata import read_recordings_table
from haptics.data.splits import load_split
from haptics.v2.classifier import K_FOLDS, piece_folds
from haptics.v2.common import SEEN, UNSEEN, load_script
from haptics.v2.derived_splits import leaking_split, learning_curve_split, second_validation_split
from haptics.v2.distribution import fid, kid
from haptics.v2.prior_metrics import global_ssim, in_overlap, windowed_ssim
from haptics.v2.runner import check_against_committed
from haptics.v2.selection import select


@pytest.fixture(scope="module")
def real():
    cfg = load_config()
    return cfg, read_recordings_table(cfg.recordings_csv), load_split(cfg.splits_dir / f"{UNSEEN}.json")


def _groups(table, mats):
    return set(table["group"][np.isin(table["material"], list(mats))].tolist())


def test_second_validation_split_is_disjoint_and_keeps_the_test_folds(real):
    cfg, t, split = real
    new = second_validation_split(t, split, cfg.seed)
    for a, b in zip(split["folds"], new["folds"]):
        tr, va, te = (set(b[f"{r}_materials"]) for r in ("train", "val", "test"))
        assert b["test_materials"] == a["test_materials"] and not va & set(a["val_materials"])
        assert tr | va | te == set(t["material"].tolist()) and not (_groups(t, tr) & _groups(t, va) or _groups(t, tr | va) & _groups(t, te))
        assert abs(len(va) - len(a["val_materials"])) <= 2


def test_learning_curve_subsets_are_nested_and_only_shrink_training(real):
    cfg, t, split = real
    subs = [learning_curve_split(t, split, f, cfg.seed) for f in (0.25, 0.5, 0.75)]
    for k, f in enumerate(split["folds"]):
        sets = [set(s["folds"][k]["train_materials"]) for s in subs] + [set(f["train_materials"])]
        assert sets[0] < sets[1] < sets[2] < sets[3]
        assert all(s["folds"][k][r] == f[r] for s in subs for r in ("val_materials", "test_materials"))
        assert abs(len(sets[0]) / len(sets[3]) - 0.25) < 0.03


def test_leaking_split_is_labelled_and_complete(real):
    cfg, t, _ = real
    s = leaking_split(t, cfg.seed)
    parts = [set(s[f"{r}_recordings"]) for r in ("train", "val", "test")]
    assert "ILLUSTRATION" in s["derived"] and sum(map(len, parts)) == 920 == len(set.union(*parts))


def test_classifier_folds_never_share_a_vibration_piece(real):
    _, t, _ = real
    f = piece_folds(t)
    for p in np.unique(t["vib_piece"]):
        assert len(set(f[t["vib_piece"] == p])) == 1
    for k in range(K_FOLDS):                                   # every material keeps training data in every classifier
        assert set(t["material"][f != k]) == set(t["material"])
    assert (f >= 0).mean() > 0.5


def test_ssim_matches_the_definition():
    r = np.random.default_rng(0)
    a = r.uniform(-1, 1, (30, 20))
    b = np.clip(a + 0.3 * r.standard_normal(a.shape), -1, 1)
    c1, c2 = 0.02 ** 2, 0.06 ** 2

    def ssim(p, q, dd):
        c = np.cov(p.ravel(), q.ravel(), ddof=dd)
        return (2 * p.mean() * q.mean() + c1) * (2 * c[0, 1] + c2) / ((p.mean() ** 2 + q.mean() ** 2 + c1) * (c[0, 0] + c[1, 1] + c2))
    assert np.isclose(global_ssim(a, b), ssim(a, b, 0)) and np.isclose(global_ssim(a, a), 1)
    want = np.mean([[ssim(a[i:i + 7, j:j + 7], b[i:i + 7, j:j + 7], 1) for j in range(14)] for i in range(24)])
    assert np.isclose(windowed_ssim(a, b), want)


def test_fid_and_kid():
    from scipy.linalg import sqrtm
    r = np.random.default_rng(1)
    x, y = r.standard_normal((200, 12)) @ r.standard_normal((12, 12)), r.standard_normal((150, 12)) + 0.3
    sx, sy = np.cov(x.T), np.cov(y.T)
    want = ((x.mean(0) - y.mean(0)) ** 2).sum() + np.trace(sx + sy - 2 * np.real(sqrtm(sx @ sy)))
    assert np.isclose(fid(x, y), want, rtol=1e-6) and abs(fid(x, x)) < 1e-6
    z = r.standard_normal((200, 12))
    same, far = (kid(z[:100], q, np.arange(100) % 25, np.arange(100) % 25 + 100) for q in (z[100:], z[100:] + 1))
    assert same["lo"] < 0 < same["hi"] and far["lo"] > same["hi"]


@pytest.mark.parametrize("lag", [-277.0, -117.0, 43.0, 203.0, 363.0])
def test_lag_correction_lines_up_an_output_that_follows_the_sound(lag):
    z, k = np.random.default_rng(2).standard_normal(6000), int(round(lag * 3))
    vib, follows_sound = z[2000:5000], z[2000 - k:5000 - k]      # vibration time t <-> sound time t + lag
    g, r = in_overlap(follows_sound, vib, lag, "sound")
    assert len(g) == 3000 - abs(k) and np.array_equal(g, r)


def _s(raw, sd=1.0, r=0.0):
    return dict(lsd_raw=raw, env_sd_err=sd, env_r=r)


def test_selection_rule():
    cand = {"A": dict(base="B", kind="accuracy"), "T1": dict(base="B", kind="time_varying"), "T2": dict(base="B", kind="time_varying")}
    base = [_s(4.4), _s(4.6)]
    ok = select({"B": base, "A": [_s(4.29), _s(4.49)], "T1": [_s(4.42, 0.5, 0.3)] * 2, "T2": [_s(4.42, 0.4, 0.3)] * 2}, cand)
    assert ok["adopted"] == ["A", "T2"]                          # only the better time-varying variant
    no = select({"B": base, "A": [_s(4.0), _s(4.55)], "T1": [_s(4.5, 0.5, 0.3)] * 2, "T2": [_s(4.4, 0.5, -0.1)] * 2}, cand)
    assert no["adopted"] == [] and len(no["candidates"]) == 3    # one split is not enough; LSD cost; worse timing


def test_final_without_an_adopted_candidate_runs_nothing(tmp_path):
    imp = load_script("v2/improve")

    class Run:
        out, smoke = tmp_path, False
    (tmp_path / "improve").mkdir()
    (tmp_path / "improve" / "selection.json").write_text(json.dumps(dict(adopted=[])), encoding="utf-8")
    assert imp.do_final(Run, None) == 0
    assert "No candidate passed" in (tmp_path / "improve" / "final.md").read_text(encoding="utf-8")


def test_comparison_with_committed_scores():
    ref = [dict(method="M", fold=0, role="test", rec_id=f"r{i}", lsd_raw=4.0) for i in range(5)]
    assert check_against_committed(ref, ref, "M", 0.01)["ok"]
    assert not check_against_committed([{**r, "lsd_raw": 4.1} for r in ref], ref, "M", 0.01)["ok"]
    assert not check_against_committed(ref, ref[:4], "M", 0.01)["ok"]      # a recording is missing


def test_tap_reader_on_files_with_the_real_structure(tmp_path, real):
    from haptics.v2.tap import build_tap_cache, tap_matrix
    mats = sorted(set(real[1]["material"].tolist()))
    rng = np.random.default_rng(3)
    for m in mats:
        (tmp_path / "TexTUM_Adjusted_193200" / "TexTUM_Adjusted_193200" / m).mkdir(parents=True)
        c, s, k = (int(x[1:]) for x in m.split("_"))
        d = tmp_path / "LMT_FinalDatabase" / "CBM_FinalDatabase" / f"C{c}" / f"S{s}" / f"M{k}"
        d.mkdir(parents=True)
        tap = 1e-3 * rng.standard_normal(66150)
        tap[30000:33000] += np.exp(-np.arange(3000) / 400) * rng.standard_normal(3000) * c
        for i in range(1, 6):
            f = d / f"C{c}_S{s}_M{k}_P1_X1_I{i}.mat"
            if i == 1:
                sio.savemat(f, {"finalMaterialRecording": dict(instance=i, soundTap=tap, soundTapSteelTooltip=tap * 0.5)})
            else:
                f.touch()                                          # only the first instance is read
    path = tmp_path / "v2" / "tap.npz"
    build_tap_cache(tmp_path, path, log=lambda *_: None)
    x, y = tap_matrix(path, mats), tap_matrix(path, mats, "steel")
    assert x.shape == (184, 200) and np.isfinite(x).all()
    assert np.allclose(x[:, :64] - y[:, :64], 6.02, atol=0.1)      # half the amplitude = 6 dB
    assert np.corrcoef(x[:, :64].mean(1), [int(m[1]) for m in mats])[0, 1] > 0.8 and (x[:, 192:] > 0).all()
