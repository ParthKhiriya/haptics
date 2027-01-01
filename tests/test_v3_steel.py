"""Round 3 on the steel tip (scripts/v3/steel_tip.py)."""
import json

import numpy as np
import pytest

from haptics.v2.common import UNSEEN, load_script
from haptics.v3.playback import IN_BAND, carrier_signal, full_log_psd
from haptics.v3.final import render
from v3_synthetic import ctx_v3

st = load_script("v3/steel_tip")
CHOICE = dict(network="AI1", kernel=True, mix=False)


@pytest.fixture(scope="module")
def ctx():
    c = ctx_v3()
    c.carrier = carrier_signal(c.data.sound)
    return c


@pytest.fixture(scope="module")
def split():
    m = [f"m{i:02d}" for i in range(12)]
    return dict(name=UNSEEN, folds=[dict(fold=0, train_materials=m[:8], val_materials=m[8:10], test_materials=m[10:]),
                                    dict(fold=1, train_materials=m[4:], val_materials=m[2:4], test_materials=m[:2])])


def test_rehearsal_never_touches_the_test_materials(tmp_path, split):
    from types import SimpleNamespace
    (tmp_path / f"{UNSEEN}.json").write_text(json.dumps(split), encoding="utf-8")
    sc = SimpleNamespace(splits_dir=tmp_path)
    pl = st.Places(tmp_path, tmp_path, (UNSEEN,), "val", 2)
    for f, orig in zip(st.steel_split(sc, pl, UNSEEN)["folds"], split["folds"]):
        assert f["test_materials"] == orig["val_materials"] and f["val_materials"] == []
        assert not set(orig["test_materials"]) & {*f["test_materials"], *f["train_materials"]}
    real = st.Places(tmp_path, tmp_path, (UNSEEN,), "test", 5)
    assert st.steel_split(sc, real, UNSEEN)["folds"] == split["folds"]


def test_kernel_learns_from_train_and_val_only_and_blends_are_plain_averages(ctx, split):
    learn, test = st.parts(ctx, split, 0)
    mat = ctx.table["material"]
    assert set(mat[learn]) == {f"m{i:02d}" for i in range(10)} and set(mat[test]) == {"m10", "m11"}
    old = {k: np.full((len(test), IN_BAND.sum()), v) for k, v in (("B1", -40.0), ("M1", -50.0), ("AI1m", -30.0), ("B4w", -60.0))}
    s = {k: v for k, (v, _) in st.spectra(ctx, old, learn, test).items()}
    assert np.allclose(s["AI1m+K"], (s["AI1m"] + s["K"]) / 2) and np.allclose(s["M1+K"], (s["M1"] + s["K-sound"]) / 2)
    assert np.allclose(s["B4w"][:, IN_BAND], -60.0)                                # the saved prediction is not changed in the band
    before = s["K"]
    ctx.full_db[test] += 30.0                                                     # the test vibrations must not matter
    try:
        assert np.allclose(st.spectra(ctx, old, learn, test)["K"][0], before)
    finally:
        ctx.full_db[test] -= 30.0


def test_final_and_control_differ_only_in_the_carrier(ctx, split):
    learn, test = st.parts(ctx, split, 1)
    old = {k: np.full((len(test), IN_BAND.sum()), -45.0) for k in ("B1", "M1", "AI1m", "B4w")}
    w = render(ctx, test, st.spectra(ctx, old, learn, test), CHOICE, noise_too=("AI1m+K",))
    assert {st.FINAL, st.SOUND, st.CONTROL, "S-B4w", "S-B1"} <= set(w)
    a, b = (full_log_psd(w[k])[:, IN_BAND] for k in (st.FINAL, st.CONTROL))
    assert np.abs(a - b).max() < 0.5 and not np.allclose(w[st.FINAL], w[st.CONTROL])


def test_summary_counts_and_tests_point_the_right_way(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for m, base in (("REF-ceiling", 3.0), ("B1", 8.0), ("S-B1", 8.0), (st.B4S, 6.0), ("S-B4w", 5.8), (st.M1S, 5.5), ("S-M1", 5.4), (st.AI1S, 5.2),
                    ("S-AI1m", 5.1), (st.SOUND, 5.3), (st.FINAL, 5.0), (st.CONTROL, 5.0)):
        for i in range(12):
            v = base + 0.1 * rng.standard_normal()
            rows.append(dict(method=m, material=f"C1_S1_M{i:02d}", rec_id=f"r{i}", **{k: v for k, *_ in st.SHOW}))
    o = st.summarise({UNSEEN: rows}, {UNSEEN: dict(distribution=None)}, tmp_path, 1, "B1")["splits"][UNSEEN]
    assert o["wins"][f"{st.FINAL} vs {st.B4S}"] == (12, 12)
    assert o["main"][0]["mean_diff"] < -0.8 and o["main"][0]["p_holm"] < 0.05
    assert (tmp_path / "steel.md").exists()


def test_second_run_and_changed_model_code_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(st, "uncommitted", lambda paths: [])
    assert st.refuse(tmp_path) is None
    monkeypatch.setattr(st, "uncommitted", lambda paths: [" M src/haptics/v3/playback.py"])
    assert "playback.py" in st.refuse(tmp_path)
    (tmp_path / "steel.json").write_text("{}")
    assert "once" in st.refuse(tmp_path)
