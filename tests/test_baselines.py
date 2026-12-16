"""Unit tests (synthetic signals) for synthesis.py, baselines.py and evaluation.score."""
from types import SimpleNamespace

import numpy as np
import pytest

from haptics.baselines import (Context, GlobalMean, Retrieval, RuleBased, _q_band, band_level_db,
                               carrier_envelope)
from haptics.evaluation import score
from haptics.metrics import log_psd, lsd, welch_psd
from haptics.synthesis import metric_freqs, noise_seed, shaped_noise


def test_metric_grid_is_the_metric_band():
    f = metric_freqs()
    assert len(f) == 84 and f[0] >= 20 and f[-1] <= 1000


def test_shaped_noise_reproduces_target_spectrum():
    f = metric_freqs()
    target = -40 - 20 * np.log10(f / 100) + 6 * np.exp(-((f - 300) / 40) ** 2)   # slope + resonance
    x = shaped_noise(target, range(50))
    raw, _ = lsd(log_psd(x), target[None])
    assert raw.mean() < 1.5                                   # only the noise-draw error remains
    assert abs((log_psd(x) - target).mean()) < 0.3            # no level bias


def test_shaped_noise_is_deterministic_per_seed():
    t = np.full(84, -30.0)
    assert np.array_equal(shaped_noise(t, [7]), shaped_noise(t, [7]))
    assert not np.array_equal(shaped_noise(t, [7]), shaped_noise(t, [8]))
    assert noise_seed("C1_S1_M1_P1_X1_I1", 5) == noise_seed("C1_S1_M1_P1_X1_I1", 5)


def test_q_band_edges():
    lo, hi = _q_band(250.0, 1.0)
    assert hi - lo == pytest.approx(250.0) and lo * hi == pytest.approx(250.0 ** 2)


def test_carrier_stays_in_its_band():
    rng = np.random.default_rng(0)
    s = rng.standard_normal(44100) * np.linspace(0.2, 1.0, 44100)      # rising loudness
    f, P = welch_psd(carrier_envelope(s))
    assert 150 <= f[P.argmax()] <= 250


def _fake_ctx(accel, materials, features=None, converted=None):
    n = len(accel)
    table = dict(rec_id=np.array([f"r{i}" for i in range(n)]), material=np.array(materials))
    return Context(data=SimpleNamespace(accel=accel), table=table, accel_db=log_psd(accel), seed=0,
                   features=features or {}, converted=converted or {})


def test_rule_based_gain_restores_level():
    rng = np.random.default_rng(1)
    accel = rng.standard_normal((6, 3000))
    ctx = _fake_ctx(accel, list("aabbcc"), converted={"x": accel * 0.1})
    m = RuleBased("x").fit(ctx, np.arange(6))
    assert m.gain_db == pytest.approx(20.0, abs=1e-6)
    wave, spec = m.predict(ctx, np.arange(6))
    assert spec is None and np.allclose(wave, accel)


def test_global_mean_weights_materials_equally():
    rng = np.random.default_rng(2)
    accel = np.concatenate([rng.standard_normal((3, 3000)), 10 * rng.standard_normal((1, 3000))])
    ctx = _fake_ctx(accel, list("aaab"))
    m = GlobalMean().fit(ctx, np.arange(4))
    expected = (ctx.accel_db[:3].mean(axis=0) + ctx.accel_db[3]) / 2
    assert np.allclose(m.spec, expected)
    wave, spec = m.predict(ctx, np.arange(2))
    assert wave.shape == (2, 3000) and np.allclose(spec, expected)


def test_retrieval_finds_the_matching_recording_and_the_medoid():
    rng = np.random.default_rng(3)
    accel = rng.standard_normal((6, 3000)) * np.array([1, 1, 1, 5, 5, 5])[:, None]
    emb = rng.standard_normal((6, 8))
    emb[5] = emb[1] + 1e-3                                    # query 5 is a near copy of training item 1
    ctx = _fake_ctx(accel, list("aaabbb"), features={"audio_x": emb})
    m = Retrieval("B2-A-x", ("audio_x",)).fit(ctx, np.arange(5))
    assert m.neighbours(ctx, np.array([5]))[0] == 1
    # material level: every recording of a material has the same embedding; output = medoid recording
    img = np.repeat(rng.standard_normal((2, 8)), 3, axis=0)
    ctx.features["image_y"] = img
    mi = Retrieval("B2-I-y", ("image_y",), material_level=True).fit(ctx, np.arange(3))
    centre = ctx.accel_db[:3].mean(axis=0)
    assert mi.neighbours(ctx, np.array([4]))[0] == np.argmin(lsd(ctx.accel_db[:3], centre[None])[0])


def test_score_of_a_perfect_prediction():
    rng = np.random.default_rng(4)
    accel = rng.standard_normal((4, 3000)) * np.array([1, 2, 4, 8])[:, None]
    ctx = _fake_ctx(accel, list("abcd"))
    s = score(ctx, np.arange(4), accel.copy(), None)
    assert np.allclose(s["lsd_raw"], 0) and np.allclose(s["lsd_raw_spec"], 0)
    assert (s["material_rank"] == 1).all()


def test_band_level_is_gain_equivariant():
    x = np.random.default_rng(5).standard_normal((2, 3000))
    assert np.allclose(band_level_db(10 * x) - band_level_db(x), 20.0)
