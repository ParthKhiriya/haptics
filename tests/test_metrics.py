import numpy as np
import pytest
import scipy.signal as ss

from haptics import metrics as M

RNG = np.random.default_rng(0)


def noise(n=3000):
    return RNG.standard_normal(n)


def test_band_has_84_bins():
    f, _ = M.welch_psd(noise())
    assert np.isclose(f[1] - f[0], 3000 / 256)
    assert M.log_psd(noise()).shape == (84,)


def test_matches_reference_bounds_definition():
    """Same PSD as analysis/step2_baseline/reference_bounds_184.py, so its numbers stay valid."""
    x = noise()
    f, p = ss.welch(x - x.mean(), fs=3000, nperseg=256, noverlap=128, window="hann")
    m = (f >= 20) & (f <= 1000)
    assert np.allclose(M.log_psd(x), 10 * np.log10(p[m] + 1e-20))


def test_lsd_identical_is_zero():
    x = M.log_psd(noise())
    raw, shape = M.lsd(x, x)
    assert raw == 0 and shape == 0


@pytest.mark.parametrize("gain", [0.1, 0.5, 2.0, 10.0])
def test_gain_changes_raw_but_not_shape(gain):
    x = noise()
    r = M.evaluate(gain * x, x)
    assert np.isclose(r["lsd_raw"], abs(20 * np.log10(gain)))
    assert r["lsd_shape"] < 1e-9
    assert np.isclose(r["rms_err_db_signed"], 20 * np.log10(gain))


def test_sine_centroid_and_bands():
    t = np.arange(3000) / 3000
    x = np.sin(2 * np.pi * 200 * t) + 1e-3 * noise()
    f, P = M.welch_psd(x)
    assert abs(M.spectral_centroid(f, P) - 200) < 15
    assert M.band_energy_db(f, P, M.PC_BAND) - M.band_energy_db(f, P, M.RA_BAND) > 30


def test_batch_shapes():
    X, Y = RNG.standard_normal((7, 3000)), RNG.standard_normal((7, 3000))
    r = M.evaluate(X, Y)
    assert all(v.shape == (7,) for v in r.values())


def test_closed_gap_endpoints():
    assert M.closed_gap(8.0, 8.0, 3.0) == 0
    assert M.closed_gap(3.0, 8.0, 3.0) == 1
    assert np.isclose(M.closed_gap(6.11, 8.19, 2.90), 0.393, atol=1e-3)


def test_retrieval_ranks():
    t = np.arange(3000) / 3000
    refs, mats = [], []
    for m, fr in (("a", 100), ("b", 300), ("c", 700)):
        for _ in range(3):
            refs.append(np.sin(2 * np.pi * fr * t) + 0.05 * noise())
            mats.append(m)
    ref_db = M.log_psd(np.array(refs))
    mats = np.array(mats)
    gen_db = M.log_psd(np.array([np.sin(2 * np.pi * 300 * t) + 0.05 * noise(),
                                 np.sin(2 * np.pi * 700 * t) + 0.05 * noise()]))
    assert M.material_retrieval_ranks(gen_db, np.array(["b", "c"]), ref_db, mats).tolist() == [1, 1]
    assert M.material_retrieval_ranks(gen_db, np.array(["a", "a"]), ref_db, mats).min() > 1
