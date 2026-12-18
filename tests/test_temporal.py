import numpy as np

from haptics.temporal import FS, envelopes, fit_beta, frame_db, modulate, overlap

rng = np.random.default_rng(0)


def _am(env_db, n=FS):
    """White noise with a known slow envelope (dB per sample)."""
    return rng.standard_normal(n) * 10 ** (env_db / 20)


def test_overlap_convention_matches_alignment():
    # positive lag: sound must be delayed -> vibration j <-> sound j + k
    assert overlap(3000, 100.0) == (0, 2700, 300)
    assert overlap(3000, -100.0) == (300, 3000, -300)


def test_frame_db_of_constant_signal():
    np.testing.assert_allclose(frame_db(np.full(3000, 0.1)), -20.0, atol=1e-9)


def test_regression_beta_recovers_a_known_coupling():
    t = np.arange(FS) / FS
    vibs, snds, lags = [], [], []
    for _ in range(40):
        ph = rng.uniform(0, 2 * np.pi)
        e = 4 * np.sin(2 * np.pi * 3 * t + ph)          # 3 Hz, ±4 dB
        snds.append(_am(e))
        vibs.append(_am(0.5 * e))                         # vibration follows at half the dB swing
        lags.append(0.0)
    assert abs(fit_beta(vibs, snds, lags) - 0.5) < 0.1


def test_modulate_keeps_energy_and_follows_the_sound_with_lag():
    t = np.arange(FS) / FS
    e = 5 * np.sin(2 * np.pi * 2 * t)
    snd = _am(e)
    k = 150                                              # 50 ms lag
    snd_lagged = np.concatenate([np.zeros(k), snd[:-k]]) + 1e-9 * rng.standard_normal(FS)
    w = rng.standard_normal(FS)
    out = modulate(w, snd_lagged, 50.0, beta=1.0)
    np.testing.assert_allclose(np.sum(out ** 2), np.sum(w ** 2), rtol=1e-9)
    ev, es = envelopes(out, snd_lagged, 50.0)
    assert np.corrcoef(ev, es)[0, 1] > 0.8
    np.testing.assert_allclose(modulate(w, snd, 0.0, beta=0.0), w)
