import numpy as np

from haptics import stats as S


def test_holm_known_example():
    assert np.allclose(S.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert np.allclose(S.holm([0.5]), [0.5])


def test_wilcoxon_direction_and_effect_size():
    rng = np.random.default_rng(1)
    b = rng.uniform(5, 8, 40)
    a = b - rng.uniform(0.1, 1.0, 40)        # a always smaller
    r = S.wilcoxon_paired(a, b)
    assert r["rank_biserial"] == -1 and r["p"] < 1e-6 and r["median_diff"] < 0


def test_bootstrap_ci():
    a, b = np.full(30, 5.0), np.full(30, 6.0)
    r = S.paired_bootstrap_ci(a, b)
    assert r["mean_diff"] == r["lo"] == r["hi"] == -1.0
    rng = np.random.default_rng(2)
    d = rng.normal(0.5, 1, 200)
    r = S.paired_bootstrap_ci(d, np.zeros(200), seed=3)
    assert r["lo"] < r["mean_diff"] < r["hi"]


def test_per_material_mean_and_summary():
    v = np.array([1.0, 3.0, 10.0, 20.0])
    m = np.array(["x", "x", "y", "y"])
    mats, means = S.per_material_mean(v, m)
    assert mats.tolist() == ["x", "y"] and means.tolist() == [2.0, 15.0]
    s = S.summarize(means, np.array([0, 1]))
    assert s["mean"] == 8.5 and s["n"] == 2
