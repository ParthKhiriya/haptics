import numpy as np

from haptics.data.dedup import copy_groups, union_find_labels
from haptics.dsp import coherence_at_shift, sound_to_accel_rate

RNG = np.random.default_rng(0)


def test_copies_are_grouped_and_independent_signals_are_not():
    x = RNG.standard_normal(3000)
    shifted = np.r_[x[50:], RNG.standard_normal(50)]     # overlapping cut sharing 2950/3000 samples
    X = np.stack([x, -x, 0.3 * x, shifted, RNG.standard_normal(3000), RNG.standard_normal(3000)])
    labels, M = copy_groups(X)
    assert len(set(labels[:4])) == 1
    assert len(set(labels)) == 3
    assert M[0, 4] < 0.2


def test_partial_overlap_below_threshold_is_not_a_copy():
    """NCC of a cut sharing a fraction p of a white-noise signal is about p: 2800/3000 -> 0.93 < 0.97."""
    x = RNG.standard_normal(3000)
    cut = np.r_[x[200:], RNG.standard_normal(200)]
    labels, M = copy_groups(np.stack([x, cut]))
    assert 0.9 < M[0, 1] < 0.97 and labels[0] != labels[1]


def test_union_find_is_transitive_and_ordered():
    assert union_find_labels(5, [(3, 4), (1, 3)]).tolist() == [0, 1, 2, 1, 1]


def test_sound_resampled_to_accel_rate():
    assert sound_to_accel_rate(RNG.standard_normal(44100)).shape == (3000,)


def test_coherence_peaks_at_true_delay():
    a = RNG.standard_normal(3000)
    k = int(0.043 * 3000)                                  # 43 ms at 3 kHz
    s = np.r_[RNG.standard_normal(k), a[:-k]] + 0.5 * RNG.standard_normal(3000)
    assert coherence_at_shift(a, s, 43) > 0.5 > coherence_at_shift(a, s, 0) + 0.3
