"""Unit tests (synthetic data) for models/audio_net.py and models/audio_methods.py."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from haptics.baselines import Context
from haptics.metrics import log_psd
from haptics.models.audio_methods import (AudioCNN, CNNConfig, RidgeAudio, distinct_sounds,
                                          material_weights, segments)
from haptics.models.audio_net import AudioNet, pool_db


def test_pool_db_is_a_power_mean():
    a, b = -10.0, -20.0
    frames = torch.tensor([[[a, b, 0.0]]])                     # (B=1, F=1, T=3)
    mask = torch.tensor([[[True, True, False]]])               # (B=1, S=1, T=3)
    expected = 10 * np.log10((10 ** (a / 10) + 10 ** (b / 10)) / 2)
    assert pool_db(frames, mask).item() == pytest.approx(expected, abs=1e-5)
    const = torch.full((2, 84, 101), -30.0)
    assert torch.allclose(pool_db(const, torch.ones(2, 1, 101, dtype=torch.bool)), torch.tensor(-30.0))


@pytest.mark.parametrize("lag", [-277.0, 43.0, 363.0])
def test_segments_match_vibration_and_sound_time(lag):
    ranges, masks = segments(lag, 1)
    (a, b), = ranges
    t = np.flatnonzero(masks[0]) * 0.01
    l = lag / 1000
    assert a == round(max(0, -l) * 3000) and b == round(min(1, 1 - l) * 3000)
    assert t.min() >= a / 3000 + l - 1e-9 and t.max() < b / 3000 + l     # vib time t <-> sound time t + lag
    assert abs(len(t) * 0.01 - (b - a) / 3000) <= 0.011


def test_three_segments_are_contiguous_and_disjoint():
    ranges, masks = segments(203.0, 3)
    assert all(r1[1] == r2[0] for r1, r2 in zip(ranges[:-1], ranges[1:]))
    assert masks.sum(axis=0).max() == 1 and masks.any(axis=1).all()


def test_distinct_sounds_and_material_weights():
    table = dict(material=np.array(list("aaab")), snd_copy_group=np.array([0, 0, 1, 0]))
    assert distinct_sounds(table, np.arange(4)).tolist() == [0, 2, 3]
    w = material_weights(np.array(list("aaab")))
    assert w[:3].sum() == pytest.approx(w[3]) and w.mean() == pytest.approx(1.0)


def test_untrained_net_outputs_the_prior():
    prior = torch.linspace(-60, -30, 84)
    net = AudioNet(prior_db=prior).eval()
    out = net(torch.randn(2, 64, 101))
    assert out.shape == (2, 84, 101)
    assert torch.allclose(out.mean(dim=(0, 2)), prior, atol=0.5)


def _synthetic_ctx(n_mat=12, per_mat=4, seed=0):
    """Vibration level depends on the sound level, so a model can learn something."""
    rng = np.random.default_rng(seed)
    n = n_mat * per_mat
    level = np.repeat(rng.uniform(-2, 2, n_mat), per_mat) + rng.normal(0, 0.1, n)
    accel = rng.standard_normal((n, 3000)) * (10 ** level)[:, None]
    spec = rng.standard_normal((n, 64, 101)) * 0.5 + level[:, None, None] * 5
    stats = np.concatenate([spec.mean(axis=2), spec.std(axis=2)], axis=1)
    table = dict(rec_id=np.array([f"r{i}" for i in range(n)]),
                 material=np.repeat([f"m{i:02d}" for i in range(n_mat)], per_mat),
                 snd_copy_group=np.tile(np.arange(per_mat), n_mat),
                 align_coupled=np.ones(n, dtype=int), align_lag_ms=np.full(n, 43.0))
    return Context(data=SimpleNamespace(accel=accel), table=table, accel_db=log_psd(accel), seed=1,
                   features={"spec_logmel": spec.astype(np.float32), "audio_logmel": stats})


def test_ridge_learns_level_and_picks_alpha_on_validation():
    ctx = _synthetic_ctx()
    train, val = np.arange(32), np.arange(32, 48)
    m = RidgeAudio(feature="audio_logmel").fit(ctx, train, val)
    assert len(m.chosen_alphas) == 1
    err = np.abs(m.predict_spectrum(ctx, val).mean(1) - ctx.accel_db[val].mean(1)).mean()
    base = np.abs(ctx.accel_db[train].mean() - ctx.accel_db[val].mean(1)).mean()
    assert err < 0.5 * base


@pytest.mark.parametrize("target,n_seg", [("material", 1), ("paired", 3)])
def test_cnn_trains_deterministically_on_cpu(target, n_seg):
    ctx = _synthetic_ctx()
    train, val = np.arange(32), np.arange(32, 48)
    cfg = CNNConfig(target=target, n_seg=n_seg, max_epochs=4, patience=10)
    a = AudioCNN("t", cfg, device="cpu").fit(ctx, train, val)
    b = AudioCNN("t", cfg, device="cpu").fit(ctx, train, val)
    assert len(a.best_epochs) == 1 and 1 <= a.best_epochs[0] <= 4
    wave, spec = a.predict(ctx, val)
    assert wave.shape == (16, 3000) and spec.shape == (16, 84) and np.isfinite(spec).all()
    assert np.allclose(spec, b.predict_spectrum(ctx, val))
    c = AudioCNN("t", cfg, device="cpu")
    c.fixed_epochs = 2
    c.fit(ctx, train, np.array([], dtype=int))                  # seen split: no validation
    assert c.best_epochs == []


def test_ensemble_averages_its_networks_in_db():
    ctx = _synthetic_ctx()
    train, val = np.arange(32), np.arange(32, 48)
    m = AudioCNN("e", CNNConfig(max_epochs=3, n_ensemble=2), device="cpu").fit(ctx, train, val)
    assert len(m.nets) == 2 and len(m.best_epochs) == 2
    f = [m._frames(ctx, val, [n]) for n in m.nets]
    assert np.allclose(m.predict_frames(ctx, val), (f[0] + f[1]) / 2, atol=1e-5)


def test_global_level_starts_at_zero_and_keeps_the_frozen_net():
    torch.manual_seed(0)
    plain = AudioNet(width=8, prior_db=torch.full((84,), -30.0))
    torch.manual_seed(0)
    glob = AudioNet(width=8, prior_db=torch.full((84,), -30.0), global_level=True)
    plain.eval(), glob.eval()
    x = torch.randn(2, 64, 101)
    torch.testing.assert_close(plain(x), glob(x))          # same init for shared layers, zero offset
    assert sum(p.numel() for p in glob.level.parameters()) == 4 * 8 + 1
