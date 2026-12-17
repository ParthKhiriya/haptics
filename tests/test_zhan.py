"""Unit tests (synthetic signals) for the B4 re-implementation (models/zhan.py)."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from haptics.baselines import Context
from haptics.metrics import log_psd, lsd
from haptics.models.zhan import (CROP, ZhanB4, ZhanResUNet, lms_to_log_psd, lms_to_waveform, sound_lms,
                                 vibration_lms)


def _vib(n=3, seed=0):
    """Coloured noise at 3 kHz with a resonance, like a texture vibration."""
    rng = np.random.default_rng(seed)
    import scipy.signal as ss
    b, a = ss.iirpeak(250, 2, fs=3000)
    return np.stack([ss.lfilter(b, a, rng.standard_normal(3000)) + 0.1 * rng.standard_normal(3000)
                     for _ in range(n)])


def test_lms_shapes():
    assert vibration_lms(_vib(2)).shape == (2, 128, 101)
    assert sound_lms(np.random.default_rng(0).standard_normal((2, 44100))).shape == (2, 128, 101)


def test_vibration_lms_inverts_cleanly():
    x = _vib(4)
    lms = vibration_lms(x)
    wave = np.stack([lms_to_waveform(m, seed=i) for i, m in enumerate(lms)])
    raw, _ = lsd(log_psd(wave), log_psd(x))
    assert raw.mean() < 1.5                                     # Griffin-Lim round trip (~0.9 dB on real data)
    spec = np.stack([lms_to_log_psd(m) for m in lms])
    raw_s, _ = lsd(spec, log_psd(x))
    assert raw_s.mean() < 1.5 and abs((spec - log_psd(x)).mean()) < 0.5


@pytest.mark.parametrize("frames", [CROP, 100])
def test_network_keeps_the_size_and_matches_table_1(frames):
    net = ZhanResUNet().eval()
    y = torch.zeros(2, 1, 128, frames)
    assert net(y).shape == y.shape
    convs = [m for m in net.modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.ConvTranspose2d))]
    assert len(convs) == 1 + 2 + 9 * 3 + 2 + 1                  # Table I: in, 2 down, 9 x 3, 2 up, out
    assert [c.out_channels for c in convs[:3]] == [64, 128, 256]


def _ctx(n=8):
    rng = np.random.default_rng(1)
    accel = _vib(n, seed=2)
    sound = rng.standard_normal((n, 44100))
    table = dict(rec_id=np.array([f"r{i}" for i in range(n)]), material=np.repeat(["a", "b"], n // 2),
                 align_coupled=np.array([1] * (n - 1) + [0]), align_lag_ms=np.full(n, 203.0))
    ctx = Context(data=SimpleNamespace(accel=accel), table=table, accel_db=log_psd(accel), seed=0)
    ctx.features["zhan_sound_lms"] = sound_lms(sound)
    ctx.features["zhan_vib_lms"] = vibration_lms(accel)
    return ctx


def test_pairs_use_only_coupled_recordings_and_undo_the_lag():
    ctx = _ctx()
    pairs = ZhanB4()._pairs(ctx, np.arange(8))
    assert len(pairs) == 7                                      # the uncoupled recording is left out
    s, v = pairs[0]
    assert s.shape == v.shape == (128, 101 - 20)                # lag 203 ms -> 20 frames shift
    assert np.array_equal(s, ctx.features["zhan_sound_lms"][0][:, 20:])
    assert np.array_equal(v, ctx.features["zhan_vib_lms"][0][:, :81])


def test_fit_and_predict_smoke():
    ctx = _ctx()
    m = ZhanB4(epochs=2, decay_start=1, crops_per_pair=1, device="cpu").fit(ctx, np.arange(6))
    assert len(m.losses) == 2 and np.isfinite(m.losses).all()
    wave, spec = m.predict(ctx, np.array([6, 7]))
    assert wave.shape == (2, 3000) and spec.shape == (2, 84) and np.isfinite(wave).all()
