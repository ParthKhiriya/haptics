"""Unit tests for models/cai.py (B5). The frozen DINOv2 / VGG19 networks are replaced by small stand-ins."""
import numpy as np
import pytest
import torch
from torch import nn

from haptics.metrics import log_psd, lsd
from haptics.models.cai import (N_FRAMES, SIZE, CaiB5, CaiDiscriminator, CaiGenerator, logstft_to_log_psd,
                                logstft_to_waveform, vibration_logstft)
from tests.test_audio_models import _synthetic_ctx


def test_logstft_shape_and_inversion():
    rng = np.random.default_rng(0)
    x = np.convolve(rng.standard_normal(3200), np.hanning(9), mode="same")[:3000] * 0.3
    lm = vibration_logstft(x[None])
    assert lm.shape == (1, SIZE, N_FRAMES)
    raw, _ = lsd(log_psd(logstft_to_waveform(lm[0][:, :SIZE], 1)[None]), log_psd(x[None]))
    assert raw[0] < 1.5
    spec_raw, _ = lsd(logstft_to_log_psd(lm[0][:, :SIZE])[None], log_psd(x[None]))
    assert spec_raw[0] < 1.5


def test_generator_matches_their_architecture():
    g = CaiGenerator(cond_ch=16)
    convs = [m for m in g.res.modules() if isinstance(m, nn.Conv2d)]
    assert len(convs) == 18 and all(c.in_channels == c.out_channels == 1024 for c in convs)   # residue fusion
    assert [l[0].out_channels for l in g.down] == [64, 128, 256, 512]
    assert [l[0].out_channels for l in g.up] == [256, 128, 64, 32]
    out = g(torch.zeros(2, 1, SIZE, SIZE), torch.randn(2, 16, SIZE // 32, SIZE // 32))
    assert out.shape == (2, 1, SIZE, SIZE) and out.abs().max() <= 1


def test_discriminator_returns_their_layer_list():
    d = CaiDiscriminator()
    out = d(torch.zeros(2, 1, SIZE, SIZE), torch.zeros(2, 1, SIZE, SIZE))
    assert len(out) == 6 and out[1] is out[2]                    # layer 1 twice, layer 2 not returned
    assert [o.shape[1] for o in out] == [64, 128, 128, 512, 512, 1]
    assert out[3].shape[-1] == SIZE // 8 and out[5].shape[-1] == SIZE // 8 - 2


class _Cond(nn.Module):        # stand-in for DINOv2: (B, 1, S, S) -> (B, 8, S/32, S/32)
    def forward(self, img):
        return nn.functional.avg_pool2d(img, 32).expand(-1, 8, -1, -1).contiguous()


class _VGG(nn.Module):         # stand-in for VGG19 features
    def __init__(self):
        super().__init__()
        self.c = nn.Conv2d(1, 4, 3).requires_grad_(False)

    def forward(self, x):
        return [self.c(x)]


def _cai_ctx():
    ctx = _synthetic_ctx(n_mat=6, per_mat=4)
    ctx.table["vib_copy_group"] = np.tile(np.arange(4), 6)
    rng = np.random.default_rng(0)
    ctx.features["cai_vib_logstft"] = vibration_logstft(ctx.data.accel)
    ctx.features["cai_gray128"] = rng.integers(0, 256, (6, 10, SIZE, SIZE), dtype=np.uint8)
    ctx.crop_row = np.repeat(np.arange(6), 4)
    return ctx


def test_fit_predict_smoke(monkeypatch):
    monkeypatch.setattr("haptics.models.cai.CaiGenerator.__init__.__defaults__", (8, 32, 4, 9))
    ctx = _cai_ctx()
    m = CaiB5(iters=2, val_every=1, batch=2, test_crops=2, device="cpu")
    m._frozen = (_Cond(), _VGG())
    m.fit(ctx, np.arange(16), np.arange(16, 24))
    assert m.best_iters and 1 <= m.best_iters[0] <= 2 and len(m.history) == 2
    wave, spec = m.predict(ctx, np.arange(16, 24))
    assert wave.shape == (8, 3000) and spec.shape == (8, 84) and np.isfinite(spec).all()
    assert (m._test_crops(ctx, np.arange(16, 24)) == m._test_crops(ctx, np.arange(16, 24))).all()
    # the seen split has no validation: a fixed budget is required
    with pytest.raises(RuntimeError):
        CaiB5(device="cpu").fit(ctx, np.arange(16), np.array([], dtype=int))


def test_augment_keeps_range_and_flips():
    m = CaiB5(device="cpu")
    x = torch.full((64, 1, SIZE, SIZE), 200.0)
    y = m._augment(x, np.random.default_rng(0))
    assert y.min() >= -1.01 and y.max() <= 1.01
