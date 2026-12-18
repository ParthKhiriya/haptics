"""Unit tests (synthetic data) for models/image_methods.py."""
import numpy as np
import pytest
import torch

from haptics.models.audio_methods import AudioCNN, CNNConfig
from haptics.models.audio_net import AudioNet
from haptics.models.image_methods import FusionNet, ImageCNN, ImageConfig, ImageNet
from tests.test_audio_models import _synthetic_ctx


def _image_ctx(n_mat=12, per_mat=4, n_crops=6, d=8, seed=0):
    """Synthetic context whose image embedding (first dimension) encodes the material's level."""
    ctx = _synthetic_ctx(n_mat, per_mat, seed)
    rng = np.random.default_rng(seed + 1)
    level = ctx.accel_db.reshape(n_mat, per_mat, -1).mean(axis=(1, 2))
    crops = rng.normal(0, 0.3, (n_mat, n_crops, d))
    crops[:, :, 0] += level[:, None] / 10
    ctx.crops = {"dinov2s": crops.astype(np.float16)}
    ctx.crop_row = np.repeat(np.arange(n_mat), per_mat)
    return ctx


def test_fusion_audio_path_is_m2s_network():
    """Same seed -> the audio part of FusionNet is initialised exactly like M2's AudioNet."""
    prior = torch.linspace(-60, -30, 84)
    torch.manual_seed(3)
    a = AudioNet(width=8, dropout=0.3, prior_db=prior)
    torch.manual_seed(3)
    f = FusionNet(img_dim=5, proj=4, width=8, dropout=0.3, prior_db=prior)
    for (ka, va), (kf, vf) in zip(a.state_dict().items(), f.audio.state_dict().items()):
        assert ka == kf and torch.equal(va, vf)
    f.eval()
    x, z = torch.randn(2, 64, 101), torch.randn(2, 5)
    no_image = f(x, z, keep=torch.zeros(2))                       # modality dropout removes the image term
    assert torch.allclose(no_image, f.audio(x)) and torch.allclose(f(x, None), f.audio(x))
    assert not torch.allclose(f(x, z), f.audio(x))


def test_fusion_global_level_option_reaches_the_audio_net():
    """Post hoc (docs/13): the option builds a zero-initialised level layer; off by default (frozen AI1)."""
    prior = torch.linspace(-60, -30, 84)
    assert FusionNet(5, 4, 8, 0.3, prior).audio.level is None
    f = FusionNet(5, 4, 8, 0.3, prior, global_level=True).eval()
    assert f.audio.level is not None and torch.count_nonzero(f.audio.level.weight) == 0


def test_image_net_is_constant_in_time_and_starts_at_the_prior():
    prior = torch.linspace(-60, -30, 84)
    net = ImageNet(img_dim=5, proj=4, dropout=0.0, prior_db=prior).eval()
    out = net(torch.randn(3, 64, 101), torch.randn(3, 5))
    assert out.shape == (3, 84, 101) and torch.equal(out[..., 0], out[..., -1])
    assert torch.allclose(out[..., 0], prior.expand(3, -1), atol=0.05)


@pytest.mark.parametrize("use_audio,eval_crops", [(False, "mean_embedding"), (True, "mean_output")])
def test_image_models_train_deterministically(use_audio, eval_crops):
    ctx = _image_ctx()
    train, val = np.arange(32), np.arange(32, 48)
    cfg = CNNConfig(target="paired" if use_audio else "material", n_seg=3 if use_audio else 1,
                    width=8, max_epochs=3, patience=10)
    icfg = ImageConfig(proj=4, p_drop_image=0.5, eval_crops=eval_crops, use_audio=use_audio)
    a = ImageCNN("t", cfg, icfg, device="cpu").fit(ctx, train, val)
    b = ImageCNN("t", cfg, icfg, device="cpu").fit(ctx, train, val)
    wave, spec = a.predict(ctx, val)
    assert wave.shape == (16, 3000) and spec.shape == (16, 84) and np.isfinite(spec).all()
    assert np.allclose(spec, b.predict_spectrum(ctx, val))
    # image stats come from the training materials only
    rows = np.unique(ctx.crop_row[train])
    assert np.allclose(a.img_mu, ctx.crops["dinov2s"][rows].astype(np.float32).reshape(-1, 8).mean(0), atol=1e-5)


def test_mean_output_equals_mean_over_crops():
    ctx = _image_ctx()
    train, val = np.arange(32), np.arange(32, 48)
    m = ImageCNN("t", CNNConfig(target="material", width=8, max_epochs=2), ImageConfig(
        proj=4, eval_crops="mean_output", use_audio=False), device="cpu").fit(ctx, train, val)
    net = m.nets[0]
    rows = torch.as_tensor(ctx.crop_row[val])
    by_crop = torch.stack([net.image(m._crops[rows, c].float()) for c in range(6)]).mean(0)
    x = torch.zeros(len(val), 64, 101)
    with torch.no_grad():
        assert torch.allclose(m._net_out(net, x, val, None)[..., 0], by_crop, atol=1e-5)


def test_image_only_learns_the_level_from_the_image():
    ctx = _image_ctx(n_mat=24)
    train, val = np.arange(64), np.arange(64, 96)
    m = ImageCNN("t", CNNConfig(target="material", width=8, max_epochs=400, patience=400, lr=1e-2),
                 ImageConfig(proj=8, use_audio=False), device="cpu").fit(ctx, train, val)
    err = np.abs(m.predict_spectrum(ctx, val).mean(1) - ctx.accel_db[val].mean(1)).mean()
    base = np.abs(ctx.accel_db[train].mean() - ctx.accel_db[val].mean(1)).mean()
    assert err < 0.7 * base


def test_m2_unchanged_by_the_hooks():
    """AudioCNN still builds a plain AudioNet and ignores the recording indices."""
    ctx = _synthetic_ctx()
    m = AudioCNN("t", CNNConfig(width=8, max_epochs=1), device="cpu").fit(ctx, np.arange(32), np.arange(32, 48))
    assert type(m.nets[0]) is AudioNet
