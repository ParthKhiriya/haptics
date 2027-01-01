"""Unit tests (synthetic data, CPU) for round 3: v3/playback.py, v3/two_output.py, v3/kernel.py."""
import numpy as np
import pytest
import torch

from haptics.metrics import FS, log_psd
from haptics.models.audio_methods import CNNConfig
from haptics.models.image_methods import ImageConfig
from haptics.temporal import _detrend, frame_db
from haptics.v2.prior_metrics import time_base
from haptics.v3.common import load_round3
from haptics.v3.final import add_blends, check_no_leak, final_rows, guard, load_with_new, new_networks, render
from haptics.v3.kernel import KernelSpectrum
from haptics.v3.new_materials import cut_crops, stretch_brightness
from haptics.v3.playback import (FULL_FREQS, IN_BAND, BandExtension, carrier_signal, full_log_psd, match_spectrum, play,
                                 play_noise)
from haptics.v3.rules import accurate, better_frames, choose
from haptics.v3.two_output import EDGE, N_OUT, TwoOutputCNN, TwoOutputNet, frame_log_psd, on_sound_clock
from tests.v3_synthetic import ctx_v3

TARGET = -50.0 - 15.0 * np.log10(np.maximum(FULL_FREQS, 10.0) / 100.0) + 4.0 * np.sin(FULL_FREQS / 90.0)


def bursts(seed=0, n=FS):
    """Noise whose strength changes strongly over time."""
    rng = np.random.default_rng(seed)
    gain = 10 ** (np.interp(np.arange(n), np.linspace(0, n, 12), rng.normal(0, 8, 12)) / 20)
    return rng.standard_normal(n) * gain


def env(x):
    return _detrend(frame_db(x))


# ---------------------------------------------------------------- playback

def test_full_spectrum_contains_the_frozen_metric_grid():
    x = bursts()
    assert IN_BAND.sum() == 84 and np.allclose(full_log_psd(x)[IN_BAND], log_psd(x))


@pytest.mark.parametrize("make", [lambda: match_spectrum(bursts(), TARGET), lambda: play(TARGET, bursts(), 0),
                                  lambda: play_noise(TARGET, 3)])
def test_played_clip_has_the_predicted_spectrum_and_level(make):
    d = (full_log_psd(make()) - TARGET)[IN_BAND]
    assert np.sqrt(np.mean(d ** 2)) < 0.2 and abs(d.mean()) < 0.1


def test_playback_follows_the_sound_and_only_the_right_sound():
    sounds = [bursts(i) for i in range(1, 7)]
    played = [env(play(TARGET, s, 0)) for s in sounds]
    r = np.array([[np.corrcoef(p, env(s))[0, 1] for s in sounds] for p in played])
    assert np.diag(r).min() > 0.6 and abs(r[~np.eye(6, dtype=bool)].mean()) < 0.2


def test_texture_controls_the_fluctuation():
    s = bursts(1)
    sd = [env(play(TARGET, s, 0, texture=a)).std() for a in (0.2, 0.6, 1.0)]
    assert sd[0] < sd[1] < sd[2]


def test_playback_is_deterministic_and_independent_of_the_sound_level():
    s = bursts(4)
    a = play(TARGET, s, 0)
    assert np.array_equal(a, play(TARGET, s, 0))
    assert np.allclose(a, play(TARGET, s * 1e-3, 0), atol=1e-9 + 1e-6 * np.abs(a).max())


def test_silent_sound_falls_back_to_noise():
    x = play(TARGET, np.zeros(FS), 5)
    assert np.isfinite(x).all() and np.sqrt(np.mean((full_log_psd(x) - TARGET)[IN_BAND] ** 2)) < 0.2
    assert not np.allclose(x, play(TARGET, np.zeros(FS), 6))


def test_network_share_moves_the_time_course_to_the_network():
    frames = np.tile(TARGET[:, None], (1, 101)) + 12 * np.sin(np.arange(101) / 8.0)
    x = play(TARGET, np.random.default_rng(0).standard_normal(FS), 0, frames_db=frames, net_share=0.7)
    want = np.interp(np.arange(len(env(x))) + 1.5, np.arange(101), 12 * np.sin(np.arange(101) / 8.0))
    assert np.corrcoef(env(x), want)[0, 1] > 0.8
    with pytest.raises(ValueError):
        play(TARGET, bursts(), 0, net_share=0.5)


def test_carrier_removes_dc_and_has_the_vibration_rate():
    t = np.arange(44100) / 44100
    c = carrier_signal(np.stack([0.5 + np.sin(2 * np.pi * 200 * t), np.sin(2 * np.pi * 5000 * t)]))
    assert c.shape == (2, 3000) and abs(c[0, 300:-300].mean()) < 0.01 and c[0].std() > 0.6
    p = full_log_psd(c)
    assert p[1, 10:].max() < p[0].max() - 60                           # 5 kHz does not fold back into the band


def test_band_extension_keeps_the_predicted_bins():
    rng = np.random.default_rng(0)
    full = TARGET + rng.normal(0, 5, (60, 1))
    e = BandExtension(alpha=1.0).fit(full, np.arange(40))
    out = e(full[40:][:, IN_BAND])
    assert np.array_equal(out[:, IN_BAND], full[40:][:, IN_BAND]) and np.abs(out - full[40:]).max() < 1.0


# ---------------------------------------------------------------- the two-output network

def test_frames_and_welch_share_one_scale():
    x = np.random.default_rng(0).standard_normal(30000) * 0.01
    f = 10 * np.log10(np.mean(10 ** (frame_log_psd(x)[:, 5:-5] / 10), axis=1))
    assert np.abs(f - full_log_psd(x))[2:-2].max() < 1.0


@pytest.mark.parametrize("lag_ms", [-277.0, 43.0, 363.0])
def test_frames_are_moved_to_the_sounds_clock(lag_ms):
    frames = np.tile(np.arange(101.0), (N_OUT, 1))                    # frame number as content
    y, m = on_sound_clock(frames, lag_ms / 1000)
    s = round(lag_ms / 10)
    t = np.flatnonzero(m)
    assert np.array_equal(y[0, t], t - s) and t.min() == max(0, s) + EDGE and t.max() == min(101, 101 + s) - EDGE - 1


def test_untrained_network_outputs_the_training_mean():
    prior, offset = torch.linspace(-60, -40, N_OUT), torch.full((N_OUT,), 2.5)
    net = TwoOutputNet(prior, offset, 8, 0.0, 6, 4).eval()
    o = net(torch.randn(3, 64, 101), torch.randn(3, 6))
    assert o.shape == (3, N_OUT, 101)
    c = net.clip(o, torch.ones(3, 101, dtype=torch.bool))
    assert torch.allclose(c.mean(dim=0), prior + offset, atol=0.5)


def small(**kw):
    cfg = CNNConfig(target="paired", n_seg=3, width=8, max_epochs=kw.pop("max_epochs", 6), batch=kw.pop("batch", 64), patience=10,
                    n_ensemble=2)
    return TwoOutputCNN("t", cfg, ImageConfig(proj=4), device="cpu", **kw)


@pytest.mark.parametrize("kw", [dict(), dict(use_image=False), dict(clip_loss="lsd"), dict(speed=True)])
def test_two_output_cnn_trains_deterministically(kw):
    ctx = ctx_v3()
    tr, s1, s2 = np.arange(32), np.arange(32, 40), np.arange(40, 48)
    a, b = small(**kw).fit(ctx, tr, s1, s2), small(**kw).fit(ctx, tr, s1, s2)
    for j in (0, 1):
        ca, fa = a.predict_both(ctx, s2, stop=j)
        assert ca.shape == (8, N_OUT) and fa.shape == (8, N_OUT, 101) and np.isfinite(ca).all()
        assert np.array_equal(ca, b.predict_both(ctx, s2, stop=j)[0])
    assert len(a.nets) == 2 and len(a.nets[0]) == 2 and len(a.best_epochs) == 4


def test_checkpoint_depends_only_on_its_own_stopping_set():
    """Scoring set 2 with the network stopped on set 1 is honest only if set 2 has no influence on it."""
    ctx = ctx_v3()
    tr, s1, s2 = np.arange(32), np.arange(32, 40), np.arange(40, 48)
    both, alone = small().fit(ctx, tr, s1, s2), small().fit(ctx, tr, s1)
    assert np.array_equal(both.predict_both(ctx, s2, stop=0)[0], alone.predict_both(ctx, s2, stop=0)[0])


def test_training_lowers_the_error_and_fixed_epochs_work():
    ctx = ctx_v3()
    tr, s1 = np.arange(32), np.arange(32, 48)
    m = small(max_epochs=30, batch=8).fit(ctx, tr, s1)
    err = np.abs((m.predict_full(ctx, s1) - ctx.full_db[s1])[:, IN_BAND].mean(1)).mean()
    base = np.abs((ctx.full_db[tr].mean(0) - ctx.full_db[s1])[:, IN_BAND].mean(1)).mean()
    assert err < 0.6 * base
    f = small()
    with pytest.raises(RuntimeError):
        f.fit(ctx, tr)
    f.fixed_epochs = 2
    assert np.isfinite(f.fit(ctx, tr).predict_full(ctx, s1)).all()


# ---------------------------------------------------------------- the kernel model

def test_kernel_model_learns_and_ignores_the_photo_when_told():
    ctx = ctx_v3()
    tr, te = np.arange(32), np.arange(32, 48)
    k = KernelSpectrum().fit(ctx, tr)
    err = np.abs((k.predict_full(ctx, te) - ctx.full_db[te])[:, IN_BAND].mean(1)).mean()
    base = np.abs((ctx.full_db[tr].mean(0) - ctx.full_db[te])[:, IN_BAND].mean(1)).mean()
    assert err < 0.7 * base
    a = KernelSpectrum(use_image=False).fit(ctx, tr).predict_full(ctx, te)
    ctx.features["image_dinov2s"] = ctx.features["image_dinov2s"] * 0 + 7.0
    assert np.array_equal(a, KernelSpectrum(use_image=False).fit(ctx, tr).predict_full(ctx, te))


# ---------------------------------------------------------------- the selection rules (docs/19 §4)

def sc(lsd, rmse=0.25, r=0.55):
    return [dict(lsd_raw=v, lms_rmse=rmse, env_r=r) for v in lsd]


def test_rules_need_a_gain_on_both_sets_and_0_05_on_average():
    base = sc([4.2, 4.4])
    assert accurate(base, sc([4.12, 4.37])) and not accurate(base, sc([4.0, 4.41])) and not accurate(base, sc([4.17, 4.36]))
    assert better_frames(base, sc([4.22, 4.42], rmse=0.244)) and not better_frames(base, sc([4.25, 4.40], rmse=0.20))


def test_choice_follows_the_fixed_order():
    s = {"AI1": sc([4.2, 4.4]), "AI2": sc([4.2, 4.4], 0.24), "AI2-lsd": sc([4.1, 4.3], 0.24), "AI2-speed": sc([4.0, 4.3], 0.24),
         "AI2-speed+K": sc([3.9, 4.2], 0.24), "AI2-speed+K|mix": sc([3.9, 4.2], 0.235, 0.47)}
    opt, kid = ["AI2-lsd", "AI2-speed"], {"AI2-speed+K": 20.0, "AI2-speed+K|mix": 22.0}
    c = choose(s, opt, kid)
    assert c["network"] == "AI2-speed" and c["kernel"] and not c["mix"] and c["final"] == "AI2-speed+K"
    assert sum(e["adopted"] for e in c["log"] if e["step"] == "b") == 1          # no combination
    s["AI2-speed+K|mix"] = sc([3.9, 4.2], 0.235, 0.52)
    assert choose(s, opt, kid)["final"] == "AI2-speed+K|mix"
    assert choose(s, opt, {**kid, "AI2-speed+K|mix": 60.0})["final"] == "AI2-speed+K"        # less realistic as a set
    s.update({"AI2": sc([4.25, 4.45], 0.25), "AI1+K": sc([4.19, 4.39])})
    c = choose(s, opt, kid)
    assert c["final"] == "AI1" and not c["mix"]                                  # AI2 rejected, options not considered


# ---------------------------------------------------------------- the final run and the exam

CHOICE = dict(network="AI2-lsd", kernel=True, mix=True)


def test_final_rows_and_blends_use_the_matching_kernel_model():
    full = {k: np.full((2, N_OUT), float(v)) for k, v in {"AI2-lsd": 0, "A2-lsd": 10, "K": 4, "K-sound": 20}.items()}
    specs = add_blends({k: (v, None) for k, v in full.items()}, CHOICE)
    assert specs["AI2-lsd+K"][0][0, 0] == 2.0 and specs["A2-lsd+K"][0][0, 0] == 15.0     # photo with photo, sound with sound
    assert final_rows(CHOICE) == ("S-AI2-lsd+K", "S-A2-lsd+K")
    assert final_rows(dict(network="AI1", kernel=False, mix=False)) == ("S-AI1", "S-M2")
    nets = new_networks(CHOICE)
    assert nets["AI2-lsd"].use_image and not nets["A2-lsd"].use_image and {n.clip_loss for n in nets.values()} == {"lsd"}
    assert new_networks(dict(network="AI1")) == {}


def test_render_gives_the_sound_only_to_methods_that_hear_it():
    ctx = ctx_v3(n_mat=3, per_mat=2)
    ctx.carrier = carrier_signal(ctx.data.sound)
    idx = np.arange(4)
    full = np.tile(TARGET, (4, 1))
    frames = np.tile(TARGET[:, None], (4, 1, 101))
    w = render(ctx, idx, {"I1": (full, None), "M2": (full, None), "AI2-lsd+K": (full, frames)}, CHOICE, noise_only=("I1",), noise_too=("AI2-lsd+K",))
    assert set(w) == {"N-I1", "S-M2", "S-AI2-lsd+K", "N-AI2-lsd+K"} and all(x.shape == (4, 3000) for x in w.values())
    assert np.allclose(w["N-I1"], w["N-AI2-lsd+K"]) and not np.allclose(w["S-M2"], w["S-AI2-lsd+K"])
    assert time_base("S-M2") == "sound" and time_base("N-I1") == "vibration"


def test_brightness_stretch_keeps_colour_differences():
    rng = np.random.default_rng(0)
    base = rng.normal(120, 6, (64, 64, 1))
    rgb = np.clip(base + np.array([20.0, 0.0, -20.0]), 0, 255).round().astype(np.uint8)
    out = stretch_brightness(rgb).astype(float)
    mid = (out.min(axis=2) > 5) & (out.max(axis=2) < 250)             # not clipped
    assert np.abs((out[..., 0] - out[..., 2])[mid] - 40).max() < 4 and out[..., 1].std() > 4 * rgb[..., 1].std()
    crops = cut_crops(np.tile(rgb, (40, 40, 1))[:2400, :2700])
    assert len(crops) == 70 and crops[0].size == (500, 500)


@pytest.mark.data
def test_new_materials_are_appended_consistently(cfg, data):
    """Only bookkeeping is checked here: no model touches the exam materials outside scripts/v3/exam.py."""
    if not (cfg.cache_dir / "v3" / "new_materials" / "crops_dinov2s.npy").exists():
        pytest.skip("run scripts/v3/prepare_new.py build")
    _, ctx = load_round3()
    ctx, new = load_with_new(cfg, ctx)
    n = len(ctx.data)
    assert len(new) == 75 and n == 995 and len(set(ctx.table["material"][new])) == 15
    assert not set(ctx.table["group"][new]) & set(ctx.table["group"][:920]) and "C3_S1_M20" not in set(ctx.table["material"])
    assert all(len(v) == n for v in (*ctx.features.values(), *ctx.table.values(), ctx.accel_db, ctx.full_db, ctx.carrier, ctx.crop_row))
    assert ctx.crop_row.max() == len(ctx.crops["dinov2s"]) - 1 == 198
    k = new[7]
    assert np.allclose(ctx.full_db[k], full_log_psd(ctx.data.accel[k])) and np.allclose(ctx.carrier[k], carrier_signal(ctx.data.sound[k]))
    for name in ("vib_copy_group", "snd_copy_group", "vib_piece"):
        assert not set(ctx.table[name][new]) & set(ctx.table[name][:920])


def test_leak_check_stops_shared_materials_and_shared_pieces():
    ctx = ctx_v3(n_mat=3, per_mat=2)
    ctx.table["joint_piece"] = np.array([0, 1, 2, 2, 4, 5])
    check_no_leak(ctx, np.arange(4), np.array([4, 5]), seen=False)
    check_no_leak(ctx, np.array([0, 2, 3]), np.array([1, 4]), seen=True)           # same material, other piece: allowed
    for learn, test, seen in ((np.arange(4), np.array([3]), False), (np.array([0]), np.array([1]), False), (np.array([2]), np.array([3]), True)):
        with pytest.raises(RuntimeError, match="leak"):
            check_no_leak(ctx, learn, test, seen)


def test_guard_allows_one_run_only(tmp_path):
    assert guard(tmp_path, "round3.json") is None or "commit first" in guard(tmp_path, "round3.json")
    (tmp_path / "round3.json").write_text("{}")
    assert "once" in guard(tmp_path, "round3.json")
