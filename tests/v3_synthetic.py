"""Small synthetic context for the round-3 tests: the vibration level follows the sound level."""
from types import SimpleNamespace

import numpy as np

from haptics.baselines import Context
from haptics.features import log_mel, log_mel_stats, resample_sound
from haptics.metrics import log_psd
from haptics.v3.playback import full_log_psd


def ctx_v3(n_mat=12, per_mat=4, n_crops=5, d=8, seed=0) -> Context:
    rng = np.random.default_rng(seed)
    n = n_mat * per_mat
    lm = rng.uniform(-1, 1, n_mat)
    level = np.repeat(lm, per_mat) + rng.normal(0, 0.05, n)
    accel = rng.standard_normal((n, 3000)) * (10 ** level)[:, None] * 0.01
    sound = rng.standard_normal((n, 44100)) * (10 ** level)[:, None] * 0.01
    crops = rng.normal(0, 0.3, (n_mat, n_crops, d))
    crops[:, :, 0] += lm[:, None]
    row = np.repeat(np.arange(n_mat), per_mat)
    mat = np.array([f"m{i:02d}" for i in row])
    table = dict(rec_id=np.array([f"r{i}" for i in range(n)]), material=mat, group=mat, snd_copy_group=np.arange(n),
                 vib_copy_group=np.arange(n), align_coupled=np.ones(n, int), align_lag_ms=np.tile([-277.0, 43.0, 203.0, 363.0], n_mat))
    feats = dict(spec_logmel=log_mel(resample_sound(sound)).astype(np.float32), audio_logmel=log_mel_stats(sound),
                 audio_ast_mean=rng.normal(0, 1, (n, 50)) + level[:, None], image_dinov2s=crops.mean(axis=1)[row])
    ctx = Context(data=SimpleNamespace(accel=accel, sound=sound), table=table, accel_db=log_psd(accel), seed=1, features=feats,
                  crops={"dinov2s": crops.astype(np.float16)}, crop_row=row)
    ctx.full_db = full_log_psd(accel)
    return ctx
