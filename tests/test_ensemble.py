import numpy as np

from haptics.models.ensemble import SpectralAverage
from tests.test_audio_models import _synthetic_ctx


class _Const:
    def __init__(self, name, value):
        self.name, self.value, self.fitted = name, value, 0

    def fit(self, ctx, train_idx, val_idx=None):
        self.fitted += 1
        return self

    def predict(self, ctx, idx):
        spec = np.full((len(idx), ctx.accel_db.shape[1]), self.value)
        return None, spec


def test_average_is_the_mean_in_db_and_respects_fit_members():
    ctx = _synthetic_ctx()
    a, b = _Const("a", -10.0), _Const("b", -20.0)
    idx = np.arange(5)
    avg = SpectralAverage("avg", [a, b], fit_members=False).fit(ctx, idx)
    assert a.fitted == b.fitted == 0
    wave, spec = avg.predict(ctx, idx)
    np.testing.assert_allclose(spec, -15.0)
    assert wave.shape[0] == len(idx)
    SpectralAverage("avg", [a, b]).fit(ctx, idx)
    assert a.fitted == b.fitted == 1
