"""Post-hoc spectral average of several methods (docs/13, candidate P2).

The predicted log-PSDs (dB, metric grid) of the members are averaged with equal weights and played as
shaped noise, like every spectral method. Averaging in dB = geometric mean of the power spectra.

With ``fit_members=False`` the members are assumed to be fitted already on the same fold: list them
before the average in ``run_split`` so each member is trained once and scored on its own too.
"""
from __future__ import annotations

import numpy as np

from haptics.synthesis import shaped_noise


class SpectralAverage:
    def __init__(self, name: str, members, fit_members: bool = True):
        self.name, self.members, self.fit_members = name, list(members), fit_members

    def fit(self, ctx, train_idx: np.ndarray, val_idx: np.ndarray | None = None) -> "SpectralAverage":
        if self.fit_members:
            for m in self.members:
                m.fit(ctx, train_idx, val_idx=val_idx)
        return self

    def predict(self, ctx, idx: np.ndarray):
        spec = np.mean([m.predict(ctx, idx)[1] for m in self.members], axis=0)
        return shaped_noise(spec, ctx.seeds(idx)), spec

    def config(self) -> dict:
        return dict(name=self.name, members=[m.name for m in self.members])
