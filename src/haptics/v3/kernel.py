"""The second opinion (docs/19 W3b): kernel ridge regression from summary features to the 129-bin vibration spectrum.

Inputs, each z-scored and reduced by PCA on the training recordings, scaled to unit spread and weighted:
  log-mel statistics of the sound (30 components, weight 1), AST sound features (40, weight 0.7), photo = mean DINOv2
  embedding of the material (20, weight 0.5; left out in the sound-only version).
These numbers were set by hand before the pilot and are not tuned. Kernel width and ridge strength are chosen by 5-fold
cross-validation over the *training materials*, so no validation material is needed. The blend with a network is the
plain average of the two predicted dB spectra.
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GroupKFold

from haptics.metrics import lsd
from haptics.models.audio_methods import distinct_sounds, material_weights
from haptics.stats import per_material_mean
from haptics.v3.playback import IN_BAND

INPUTS = (("audio_logmel", 30, 1.0), ("audio_ast_mean", 40, 0.7), ("image_dinov2s", 20, 0.5))
GAMMAS, ALPHAS = (0.003, 0.01, 0.03, 0.1), (0.03, 0.1, 0.3, 1.0, 3.0)


class KernelSpectrum:
    def __init__(self, use_image: bool = True):
        self.use_image = use_image
        self.name = "K-sound+photo" if use_image else "K-sound"
        self.inputs = INPUTS if use_image else INPUTS[:2]
        self.chosen: tuple[float, float] | None = None

    def _embed(self, ctx, idx: np.ndarray) -> np.ndarray:
        idx = np.asarray(idx)
        return np.concatenate([w * p.transform((ctx.features[k][idx] - mu) / sd) / s
                               for (k, _, w), (mu, sd, p, s) in zip(self.inputs, self.maps)], axis=1)

    def fit(self, ctx, train_idx: np.ndarray) -> "KernelSpectrum":
        tr = distinct_sounds(ctx.table, np.asarray(train_idx))
        mat = ctx.table["material"][tr]
        groups, w, y = ctx.table["group"][tr], material_weights(mat), ctx.full_db[tr]
        self.maps = []
        for k, n, _ in self.inputs:
            x = ctx.features[k][tr]
            mu, sd = x.mean(axis=0), x.std(axis=0) + 1e-6
            p = PCA(min(n, *x.shape), random_state=0).fit((x - mu) / sd)
            self.maps.append((mu, sd, p, float(p.transform((x - mu) / sd).std())))
        x = self._embed(ctx, tr)
        folds = list(GroupKFold(5).split(x, groups=groups))

        def cv(gamma, alpha):
            out = np.empty(len(x))
            for a, b in folds:
                mean = np.average(y[a], axis=0, weights=w[a])
                m = KernelRidge(alpha=alpha, kernel="rbf", gamma=gamma).fit(x[a], y[a] - mean, sample_weight=w[a])
                out[b] = lsd((m.predict(x[b]) + mean)[:, IN_BAND], y[b][:, IN_BAND])[0]
            return float(per_material_mean(out, mat)[1].mean())

        _, *best = min((cv(g, a), g, a) for g in GAMMAS for a in ALPHAS)
        self.chosen = tuple(best)
        self.mean = np.average(y, axis=0, weights=w)
        self.model = KernelRidge(alpha=best[1], kernel="rbf", gamma=best[0]).fit(x, y - self.mean, sample_weight=w)
        return self

    def predict_full(self, ctx, idx: np.ndarray) -> np.ndarray:
        """(n, 129) dB."""
        return self.model.predict(self._embed(ctx, idx)) + self.mean
