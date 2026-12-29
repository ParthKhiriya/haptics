"""Cai et al.'s accuracy metric: a classifier trained on real vibrations judges the generated ones (docs/17 §2).

It is a measuring instrument, not one of our models: it sees real recordings of all materials, including those that are
unseen by the generators. Two outputs: the material (183 classes; brass and bronze share recordings and count as one)
and the category (8 classes, closest to Cai's 9).

**Cross-fitting.** Many of the five windows of a material overlap, and retrieval methods play back real recordings. A
classifier must not judge a recording it was trained on. The independent vibration pieces of each material are spread
over K classifiers; classifier k is trained without the pieces of fold k. A clip is judged by the classifier that has
not seen (a) the real recording it is a copy of, or, for a synthetic clip, (b) its target recording. 49 materials
have a single piece, which must stay in training: they are left out of the ``fair`` accuracy (and of its ceiling).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from haptics.models.zhan import vibration_lms
from haptics.v2.prior_metrics import centred

K_FOLDS = 3
CROP = 64                      # training crop, frames of 10 ms


def piece_folds(table: dict, k: int = K_FOLDS) -> np.ndarray:
    """Held-out fold of every recording (-1 = single-piece group, never held out)."""
    out = np.full(len(table["group"]), -1)
    for g in np.unique(table["group"]):
        idx = np.flatnonzero(table["group"] == g)
        pieces = list(dict.fromkeys(table["vib_piece"][idx].tolist()))
        # every material of a merged group needs training data in every fold; otherwise keep the group in training
        ok = len(pieces) >= 2 and all(
            np.any((table["material"][idx] == m) & ([pieces.index(p) % k != f for p in table["vib_piece"][idx]]))
            for m in np.unique(table["material"][idx]) for f in range(k))
        if ok:
            out[idx] = [pieces.index(p) % k for p in table["vib_piece"][idx]]
    return out


class SpectrogramNet(nn.Module):
    def __init__(self, n_mat: int, n_cat: int, width: int = 24, dropout: float = 0.3):
        super().__init__()
        layers, c = [], 1
        for w in (width, width, 2 * width, 2 * width):
            layers += [nn.Conv2d(c, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(), nn.MaxPool2d((2, 2))]
            c = w
        self.body, self.drop = nn.Sequential(*layers), nn.Dropout(dropout)
        self.mat, self.cat = nn.Linear(c * 8 * 2, n_mat), nn.Linear(c * 8 * 2, n_cat)      # 8 mel rows; mean and max over time

    def forward(self, x):
        h = self.body(x[:, None]).flatten(1, 2)
        h = self.drop(torch.cat([h.mean(-1), h.amax(-1)], 1))
        return self.mat(h), self.cat(h)


class CrossFitClassifier:
    def __init__(self, epochs: int = 60, batch: int = 64, lr: float = 2e-3, seed: int = 0, device: str | None = None):
        self.epochs, self.batch, self.lr, self.seed = epochs, batch, lr, seed
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    def fit(self, accel: np.ndarray, table: dict) -> "CrossFitClassifier":
        self.fold = piece_folds(table)
        self.groups, self.y = np.unique(table["group"], return_inverse=True)
        self.cats, self.c = np.unique(table["cls"], return_inverse=True)
        X = vibration_lms(centred(accel))
        self.nets, self.stats = [], []
        for f in range(K_FOLDS):
            tr = np.flatnonzero(self.fold != f)
            mu, sd = X[tr].mean(axis=(0, 2))[:, None], X[tr].std(axis=(0, 2))[:, None] + 1e-6
            self.stats.append((mu, sd))
            self.nets.append(self._train((X[tr] - mu) / sd, self.y[tr], self.c[tr], self.seed + f))
        return self

    def _train(self, X, y, c, seed):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = SpectrogramNet(len(self.groups), len(self.cats)).to(self.device)
        X = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        y, c = (torch.as_tensor(v, dtype=torch.long, device=self.device) for v in (y, c))
        w = [1.0 / torch.bincount(v, minlength=n).clamp(min=1).float() for v, n in ((y, len(self.groups)), (c, len(self.cats)))]
        w = [v / v.mean() for v in w]                             # every material / category counts equally
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-2)
        steps = max(1, int(np.ceil(len(X) / self.batch)))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, self.lr, total_steps=self.epochs * steps)
        for _ in range(self.epochs):
            net.train()
            for j in np.array_split(rng.permutation(len(X)), steps):
                o = int(rng.integers(0, X.shape[-1] - CROP + 1))
                x = X[torch.as_tensor(j, device=self.device)][:, :, o:o + CROP].clone()
                m = int(rng.integers(0, 13))                       # frequency mask
                s = int(rng.integers(0, X.shape[1] - m + 1))
                x[:, s:s + m] = 0.0
                a, b = net(x)
                loss = (nn.functional.cross_entropy(a, y[j], weight=w[0], label_smoothing=0.1)
                        + nn.functional.cross_entropy(b, c[j], weight=w[1], label_smoothing=0.1))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
        return net.eval()

    @torch.no_grad()
    def judge(self, wave: np.ndarray, target: np.ndarray, source: np.ndarray, batch: int = 256) -> dict[str, np.ndarray]:
        """Scores of clips whose target recordings are ``target``; ``source`` = copied real recording or -1.
        ``fair`` marks the clips whose judge had not seen the recording in question."""
        ref = np.where(source >= 0, source, target)
        fold = self.fold[ref]
        X = vibration_lms(centred(wave))
        rank, cat = np.zeros(len(X), int), np.zeros(len(X), bool)
        for f in range(K_FOLDS):
            sel = np.flatnonzero(np.where(fold < 0, 0, fold) == f)
            mu, sd = self.stats[f]
            for i in range(0, len(sel), batch):
                s = sel[i:i + batch]
                a, b = self.nets[f](torch.as_tensor((X[s] - mu) / sd, dtype=torch.float32, device=self.device))
                a, b = a.cpu().numpy(), b.cpu().numpy()
                rank[s] = (a > a[np.arange(len(s)), self.y[target[s]]][:, None]).sum(1) + 1
                cat[s] = b.argmax(1) == self.c[target[s]]
        return dict(clf_top1=(rank == 1).astype(float), clf_top5=(rank <= 5).astype(float), cat_acc=cat.astype(float),
                    fair=(fold >= 0) & (self.fold[target] >= 0))
