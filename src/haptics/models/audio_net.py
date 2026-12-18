"""Audio -> vibration-spectrum network (docs/05 D9 A: log-mel + small CNN trained from scratch).

Input: log-mel spectrogram of the contact sound, (batch, 64 mel bands, T frames at 10 ms), z-scored per
mel band with *training-set* statistics (never per clip: the sound level carries vibration-level
information, docs/05 D9).

Output: a vibration log-PSD (dB, the 84-bin metric grid) **for every audio frame**, (batch, 84, T).
The network is fully convolutional in time (receptive field about +-70 ms), so the same network serves
every supervision variant of the D6 ablation; only the pooling and the target change:

* clip-level: pool all frames -> one spectrum per clip;
* time-resolved: pool the frames that match a vibration segment (after undoing the per-instance lag).

Pooling averages **power** over frames (10 log10 of the mean of 10^(dB/10)), which is what a Welch
estimate of the generated vibration measures.

Layout: 4 x [Conv2d 3x3, BatchNorm, GELU, max-pool 2 along mel only] (64 -> 4 mel rows, time kept),
then 2 dilated Conv1d layers over time with dropout, then a 1x1 head. The head bias starts at the
training mean spectrum, so an untrained network outputs B1 and training learns the deviation.

Optional ``global_level`` (post hoc candidate P3/P4, docs/13): a linear layer on the time-averaged temporal
features gives one dB offset per clip, added to every frame. It sees the whole clip, whereas each frame sees
about +-70 ms. Initialised to zero, so the untrained network is unchanged; off by default (M2 does not use it).
"""
from __future__ import annotations

import math

import torch
from torch import nn

LN10_OVER_10 = math.log(10.0) / 10.0


def pool_db(frames_db: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Power-mean pooling over time.

    frames_db: (B, F, T) dB; mask: (B, S, T) bool (S segments). Returns (B, S, F) dB.
    10 log10( sum_t m_t 10^(x_t/10) / sum_t m_t ), computed with logsumexp for stability.
    """
    x = frames_db.unsqueeze(1) * LN10_OVER_10                      # (B, 1, F, T) natural-log power
    m = mask.unsqueeze(2)                                          # (B, S, 1, T)
    x = x.masked_fill(~m, float("-inf"))
    lse = torch.logsumexp(x, dim=-1)                               # (B, S, F)
    n = m.sum(dim=-1).clamp(min=1).to(frames_db.dtype)             # (B, S, 1)
    return (lse - torch.log(n)) / LN10_OVER_10


class AudioNet(nn.Module):
    def __init__(self, n_mels: int = 64, n_out: int = 84, width: int = 16, dropout: float = 0.3,
                 prior_db: torch.Tensor | None = None, global_level: bool = False):
        super().__init__()
        c = width
        chans = [1, c, c, 2 * c, 2 * c]
        blocks = []
        for cin, cout in zip(chans[:-1], chans[1:]):
            blocks += [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.GELU(),
                       nn.MaxPool2d((2, 1))]
        self.conv2d = nn.Sequential(*blocks)
        rows = n_mels // 16
        h = 4 * c
        self.temporal = nn.Sequential(
            nn.Conv1d(2 * c * rows, h, 3, padding=1, bias=False), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(h, h, 3, padding=2, dilation=2, bias=False), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(dropout),
        )
        self.head = nn.Conv1d(h, n_out, 1)
        nn.init.normal_(self.head.weight, std=1e-3)
        with torch.no_grad():
            self.head.bias.copy_(prior_db if prior_db is not None else torch.zeros(n_out))
        self.level = None
        if global_level:
            self.level = nn.Linear(h, 1)
            nn.init.zeros_(self.level.weight)
            nn.init.zeros_(self.level.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, n_mels, T) -> (B, n_out, T) frame-wise log-PSD in dB."""
        z = self.conv2d(x.unsqueeze(1))                            # (B, 2c, n_mels/16, T)
        z = z.flatten(1, 2)                                        # (B, 2c * rows, T)
        z = self.temporal(z)
        out = self.head(z)
        if self.level is not None:
            out = out + self.level(z.mean(dim=-1))[:, :, None]
        return out
