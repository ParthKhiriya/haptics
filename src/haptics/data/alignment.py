"""Sound -> vibration alignment of the LMT-184 bare-finger sliding recordings (docs/04 §1.2).

Measured in Step 2: the stored 1 s audio clip is offset from the vibration clip by a lag that depends
on the instance index n (from the file name):

    lag(I_n) ≈ 43 + 160 * (n - 3) ms   ->   I1 -277, I2 -117, I3 +43, I4 +203, I5 +363 ms

(positive = the sound must be delayed to match the vibration). Some I1/I2 clips instead sit at
+43 ms because they share content with I3.

A recording is **coupled** if the mean coherence (20-1000 Hz) at its best candidate lag (rule lag or
43 ms) exceeds the 99th percentile of a control: the same vibration against the sound of a random
recording from a *different material group*, scored at the same two lags (≈1 % false positives).
The steel-tip channels show no coupling at any lag and are not aligned.
"""
from __future__ import annotations

import numpy as np

from haptics.dsp import coherence_at_shift, highpass_accel, sound_to_accel_rate

RULE_LAG_MS = {1: -277.0, 2: -117.0, 3: 43.0, 4: 203.0, 5: 363.0}
TAP_LATENCY_MS = 43.0
CONTROL_PERCENTILE = 99.0


def score_alignment(accel: np.ndarray, sound: np.ndarray, instance: np.ndarray, group: np.ndarray,
                    seed: int) -> dict[str, np.ndarray | float]:
    """Score every recording at its candidate lags against a different-group control.

    Returns arrays (one entry per recording): ``coh``, ``lag_ms``, ``control_coh``, ``coupled``,
    ``usable_s`` (seconds of overlap left after the shift), and the scalar ``threshold``.
    """
    rng = np.random.default_rng(seed)
    n = len(accel)
    A = highpass_accel(accel)
    S = sound_to_accel_rate(sound)
    coh = np.empty(n)
    lag = np.empty(n)
    ctrl = np.empty(n)
    for k in range(n):
        lags = [RULE_LAG_MS[int(instance[k])], TAP_LATENCY_MS]
        c = [coherence_at_shift(A[k], S[k], x) for x in lags]
        j = int(np.argmax(c))
        coh[k], lag[k] = c[j], lags[j]
        other = rng.choice(np.flatnonzero(group != group[k]))
        ctrl[k] = max(coherence_at_shift(A[k], S[other], x) for x in lags)
    thr = float(np.percentile(ctrl, CONTROL_PERCENTILE))
    return dict(coh=coh, lag_ms=lag, control_coh=ctrl, coupled=coh > thr,
                usable_s=1.0 - np.abs(lag) / 1000.0, threshold=thr)
