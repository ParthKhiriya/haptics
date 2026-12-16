"""Inspect tap and sliding signals of a few LMT-184 materials and save explanatory figures.

For each chosen recording it:
  * detects individual taps in accelTap (3 kHz) and soundTap (44.1 kHz) and prints their times,
    so we can see how many taps a 5 s recording holds and whether audio and accel are synchronised;
  * checks sliding accelDFT (3 kHz) vs sound (44.1 kHz) envelope correlation for synchronisation;
  * plots time signals, spectra and the force channels to analysis/step1_dataset/out/figs/.

Usage:
    python analysis/step1_dataset/inspect_184_signals.py <CBM_FinalDatabase dir> [rel/path.mat ...]
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio
import scipy.signal as ss

FS_ACC = 3000      # accelerometer / force channels (verified: 3000 samples per 1 s sliding)
FS_AUD = 44100     # microphone (verified: 44100 samples per 1 s sliding)
OUT = os.path.join(os.path.dirname(__file__), "out", "figs")

DEFAULT = [
    "C1/S1/M1/C1_S1_M1_P1_X1_I1.mat",
    "C7/S1/M1",
    "C3/S3/M1",
    "C2/S1/M1",
    "C6/S1/M1",
    "C5/S1/M1",
]


def resolve(root, rel):
    p = os.path.join(root, rel)
    if os.path.isdir(p):
        p = os.path.join(p, sorted(f for f in os.listdir(p) if f.endswith(".mat"))[0])
    return p


def envelope(x, fs, smooth_ms=2.0):
    e = np.abs(ss.hilbert(x - np.mean(x)))
    k = max(1, int(fs * smooth_ms / 1000))
    return np.convolve(e, np.ones(k) / k, mode="same")


def detect_taps(x, fs, min_gap_s=0.25, rel_thresh=0.3):
    e = envelope(x, fs)
    peaks, _ = ss.find_peaks(e, height=rel_thresh * e.max(), distance=int(min_gap_s * fs))
    return peaks / fs, e


def main(root, rels):
    os.makedirs(OUT, exist_ok=True)
    for rel in rels:
        p = resolve(root, rel)
        r = sio.loadmat(p, squeeze_me=True, struct_as_record=False)["finalMaterialRecording"]
        mid, name = r.materialID, r.materialNameEnglish
        a_tap, s_tap = np.asarray(r.accelTap, float), np.asarray(r.soundTap, float)
        a_sl, s_sl = np.asarray(r.accelDFT, float), np.asarray(r.sound, float)
        ta, ea = detect_taps(a_tap, FS_ACC)
        ts, es = detect_taps(s_tap, FS_AUD)
        print(f"\n=== {mid} ({name})")
        print(f" tap   accel: {len(a_tap)} samp = {len(a_tap)/FS_ACC:.3f}s, taps at {np.round(ta,3)}")
        print(f" tap   sound: {len(s_tap)} samp = {len(s_tap)/FS_AUD:.3f}s, taps at {np.round(ts,3)}")
        print(f" slide accel: {len(a_sl)/FS_ACC:.3f}s  sound: {len(s_sl)/FS_AUD:.3f}s")
        # sliding synchronisation: correlate 2 ms envelopes after resampling both to 1 kHz
        ea_s = ss.resample_poly(envelope(a_sl, FS_ACC), 1, 3)
        es_s = ss.resample_poly(envelope(s_sl, FS_AUD), 10, 441)
        n = min(len(ea_s), len(es_s))
        c = np.corrcoef(ea_s[:n], es_s[:n])[0, 1]
        xc = ss.correlate(ea_s[:n] - ea_s[:n].mean(), es_s[:n] - es_s[:n].mean(), mode="full")
        lag = (np.argmax(xc) - (n - 1))
        print(f" slide envelope corr(0 lag)={c:.2f}, best lag={lag} ms")
        print(f" normalForce sliding mean={np.mean(r.normalForce):.2f} (max {np.max(r.normalForce):.2f})"
              f", friction mean={np.mean(r.frictionForce):.2f}")

        fig, ax = plt.subplots(4, 2, figsize=(14, 12))
        t = np.arange(len(a_tap)) / FS_ACC
        ax[0, 0].plot(t, a_tap, lw=.6); ax[0, 0].set_title(f"accelTap (3 kHz) — {mid} {name}")
        ax[0, 0].plot(ta, np.interp(ta, t, a_tap), "rx")
        t2 = np.arange(len(s_tap)) / FS_AUD
        ax[0, 1].plot(t2, s_tap, lw=.4); ax[0, 1].set_title("soundTap (44.1 kHz)")
        ax[0, 1].plot(ts, np.interp(ts, t2, s_tap), "rx")
        # zoom on first tap
        if len(ta):
            t0 = ta[0]
            m = (t > t0 - .02) & (t < t0 + .15); ax[1, 0].plot(t[m] * 1000, a_tap[m])
            ax[1, 0].set_title("first tap, accel (ms)")
        if len(ts):
            t0 = ts[0]
            m = (t2 > t0 - .02) & (t2 < t0 + .15); ax[1, 1].plot(t2[m] * 1000, s_tap[m], lw=.5)
            ax[1, 1].set_title("first tap, sound (ms)")
        ts_ = np.arange(len(a_sl)) / FS_ACC
        ax[2, 0].plot(ts_, a_sl, lw=.5); ax[2, 0].set_title("accelDFT sliding (3 kHz)")
        ax[2, 1].plot(np.arange(len(s_sl)) / FS_AUD, s_sl, lw=.3); ax[2, 1].set_title("sound sliding (44.1 kHz)")
        f, P = ss.welch(a_sl, FS_ACC, nperseg=512)
        ax[3, 0].semilogy(f, P); ax[3, 0].set_title("PSD accelDFT sliding"); ax[3, 0].set_xlabel("Hz")
        f2, P2 = ss.welch(s_sl, FS_AUD, nperseg=4096)
        ax[3, 1].semilogy(f2, P2); ax[3, 1].set_xscale("log"); ax[3, 1].set_title("PSD sound sliding")
        ax[3, 1].set_xlabel("Hz")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f"{mid}_overview.png"), dpi=90)
        plt.close(fig)

        fig, ax = plt.subplots(1, 3, figsize=(15, 3.5))
        for k, (nm, fs) in enumerate([("normalForce", FS_ACC), ("frictionForce", FS_ACC), ("pressure", 1250)]):
            x = np.asarray(getattr(r, nm), float)
            ax[k].plot(np.arange(len(x)) / fs, x, lw=.6); ax[k].set_title(f"{nm} ({len(x)} samples)")
        fig.tight_layout(); fig.savefig(os.path.join(OUT, f"{mid}_forces.png"), dpi=90); plt.close(fig)

        im = np.asarray(r.displayImage)
        fig, ax = plt.subplots(1, 3, figsize=(12, 5))
        for k, nm in enumerate(["displayImage", "macroImage", "illuminatedImage"]):
            ax[k].imshow(np.asarray(getattr(r, nm))[::8, ::8]); ax[k].set_title(nm); ax[k].axis("off")
        fig.tight_layout(); fig.savefig(os.path.join(OUT, f"{mid}_images.png"), dpi=80); plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or DEFAULT)
