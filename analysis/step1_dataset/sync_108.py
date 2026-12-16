"""LMT-108: check whether Movement (sliding) sound and acceleration share a time base.

Both streams start with the impact of the pen touching the surface. If the recordings were
triggered together, the impact appears at (nearly) the same time in both; we measure the onset in
each and report the distribution of the difference. Also confirms that tap files are cut around
their own peaks (sound peak fixed at sample 1500, accel peak near sample 400).

Usage: python analysis/step1_dataset/sync_108.py <LMT_108_SurfaceMaterials_Database dir>
"""
import glob
import os
import sys

import numpy as np
import scipy.signal as ss
import soundfile as sf

FS_ACC, FS_AUD = 10000, 44100


def onset(x, fs, frac=0.2, ms=2.0):
    e = np.abs(ss.hilbert(x - np.median(x[: int(0.02 * fs)])))
    k = max(1, int(fs * ms / 1000))
    e = np.convolve(e, np.ones(k) / k, mode="same")
    return np.argmax(e > frac * e.max()) / fs


def main(B):
    mats = sorted({os.path.basename(p).split("_")[0]
                   for p in glob.glob(f"{B}/SoundScans/Movement/Training/*.wav")})
    rng = np.random.default_rng(0)
    diffs, tap_acc_pk, tap_snd_pk = [], [], []
    for m in rng.choice(mats, 30, replace=False):
        for i in (1, 5):
            ax = [np.loadtxt(f"{B}/AccelScansComponents/Movement/Training/{m}_Movement_{c}_train{i}.txt")
                  for c in "XYZ"]
            a = np.sqrt(sum((v - v.mean()) ** 2 for v in ax))
            s, _ = sf.read(f"{B}/SoundScans/Movement/Training/{m}_Sound_Movement_train{i}.wav")
            diffs.append((onset(s, FS_AUD) - onset(a, FS_ACC)) * 1000)
            ta = np.loadtxt(f"{B}/AccelScansComponents/Tapping/Training/{m}_Tapping_Z_train{i}.txt")
            ts, _ = sf.read(f"{B}/SoundScans/Tapping/Training/{m}_Sound_Tapping_train{i}.wav")
            tap_acc_pk.append(int(np.argmax(np.abs(ta - np.median(ta)))))
            tap_snd_pk.append(int(np.argmax(np.abs(ts))))
    d = np.array(diffs)
    print(f"Movement onset(sound) - onset(accel) over {len(d)} files: median {np.median(d):.1f} ms, "
          f"IQR [{np.percentile(d,25):.1f}, {np.percentile(d,75):.1f}] ms, min {d.min():.0f}, max {d.max():.0f}")
    print("Tap accel peak sample: median", np.median(tap_acc_pk), "range", min(tap_acc_pk), max(tap_acc_pk))
    print("Tap sound peak sample: median", np.median(tap_snd_pk), "range", min(tap_snd_pk), max(tap_snd_pk),
          "| fraction exactly 1500:", np.mean(np.array(tap_snd_pk) == 1500))

    # Envelope cross-correlation over the full 4.8 s: hand speed/force changes modulate both signals,
    # so synchronised recordings must show a clear correlation peak near zero lag.
    def env200(x, fs):
        e = np.abs(ss.hilbert(x - x.mean()))
        k = int(fs * 0.02)
        return ss.resample_poly(np.convolve(e, np.ones(k) / k, "same"), 200, fs)

    rng = np.random.default_rng(1)
    res = []
    for m in rng.choice(mats, 25, replace=False):
        for i in (2, 7):
            ax = [np.loadtxt(f"{B}/AccelScansComponents/Movement/Training/{m}_Movement_{c}_train{i}.txt")
                  for c in "XYZ"]
            a = np.sqrt(sum((v - v.mean()) ** 2 for v in ax))
            s, _ = sf.read(f"{B}/SoundScans/Movement/Training/{m}_Sound_Movement_train{i}.wav")
            ea, es = env200(a, FS_ACC), env200(s, FS_AUD)
            n = min(len(ea), len(es))
            ea, es = ea[:n] - ea[:n].mean(), es[:n] - es[:n].mean()
            xc = ss.correlate(ea, es, "full") / (np.linalg.norm(ea) * np.linalg.norm(es))
            res.append((xc[n - 1], xc.max(), (np.argmax(xc) - (n - 1)) * 5))
    r = np.array(res)
    print(f"Envelope xcorr over {len(r)} pairs: corr@0 median {np.median(r[:,0]):.2f}, "
          f"best corr median {np.median(r[:,1]):.2f}, best lag IQR {np.percentile(r[:,2],[25,75])} ms, "
          f"fraction |lag|<=20 ms: {np.mean(np.abs(r[:,2]) <= 20):.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
