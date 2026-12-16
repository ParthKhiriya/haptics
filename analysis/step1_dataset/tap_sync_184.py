"""Measure, for every LMT-184 recording, how tap audio and tap acceleration line up in time.

Per file it writes: number of taps detected in accelTap / soundTap, time of the strongest tap in
each, and their difference (sound minus accel, in ms). A stable offset means the two streams share a
clock with a fixed latency (so pairs can be aligned); a scattered offset means they cannot be
trusted at sample level. The same is done for the steel-tooltip channels.

Usage:
    python analysis/step1_dataset/tap_sync_184.py <CBM_FinalDatabase dir> <out.csv>
"""
import csv
import glob
import os
import sys

import numpy as np
import scipy.io as sio
import scipy.signal as ss

FS_ACC, FS_AUD = 3000, 44100


def env(x, fs, ms=1.0):
    e = np.abs(ss.hilbert(x - np.median(x)))
    k = max(1, int(fs * ms / 1000))
    return np.convolve(e, np.ones(k) / k, mode="same")


def taps(x, fs):
    e = env(x, fs)
    pk, _ = ss.find_peaks(e, height=0.3 * e.max(), distance=int(0.25 * fs))
    onset = None
    if len(pk):
        main = pk[np.argmax(e[pk])]
        # onset = first sample before the main peak where envelope exceeds 10% of peak
        pre = np.where(e[:main + 1] < 0.1 * e[main])[0]
        onset = (pre[-1] + 1) if len(pre) else 0
        return len(pk), main / fs, onset / fs, float(e[main])
    return 0, np.nan, np.nan, 0.0


def main(root, out):
    files = sorted(glob.glob(os.path.join(root, "C*", "S*", "M*", "*.mat")))
    cols = ["file", "tip", "n_acc", "n_snd", "acc_peak_s", "snd_peak_s", "acc_onset_s", "snd_onset_s",
            "peak_offset_ms", "onset_offset_ms", "acc_peak_env", "snd_peak_env"]
    # resume: skip files already written (the full run takes ~30 min)
    done = set()
    if os.path.exists(out):
        with open(out, newline="") as fh:
            done = {row["file"] for row in csv.DictReader(fh)}
    with open(out, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        if not done:
            w.writeheader()
        for n, f in enumerate(files):
            if os.path.relpath(f, root) in done:
                continue
            try:
                r = sio.loadmat(f, squeeze_me=True, struct_as_record=False)["finalMaterialRecording"]
            except Exception as e:
                print("ERR unreadable", f, e)
                continue
            for tip, a_name, s_name in [("default", "accelTap", "soundTap"),
                                        ("steel", "accelTapSteelTooltip", "soundTapSteelTooltip")]:
                if a_name not in r._fieldnames or s_name not in r._fieldnames:
                    print("MISSING", a_name, "or", s_name, "in", f)
                    continue
                a = np.asarray(getattr(r, a_name), float)
                s = np.asarray(getattr(r, s_name), float)
                na, pa, oa, ea = taps(a, FS_ACC)
                ns, ps, os_, es = taps(s, FS_AUD)
                w.writerow(dict(file=os.path.relpath(f, root), tip=tip, n_acc=na, n_snd=ns,
                                acc_peak_s=pa, snd_peak_s=ps, acc_onset_s=oa, snd_onset_s=os_,
                                peak_offset_ms=(ps - pa) * 1000, onset_offset_ms=(os_ - oa) * 1000,
                                acc_peak_env=ea, snd_peak_env=es))
            fh.flush()
            if n % 100 == 0:
                print(n, "/", len(files), flush=True)
    print("done")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
