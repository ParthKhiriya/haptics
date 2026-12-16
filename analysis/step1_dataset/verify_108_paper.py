"""Check the LMT-108 files against the recording procedure described in the paper.

Paper: Strese, Boeck, Steinbach, "Content-based surface material retrieval", IEEE WHC 2017,
Sec. II-B. It says the 10 training recordings per material were made by the first author and the
10 testing recordings by ten other subjects, i.e. they should be independent.

Tests, over ALL materials:
  A. movement accel (Z, 20 Hz high-passed): correlation of train_i[2.4 s:] with test_i[:2.4 s]
     versus the control train_i[2.4 s:] with test_j[:2.4 s], j != i.
  B. tap accel: max normalised cross-correlation of train_i with test_i vs train_i with test_j.
  C. sound <-> accel pairing: correlation of 10 ms log-energy envelopes (best lag within +-1 s)
     for every (accel train_i, sound train_j) pair, to see whether sound file j belongs to accel
     file i under some other numbering.

Usage: python verify_108_paper.py <108 root> [n_materials_for_C]
Writes out/verify_108_paper.csv (tests A, B) and prints summaries.
"""
import csv
import glob
import os
import sys

import numpy as np
import scipy.signal as ss
from scipy.io import wavfile

ROOT = sys.argv[1]
N_C = int(sys.argv[2]) if len(sys.argv) > 2 else 20
OUT = os.path.join(os.path.dirname(__file__), "out")
FS_A, FS_S = 10_000, 44_100
SOS = ss.butter(4, 20, "highpass", fs=FS_A, output="sos")


def txt(path):
    with open(path) as f:
        return np.array(f.read().split(), dtype=float)


def acc(kind, split, m, i, ax="Z"):
    t = "train" if split == "Training" else "test"
    return ss.sosfiltfilt(SOS, txt(f"{ROOT}/AccelScansComponents/{kind}/{split}/{m}_{kind}_{ax}_{t}{i}.txt"))


def r(a, b):
    n = min(len(a), len(b))
    return float(np.corrcoef(a[:n], b[:n])[0, 1])


def max_ncc(a, b):
    c = ss.correlate(a, b, "full", method="fft")
    return float(np.max(np.abs(c)) / np.sqrt(np.sum(a**2) * np.sum(b**2)))


def env(x, fs, hop_s=0.01):
    h = int(fs * hop_s)
    n = len(x) // h
    e = np.log10(np.mean(x[: n * h].reshape(n, h) ** 2, axis=1) + 1e-12)
    return (e - e.mean()) / (e.std() + 1e-12)


def best_env_corr(ea, es, max_lag=100):
    best = -1.0
    for k in range(-max_lag, max_lag + 1):
        a, b = (ea[k:], es) if k >= 0 else (ea, es[-k:])
        n = min(len(a), len(b))
        if n > 200:
            best = max(best, float(np.corrcoef(a[:n], b[:n])[0, 1]))
    return best


mats = sorted({os.path.basename(p).split("_Movement")[0]
               for p in glob.glob(f"{ROOT}/AccelScansComponents/Movement/Training/*_Z_train1.txt")})
print(f"{len(mats)} materials")

rows = []
H = int(2.4 * FS_A)
for mi, m in enumerate(mats):
    tr = [acc("Movement", "Training", m, i) for i in range(1, 11)]
    te = [acc("Movement", "Testing", m, i) for i in range(1, 11)]
    ttr = [acc("Tapping", "Training", m, i) for i in range(1, 11)]
    tte = [acc("Tapping", "Testing", m, i) for i in range(1, 11)]
    for i in range(10):
        j = (i + 1) % 10
        rows.append(dict(
            material=m, i=i + 1,
            move_same=r(tr[i][H:], te[i][:H]), move_ctrl=r(tr[i][H:], te[j][:H]),
            tap_same=max_ncc(ttr[i], tte[i]), tap_ctrl=max_ncc(ttr[i], tte[j]),
        ))
    if mi % 20 == 0:
        print("  A/B done", mi, m, flush=True)

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "verify_108_paper.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)


def summ(key):
    v = np.array([x[key] for x in rows])
    return f"median {np.median(v):.3f}  [5%,95%] {np.percentile(v, 5):.3f},{np.percentile(v, 95):.3f}  frac>0.5 {np.mean(v > 0.5):.2f}"


print("\nA. movement accel, train_i[2.4s:] vs test_i[:2.4s]")
print("   same index :", summ("move_same"))
print("   control    :", summ("move_ctrl"))
print("B. tap accel, max NCC")
print("   same index :", summ("tap_same"))
print("   control    :", summ("tap_ctrl"))

# C. sound <-> accel envelope pairing (train files only)
print(f"\nC. sound<->accel envelope pairing on {N_C} materials (rows accel i, cols sound j)")
rng = np.random.default_rng(0)
hits_same, best_idx = [], []
M = np.zeros((10, 10))
for m in rng.choice(mats, min(N_C, len(mats)), replace=False):
    ea = []
    for i in range(1, 11):
        a = np.sqrt(sum(acc("Movement", "Training", m, i, ax) ** 2 for ax in "XYZ"))
        ea.append(env(a - a.mean(), FS_A))
    es = []
    for j in range(1, 11):
        fs, s = wavfile.read(f"{ROOT}/SoundScans/Movement/Training/{m}_Sound_Movement_train{j}.wav")
        s = s.astype(float)
        if s.ndim > 1:
            s = s.mean(axis=1)
        s = ss.sosfiltfilt(ss.butter(4, [100, 7000], "bandpass", fs=fs, output="sos"), s)
        es.append(env(s, fs))
    C = np.array([[best_env_corr(ea[i], es[j]) for j in range(10)] for i in range(10)])
    M += C
    best_idx.append(np.argmax(C, axis=1) + 1)
    print(f"  {m:34s} best sound file per accel file: {list(np.argmax(C, axis=1) + 1)}  "
          f"max corr {C.max():.2f}, diag median {np.median(np.diag(C)):.2f}")
M /= min(N_C, len(mats))
print("\nmean best-lag envelope correlation (rows accel train1..10, cols sound train1..10):")
print(np.array2string(M, precision=2, max_line_width=200))
