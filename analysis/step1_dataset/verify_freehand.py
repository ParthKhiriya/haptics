"""Was a recording made by a machine with controlled force/speed, or by a human hand? Test it in the data.

WHAT "CONTROLLED" MEANS AT TUM (Strese et al., IEEE ToH 2017, Sec. 3.3.1)
    The only controlled LMT recordings were made with a PID-controlled Phantom Omni robot arm pressing
    a stylus on a motorised rotating plate, with scan force OR scan velocity increased *linearly*
    over the recording (43 surfaces, part of the old 69-surface database).

FINGERPRINTS WE CAN MEASURE WITHOUT ANY METADATA
    A. Ramp test: a linear force/velocity ramp makes the vibration envelope (RMS in 50 ms frames)
       follow a straight line.  -> controlled: high R^2 of a linear fit, same slope sign every time.
                                -> freehand: low R^2, random slope sign.
    B. Repeatability test: a robot repeats the same trajectory, so two recordings of the same
       material have similarly shaped envelopes.  -> controlled: high envelope correlation between
       recordings; freehand: near zero.
    C. Steadiness test: coefficient of variation (std/mean) of the envelope and of the measured
       force. A PID loop holds the commanded value; a hand does not.
    D. (184 only) Force trace: normalForce during the stroke. Controlled = flat or a clean ramp;
       freehand = wobbly, with hand tremor.

    No single number "proves" anything; the four together give a clear picture. Figures are saved so
    you can judge by eye as well.

Usage:
    python analysis/step1_dataset/verify_freehand.py 108 <LMT_108_SurfaceMaterials_Database dir> [n_materials]
    python analysis/step1_dataset/verify_freehand.py 184 <CBM_FinalDatabase dir> [n_materials]
Outputs: analysis/step1_dataset/out/freehand_<db>.csv and out/figs/freehand_<db>_*.png
"""
import csv
import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join(os.path.dirname(__file__), "out")
RNG = np.random.default_rng(0)


def envelope(x, fs, frame_s=0.05):
    """RMS of the mean-removed signal in non-overlapping frames."""
    x = np.asarray(x, float) - np.mean(x)
    n = int(fs * frame_s)
    k = len(x) // n
    return np.sqrt(np.mean(x[: k * n].reshape(k, n) ** 2, axis=1))


def ramp_r2(e):
    """R^2 and slope sign of a straight-line fit to the envelope."""
    t = np.arange(len(e))
    p = np.polyfit(t, e, 1)
    fit = np.polyval(p, t)
    ss_res, ss_tot = np.sum((e - fit) ** 2), np.sum((e - e.mean()) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else 0.0, np.sign(p[0])


def cv(x):
    x = np.asarray(x, float)
    return float(np.std(x) / np.mean(x)) if np.mean(x) > 0 else np.nan


def pairwise_corr(envs):
    """Mean Pearson correlation between all pairs of equal-length envelopes."""
    n = min(len(e) for e in envs)
    E = np.array([e[:n] for e in envs])
    C = np.corrcoef(E)
    iu = np.triu_indices(len(E), 1)
    return float(np.mean(C[iu]))


# ----------------------------------------------------------------------------------------------- 108
def run108(B, n_mat):
    fs = 10000
    mats = sorted({os.path.basename(p).split("_")[0]
                   for p in glob.glob(f"{B}/AccelScansComponents/Movement/Training/*_X_train1.txt")})
    if n_mat:
        mats = list(RNG.choice(mats, n_mat, replace=False))
    rows, example = [], {}
    for m in mats:
        for split, tag in (("Training", "train"), ("Testing", "test")):
            envs = []
            for i in range(1, 11):
                ax = [np.loadtxt(f"{B}/AccelScansComponents/Movement/{split}/{m}_Movement_{c}_{tag}{i}.txt")
                      for c in "XYZ"]
                mag = np.sqrt(sum((a - a.mean()) ** 2 for a in ax))  # rough 3-axis magnitude
                e = envelope(mag, fs)
                r2, sg = ramp_r2(e)
                f1 = np.loadtxt(f"{B}/FricScans/FSR1/{split}/{m}_FrictionFSR1_Movement_{tag}{i}.txt")
                f2 = np.loadtxt(f"{B}/FricScans/FSR2/{split}/{m}_FrictionFSR2_Movement_{tag}{i}.txt")
                rows.append(dict(material=m, split=split, rec=i, env_ramp_r2=r2, env_slope_sign=sg,
                                 env_cv=cv(e), fsr1_cv=cv(f1), fsr2_cv=cv(f2),
                                 fsr1_ramp_r2=ramp_r2(envelope(f1, fs) * 0 + f1[: len(f1) // 500 * 500]
                                                      .reshape(-1, 500).mean(1))[0]))
                envs.append(e)
                if len(example) < 6 and i <= 3:
                    example.setdefault(m, []).append((e, f1, f2))
            for r in rows[-10:]:
                r["material_envelope_repeatability"] = pairwise_corr(envs)
        print("done", m, flush=True)
    write(rows, "108")
    summarize(rows, "108")
    plot_examples(example, fs, "108")


# ----------------------------------------------------------------------------------------------- 184
def run184(root, n_mat):
    import scipy.io as sio
    textum = os.path.join(os.path.dirname(__file__), "..", "..", "dataset_184", "TexTUM_Adjusted_193200",
                          "TexTUM_Adjusted_193200")
    official = sorted(os.listdir(textum))
    if n_mat:
        official = list(RNG.choice(official, n_mat, replace=False))
    rows, example = [], {}
    for key in official:
        c, s, m = key.split("_")
        files = sorted(f for f in glob.glob(os.path.join(root, c, s, f"M{int(m[1:])}", "*.mat"))
                       if not os.path.basename(f).startswith("tmp"))
        envs, envs_steel = [], []
        for f in files:
            r = sio.loadmat(f, squeeze_me=True, struct_as_record=False)["finalMaterialRecording"]
            e = envelope(r.accelDFT, 3000)
            es = envelope(r.accelDFTSteelTooltip, 3000)
            fn = np.asarray(r.normalForce, float)
            stroke = fn[fn > 0.2 * fn.max()]  # samples while the unit is pressed on the surface
            r2, sg = ramp_r2(e)
            fr2, fsg = ramp_r2(envelope(stroke, 3000) * 0 + stroke[: len(stroke) // 150 * 150]
                               .reshape(-1, 150).mean(1))
            rows.append(dict(material=key, file=os.path.basename(f), env_ramp_r2=r2, env_slope_sign=sg,
                             env_cv=cv(e), steel_env_cv=cv(es), force_stroke_cv=cv(stroke),
                             force_stroke_ramp_r2=fr2, force_stroke_s=len(stroke) / 3000,
                             force_mean_N=float(stroke.mean()), force_peak_N=float(fn.max())))
            envs.append(e)
            envs_steel.append(es)
            if len(example) < 6:
                example.setdefault(key, []).append((e, fn, None))
        for rr in rows[-len(files):]:
            rr["material_envelope_repeatability"] = pairwise_corr(envs)
        print("done", key, flush=True)
    write(rows, "184")
    summarize(rows, "184")
    plot_examples(example, 3000, "184")


# ------------------------------------------------------------------------------------------- output
def write(rows, db):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"freehand_{db}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def summarize(rows, db):
    def q(k):
        v = np.array([r[k] for r in rows if k in r and np.isfinite(r[k])], float)
        return f"median {np.median(v):.3f}  [5%..95%: {np.percentile(v, 5):.3f} .. {np.percentile(v, 95):.3f}]"

    print(f"\n===== LMT-{db}: {len(rows)} recordings, {len({r['material'] for r in rows})} materials")
    print("A. Ramp test, R^2 of straight-line fit to vibration envelope:", q("env_ramp_r2"))
    s = np.array([r["env_slope_sign"] for r in rows])
    print(f"   envelope slope sign: {np.mean(s > 0):.0%} rising, {np.mean(s < 0):.0%} falling")
    print("B. Repeatability, envelope correlation between recordings of the same material:",
          q("material_envelope_repeatability"))
    print("C. Steadiness, CV of vibration envelope:", q("env_cv"))
    for k in ("fsr1_cv", "fsr2_cv", "fsr1_ramp_r2", "force_stroke_cv", "force_stroke_ramp_r2",
              "force_stroke_s", "force_mean_N"):
        if k in rows[0]:
            print(f"   {k}: {q(k)}")
    print("Reading guide: controlled linear-ramp recordings would give R^2 near 1 with one slope sign,\n"
          "repeatability near 1 and small force CV. Freehand gives low R^2, mixed signs, repeatability\n"
          "near 0 and large force CV.")


def plot_examples(example, fs, db):
    fig, ax = plt.subplots(len(example), 2, figsize=(14, 2.2 * len(example)), squeeze=False)
    for row, (m, recs) in enumerate(example.items()):
        for e, f1, _ in recs[:3]:
            ax[row, 0].plot(np.arange(len(e)) * 0.05, e, lw=.8)
            ax[row, 1].plot(np.arange(len(f1)) / fs, f1, lw=.6)
        ax[row, 0].set_title(f"{m}: vibration envelope (50 ms RMS), 3 recordings", fontsize=9)
        ax[row, 1].set_title(f"{m}: force sensor ({'FSR1 voltage' if db == '108' else 'normalForce'})",
                             fontsize=9)
    ax[-1, 0].set_xlabel("time [s]")
    ax[-1, 1].set_xlabel("time [s]")
    fig.tight_layout()
    os.makedirs(os.path.join(OUT, "figs"), exist_ok=True)
    p = os.path.join(OUT, "figs", f"freehand_{db}_examples.png")
    fig.savefig(p, dpi=90)
    print("figure:", p)


if __name__ == "__main__":
    db, root = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    (run108 if db == "108" else run184)(root, n)
