"""Round-3 figures for the slides and the paper: results/figures/fig17 ... fig22 (.png + .pdf).

    uv run --no-sync python analysis/step5_round3/make_figures.py [fig17 fig18 ...]

Reads results/v3/ only, except fig. 17, which also needs the played clips in cache/outputs/round3/. Nothing is trained and
nothing is scored again. Same style and colour roles as the earlier figures: blue = ours, orange = prior work, grey =
simple baselines and controls, black = real recordings. Pale blue / pale orange = an earlier or modified version.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from haptics.stats import paired_bootstrap_ci
from haptics.v2.plotting import AXIS, BASE, INK, INK2, OURS, PRIOR, REAL, STYLE, plt, save
from haptics.v2.tables import by_material

ROOT = Path(__file__).resolve().parents[2]
V3, OUT, SPLIT = ROOT / "results" / "v3", ROOT / "results" / "figures", "unseen_material_5fold"
OURS2, PRIOR2 = "#9cc4f2", "#f9bd9c"                         # pale: earlier version / with our playback
FINAL, SOUND, NOISE = "S-AI1+K", "S-M2+K", "N-AI1+K"
AI1, M2 = "AI1-cnn-audio+image", "M2-cnn-segments-paired"
plt.rcParams.update(STYLE)


def rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        out = list(csv.DictReader(f))
    for r in out:
        for k, v in r.items():
            if k not in ("method", "split", "material", "rec_id"):
                r[k] = float(v) if v else float("nan")
    return out


def mean_ci(d: dict[str, float]) -> tuple[float, float, float]:
    v = np.array(list(d.values()))
    c = paired_bootstrap_ci(v, np.zeros_like(v), seed=0)
    return float(v.mean()), c["lo"], c["hi"]


def bars(ax, values, colours, fmt, top=None, ci=None):
    """Horizontal bars, first one on top, value at the end (behind the interval if there is one)."""
    y = np.arange(len(values))[::-1]
    top = top or max(values) * 1.2
    ax.barh(y, values, height=0.6, color=colours)
    for i, (yi, v) in enumerate(zip(y, values)):
        end = v
        if ci:
            ax.plot(ci[i], [yi, yi], color=INK, lw=1.3, zorder=4)
            end = ci[i][1]
        ax.text(max(end, 0) + 0.02 * top, yi, fmt.format(v), va="center", fontsize=10.5, color=INK)
    ax.set_xlim(0, top)
    ax.set_yticks(y, [])
    ax.grid(axis="y", visible=False)


def fig17():
    """One typical clip: the sound's own spectrum, the played spectrum, and the strength over time with noise and with sound."""
    from haptics.config import load_config
    from haptics.data.lmt184 import load_cache
    from haptics.data.metadata import read_recordings_table
    from haptics.dsp import highpass_accel
    from haptics.metrics import welch_psd
    from haptics.temporal import HOP, _detrend, frame_db
    from haptics.v2.prior_metrics import in_overlap, time_base
    from haptics.v2.runner import load_outputs
    from haptics.v3.playback import carrier_signal
    cfg = load_config()
    data, t = load_cache(cfg.cache_file), read_recordings_table(cfg.recordings_csv)
    o = load_outputs(cfg.cache_dir / "outputs", "round3", SPLIT)
    wave = {m: dict(zip(map(int, o[m]["idx"]), o[m]["wave"])) for m in (NOISE, FINAL)}

    def env(m, k):
        ref = np.asarray(data.accel[k], float)
        gen = ref if m == "real" else np.asarray(wave[m][k], float)
        return _detrend(frame_db(highpass_accel(in_overlap(gen, ref, float(t["align_lag_ms"][k]), time_base(m))[0])))
    # not a picked clip: the one whose correlations and raw LSD are closest to the medians over all aligned test clips
    score = {(r["rec_id"], r["method"]): r for r in rows(V3 / "test" / f"{SPLIT}_per_recording.csv") if r["method"] in (NOISE, FINAL)}
    ids = [k for k in wave[FINAL] if t["align_coupled"][k]]
    q = np.array([[score[t["rec_id"][k], NOISE]["env_r"], score[t["rec_id"][k], FINAL]["env_r"], score[t["rec_id"][k], FINAL]["lsd_raw"]] for k in ids])
    i = int(np.argmin((np.abs(q - np.median(q, axis=0)) / q.std(axis=0)).sum(axis=1)))
    k = ids[i]
    print("fig17 clip:", t["rec_id"][k], t["name_en"][k], "r noise / r sound / LSD", q[i].round(3), "medians", np.median(q, axis=0).round(3))

    db = lambda x: 10 * np.log10(welch_psd(x)[1] + 1e-20)
    f = welch_psd(wave[FINAL][k])[0]
    b = (f >= 20) & (f <= 1000)
    real, played, snd = (db(np.asarray(x, float)) for x in (data.accel[k], wave[FINAL][k], carrier_signal(data.sound[k])))
    snd = snd + (played[b].mean() - snd[b].mean())
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.1), gridspec_kw=dict(wspace=0.24))
    ax = axes[0]
    ax.plot(f[b], snd[b], color=BASE, lw=2, ls=(0, (4, 2)), label="the sound itself (level matched)")
    ax.plot(f[b], real[b], color=REAL, lw=2, label="real vibration")
    ax.plot(f[b], played[b], color=OURS, lw=2, label="what we play = our prediction")
    ax.set_xscale("log")
    ax.set_xticks([20, 50, 100, 200, 500, 1000], ["20", "50", "100", "200", "500", "1000"])
    ax.minorticks_off()
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Power (dB)")
    ax.set_title("Spectrum: filtered to our prediction")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.3 * (hi - lo), hi)
    ax.legend(loc="lower left", fontsize=9)
    for ax, m, c, title in ((axes[1], NOISE, BASE, "Until round 2: noise"), (axes[2], FINAL, OURS, "Now: the filtered sound")):
        y, g = env("real", k), env(m, k)
        x = np.arange(len(y)) * HOP / 3000
        ax.plot(x, y, color=REAL, lw=2, label="real vibration")
        ax.plot(x, g[:len(x)], color=c, lw=2, label="played")
        ax.set_title(f"{title} (r = {score[t['rec_id'][k], m]['env_r']:.2f})")
        ax.set_xlabel("Time (s)")
    lo = min(a.get_ylim()[0] for a in axes[1:])
    hi = max(a.get_ylim()[1] for a in axes[1:])
    for ax in axes[1:]:
        ax.set_ylim(lo, hi + 0.16 * (hi - lo))
        ax.legend(loc="upper right", ncol=2, fontsize=9)
    axes[1].set_ylabel("Strength over time (dB)")
    save(fig, OUT / "fig17_sound_playback")


def fig18():
    """Six methods on five metrics, including the ones where we do not win."""
    r = rows(V3 / "test" / f"{SPLIT}_per_recording.csv")
    order = [("REF-ceiling", "Another real recording", REAL), (FINAL, "Ours, final", OURS), (SOUND, "Ours, sound only", OURS),
             (AI1, "Ours before round 3", OURS2), ("B4-zhan", "Zhan 2024, as published", PRIOR), ("S-B4", "Zhan 2024 + our playback", PRIOR2)]
    panels = (("lsd_raw", "Raw LSD (dB) ↓", "{:.2f}", 5.6), ("lms_rmse", "Spectrogram RMSE ↓", "{:.3f}", 0.44), ("lms_ssim", "Spectrogram SSIM ↑", "{:.2f}", 0.66),
              ("env_r", "Correlation over time ↑", "{:.2f}", 0.74), ("env_sd_err", "Fluctuation error (dB) ↓", "{:.2f}", 1.8))
    fig, axes = plt.subplots(1, 5, figsize=(13.4, 4.5), gridspec_kw=dict(wspace=0.1))
    for ax, (k, title, fmt, top) in zip(axes, panels):
        v = [mean_ci(by_material(r, m, k)) for m, *_ in order]
        bars(ax, [x[0] for x in v], [c for *_, c in order], fmt, top, ci=[x[1:] for x in v])
        ax.set_title(title, fontsize=11)
        ax.set_xticks([])
        ax.grid(visible=False)
        ax.spines["bottom"].set_visible(False)
    axes[0].set_yticks(np.arange(len(order))[::-1], [n for _, n, _ in order], fontsize=10.5, color=INK)
    save(fig, OUT / "fig18_round3_scores")


def fig19():
    """Raw LSD after each step, for both inputs and for Zhan's model."""
    m = json.loads((V3 / "test" / "round3.json").read_text(encoding="utf-8"))["means"][SPLIT]
    v = lambda k: m[k]["lsd_raw"]
    fig, ax = plt.subplots(figsize=(7.2, 4.9))
    for keys, c, ls, name, dy in ((("B4-zhan", "S-B4"), PRIOR, "-", "Zhan 2024 (sound)", 0.0), ((M2, "S-M2", SOUND), OURS, "--", "Ours: sound", 0.0),
                                  ((AI1, "S-AI1", FINAL), OURS, "-", "Ours: sound + photo", 0.0)):
        y = [v(k) for k in keys]
        ax.plot(range(len(y)), y, color=c, ls=ls, marker="o", ms=8, mec="white", mew=1.3)
        for x, a in enumerate(y):
            low = keys[x] == FINAL                           # below the point: above it is the dashed line
            ax.text(x, a - 0.035 if low else a + 0.03, f"{a:.2f}", ha="center", va="top" if low else "bottom", fontsize=10.5, color=INK)
        ax.text(len(y) - 1 + 0.09, y[-1] + dy, name, va="center", fontsize=10.5, color=INK)
    x = v("REF-ceiling")
    ax.axhline(x, color=REAL, lw=1.3, ls=(0, (4, 3)), zorder=1)
    ax.text(-0.22, x - 0.022, f"another real recording ({x:.2f})", fontsize=9, color=INK2, va="top")
    ax.set_xticks([0, 1, 2], ["before round 3", "+ sound playback\n(no training)", "+ kernel model"], fontsize=10.5, color=INK)
    ax.set_xlim(-0.25, 2.75)
    ax.set_ylim(3.85, 4.6)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Raw LSD, unseen materials (dB, lower is better)")
    save(fig, OUT / "fig19_round3_steps")


def fig20():
    """Final model against Zhan, one dot per material."""
    r = rows(V3 / "test" / f"{SPLIT}_per_recording.csv")
    a, b = by_material(r, FINAL, "lsd_raw"), by_material(r, "B4-zhan", "lsd_raw")
    k = sorted(a)
    x, y = np.array([b[i] for i in k]), np.array([a[i] for i in k])
    fig, ax = plt.subplots(figsize=(5.9, 5.7))
    lim = (1.4, 27)
    ax.plot(lim, lim, color=AXIS, lw=1.4, zorder=1)
    ax.scatter(x, y, s=34, color=OURS, edgecolor="white", lw=0.7, alpha=0.9, zorder=3)
    for m, name, dx, dy in (("C3_S1_M21", "“Tar”", 1.0, 0.86),):
        ax.text(b[m] * dx, a[m] * dy, name, fontsize=9.5, color=INK2, ha="center", va="center")
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim)
    tick = [2, 3, 5, 10, 20]
    ax.set_xticks(tick, map(str, tick))
    ax.set_yticks(tick, map(str, tick))
    ax.minorticks_off()
    ax.set_xlabel("Zhan 2024, as published: raw LSD (dB)")
    ax.set_ylabel("Ours, final: raw LSD (dB)")
    ax.text(0.97, 0.06, f"ours is better on {(y < x).sum()} of {len(k)}", transform=ax.transAxes, ha="right", fontsize=11, color=INK, fontweight="bold")
    ax.text(0.03, 0.94, f"Zhan is better on {(y > x).sum()}", transform=ax.transAxes, fontsize=11, color=INK2)
    print("fig20: means", x.mean().round(3), y.mean().round(3), "r of log LSD", np.corrcoef(np.log(x), np.log(y))[0, 1].round(2))
    save(fig, OUT / "fig20_final_vs_zhan")


def fig21():
    """The exam: every one of the 15 new materials."""
    r = rows(V3 / "exam" / "per_recording.csv")
    from haptics.data.metadata import read_recordings_table
    t = read_recordings_table(ROOT / "meta" / "new_materials" / "lmt184_recordings.csv")
    name = dict(zip(t["material"].tolist(), t["name_en"].tolist()))
    a, b = by_material(r, FINAL, "lsd_raw"), by_material(r, "B4-zhan", "lsd_raw")
    k = sorted(a, key=lambda m: a[m] - b[m])
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    for y, m in zip(range(len(k))[::-1], k):
        ax.plot([a[m], b[m]], [y, y], color=OURS2 if a[m] < b[m] else PRIOR2, lw=3, zorder=2, solid_capstyle="round")
        tie = abs(a[m] - b[m]) < 0.1                         # almost equal: the smaller diamond lies on top, so both are visible
        ax.scatter(a[m], y, s=110 if tie else 80, color=OURS, edgecolor="white", lw=1.2, zorder=3)
        ax.scatter(b[m], y, s=34 if tie else 72, color=PRIOR, edgecolor="white", lw=1.2, zorder=4, marker="D")
    ax.scatter([], [], s=80, color=OURS, label="ours, final")
    ax.scatter([], [], s=72, color=PRIOR, marker="D", label="Zhan 2024, as published")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2)
    n = sum(a[m] < b[m] for m in k)
    ax.axhline(len(k) - n - 0.5, color=AXIS, lw=1.2, ls=(0, (4, 3)))
    ax.text(8.15, len(k) - n - 0.3, f"ours better: {n}", ha="right", va="bottom", fontsize=9.5, color=INK2)
    ax.text(8.15, len(k) - n - 0.7, f"Zhan better: {len(k) - n}", ha="right", va="top", fontsize=9.5, color=INK2)
    ax.set_yticks(range(len(k))[::-1], [name[m].replace("porcellaine", "porcelain") for m in k], fontsize=10.5, color=INK)
    ax.set_ylim(-0.6, len(k) - 0.4)
    ax.set_xlim(1.8, 8.3)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Raw LSD (dB, lower is better)")
    print("fig21: means", np.mean([a[m] for m in k]).round(3), np.mean([b[m] for m in k]).round(3))
    save(fig, OUT / "fig21_exam")


def fig22():
    """Steel tip, unseen materials."""
    m = json.loads((V3 / "steel" / "steel.json").read_text(encoding="utf-8"))["splits"][SPLIT]["means"]
    order = [("S-AI1m+K", "Ours, final", OURS), ("AI1m-steel", "Ours before round 3", OURS2), ("S-M1+K", "Ours, sound only", OURS),
             ("S-B4w", "Zhan 2024 + our playback", PRIOR2), ("B4-zhan-weak", "Zhan 2024, as published", PRIOR), ("B1-global-mean", "Global mean", BASE)]
    fig, ax = plt.subplots(figsize=(6.9, 4.5))
    bars(ax, [m[k]["lsd_raw"] for k, *_ in order], [c for *_, c in order], "{:.2f}", 8.8)
    ax.set_yticks(np.arange(len(order))[::-1], [n for _, n, _ in order], fontsize=10.5, color=INK)
    x = m["REF-ceiling"]["lsd_raw"]
    ax.axvline(x, color="white", lw=3.2, zorder=3)
    ax.axvline(x, color=REAL, lw=1.4, ls=(0, (4, 3)), zorder=4)
    ax.set_ylim(-0.55, len(order) + 0.15)
    ax.text(x, len(order) - 0.25, f"another real recording ({x:.2f})", fontsize=9, color=INK2, ha="center", va="center",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=5)
    ax.set_xlabel("Raw LSD, unseen materials (dB, lower is better)")
    save(fig, OUT / "fig22_steel_round3")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for f in sys.argv[1:] or ["fig17", "fig18", "fig19", "fig20", "fig21", "fig22"]:
        globals()[f]()
