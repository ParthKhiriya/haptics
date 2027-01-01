"""Round-2 figures for the slides and the paper: results/figures/fig11 ... fig16 (.png + .pdf).

    uv run python analysis/step4_round2/make_figures.py [fig11 fig12 ...]

Reads results/v2/ only, except fig. 14, which also needs the saved waveforms in cache/outputs/. Nothing is trained.
Same style and colour roles as analysis/step3_figures/make_figures.py: blue = ours, orange = prior work, grey = simple
baselines and references, black = real recordings.
"""
import json
import sys
from pathlib import Path

import numpy as np

from haptics.v2.plotting import BASE, INK, INK2, OURS, PRIOR, REAL, STYLE, plt, save

ROOT = Path(__file__).resolve().parents[2]
V2, OUT, SPLIT = ROOT / "results" / "v2", ROOT / "results" / "figures", "unseen_material_5fold"
NAME = {"B1-global-mean": "Global mean", "B2-A-logmel": "Nearest sound", "B2-I-resnet50": "Nearest photo",
        "B2-AI-logmel+resnet50": "Nearest sound + photo", "B3-spectrum-logmel-k20": "Neighbour average", "B4-zhan": "Zhan 2024 (audio)",
        "B5-cai": "Cai 2021 (image)", "M2-cnn-segments-paired": "Ours: audio", "I1-cnn-image": "Ours: image",
        "AI1-cnn-audio+image": "Ours: audio + image", "REF-ceiling": "Real, same material", "B4-zhan-weak": "Zhan 2024 (audio)",
        "M1-steel": "Ours: audio", "I1-steel": "Ours: image", "AI1m-steel": "Ours: audio + image",
        "M1-steel-from-finger-sound": "Ours: sound of the finger", "silence": "Silence"}
plt.rcParams.update(STYLE)


def load(part: str) -> dict:
    return json.loads((V2 / part).read_text(encoding="utf-8"))


def colour(m: str) -> str:
    if m == "REF-ceiling":
        return REAL
    return PRIOR if m.startswith(("B4", "B5")) else BASE if m.startswith("B") or m == "silence" else OURS


def hbars(ax, methods, values, fmt, xlabel):
    """Horizontal bars, first method on top, value at the end of each bar."""
    y = np.arange(len(methods))[::-1]
    ax.barh(y, values, height=0.62, color=[colour(m) for m in methods])
    for yi, v in zip(y, values):
        ax.text(v + 0.012 * max(values), yi, fmt.format(v), va="center", fontsize=10.5, color=INK)
    ax.set_yticks(y, [NAME[m] for m in methods], fontsize=10.5, color=INK)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(values) * 1.13)
    ax.set_xlabel(xlabel)


def dumbbells(ax, tests, gap_fmt="+{:.2f}"):
    """Open marker = mean_b, filled marker = mean_a, difference written beside the filled one."""
    for y, t in zip(range(len(tests))[::-1], tests):
        c = colour(t["method"])
        ax.plot([t["mean_b"], t["mean_a"]], [y, y], color=c, lw=2.2, zorder=2)
        ax.scatter(t["mean_b"], y, s=72, facecolor="white", edgecolor=c, lw=2.2, zorder=3)
        ax.scatter(t["mean_a"], y, s=72, color=c, edgecolor="white", lw=1.2, zorder=3)
        ax.text(t["mean_a"] + 0.13, y, gap_fmt.format(t["mean_a"] - t["mean_b"]), va="center", fontsize=10, color=INK2)
    ax.set_yticks(range(len(tests))[::-1], [NAME[t["method"]] for t in tests], fontsize=10.5, color=INK)
    ax.set_ylim(-0.6, len(tests) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Raw LSD (dB, lower is better)")


def marker_legend(ax, open_label, filled_label):
    ax.scatter([], [], s=72, facecolor="white", edgecolor=INK2, lw=2.2, label=open_label)
    ax.scatter([], [], s=72, color=INK2, label=filled_label)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2)


def fig11():
    d = load("seen_vs_unseen/summary.json")
    tests = sorted((t for t in d["tests"]["lsd_raw"] if not t["method"].startswith("B0")), key=lambda t: t["mean_a"])
    fig, ax = plt.subplots(figsize=(6.9, 5.3))
    dumbbells(ax, tests)
    marker_legend(ax, "material seen in training", "material unseen")
    ax.set_xlim(3, 8.6)
    x = d["references"]["ceiling_raw"]
    ax.axvline(x, color=INK2, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.text(x + 0.06, -0.42, f"another real recording of the material ({x:.2f})", fontsize=9, color=INK2, va="center")
    save(fig, OUT / "fig11_seen_vs_unseen")


def fig12():
    tests = sorted((t for t in load("leaky_split/summary.json")["tests"] if not t["method"].startswith("B0")), key=lambda t: t["mean_a"])
    fig, ax = plt.subplots(figsize=(6.9, 5.1))
    dumbbells(ax, tests, "\N{MINUS SIGN}{:.2f}")
    marker_legend(ax, "random split (leaks)", "leak-free, unseen materials")
    ax.set_xlim(2, 8)
    save(fig, OUT / "fig12_leaking_split")


def fig13():
    tab, chk = load("prior_metrics/summary.json")[SPLIT]["table"], load("metric_checks.json")["mean"]
    order = ["silence", "REF-ceiling", "B1-global-mean", "B4-zhan", "B5-cai", "M2-cnn-segments-paired", "AI1-cnn-audio+image"]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 3.9), gridspec_kw=dict(wspace=0.08))
    for ax, key, title in ((axes[0], "lms_rmse", "Spectrogram RMSE: silence is worst, as it should be"),
                           (axes[1], "wav_rmse", "Waveform RMSE: silence wins, so it cannot judge")):
        v = [chk["silence"][key] if m == "silence" else tab[m][key] for m in order]
        hbars(ax, order, v, "{:.3f}", "error (lower is better)")
        ax.set_title(title)
    axes[1].set_yticklabels([])
    save(fig, OUT / "fig13_metric_validity")


def fig14():
    from haptics.config import load_config
    from haptics.context import load_context
    from haptics.dsp import highpass_accel
    from haptics.temporal import HOP, _detrend, frame_db
    from haptics.v2.prior_metrics import in_overlap, time_base
    from haptics.v2.runner import load_outputs
    cfg = load_config()
    ctx = load_context(cfg)
    t, store = ctx.table, cfg.cache_dir / "outputs"
    tv, ai1, b4 = "TV-frames-AI1", "AI1-cnn-audio+image", "B4-zhan"
    wave = {m: dict(zip(map(int, o["idx"]), o["wave"])) for g, m in (("improve_final", tv), ("image", ai1), ("zhan", b4))
            for o in [load_outputs(store, g, SPLIT)[m]]}

    def env(m, k):
        ref = np.asarray(ctx.data.accel[k], float)
        gen = ref if m == "real" else np.asarray(wave[m][k], float)
        return _detrend(frame_db(highpass_accel(in_overlap(gen, ref, float(t["align_lag_ms"][k]), time_base(m))[0])))
    ids = [k for k in wave[tv] if t["align_coupled"][k]]
    r = np.array([[np.corrcoef(env(m, k), env("real", k))[0, 1] for m in (ai1, tv, b4)] for k in ids])
    # not a picked clip: the one whose three correlations are closest to the three medians, so no method is flattered
    i = int(np.argmin(np.abs(r - np.median(r, axis=0)).sum(axis=1)))
    k, rr = ids[i], dict(zip((ai1, tv, b4), map(float, r[i])))
    print("fig14 example:", t["rec_id"][k], t["name_en"][k], rr, "medians", np.median(r, axis=0))
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9), sharey=True, gridspec_kw=dict(wspace=0.06))
    for ax, m, lab, c in zip(axes, (ai1, tv, b4), ("Ours now: steady", "Ours, time-varying", "Zhan 2024"), (BASE, OURS, PRIOR)):
        real, gen = env("real", k), env(m, k)
        x = np.arange(len(real)) * HOP / 3000
        ax.plot(x, real, color=REAL, lw=2, label="real vibration")
        ax.plot(x, gen[:len(x)], color=c, lw=2, label="generated")
        ax.set_title(f"{lab} (r = {rr[m]:.2f})")
        ax.set_xlabel("Time (s)")
        ax.legend(loc="upper right", ncol=2, fontsize=9)
    lo, hi = axes[0].get_ylim()
    axes[0].set_ylim(lo, hi + 0.18 * (hi - lo))
    axes[0].set_ylabel("Strength over time (dB)")
    save(fig, OUT / "fig14_time_varying")


def fig15():
    d = load("learning_curve/summary.json")
    fr = sorted(d["mean_lsd_raw"], key=float)
    x = [d["n_train"][f] for f in fr]
    fig, ax = plt.subplots(figsize=(6.9, 4.9))
    for m, ls, dy in (("B1-global-mean", "-", 0), ("I1-cnn-image", ":", 0), ("M2-cnn-segments-paired", "--", 0.07), ("AI1-cnn-audio+image", "-", -0.07)):
        y = [d["mean_lsd_raw"][f][m]["mean"] for f in fr]
        ax.plot(x, y, color=colour(m), ls=ls, marker="o", ms=7, mec="white", mew=1.2)
        ax.text(x[-1] + 2.5, y[-1] + dy, f"{NAME[m]} ({y[-1]:.2f})", va="center", fontsize=10.5, color=INK)
    ax.set_xticks(x, [f"{v:.0f}" for v in x])
    ax.set_xlim(25, 178)
    ax.set_ylim(4, 7.2)
    ax.set_xlabel("Materials used for training")
    ax.set_ylabel("Raw LSD, unseen materials (dB)")
    save(fig, OUT / "fig15_learning_curve")


def fig16():
    d = load("steel/summary.json")[SPLIT]
    order = ["AI1m-steel", "M1-steel", "M1-steel-from-finger-sound", "B4-zhan-weak", "I1-steel", "B3-spectrum-logmel-k20", "B1-global-mean"]
    v = [d["methods"][f"{m}|test"]["lsd_raw"]["mean"] for m in order]
    fig, ax = plt.subplots(figsize=(6.9, 4.7))
    hbars(ax, order, v, "{:.2f}", "Raw LSD, unseen materials (dB, lower is better)")
    x = d["references"]["ceiling_raw"]
    ax.axvline(x, color="white", lw=3.2, zorder=3)
    ax.axvline(x, color=REAL, lw=1.4, ls=(0, (4, 3)), zorder=4)
    ax.set_ylim(-0.55, len(order) + 0.15)
    ax.text(x, len(order) - 0.2, f"another real recording ({x:.2f})", fontsize=9, color=INK2, ha="center", va="center",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=5)
    save(fig, OUT / "fig16_steel_tip")


if __name__ == "__main__":
    for f in sys.argv[1:] or ["fig11", "fig12", "fig13", "fig14", "fig15", "fig16"]:
        globals()[f]()
