"""Figures for the supervisor meeting and the paper (explained in docs/15_figures_explained.md).

    uv run python analysis/step3_figures/make_figures.py            -> results/figures/fig*.png + .pdf

Reads only saved results (per-recording CSVs, tuning logs, main_table.json), except:
* Fig. 3 needs analysis/step3_figures/out/fold0_spectra.npz (example_predictions.py, ~25 min GPU, run once);
* Fig. 5 and Fig. 10 recompute signal levels / envelopes from the cache (seconds, no training).
All numbers are means over materials on the unseen-material test folds unless a caption says otherwise.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
OUT = RES / "figures"
SPLIT = "unseen_material_5fold"

# ---------------------------------------------------------------- style (reference palette, docs/15 §0)
OURS, PRIOR, BASE, REAL = "#257de0", "#f47230", "#9c9c9c", "#191919"
POS, NEG, MID = "#ec4647", "#257de0", "#efefef"          # diverging pair: red (worse) / blue (better)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10.5,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.frameon": False, "legend.fontsize": 9.5, "lines.linewidth": 2.0, "savefig.facecolor": "white",
    "figure.facecolor": "white",
})


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- data helpers
FILES = {"baselines": RES / "baselines", "audio": RES / "audio_models", "image": RES / "image_models",
         "b4": RES / "b4_zhan", "b5": RES / "b5_cai"}
_rows: dict[str, list[dict]] = {}


def rows(source: str) -> list[dict]:
    if source not in _rows:
        with open(FILES[source] / f"{SPLIT}_per_recording.csv", encoding="utf-8") as f:
            _rows[source] = [r for r in csv.DictReader(f) if r["role"] == "test"]
    return _rows[source]


def per_material(source: str, method: str, metric: str = "lsd_raw") -> dict[str, float]:
    acc = defaultdict(list)
    for r in rows(source):
        if r["method"] == method and r[metric] not in ("", "nan"):
            acc[r["material"]].append(float(r[metric]))
    return {m: float(np.mean(v)) for m, v in acc.items()}


def boot_ci(values, n_boot: int = 10000, seed: int = 0) -> tuple[float, float]:
    v = np.asarray(values, float)
    b = v[np.random.default_rng(seed).integers(0, len(v), (n_boot, len(v)))].mean(axis=1)
    return tuple(np.percentile(b, [2.5, 97.5]))


def names() -> dict[str, str]:
    with open(ROOT / "meta" / "lmt184_recordings.csv", encoding="utf-8") as f:
        return {r["material"]: r["name_en"] for r in csv.DictReader(f)}


TABLE = json.loads((RES / "main_table.json").read_text(encoding="utf-8"))
REF = TABLE["references"]
SEL = json.loads((RES / "baselines" / "summary.json").read_text(encoding="utf-8"))["selected_variants"]

# (label, source, method, colour)
METHODS = [
    ("B0 rule-based", "baselines", SEL["B0"], BASE),
    ("B1 global mean", "baselines", SEL["B1-global-mean"], BASE),
    ("B2-A audio retrieval", "baselines", SEL["B2-A"], BASE),
    ("B2-I image retrieval", "baselines", SEL["B2-I"], BASE),
    ("B2-AI audio+image retrieval", "baselines", SEL["B2-AI"], BASE),
    ("B3 neighbour average", "baselines", SEL["B3"], BASE),
    ("B4 Zhan 2024 (audio)", "b4", "B4-zhan", PRIOR),
    ("B5 Cai 2021 (image)", "b5", "B5-cai", PRIOR),
    ("Ours: image (I1)", "image", "I1-cnn-image", OURS),
    ("Ours: audio (M2)", "audio", "M2-cnn-segments-paired", OURS),
    ("Ours: audio+image (AI1)", "image", "AI1-cnn-audio+image", OURS),
]


def ref_line(ax, x, label, y_text, vertical=True, color=INK2, side="left"):
    if vertical:
        ax.axvline(x, color=color, lw=1.2, ls=(0, (4, 3)), zorder=1)
        dx = 0.012 * (ax.get_xlim()[1] - ax.get_xlim()[0]) * (1 if side == "left" else -1)
        ax.text(x + dx, y_text, label, color=color, fontsize=8.5, ha=side, va="bottom")
    else:
        ax.axhline(x, color=color, lw=1.2, ls=(0, (4, 3)), zorder=1)
        ax.text(y_text, x, label, color=color, fontsize=8.5, ha="left", va="bottom")


# ---------------------------------------------------------------- Fig. 1: pipeline
def fig1_pipeline():
    fig, ax = plt.subplots(figsize=(12.5, 4.2))
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    def box(x, y, w, h, title, sub, color, fill):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=fill, ec=color, lw=1.6))
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=9.6, color=INK, weight="bold")
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=8.3, color=INK2, linespacing=1.3)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=13, lw=1.4, color=INK2))

    y, h, w = 2.35, 1.15, 1.85
    xs = [0.05, 2.15, 4.25, 6.35, 8.45, 10.55]
    blue_fill, grey_fill = "#e8f1fc", "#f4f4f4"
    box(xs[0], y, w, h, "Contact sound", "finger sliding\n1 s, 44.1 kHz", AXIS, grey_fill)
    box(xs[1], y, w, h, "Log-mel spectrogram", "16 kHz, 64 bands\n10 ms frames (64 x 101)", AXIS, grey_fill)
    box(xs[2], y, w, h, "Audio CNN (M2)", "0.22 M params per net\n5-net ensemble", OURS, blue_fill)
    box(xs[3], y, w, h, "Vibration spectrum", "84 values, dB\n20-1000 Hz", OURS, blue_fill)
    box(xs[4], y, w, h, "Shaped noise", "white noise filtered\nto the spectrum, 3 kHz", AXIS, grey_fill)
    box(xs[5], y, 1.45, h, "Actuator", "felt by the finger\n(experiment)", AXIS, grey_fill)
    for a, b in zip(xs[:-1], xs[1:]):
        arrow(a + w + 0.02, y + h / 2, b - 0.02, y + h / 2)

    # image branch
    yb = 0.45
    box(xs[1], yb, w, 1.0, "Surface photo", "350 crops per material", AXIS, grey_fill)
    box(xs[2], yb, w, 1.0, "DINOv2-S (frozen)", "+ small trained branch", OURS, blue_fill)
    arrow(xs[1] + w + 0.02, yb + 0.5, xs[2] - 0.02, yb + 0.5)
    xa = xs[3] + w / 2
    ax.plot([xs[2] + w + 0.02, xa], [yb + 0.5, yb + 0.5], color=INK2, lw=1.4)
    arrow(xa, yb + 0.5, xa, y - 0.02)
    ax.text(xa + 0.1, 1.55, "image term added\nat the output (AI1)", fontsize=8.3, color=OURS, ha="left",
            va="bottom")

    # scoring
    ax.add_patch(FancyBboxPatch((xs[4], 0.45), 3.95, 1.0, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="white", ec=INK2, lw=1.2, ls=(0, (4, 3))))
    ax.text(xs[4] + 3.95 / 2, 1.08, "Scoring: LSD vs the real vibration", ha="center", fontsize=10,
            weight="bold", color=INK)
    ax.text(xs[4] + 3.95 / 2, 0.72, "Welch PSD of the played waveform, 20-1000 Hz;\nunseen materials only",
            ha="center", fontsize=8.3, color=INK2)
    arrow(xs[4] + w / 2, y - 0.02, xs[4] + w / 2, 1.47)
    ax.set_title("Fig. 1  Our pipeline: from the contact sound (and a photo) to a playable vibration", pad=4)
    save(fig, "fig01_pipeline")


# ---------------------------------------------------------------- Fig. 2: main results
def fig2_main():
    stats = []
    for label, src, meth, col in METHODS:
        out = {}
        for metric in ("lsd_raw", "lsd_shape"):
            v = np.array(list(per_material(src, meth, metric).values()))
            out[metric] = (v.mean(), *boot_ci(v))
        stats.append((label, col, out))
    stats.sort(key=lambda s: -s[2]["lsd_raw"][0])          # best at the top
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True, gridspec_kw=dict(wspace=0.08))
    limits = {"lsd_raw": (0, 10.6), "lsd_shape": (0, 4.9)}
    refs = {"lsd_raw": ("floor_raw", "ceiling_raw", "oracle_raw"), "lsd_shape": ("floor_shape", "ceiling_shape",
                                                                                "oracle_shape")}
    titles = {"lsd_raw": "Raw LSD (level + shape), dB", "lsd_shape": "Shape LSD (level removed), dB"}
    ypos = np.arange(len(stats))
    for ax, metric in zip(axes, ("lsd_raw", "lsd_shape")):
        lo, hi = limits[metric]
        for i, (label, col, s) in enumerate(stats):
            m, a, b = s[metric]
            shown = min(m, hi * 0.96)
            ax.barh(i, shown, height=0.62, color=col, zorder=2)
            if m > hi:
                ax.text(shown - 0.1, i, f"{m:.1f}  (off scale)", va="center", ha="right", fontsize=8.5,
                        color="white", weight="bold", zorder=3)
            else:
                ax.errorbar(m, i, xerr=[[m - a], [b - m]], fmt="none", ecolor=INK, elinewidth=1.1, capsize=2.5,
                            zorder=3)
                ax.text(b + hi * 0.012, i, f"{m:.2f}", va="center", fontsize=8.8, color=INK, zorder=4,
                        bbox=dict(fc="white", ec="none", pad=0.4))
        ax.set_xlim(lo, hi)
        f, c, o = (REF[k] for k in refs[metric])
        top = len(stats) - 0.4
        ref_line(ax, f, f"floor\n{f:.2f}", top)
        ref_line(ax, c, f"ceiling\n{c:.2f}", top)
        ref_line(ax, o, f"oracle\n{o:.2f}", top, color="#9c9c9c", side="right")
        ax.set_ylim(-0.6, len(stats) + 0.9)
        ax.set_xlabel(titles[metric] + "  (lower is better)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels([s[0] for s in stats], color=INK)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (OURS, PRIOR, BASE)]
    fig.legend(handles, ["Ours", "Prior work (re-implemented on our split)", "Simple baselines"],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Fig. 2  Main result on materials the models never saw (184 materials, 5 folds; "
                 "error bars = 95 % CI over materials)", x=0.01, ha="left", fontsize=12, weight="bold", color=INK)
    save(fig, "fig02_main_results")


# ---------------------------------------------------------------- Fig. 3: example spectra
def fig3_examples():
    p = Path(__file__).parent / "out" / "fold0_spectra.npz"
    if not p.exists():
        print("skip fig03 (run example_predictions.py first)")
        return
    d = np.load(p, allow_pickle=True)
    sys.path.insert(0, str(ROOT / "src"))
    from haptics.synthesis import metric_freqs
    f = metric_freqs()
    nm = names()
    picks = [("C5_S1_M09", "a good case"), ("C6_S2_M07", "a typical case"),
             ("C1_S2_M01", "a case where Zhan does better"), ("C1_S2_M63", "a failure")]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.4), sharex=True, gridspec_kw=dict(hspace=0.42, wspace=0.18))
    series = [("real", "Real recording", REAL, "-", 2.2), ("M2", "Ours (M2)", OURS, "-", 2.0),
              ("B4", "Zhan 2024 (B4)", PRIOR, "-", 1.8), ("B1", "Global mean (B1)", BASE, (0, (4, 3)), 1.6)]
    for ax, (mat, tag) in zip(axes.ravel(), picks):
        k = np.flatnonzero(d["material"] == mat)[0]
        for key, lab, col, ls, lw in series:
            ax.plot(f, d[key][k], color=col, ls=ls, lw=lw, label=lab, zorder=3 if key == "real" else 2)
        lsd = {key: float(np.sqrt(np.mean((d[key][k] - d["real"][k]) ** 2))) for key in ("M2", "B4", "B1")}
        ax.set_xscale("log")
        ax.set_xticks([20, 50, 100, 200, 500, 1000])
        ax.set_xticklabels(["20", "50", "100", "200", "500", "1000"])
        ax.set_title(f"{nm[mat]}: {tag}", fontsize=11, pad=20)
        ax.text(0.0, 1.015, f"LSD on this recording: ours {lsd['M2']:.1f} | Zhan {lsd['B4']:.1f} | global mean "
                f"{lsd['B1']:.1f} dB", transform=ax.transAxes, ha="left", va="bottom", fontsize=8.8, color=INK2)
    for ax in axes[1]:
        ax.set_xlabel("Frequency (Hz)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Vibration power (dB)")
    axes[0, 0].legend(loc="lower left", ncol=2)
    fig.suptitle("Fig. 3  Real vs generated vibration spectra for four unseen materials (fold 0; spectra of the "
                 "waveforms as played)", x=0.01, ha="left", fontsize=12, weight="bold", color=INK)
    save(fig, "fig03_example_spectra")


# ---------------------------------------------------------------- Fig. 4: M2 vs B4 per material
def fig4_m2_vs_b4():
    a = per_material("audio", "M2-cnn-segments-paired")
    b = per_material("b4", "B4-zhan")
    mats = sorted(a)
    x, y = np.array([b[m] for m in mats]), np.array([a[m] for m in mats])
    nm = names()
    fig, ax = plt.subplots(figsize=(6.6, 6.2))
    ax.plot([1.3, 25], [1.3, 25], color=AXIS, lw=1.2, zorder=1)
    ax.scatter(x, y, s=34, color=OURS, edgecolor="white", linewidth=1.2, zorder=3, alpha=0.9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    t = [2, 3, 5, 10, 20]
    ax.set_xticks(t)
    ax.set_xticklabels(t)
    ax.set_yticks(t)
    ax.set_yticklabels(t)
    ax.set_xlim(1.3, 25)
    ax.set_ylim(1.3, 25)
    from matplotlib.ticker import NullFormatter
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Zhan 2024 (B4): raw LSD per material (dB)")
    ax.set_ylabel("Ours (M2): raw LSD per material (dB)")
    for m, off in (("C3_S1_M21", (-8, -12)), ("C1_S2_M63", (7, -4)), ("C1_S2_M25", (-8, 6)),
                   ("C5_S1_M01", (7, 2))):
        ax.annotate(nm[m], (b[m], a[m]), xytext=off, textcoords="offset points", fontsize=8.5, color=INK2,
                    ha="left" if off[0] > 0 else "right")
    better = int((y < x).sum())
    r = np.corrcoef(np.log(x), np.log(y))[0, 1]
    ax.text(0.03, 0.97, f"Below the line = ours better: {better} of {len(mats)} materials\n"
                        f"Mean 4.34 vs 4.43 dB, Wilcoxon p_holm = 0.074 (tie)\n"
                        f"Errors correlate strongly (r = {r:.2f}): same hard materials",
            transform=ax.transAxes, va="top", fontsize=9, color=INK)
    ax.set_title("Fig. 4  Ours vs Zhan, material by material (unseen test)")
    save(fig, "fig04_m2_vs_zhan")


# ---------------------------------------------------------------- Fig. 5: level is the remaining error
def fig5_level():
    sys.path.insert(0, str(ROOT / "src"))
    from haptics.baselines import band_level_db
    from haptics.config import load_config
    from haptics.data.lmt184 import load_cache
    cfg = load_config()
    data = load_cache(cfg.cache_file)
    real_level = dict(zip(data.rec_id, band_level_db(data.accel)))

    def levels(source, method):
        acc_r, acc_p = defaultdict(list), defaultdict(list)
        for r in rows(source):
            if r["method"] == method:
                lr = real_level[r["rec_id"]]
                acc_r[r["material"]].append(lr)
                acc_p[r["material"]].append(lr + float(r["rms_err_db_signed"]))
        mats = sorted(acc_r)
        levels.mats = mats
        return np.array([np.mean(acc_r[m]) for m in mats]), np.array([np.mean(acc_p[m]) for m in mats])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), gridspec_kw=dict(wspace=0.62))
    ax = axes[0]
    rb, pb = levels("baselines", SEL["B1-global-mean"])
    rm, pm = levels("audio", "M2-cnn-segments-paired")
    lo, hi = min(rb.min(), rm.min(), pm.min()) - 3, max(rb.max(), rm.max(), pm.max()) + 3
    ax.plot([lo, hi], [lo, hi], color=AXIS, lw=1.2, zorder=1)
    ax.scatter(rb, pb, s=22, color=BASE, edgecolor="white", linewidth=0.8, label="Global mean (B1)", zorder=2)
    ax.scatter(rm, pm, s=30, color=OURS, edgecolor="white", linewidth=1.0, label="Ours (M2)", zorder=3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Real vibration level (dB, 20-1000 Hz)")
    ax.set_ylabel("Generated vibration level (dB)")
    r = np.corrcoef(rm, pm)[0, 1]
    nm = names()
    for m, off in (("C3_S1_M21", (-8, 0)), ("C6_S4_M01", (-8, 0)), ("C5_S1_M01", (8, 0))):
        i = levels.mats.index(m)
        ax.annotate(nm[m].lower(), (rm[i], pm[i]), xytext=off, textcoords="offset points", fontsize=8.5,
                    color=INK2, ha="right" if off[0] < 0 else "left", va="center")
    ax.legend(loc="upper left")
    ax.text(0.97, 0.04, f"Ours: r = {r:.2f}, mean |error| 3.30 dB\nGlobal mean: one level for all, 6.20 dB",
            transform=ax.transAxes, ha="right", fontsize=9, color=INK)
    ax.set_title("(a) Level per material: real vs generated", fontsize=11)

    ax = axes[1]
    labels, lev, shp = [], [], []
    for label, src, meth, _ in METHODS:
        if label.startswith(("B0", "B2-I", "B2-AI")):
            continue
        labels.append(label.split(" (")[0] if not label.startswith("Ours") else label)
        lev.append(np.mean(list(per_material(src, meth, "rms_err_db").values())))
        shp.append(np.mean(list(per_material(src, meth, "lsd_shape").values())))
    order = np.argsort(lev)[::-1]
    yy = np.arange(len(order))
    ax.barh(yy - 0.19, [lev[i] for i in order], height=0.36, color="#4a4a4a", label="Level error (dB)")
    ax.barh(yy + 0.19, [shp[i] for i in order], height=0.36, color="#c2c2c2", label="Shape LSD (dB)")
    ax.set_yticks(yy)
    ax.set_yticklabels([labels[i] for i in order], color=INK)
    ax.grid(axis="y", visible=False)
    ax.axvline(REF["ceiling_shape"], color=INK2, lw=1.2, ls=(0, (4, 3)))
    ax.text(REF["ceiling_shape"] + 0.08, len(order) - 0.45, "shape ceiling 2.60", fontsize=8.5, color=INK2)
    ax.set_xlabel("dB (lower is better)")
    ax.legend(loc="upper right")
    ax.set_title("(b) Level error is now larger than the shape error", fontsize=11)
    fig.suptitle("Fig. 5  What is left to fix: how strongly a new material vibrates", x=0.01, ha="left",
                 fontsize=12, weight="bold", color=INK)
    save(fig, "fig05_level_error")


# ---------------------------------------------------------------- Fig. 6: modality ablation
def fig6_modalities():
    def mean(src, meth):
        return np.mean(list(per_material(src, meth).values()))
    groups = ["No input", "Image only", "Audio only", "Audio + image"]
    bars = {  # group -> list of (label, value, colour)
        "No input": [("Global mean", mean("baselines", SEL["B1-global-mean"]), BASE)],
        "Image only": [("Retrieval", mean("baselines", SEL["B2-I"]), BASE),
                       ("Cai 2021", mean("b5", "B5-cai"), PRIOR), ("Ours", mean("image", "I1-cnn-image"), OURS)],
        "Audio only": [("Retrieval", mean("baselines", SEL["B2-A"]), BASE),
                       ("Zhan 2024", mean("b4", "B4-zhan"), PRIOR),
                       ("Ours", mean("audio", "M2-cnn-segments-paired"), OURS)],
        "Audio + image": [("Retrieval", mean("baselines", SEL["B2-AI"]), BASE),
                          ("Ours", mean("image", "AI1-cnn-audio+image"), OURS)],
    }
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    x0, ticks, w = 0.0, [], 0.62
    for g in groups:
        n = len(bars[g])
        xs = x0 + np.arange(n) * (w + 0.08)
        for xi, (lab, v, col) in zip(xs, bars[g]):
            ax.bar(xi, v, width=w, color=col, zorder=2)
            ax.text(xi, v + 0.12, f"{v:.2f}", ha="center", fontsize=9, color=INK)
            ax.text(xi, 0.15, lab, ha="center", va="bottom", fontsize=8.2, color="white", rotation=90,
                    weight="bold")
        ticks.append(xs.mean())
        x0 = xs[-1] + w + 0.75
    ax.set_xticks(ticks)
    ax.set_xticklabels(groups, color=INK, fontsize=10.5)
    ax.grid(axis="x", visible=False)
    xend = x0 - 0.75
    for k, lab in (("floor_raw", "floor\n(wrong material)"), ("ceiling_raw", "ceiling\n(another real\nrecording)")):
        ax.plot([-0.6, xend + 0.05], [REF[k], REF[k]], color=INK2, lw=1.2, ls=(0, (4, 3)), zorder=1)
        ax.text(xend + 0.15, REF[k], f"{lab}\n{REF[k]:.2f}", ha="left", va="center", fontsize=8.5, color=INK2)
    ax.set_xlim(-0.6, xend + 1.6)
    ax.set_ylim(0, 10)
    ax.set_ylabel("Raw LSD on unseen materials (dB, lower is better)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (OURS, PRIOR, BASE)]
    ax.legend(handles, ["Ours", "Prior work", "Simple baselines"], loc="upper left", ncol=3)
    ax.set_title("Fig. 6  Modality ablation: what each input is worth on new materials")
    save(fig, "fig06_modality_ablation")


# ---------------------------------------------------------------- Fig. 7: image gain per material
def fig7_image_gain():
    a = per_material("image", "AI1-cnn-audio+image")
    b = per_material("audio", "M2-cnn-segments-paired")
    nm = names()
    mats = sorted(a, key=lambda m: a[m] - b[m])
    d = np.array([a[m] - b[m] for m in mats])
    s3 = json.loads((RES / "image_models" / "summary.json").read_text(encoding="utf-8"))[SPLIT]["s3"]["lsd_raw"]
    fig, ax = plt.subplots(figsize=(11.5, 5.0))
    ax.bar(np.arange(len(d)), d, width=0.82, color=np.where(d < 0, NEG, POS), zorder=2)
    ax.axhline(0, color=AXIS, lw=1)
    ax.grid(axis="x", visible=False)
    ax.set_xlim(-1, len(d))
    ax.set_xticks([])
    ax.set_xlabel(f"The {len(d)} materials, sorted by the change")
    ax.set_ylabel("Raw LSD change, audio+image minus audio (dB)")
    for m in ("C3_S1_M21", "C1_S2_M58", "C1_S2_M25", "C5_S1_M01", "C4_S1_M03", "C2_S3_M13"):
        if m in a:
            i = mats.index(m)
            ax.annotate(nm[m], (i, d[i]), xytext=(8 if d[i] < 0 else -8, 0), textcoords="offset points",
                        ha="left" if d[i] < 0 else "right", va="center", fontsize=8.5, color=INK2)
    better = int((d < 0).sum())
    ax.text(0.5, 0.96, f"Image helps (blue): {better} materials  |  image hurts (red): {len(d) - better}\n"
                       f"Mean change {s3['mean_diff']:+.3f} dB, 95 % CI [{s3['lo']:+.3f}, {s3['hi']:+.3f}]: "
                       "small, driven by a few big rescues", transform=ax.transAxes, ha="center", va="top",
            fontsize=9.5, color=INK)
    ax.set_title("Fig. 7  What the photo adds, material by material (S3, unseen test)")
    save(fig, "fig07_image_gain_per_material")


# ---------------------------------------------------------------- Fig. 8: model size vs error
def fig8_model_size():
    sys.path.insert(0, str(ROOT / "src"))
    import torch
    from haptics.models.audio_net import AudioNet

    def n_params(width):
        net = AudioNet(width=width, dropout=0.3, prior_db=torch.zeros(84))
        return sum(p.numel() for p in net.parameters())
    trials = []
    for line in open(RES / "audio_models" / "tuning_log.jsonl", encoding="utf-8"):
        r = json.loads(line)
        p = r.get("params") or {}
        if r["method"].startswith("M2") and p.get("dropout") == 0.3 and p.get("lr") == 0.002 \
                and p.get("weight_decay") == 0.01 and not p.get("global_level"):
            k = (p["width"], p.get("n_ensemble") or 1)
            trials.append((k, r["val_lsd_raw"]))
    best = {}
    for k, v in trials:
        best[k] = v                                     # last logged run of each setting
    feat = np.load(ROOT / "cache" / "features" / "logmel_stats.npy", mmap_mode="r").shape[1]
    zhan_val = [json.loads(l) for l in open(RES / "post_hoc" / "tuning_log.jsonl", encoding="utf-8")]
    zhan_val = [r["val_lsd_raw"] for r in zhan_val if r["method"] == "B4-zhan"][0]
    ridge_val = [json.loads(l) for l in open(RES / "audio_models" / "tuning_log.jsonl", encoding="utf-8")]
    ridge_val = [r["val_lsd_raw"] for r in ridge_val if r["method"].startswith("M0")][-1]
    pts = [((feat + 1) * 84, ridge_val, "Linear (ridge)", BASE)]
    for (w, e), v in sorted(best.items()):
        lab = f"CNN width {w}" + (f" x{e} ensemble" if e > 1 else "") + (" = M2 (frozen)" if (w, e) == (32, 5) else "")
        pts.append((n_params(w) * e, v, lab, OURS))
    pts.append((16.7e6, zhan_val, "Zhan 2024 U-Net", PRIOR))
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    for x, y, lab, col in pts:
        ax.scatter(x, y, s=80, color=col, edgecolor="white", linewidth=1.5, zorder=3)
        off, ha = ((9, -16), "left") if "width 64" in lab else (((-9, -16), "right") if "M2" in lab else ((9, 6), "left"))
        ax.annotate(lab, (x, y), xytext=off, textcoords="offset points", fontsize=9, color=INK, ha=ha)
    ax.set_xscale("log")
    ax.set_xlabel("Trainable parameters (log scale)")
    ax.set_ylabel("Validation raw LSD (dB, lower is better)")
    ax.set_ylim(3.85, 4.7)
    ax.set_xlim(4e3, 6e7)
    ax.set_title("Fig. 8  Bigger models do not help: the data, not the model size, is the limit")
    ax.text(0.99, 0.03, "Validation folds only (unseen materials). Ensembles count all five nets.",
            transform=ax.transAxes, ha="right", fontsize=8.5, color=INK2)
    save(fig, "fig08_model_size")


# ---------------------------------------------------------------- Fig. 9: per class
def fig9_classes():
    classes = {"1": "Wood", "2": "Biodegradable", "3": "Polymers", "4": "Ceramics", "5": "Glasses", "6": "Stones",
               "7": "Metals", "8": "Composites"}
    cls_of = {}
    with open(ROOT / "meta" / "lmt184_recordings.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cls_of[r["material"]] = r["cls"]
    series = [("Global mean (B1)", "baselines", SEL["B1-global-mean"], BASE, "s"),
              ("Zhan 2024 (B4)", "b4", "B4-zhan", PRIOR, "D"),
              ("Ours (M2)", "audio", "M2-cnn-segments-paired", OURS, "o")]
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    keys = sorted(classes)
    for j, (lab, src, meth, col, mk) in enumerate(series):
        pm = per_material(src, meth)
        for i, c in enumerate(keys):
            v = [x for m, x in pm.items() if cls_of[m] == c]
            ax.scatter(np.mean(v), i + (j - 1) * 0.18, s=70, marker=mk, color=col, edgecolor="white",
                       linewidth=1.2, zorder=3, label=lab if i == 0 else None)
    n = defaultdict(int)
    for m, c in cls_of.items():
        n[c] += 0
    pm = per_material("audio", "M2-cnn-segments-paired")
    for m in pm:
        n[cls_of[m]] += 1
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([f"{classes[c]}  (n = {n[c]})" for c in keys], color=INK)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Raw LSD, mean over the class's materials (dB, lower is better)\n"
                  "Classes with n = 4 are too small to compare reliably.")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title("Fig. 9  Results by material class (unseen test)")
    save(fig, "fig09_by_class")


# ---------------------------------------------------------------- Fig. 10: temporal envelope (P5)
def fig10_envelope():
    sys.path.insert(0, str(ROOT / "src"))
    from haptics.config import load_config
    from haptics.context import load_context
    from haptics.dsp import highpass_accel, sound_to_accel_rate
    from haptics.synthesis import shaped_noise
    from haptics.temporal import HOP, _detrend, frame_db, modulate, overlap
    cfg = load_config()
    ctx = load_context(cfg)
    t = ctx.table
    A = highpass_accel(ctx.data.accel)
    S = sound_to_accel_rate(ctx.data.sound)
    beta = float(np.mean([b["match_sd"] for b in json.loads(
        (ROOT / "analysis" / "step3_posthoc" / "out" / "envelope_modulation.json").read_text())["betas"]]))
    rep = np.flatnonzero(t["vib_is_rep"] == 1)
    noise = shaped_noise(ctx.accel_db[rep], ctx.seeds(rep))
    sd_real = np.array([_detrend(frame_db(A[k])).std() for k in rep])
    sd_noise = np.array([_detrend(frame_db(highpass_accel(x))).std() for x in noise])

    # example: an aligned recording whose real/sound envelope correlation is near the 75th percentile
    cand = [i for i, k in enumerate(rep) if t["align_coupled"][k] == 1]
    corr = []
    for i in cand:
        k = rep[i]
        j0, j1, kk = overlap(len(A[k]), float(t["align_lag_ms"][k]))
        corr.append(np.corrcoef(_detrend(frame_db(A[k][j0:j1])), _detrend(frame_db(S[k][j0 + kk:j1 + kk])))[0, 1])
    corr = np.array(corr)
    i = cand[int(np.argmin(np.abs(corr - np.percentile(corr, 75))))]
    k = rep[i]
    lag = float(t["align_lag_ms"][k])
    j0, j1, _ = overlap(len(A[k]), lag)
    mod = modulate(noise[i], S[k], lag, beta)
    env = {lab: _detrend(frame_db(highpass_accel(x)[j0:j1] if lab != "real" else A[k][j0:j1]))
           for lab, x in (("real", None), ("noise", noise[i]), ("mod", mod))}
    tt = (j0 + np.arange(len(env["real"])) * HOP) / 3000.0

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw=dict(width_ratios=[1.6, 1], wspace=0.22))
    ax = axes[0]
    ax.plot(tt, env["real"], color=REAL, lw=2.0, label="Real vibration")
    ax.plot(tt, env["noise"], color=BASE, lw=1.6, label="What we play now (steady shaped noise)")
    ax.plot(tt, env["mod"], color=OURS, lw=1.8, label="Modulated by the sound envelope (P5)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Strength over time (dB, trend removed)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8.8)
    name = names()[t["material"][k]]
    ax.set_title(f"(a) Example: {name} (same spectrum, only the timing differs)", fontsize=11)
    ax = axes[1]
    bins = np.linspace(0, 6, 31)
    ax.hist(sd_noise, bins=bins, color=BASE, alpha=0.85, label=f"Shaped noise (median {np.median(sd_noise):.2f})")
    ax.hist(sd_real, bins=bins, color=REAL, alpha=0.55, label=f"Real sliding (median {np.median(sd_real):.2f})")
    ax.set_xlabel("Fluctuation of strength: envelope SD (dB)")
    ax.set_ylabel("Number of recordings")
    ax.legend(loc="upper right", fontsize=8.8)
    ax.set_title(f"(b) Real fluctuates more in {100 * np.mean(sd_real > sd_noise):.0f} % of {len(rep)} recordings",
                 fontsize=11)
    fig.suptitle("Fig. 10  What LSD cannot see: real sliding rises and falls in strength, our steady noise does not",
                 x=0.01, ha="left", fontsize=12, weight="bold", color=INK)
    save(fig, "fig10_temporal_envelope")


FIGS = {"1": fig1_pipeline, "2": fig2_main, "3": fig3_examples, "4": fig4_m2_vs_b4, "5": fig5_level,
        "6": fig6_modalities, "7": fig7_image_gain, "8": fig8_model_size, "9": fig9_classes, "10": fig10_envelope}

if __name__ == "__main__":
    for key in (sys.argv[1:] or FIGS):
        FIGS[key]()
