"""Demo figures (PNG, sized for a phone screen: large type, one message per figure)."""
from __future__ import annotations

import os
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

INK = "#1d1d1f"
BG = "#f4f2ee"
ACCENT = "#d9480f"
BLUE = "#3f5f8f"
GREEN = "#4f7a5a"
GREY = (0.11, 0.11, 0.12, 0.45)


def _style():
    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
        "axes.edgecolor": (0.11, 0.11, 0.12, 0.5), "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": (0.11, 0.11, 0.12, 0.75), "ytick.color": (0.11, 0.11, 0.12, 0.75),
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": (0.11, 0.11, 0.12, 0.08), "font.size": 14, "axes.titlesize": 16,
        "axes.titleweight": "bold", "axes.labelsize": 14, "legend.fontsize": 12, "legend.frameon": False,
        "lines.linewidth": 2.4, "xtick.labelsize": 12, "ytick.labelsize": 12,
    })


def _save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, name)
    fig.savefig(p, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return p


def plot_error_catastrophe(out_dir, f0=10.0, L=100):
    from . import quasispecies as qs
    _style()
    mus = np.linspace(1e-4, 0.04, 400)
    closed = np.array([qs.single_peak_steady_state(f0, m, L) for m in mus])
    land = qs.Landscape.single_peak(f0, L)
    mus_c = np.linspace(1e-4, 0.04, 90)
    back = np.array([qs.steady_state(land, m)["master_freq"] for m in mus_c])
    mu_c = qs.single_peak_threshold(f0, L)
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    ax.fill_between(mus, 0, closed, color=BLUE, alpha=0.12, lw=0)
    ax.plot(mus, closed, color=BLUE, label="no back-mutation (closed form)")
    ax.plot(mus_c, back, color=INK, lw=1.6, ls="--", label="with back-mutation (exact classes;\n overlaps the closed form)")
    ax.axvline(mu_c, color=ACCENT, lw=2)
    ax.annotate(f"error threshold\nμc = {mu_c:.4f}\n(≈ ln f0 / L = {np.log(f0) / L:.4f})",
                xy=(mu_c, 0.55), xytext=(mu_c + 0.0022, 0.55), color=ACCENT, fontsize=13, va="center")
    m0 = 0.01
    x0 = qs.single_peak_steady_state(f0, m0, L)
    ax.plot([m0], [x0], "o", color=BLUE, ms=8)
    ax.annotate(f"μ = 0.01: x0* = {x0:.3f}", xy=(m0, x0), xytext=(m0 + 0.0012, x0 + 0.03), fontsize=12, color=BLUE)
    ax.set_xlim(0, 0.04)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("mutation rate per site, μ")
    ax.set_ylabel("master-sequence frequency")
    ax.set_title(f"Error catastrophe (f0 = {f0:g}, L = {L})", loc="left")
    ax.legend(loc="upper right")
    return _save(fig, out_dir, "error_catastrophe.png")


GS_CMAP = LinearSegmentedColormap.from_list("gs", ["#f4efe6", "#e9c46a", "#d9480f", "#5a1a0a", "#1d1d1f"])


def plot_gray_scott(out_dir, n=256, steps=25000):
    from . import patterns as pt
    _style()
    names = ["coral", "spots"]
    F = [pt.PEARSON[k][0] for k in names]
    K = [pt.PEARSON[k][1] for k in names]
    u, v, snaps = pt.gray_scott(F, K, n=n, steps=steps, snapshots=10, dtype=np.float32, seed=1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.6))
    labels = []
    for i, (ax, nm) in enumerate(zip(axes, names)):
        c = pt.classify_pattern(v[i], snaps[-2][i])
        labels.append(c["label"])
        ax.imshow(v[i], cmap=GS_CMAP, interpolation="bilinear", vmin=0, vmax=max(0.35, float(v[i].max())))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"{nm}: F={F[i]}, k={K[i]}", fontsize=14, loc="left")
        ax.text(0.02, 0.03, f"classified: {c['label']}" + (" (moving)" if c.get("dynamic") else ""),
                transform=ax.transAxes, fontsize=12, color=INK,
                bbox=dict(boxstyle="round,pad=0.3", fc=BG, ec="none", alpha=0.85))
    fig.suptitle(f"Gray–Scott patterns from one seeded square ({steps:,} steps)", x=0.02, ha="left",
                 fontsize=16, fontweight="bold")
    fig.tight_layout()
    return _save(fig, out_dir, "gray_scott.png"), labels


def plot_raf_probability(out_dir, ns=(6, 8, 10, 12), fs=None, samples=50, seed=0):
    from . import raf
    _style()
    fs = np.round(np.arange(0.25, 3.01, 0.125), 3) if fs is None else np.asarray(fs)
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    ax.axvspan(1, 2, color=GREEN, alpha=0.10, lw=0)
    ax.text(1.55, 0.32, "1–2\nreactions\ncatalysed\nper\nmolecule", ha="left", va="center", fontsize=12, color=GREEN)
    cols = ["#b8c3d6", "#7d93b8", BLUE, ACCENT]
    curves = {}
    for c, n in zip(cols, ns):
        pr = raf.raf_probability(fs, n=n, samples=samples, seed=seed)
        curves[n] = pr
        ax.plot(fs, pr, "o-", color=c, ms=5, label=f"max length n = {n}")
    ax.axhline(0.5, color=GREY, lw=1, ls=":")
    ax.set_xlabel("level of catalysis f (reactions catalysed per molecule)")
    ax.set_ylabel("probability a RAF exists")
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlim(fs.min() - 0.05, fs.max() + 0.05)
    ax.set_title("Autocatalytic sets appear abruptly", loc="left")
    ax.legend(loc="center right")
    return _save(fig, out_dir, "raf_probability.png"), {"f": fs, **{f"n{n}": v for n, v in curves.items()}}


def plot_gs_regimes(out_dir, nF=13, nk=11, n=64, steps=8000):
    from . import patterns as pt
    _style()
    Fs = np.linspace(0.01, 0.08, nF)
    ks = np.linspace(0.045, 0.07, nk)
    res = pt.gs_sweep(Fs, ks, n=n, steps=steps)
    cats = ["trivial", "uniform", "single", "spots", "holes", "stripes"]
    colors = {"trivial": "#e7e3dc", "uniform": "#c9c2b6", "single": "#a7b4c9", "spots": ACCENT,
              "holes": BLUE, "stripes": "#5a1a0a"}
    fig, ax = plt.subplots(figsize=(7.2, 7.4))
    lab = res["label"]
    for c in cats:
        for dyn in (False, True):
            m = np.vectorize(lambda s: s.rstrip("*") == c and s.endswith("*") == dyn)(lab)
            if m.any():
                ax.scatter(res["k"][m], res["F"][m], s=150, marker="o" if not dyn else "D",
                           color=colors[c], edgecolor=INK if dyn else "none", lw=0.8,
                           label={"trivial": "trivial (u=1, v=0)", "uniform": "uniform, non-trivial"}.get(c, c)
                           + (" (moving)" if dyn else ""))
    kk = np.linspace(0.045, 0.07, 200)
    Fsn = np.linspace(0.0005, 0.0625, 400)
    ax.plot([pt.gs_saddle_node_k(f) for f in Fsn], Fsn, color=INK, lw=1.4, label="saddle-node F = 4(F+k)²")
    for nm, (F, k) in pt.PEARSON.items():
        if nm in ("coral", "spots"):
            ax.plot(k, F, "*", ms=16, color="#ffd43b", mec=INK)
            ax.annotate(nm, (k, F), xytext=(5, 5), textcoords="offset points", fontsize=12)
    ax.set_xlim(0.0435, 0.0715)
    ax.set_ylim(0.005, 0.085)
    ax.set_xlabel("kill rate k")
    ax.set_ylabel("feed rate F")
    ax.set_title("Gray–Scott regime map", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.13), fontsize=11, ncol=2, handletextpad=0.3,
              columnspacing=1.0)
    return _save(fig, out_dir, "gray_scott_regimes.png")


def demo(out_dir="/workspace/work/ool/demo", quick=False):
    t0 = time.perf_counter()
    paths = {}
    paths["error_catastrophe"] = plot_error_catastrophe(out_dir)
    p, labels = plot_gray_scott(out_dir, n=128 if quick else 256, steps=8000 if quick else 25000)
    paths["gray_scott"] = p
    p, data = plot_raf_probability(out_dir, ns=(6, 8) if quick else (6, 8, 10, 12), samples=10 if quick else 30)
    paths["raf_probability"] = p
    paths["gray_scott_regimes"] = plot_gs_regimes(out_dir, nF=8 if quick else 13, nk=6 if quick else 11,
                                                   steps=5000 if quick else 8000)
    return {"paths": paths, "gray_scott_labels": labels, "raf_curves": {k: np.asarray(v).tolist() for k, v in data.items()},
            "seconds": round(time.perf_counter() - t0, 1)}
