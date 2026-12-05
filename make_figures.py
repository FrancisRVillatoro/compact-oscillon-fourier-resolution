"""Figures of the manuscript, written as separate single-panel vector PDFs.

Run from the directory that contains this file with

    python make_figures.py

The panels are written to the subdirectory figures, which git ignores.  The
optional arguments --data and --out change the directory that holds the
calculation folders and the directory that receives the PDF files.

Eleven panels are drawn from the tabulated results and from closed formulae.
Four panels (snapshots, initial velocity, tip detail and tip signal) evaluate
the exact field of oscilones.py and the temporal Fourier coefficients of
medicion.py at a few hundred points.  Three panels of the figure on constant
proper acceleration evaluate the edge traces of hiperbola.py on a sweep of the
resolution parameter.  The whole script runs in a few seconds.
"""
import argparse
import csv
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

logging.getLogger("fontTools").setLevel(logging.ERROR)

HERE = Path(__file__).resolve().parent
H = 0.5
L = 1 / 6
BETA3 = 27 / 16

# Colour identifies the boundary family in every figure.  The three hues pass
# the colour-vision checks pairwise; the straight edge, used as a reference,
# is drawn in neutral grey.  Marker shape and line style repeat the encoding.
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#666666"
INK, GRID, AXIS = "#191919", "#e7e7e7", "#8c8c8c"
FAMILY = {
    "A": dict(color=BLUE, marker="o", ls="-", name="A"),
    "B": dict(color=ORANGE, marker="s", ls="-", name="B"),
    "H": dict(color=AQUA, marker="^", ls="-", name="hyperbolic"),
    "R": dict(color=GREY, marker="D", ls="-", name="straight"),
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
    "font.size": 9.5,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": AXIS,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.45,
    "ytick.minor.width": 0.45,
    "lines.linewidth": 1.6,
    "lines.markersize": 5.2,
    "lines.markeredgewidth": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

SIZE = (3.45, 2.75)
BOX = [0.185, 0.165, 0.785, 0.80]


def panel(grid="both"):
    fig = plt.figure(figsize=SIZE)
    ax = fig.add_axes(BOX)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(which="major", length=3)
    ax.tick_params(which="minor", length=1.6)
    if grid:
        ax.grid(axis=grid, which="major", lw=0.45, color=GRID)
    ax.set_axisbelow(True)
    return fig, ax


def save(fig, out, name):
    fig.savefig(out / name, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def read(data, name):
    with (data / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def marks(ax, x, y, key, filled=True, line=True, **extra):
    style = FAMILY[key]
    return ax.plot(x, y, color=style["color"], marker=style["marker"],
                   ls=style["ls"] if line else "none",
                   mfc=style["color"] if filled else "white",
                   mec="white" if filled else style["color"],
                   label=style["name"], **extra)[0]


def label(ax, x, y, text, **kw):
    kw.setdefault("fontsize", 9)
    return ax.text(x, y, text, color=INK, **kw)


# ---------------------------------------------------------------------------
# Figure 1.  One oscillon (boundary A, delta = 0.2) and its truncation, N = 16
# ---------------------------------------------------------------------------
DELTA1, N1 = 0.2, 16


def gap_a(u, delta):
    return delta * u + u * u / 4


def gap_b(u, delta):
    return delta * u + BETA3 * np.maximum(u - L, 0) ** 3


def dwell(gap, cutoff, delta):
    """Root of gap(u) = 1/cutoff on (0, H), or H when the gap never opens that far."""
    if gap(H, delta) <= 1 / cutoff:
        return H
    lo, hi = 0.0, H
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if gap(mid, delta) < 1 / cutoff else (lo, mid)
    return (lo + hi) / 2


def fig1_snapshots(out, mods):
    osc = mods["Oscilon"]("A", DELTA1)
    width = 1 + osc.borde(H)
    x = np.linspace(-0.04, width + 0.04, 1801)
    fig, ax = panel()
    times = [(1 / 16, "1/16"), (1 / 8, "1/8"), (1 / 4, "1/4"),
             (3 / 8, "3/8"), (7 / 16, "7/16")]
    shades = ["#a9cdf5", "#6ea7ea", BLUE, "#1a5fb0", "#0f3a70"]
    for (t, text), shade in zip(times, shades):
        phi = np.where((x >= osc.borde(t)) & (x <= 1 + osc.borde(t)),
                       osc.campo(t, x), 0.0)
        ax.plot(x, phi, color=shade, lw=1.6, label=rf"$t={text}$")
    ax.legend(loc="upper right", frameon=False, handlelength=1.5, borderaxespad=0.0,
              labelspacing=0.25, handletextpad=0.5)
    ax.set(xlim=(-0.05, 1.42), ylim=(0, 0.071), xlabel=r"$x$",
           ylabel=r"field $\phi(t,x)$")
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_yticks([0, 0.02, 0.04, 0.06])
    save(fig, out, "fig1_snapshots.pdf")


def fig1_spacetime(out):
    delta, cutoff = DELTA1, N1
    y = lambda t: (1 - delta - H / 2) * t + t * t / 4
    big_y = y(H)
    tip = H + big_y
    tau = dwell(gap_a, cutoff, delta)
    t = np.linspace(0, H, 400)
    fig, ax = panel(grid=None)
    ax.fill_betweenx(t, y(t), 1 + y(t), color=BLUE, alpha=0.10, lw=0)
    ax.fill_betweenx(t, tip + t, 1 + y(t), color=GREY, alpha=0.30, lw=0)
    ax.plot(y(t), t, color=BLUE, lw=1.8)
    ax.plot(1 + y(t), t, color=BLUE, lw=1.8)
    dash = (0, (4, 2.2))
    ax.plot([tip, 1 + big_y], [0, H], color=INK, lw=0.9, ls=dash)
    ax.plot([tip, big_y], [0, H], color=INK, lw=0.9, ls=dash)
    ax.plot([tip], [0], marker="o", ms=4.2, color=INK, clip_on=False, zorder=5)
    ax.axhline(H, color=AXIS, lw=0.5)
    t0 = H - tau
    arrow = dict(arrowstyle="<->", lw=0.75, color=INK, shrinkA=0, shrinkB=0,
                 mutation_scale=6)
    ax.annotate("", xy=(tip + t0, t0), xytext=(1 + y(t0), t0), arrowprops=arrow)
    ax.annotate(r"$1/N$", xy=(tip + t0 + 0.031, t0 - 0.004), xytext=(1.25, 0.135),
                fontsize=9, color=INK, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", lw=0.5, color=INK, shrinkA=1,
                                shrinkB=1))
    xb = 1 + big_y + 0.075
    ax.annotate("", xy=(xb, t0), xytext=(xb, H), arrowprops=arrow)
    ax.plot([1 + y(t0) + 0.01, xb + 0.02], [t0, t0], color=INK, lw=0.4)
    label(ax, xb + 0.022, (t0 + H) / 2, r"$\tau_N$", ha="left", va="center")
    ax.annotate("", xy=(tip, 0.018), xytext=(1.0, 0.018), arrowprops=arrow)
    label(ax, 0.945, 0.033, r"$D$", ha="center", va="bottom")
    label(ax, tip - 0.035, 0.022, r"$x_*$", ha="right", va="bottom")
    label(ax, 0.80, 0.42, "support", ha="center", va="center", fontsize=9)
    label(ax, 0.40, 0.085, "characteristics", ha="center", va="center", fontsize=8.5)
    ax.set(xlim=(-0.05, 1.55), ylim=(0, 0.535), xlabel=r"$x$", ylabel=r"$t$")
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_yticks([0, 0.25, 0.5], ["0", "1/4", "1/2"])
    save(fig, out, "fig1_spacetime.pdf")


def fig1_velocity(out, mods):
    osc = mods["Oscilon"]("A", DELTA1)
    width = 1 + osc.borde(H)
    x = np.linspace(0, width, 1401)
    a, _ = mods["modos"](osc, N1, x)
    fig, ax = panel()
    ax.plot(x, np.where(x <= 1, osc.psi(x), 0.0), color=BLUE, lw=1.8, label="exact")
    ax.plot(x, a.sum(axis=0), color=INK, lw=1.0, ls=(0, (4, 2)),
            label=rf"$N={N1}$ harmonics")
    ax.legend(loc="upper left", frameon=False, handlelength=2.2, borderaxespad=0.2)
    ax.set(xlim=(0, 1.36), ylim=(-0.04, 0.56), xlabel=r"$x$",
           ylabel=r"initial velocity $\phi_t(0,x)$")
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_yticks([0, 0.25, 0.5], ["0", "1/4", "1/2"])
    save(fig, out, "fig1_velocity.pdf")


def fig1_tip(out, mods):
    osc = mods["Oscilon"]("A", DELTA1)
    tip = osc.qstar
    tau = dwell(gap_a, N1, DELTA1)
    x = np.linspace(tip - 0.13, tip + 0.19, 1201)
    a, _ = mods["modos"](osc, N1, x)
    at, _ = mods["modos"](osc, N1, [tip])
    fig, ax = panel()
    ax.axvspan(tip, tip + 1 / N1, color=GREY, alpha=0.16, lw=0)
    ax.plot(x, np.where(x <= 1, osc.psi(x), 0.0), color=BLUE, lw=1.8)
    ax.plot(x, a.sum(axis=0), color=INK, lw=1.0, ls=(0, (4, 2)))
    arrow = dict(arrowstyle="<->", lw=0.75, color=INK, shrinkA=0, shrinkB=0,
                 mutation_scale=6)
    xw = tip + 1 / N1
    ax.plot([tip, xw + 0.035], [H, H], color=INK, lw=0.4)
    ax.plot([xw, xw + 0.035], [H - tau, H - tau], color=INK, lw=0.4)
    ax.annotate("", xy=(xw + 0.028, H - tau), xytext=(xw + 0.028, H), arrowprops=arrow)
    label(ax, xw + 0.038, H - tau / 2, r"$\tau_N$", ha="left", va="center")
    ax.annotate("", xy=(tip - 0.02, float(at.sum())), xytext=(tip - 0.02, H),
                arrowprops=arrow)
    ax.plot([tip - 0.028, tip], [float(at.sum())] * 2, color=INK, lw=0.4)
    ax.plot([tip - 0.028, tip], [H, H], color=INK, lw=0.4)
    label(ax, tip - 0.036, (H + float(at.sum())) / 2, r"$\mathcal{T}_N$", ha="right",
          va="center")
    label(ax, tip + 0.5 / N1, 0.115, r"$1/N$", ha="center", va="bottom")
    ax.set(xlim=(tip - 0.13, tip + 0.19), ylim=(0.09, 0.535), xlabel=r"$x$",
           ylabel=r"initial velocity $\phi_t(0,x)$")
    ax.set_xticks([tip - 0.1, tip, tip + 0.1],
                  [r"$x_*-0.1$", r"$x_*$", r"$x_*+0.1$"])
    ax.set_yticks([0.1, 0.2, 0.3, 0.4, 0.5])
    save(fig, out, "fig1_tip.pdf")
    return tau, H - float(at.sum())


# ---------------------------------------------------------------------------
# Figure 2.  Matched pair, N = 256 and delta = N^-2
# ---------------------------------------------------------------------------
N2 = 256
DELTA2 = N2 ** -2.0
GAPS = {"A": gap_a, "B": gap_b}


def fig2_gaps(out):
    u = np.geomspace(1e-5, H, 900)
    fig, ax = panel()
    ax.axhline(1 / N2, color=INK, lw=0.7, ls=(0, (4, 2.2)))
    label(ax, 0.008, 1.35 / N2, r"$1/N$", ha="left", va="bottom")
    for key in "AB":
        style = FAMILY[key]
        ax.plot(u, GAPS[key](u, DELTA2), color=style["color"], lw=1.8)
        tau = dwell(GAPS[key], N2, DELTA2)
        ax.plot([tau], [1 / N2], marker=style["marker"], ms=5.6, mfc="white",
                mec=style["color"], mew=1.2, zorder=4, ls="none")
        ax.plot([tau, tau], [2e-7, 1 / N2], color=style["color"], lw=0.7)
    label(ax, 0.060, 2.6e-3, "A", ha="center", va="center", fontsize=10)
    label(ax, 0.215, 2.0e-5, "B", ha="center", va="center", fontsize=10)
    label(ax, 0.125 + 0.008, 4.5e-7, r"$\tau_N^{\rm A}$", ha="left", va="bottom")
    label(ax, dwell(gap_b, N2, DELTA2) + 0.008, 4.5e-7, r"$\tau_N^{\rm B}$",
          ha="left", va="bottom")
    ax.set(yscale="log", xlim=(0, 0.5), ylim=(2e-7, 0.15),
           xlabel=r"time before the half period, $u$", ylabel=r"gap $d(u)$")
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_yticks([1e-6, 1e-4, 1e-2])
    ax.yaxis.set_minor_locator(NullLocator())
    save(fig, out, "fig2_gaps.pdf")


def fig2_profiles(out):
    u = np.r_[0, np.geomspace(1e-9, H, 3000)]
    tip = 1 - gap_a(H, DELTA2)
    fig, ax = panel()
    ax.axvspan(tip, tip + 1 / N2, color=GREY, alpha=0.16, lw=0)
    for key in "AB":
        style = FAMILY[key]
        d = GAPS[key](u, DELTA2)
        xs = np.r_[(tip - (2 * u - d))[::-1], tip + d]
        ps = np.r_[(H - u)[::-1], H - u]
        ax.plot(xs, ps, color=style["color"], lw=1.8, label=style["name"])
        tau = dwell(GAPS[key], N2, DELTA2)
        ax.plot([tip + 1 / N2], [H - tau], marker=style["marker"], ms=5.6,
                mfc="white", mec=style["color"], mew=1.2, zorder=4, ls="none")
    label(ax, tip + 0.0105, 0.325, "A", ha="center", va="center", fontsize=10)
    label(ax, tip + 0.0105, 0.125, "B", ha="center", va="center", fontsize=10)
    label(ax, tip + 0.5 / N2, 0.012, r"$1/N$", ha="center", va="bottom", fontsize=8.5)
    ax.set(xlim=(tip - 0.03, tip + 0.045), ylim=(0, 0.535), xlabel=r"$x$",
           ylabel=r"initial velocity $\psi(x)$")
    ax.set_xticks([tip, tip + 0.02, tip + 0.04],
                  [r"$x_*$", r"$x_*+0.02$", r"$x_*+0.04$"])
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    save(fig, out, "fig2_profiles.pdf")


def fig2_signal(out, mods):
    span = 3 / N2
    t = np.r_[-np.geomspace(1e-9, span, 900)[::-1], 0.0, np.geomspace(1e-9, span, 900)]
    omega = 2 * np.pi * np.arange(1, N2 + 1)
    fig, ax = panel()
    ax.axvspan(-1 / N2, 1 / N2, color=GREY, alpha=0.16, lw=0)
    values = {}
    for key in "AB":
        style = FAMILY[key]
        osc = mods["Oscilon"](key, DELTA2)
        exact = osc.derivadas(t, osc.qstar)[0]
        a, _ = mods["modos"](osc, N2, [osc.qstar])
        approx = np.cos(np.outer(t, omega)) @ a[:, 0]
        ax.plot(t, exact, color=style["color"], lw=1.8)
        ax.plot(t, approx, color=INK, lw=1.0, ls=(0, (4, 2)))
        values[key] = H - float(a.sum())
    handles = [Line2D([], [], color=GREY, lw=1.8, label="exact"),
               Line2D([], [], color=INK, lw=1.0, ls=(0, (4, 2)),
                      label=rf"$N={N2}$ harmonics")]
    ax.legend(handles=handles, loc="lower center", frameon=False, handlelength=2.2,
              borderaxespad=0.1, ncol=1)
    label(ax, -0.0108, 0.432, "A", ha="center", va="center", fontsize=10)
    label(ax, -0.0108, 0.353, "B", ha="center", va="center", fontsize=10)
    ax.set(xlim=(-span, span), ylim=(0.27, 0.52), xlabel=r"$t$",
           ylabel=r"velocity at the tip, $\phi_t(t,x_*)$")
    ax.set_xticks([-2 / N2, -1 / N2, 0, 1 / N2, 2 / N2],
                  [r"$-2/N$", r"$-1/N$", "0", r"$1/N$", r"$2/N$"])
    ax.set_yticks([0.3, 0.35, 0.4, 0.45, 0.5])
    save(fig, out, "fig2_signal.pdf")
    return values


def fig2_tip_error(out, data):
    rows = [r for r in read(data, "pair/trazas.csv") if r["regimen"] == "N^-2"]
    n = np.geomspace(50, 21000, 300)
    fig, ax = panel()
    ax.plot(n, 1 / (np.pi * np.sqrt(n)), color=INK, lw=0.8, ls=(0, (4, 2.2)))
    ax.plot(n, 1 / 12 + 0.194077 * n ** (-1 / 3), color=INK, lw=0.8, ls=(0, (4, 2.2)))
    ax.axhline(1 / 12, color=INK, lw=0.6, ls=(0, (1, 1.6)))
    for key in "AB":
        sel = sorted((r for r in rows if r["borde"] == key), key=lambda r: int(r["N"]))
        marks(ax, [int(r["N"]) for r in sel], [float(r["traza_t"]) for r in sel], key,
              line=False, ms=5.8, zorder=4)
    label(ax, 1500, 0.0115, r"$1/(\pi\sqrt{N})$", ha="left", va="bottom", fontsize=8.5)
    label(ax, 19000, 0.071, r"$1/12$", ha="right", va="top", fontsize=8.5)
    label(ax, 400, 0.128, r"$1/12+0.194\,N^{-1/3}$", ha="left", va="bottom",
          fontsize=8.5)
    ax.legend(loc="lower left", frameon=False, handletextpad=0.2, borderaxespad=0.2,
              ncol=2, columnspacing=1.0)
    ax.set(xscale="log", yscale="log", xlim=(50, 21000), ylim=(0.0018, 0.26),
           xlabel=r"number of harmonics, $N$", ylabel=r"tip error $\mathcal{T}_N$")
    ax.set_xticks([64, 256, 1024, 4096, 16384], ["64", "256", "1024", "4096", "16384"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks([0.002, 0.01, 0.05, 0.2], ["0.002", "0.01", "0.05", "0.2"])
    ax.yaxis.set_minor_locator(NullLocator())
    save(fig, out, "fig2_tip_error.pdf")


# ---------------------------------------------------------------------------
# Figure 3.  Constant proper acceleration
# ---------------------------------------------------------------------------
ALPHAS = {0.5: "o", 1.0: "s", 3.0: "^"}
CUTOFFS3 = (64, 1024)


def hyperbola_sweep(mods):
    """Edge traces of the hyperbolic boundary on staggered grids of z = N delta."""
    rows = []
    base = np.geomspace(0.01, 40, 12)
    step = (base[1] / base[0]) ** (1 / 6)
    for i, alpha in enumerate(ALPHAS):
        for j, n in enumerate(CUTOFFS3):
            for z in base * step ** (2 * i + 3 * j):
                delta = z / n
                try:
                    b = mods["Hiperbola"](alpha, delta)
                except ValueError:
                    continue
                tip, edge, _ = mods["trazas_parches"](b, n)
                tip_c, edge_c = mods["recta"](n, b.bar)
                rows.append(dict(alpha=alpha, N=n, z=z, zbar=n * b.bar, delta=delta,
                                 T=tip, X=edge, Tc=tip_c, Xc=edge_c))
    return rows


def fig3_worldline(out, mods):
    alpha, delta = 3.0, 0.16
    b = mods["Hiperbola"](alpha, delta)
    t = np.linspace(0, H, 300)
    y = b.y(t)
    big_y = float(b.y(H))
    tip = b.qstar
    fig, ax = panel(grid=None)
    ax.fill_betweenx(t, y, 1 + y, color=AQUA, alpha=0.12, lw=0)
    for shift in (0, 1):
        ax.plot(shift + y, t, color=AQUA, lw=1.9)
        ax.plot([shift, shift + big_y], [0, H], color=GREY, lw=1.0, ls=(0, (4, 2.2)))
    ax.plot([tip, 1 + big_y], [0, H], color=INK, lw=0.7, ls=(0, (1, 1.6)))
    ax.plot([tip, big_y], [0, H], color=INK, lw=0.7, ls=(0, (1, 1.6)))
    ax.plot([tip], [0], marker="o", ms=4.2, color=INK, clip_on=False, zorder=5)
    ax.axhline(H, color=AXIS, lw=0.5)
    handles = [Line2D([], [], color=AQUA, lw=1.9, label="hyperbolic arc"),
               Line2D([], [], color=GREY, lw=1.0, ls=(0, (4, 2.2)), label="chord")]
    ax.legend(handles=handles, loc="center", bbox_to_anchor=(0.565, 0.83), frameon=False,
              handlelength=2.0, borderaxespad=0.0, labelspacing=0.3)
    label(ax, tip - 0.035, 0.022, r"$x_*$", ha="right", va="bottom")
    ax.set(xlim=(-0.05, 1.42), ylim=(0, 0.535), xlabel=r"$x$", ylabel=r"$t$")
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_yticks([0, 0.25, 0.5], ["0", "1/4", "1/2"])
    save(fig, out, "fig3_worldline.pdf")


def sweep_marks(ax, rows, xkey, value, cutoffs=CUTOFFS3):
    for alpha, marker in ALPHAS.items():
        for n in cutoffs:
            sel = [r for r in rows if r["alpha"] == alpha and r["N"] == n]
            filled = n == CUTOFFS3[-1]
            ax.plot([r[xkey] for r in sel], [value(r) for r in sel], ls="none",
                    marker=marker, ms=5.0, mfc=AQUA if filled else "white",
                    mec="white" if filled else AQUA, mew=0.6 if filled else 1.0,
                    zorder=4 if filled else 3)
    handles = [Line2D([], [], ls="none", marker=m, ms=5.0, mfc=AQUA, mec="white",
                      label=rf"$\alpha={a:g}$") for a, m in ALPHAS.items()]
    return handles


def fig3_profiles(out, mods, rows):
    z = np.geomspace(5e-3, 200, 500)
    spec = (("T", 1, r"$F(z)$", r"tip error $\mathcal{T}_N$", "fig3_tip.pdf"),
            ("X", 2, r"$F(2z)$", r"edge error $\mathcal{X}_N$", "fig3_edge.pdf"))
    for key, factor, text, ylabel, name in spec:
        fig, ax = panel()
        ax.plot(z, [mods["perfil"](factor * v) for v in z], color=INK, lw=0.9)
        handles = sweep_marks(ax, rows, "zbar", lambda r: r[key])
        handles.append(Line2D([], [], color=INK, lw=0.9, label=text))
        ax.legend(handles=handles, loc="upper right", frameon=False, handlelength=1.6,
                  handletextpad=0.4, borderaxespad=0.1, labelspacing=0.3)
        ax.set(xscale="log", xlim=(6e-3, 150), ylim=(0, 0.27),
               xlabel=r"$z=N\bar\delta$", ylabel=ylabel)
        ax.set_xticks([1e-2, 1e-1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_yticks([0, 0.05, 0.1, 0.15, 0.2, 0.25])
        save(fig, out, name)


def fig3_arc_chord(out, rows):
    z = np.geomspace(5e-3, 200, 800)
    fig, ax = panel()
    ax.plot(z, 1 - np.sinc(z), color=INK, lw=0.9)

    def scaled(r):
        return ((r["T"] - r["Tc"]) * 2 * np.sqrt(2) * np.pi ** 2 * r["N"]
                * np.sqrt(r["delta"]) / r["alpha"])

    handles = sweep_marks(ax, rows, "z", scaled, cutoffs=CUTOFFS3[-1:])
    handles.append(Line2D([], [], color=INK, lw=0.9, label=r"$1-\sin(\pi z)/(\pi z)$"))
    ax.legend(handles=handles, loc="upper left", frameon=False, handlelength=1.6,
              handletextpad=0.4, borderaxespad=0.1, labelspacing=0.3)
    ax.set(xscale="log", xlim=(6e-3, 150), ylim=(0, 1.45), xlabel=r"$z=N\delta$",
           ylabel=r"scaled $\mathcal{T}_N-\mathcal{T}_N^{\rm c}$")
    ax.set_xticks([1e-2, 1e-1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks([0, 0.5, 1.0])
    save(fig, out, "fig3_arc_chord.pdf")
    big = [r for r in rows if r["N"] == CUTOFFS3[-1]]
    return max(abs(scaled(r) / (1 - np.sinc(r["z"])) - 1) for r in big)


# ---------------------------------------------------------------------------
# Figure 4.  Sampled uniform errors against the dwell time (60 cases)
# ---------------------------------------------------------------------------
def fig_test(out, data):
    rows = read(data, "energy/energias.csv")
    tau = np.geomspace(0.03, 0.6, 50)
    spec = (("max_t", "fig4_error_t.pdf",
             r"sampled $\|\partial_t(\phi-\phi_N)\|_\infty$", 2 * np.pi ** 2,
             r"$\tau_N/(2\pi^2)$"),
            ("max_q", "fig4_error_x.pdf",
             r"sampled $\|\partial_x(\phi-\phi_N)\|_\infty$", 4 * np.pi ** 2,
             r"$\tau_N/(4\pi^2)$"))
    ranges = {}
    for column, name, ylabel, low, lowtext in spec:
        fig, ax = panel()
        ax.plot(tau, tau / 2, color=INK, lw=0.8, ls=(0, (4, 2.2)))
        ax.plot(tau, tau / low, color=INK, lw=0.8, ls=(0, (4, 2.2)))
        for key in "ABRH":
            sel = [r for r in rows if r["borde"] == key]
            marks(ax, [float(r["tau"]) for r in sel], [float(r[column]) for r in sel],
                  key, line=False, filled=(key in "AB"), ms=5.4, zorder=4,
                  alpha=0.95)
        ratios = [float(r[column]) / float(r["tau"]) for r in rows]
        ranges[column] = (min(ratios), max(ratios))
        label(ax, 0.20, 0.118, r"$\tau_N/2$", ha="right", va="bottom", fontsize=8.5)
        label(ax, 0.33, 0.0058 if low > 30 else 0.0118, lowtext, ha="left", va="top",
              fontsize=8.5)
        ax.legend(loc="upper left", frameon=False, handletextpad=0.2,
                  borderaxespad=0.1, ncol=2, columnspacing=1.0)
        ax.set(xscale="log", yscale="log", xlim=(0.03, 0.6), ylim=(0.0007, 0.6),
               xlabel=r"dwell time $\tau_N$", ylabel=ylabel)
        ax.set_xticks([0.05, 0.1, 0.2, 0.5], ["0.05", "0.1", "0.2", "0.5"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_yticks([0.001, 0.01, 0.1], ["0.001", "0.01", "0.1"])
        ax.yaxis.set_minor_locator(NullLocator())
        save(fig, out, name)
    return ranges


# ---------------------------------------------------------------------------
# Figure 5.  Energy
# ---------------------------------------------------------------------------
def fig5(out, data):
    sweep = [r for r in read(data, "energy/energias.csv") if r["regimen"] == "N^-2"]
    last = {r["borde"]: r for r in read(data, "energy/limite.csv")}
    fine = {r["borde"]: r for r in read(data, "energy/refinamiento_1024.csv")}
    window = read(data, "energy/detector.csv")
    limits = {float(r["L"]): float(r["C"])
              for r in read(data, "energy/coeficientes_limite.csv") if float(r["z"]) == 0}
    ticks = ([32, 64, 128, 256, 512, 1024], ["32", "64", "128", "256", "512", "1024"])

    def series(key, column):
        sel = sorted((r for r in sweep if r["borde"] == key), key=lambda r: int(r["N"]))
        n = [int(r["N"]) for r in sel] + [1024]
        source = fine if column in ("deficit_global_rel", "N_defecto") else last
        v = [float(r[column]) for r in sel] + [float(source[key][column])]
        return np.array(n), np.array(v)

    def finish(ax, ylabel):
        ax.set(xscale="log", xlim=(27, 1250), xlabel=r"number of harmonics, $N$",
               ylabel=ylabel)
        ax.set_xticks(*ticks)
        ax.xaxis.set_minor_locator(NullLocator())

    fig, ax = panel()
    for value, text in ((100 * 11 / 36, r"$11/36$"), (75.0, r"$3/4$")):
        ax.axhline(value, color=INK, lw=0.6, ls=(0, (1, 1.6)))
        label(ax, 1230, value + (1.5 if value > 50 else -1.5), text, ha="right",
              va="bottom" if value > 50 else "top", fontsize=8.5)
    for key in "ABH":
        n, v = series(key, "deficit_local")
        marks(ax, n, 100 * v, key, ms=5.4, lw=1.3)
    ax.legend(loc="upper center", frameon=False, handletextpad=0.4, borderaxespad=0.0,
              handlelength=1.8, ncol=3, columnspacing=1.2)
    finish(ax, r"peak density deficit (%)")
    ax.set(ylim=(0, 100))
    ax.set_yticks([0, 25, 50, 75, 100])
    save(fig, out, "fig5_peak.pdf")

    fig, ax = panel()
    for key in "ABH":
        sel = sorted((r for r in window if r["borde"] == key), key=lambda r: int(r["N"]))
        marks(ax, [int(r["N"]) for r in sel],
              [100 * float(r["deficit_sensor_rel"]) for r in sel], key, ms=5.4, lw=1.3)
    ax.legend(loc="lower left", frameon=False, handletextpad=0.4, borderaxespad=0.2,
              handlelength=1.8)
    finish(ax, r"aperture energy deficit (%)")
    ax.set(yscale="log", ylim=(0.02, 20))
    ax.set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
    ax.yaxis.set_minor_locator(NullLocator())
    save(fig, out, "fig5_aperture.pdf")

    fig, ax = panel()
    for key in "ABH":
        n, v = series(key, "deficit_global_rel")
        marks(ax, n, 100 * v, key, ms=5.4, lw=1.3)
    ax.legend(loc="lower left", frameon=False, handletextpad=0.4, borderaxespad=0.2,
              handlelength=1.8)
    finish(ax, r"mean energy deficit (%)")
    ax.set(yscale="log", ylim=(5e-6, 2))
    ax.set_yticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1])
    ax.yaxis.set_minor_locator(NullLocator())
    save(fig, out, "fig5_total.pdf")

    fig, ax = panel()
    for length, text, dy in ((L, r"$\Lambda_{1/6}(0)$", 0.72), (H, r"$\Lambda_{1/2}(0)$", 1.12)):
        ax.axhline(limits[length], color=INK, lw=0.6, ls=(0, (1, 1.6)))
        label(ax, 1230, limits[length] * dy, text, ha="right",
              va="top" if dy < 1 else "bottom", fontsize=8.5)
    for key in "ABH":
        n, v = series(key, "N_defecto")
        marks(ax, n, v, key, ms=5.4, lw=1.3)
    ax.legend(loc="lower left", frameon=False, handletextpad=0.4, borderaxespad=0.2,
              handlelength=1.8)
    finish(ax, r"$N\,(E-\overline{E}_N)$")
    ax.set(yscale="log", ylim=(3e-6, 2e-2))
    ax.set_yticks([1e-5, 1e-4, 1e-3, 1e-2])
    ax.yaxis.set_minor_locator(NullLocator())
    save(fig, out, "fig5_scaled.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=HERE / "calculations")
    parser.add_argument("--out", type=Path, default=HERE / "figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sys.path.append(str(args.data / "energy"))
    from hiperbola import Hiperbola, perfil, recta, trazas_parches
    from medicion import modos
    from oscilones import Oscilon
    mods = dict(Oscilon=Oscilon, modos=modos, perfil=perfil, Hiperbola=Hiperbola,
                recta=recta, trazas_parches=trazas_parches)

    fig1_snapshots(args.out, mods)
    fig1_spacetime(args.out)
    fig1_velocity(args.out, mods)
    tau, tip = fig1_tip(args.out, mods)
    print(f"Figure 1: delta={DELTA1}, N={N1}, tau_N={tau:.6f}, tip error={tip:.6f}")
    fig2_gaps(args.out)
    fig2_profiles(args.out)
    values = fig2_signal(args.out, mods)
    print(f"Figure 2: N={N2}, delta=N^-2, tau_N(A)={dwell(gap_a, N2, DELTA2):.6f}, "
          f"tau_N(B)={dwell(gap_b, N2, DELTA2):.6f}, "
          f"tip errors A={values['A']:.6f}, B={values['B']:.6f}")
    fig2_tip_error(args.out, args.data)
    rows = hyperbola_sweep(mods)
    fig3_worldline(args.out, mods)
    fig3_profiles(args.out, mods, rows)
    worst = fig3_arc_chord(args.out, rows)
    gap_t = max(abs(r["T"] - mods["perfil"](r["zbar"])) for r in rows if r["N"] == 1024)
    gap_x = max(abs(r["X"] - mods["perfil"](2 * r["zbar"])) for r in rows if r["N"] == 1024)
    print(f"Figure 3: {len(rows)} sweep points; at N=1024, max |T_N-F| = {gap_t:.2e}, "
          f"max |X_N-F(2z)| = {gap_x:.2e}, largest relative departure of the scaled "
          f"arc-chord difference from 1-sinc = {worst:.3f}")
    ranges = fig_test(args.out, args.data)
    for column, (low, high) in ranges.items():
        print(f"Figure 4: {column}/tau_N in [{low:.4f}, {high:.4f}]")
    fig5(args.out, args.data)


if __name__ == "__main__":
    main()
