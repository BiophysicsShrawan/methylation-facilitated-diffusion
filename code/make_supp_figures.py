#!/usr/bin/env python3
"""
make_supp_figures.py -- Supplementary Figures S1-S4 and S6 at 600 dpi, in the style of the main figures.

Reads the source-data files written by the original scripts (values unchanged):
  si_figures/s1_fig_data.csv ... s4_fig_data.csv          (generate_si_figures.py)
  publication_figures/fig2A_actb_baseline_data.csv,
  publication_figures/fig2B_actb_significance_trend_data.csv   (generate_publication_figures.py)
and writes, at their printed size and exactly 600 dpi (PNG) plus vector PDF:
  s1_fig_myc_sensitivity      120 x 66 mm   MYC single-locus parameter sensitivity
  s2_fig_concentration        100 x 82 mm   positional concentration vs residual
  s3_fig_cpg_confound         178 x 68 mm   CpG count vs residual (A K562, B GM12878)
  s4_fig_accessibility_scatter 100 x 94 mm  raw peak-based accessibility, K562 vs GM12878
  fig2_actb_outlier           178 x 74 mm   (Figure S6) control-panel baseline and ACTB trend
Run in meth-data:   python3 make_supp_figures.py      (seconds; no simulation)
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

import make_figures_v3 as mf          # same fonts, colours and helpers as the main figures

plt = mf.plt
MM, BLUE, ORANGE, INK, INK2, GREY, GRID = mf.MM, mf.BLUE, mf.ORANGE, mf.INK, mf.INK2, mf.GREY, mf.GRID
DPI = 600
SRC = {"s1": "si_figures/s1_fig_data.csv", "s2": "si_figures/s2_fig_data.csv", "s3": "si_figures/s3_fig_data.csv",
       "s4": "si_figures/s4_fig_data.csv", "s6a": "publication_figures/fig2A_actb_baseline_data.csv",
       "s6b": "publication_figures/fig2B_actb_significance_trend_data.csv"}
BASELINE = {"U_MAX_KT": 1.5, "K_OFF_0_PER_S": 2.0, "K_ON_PER_S": 4.0}
PNAME = {"U_MAX_KT": r"$U_{\max}$", "K_OFF_0_PER_S": r"$k_{\mathrm{off},0}$", "K_ON_PER_S": r"$k_{\mathrm{on}}$"}


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig("{}.{}".format(name, ext), dpi=DPI)        # fixed size: no bbox cropping
    plt.close(fig)
    print("  {}.png/.pdf".format(name))


def ring_actb(ax, x, y, label=True, dx=0.0, dy=0.0, ha="left"):
    ax.scatter([x], [y], s=70, facecolor="none", edgecolor=ORANGE, lw=1.1, zorder=5)
    if label:
        ax.annotate("ACTB", (x, y), (x + dx, y + dy), fontsize=6, color=ORANGE, fontstyle="italic",
                    fontweight="bold", ha=ha, va="center")


def points(ax, d, x, y):
    ctl, gen = d[d.panel != "gene"], d[d.panel == "gene"]
    ax.scatter(ctl[x], ctl[y], s=14, marker="^", color=GREY, lw=0, label="Controls (n = {})".format(len(ctl)),
               zorder=2)
    ax.scatter(gen[x], gen[y], s=26, color=BLUE, edgecolor="white", lw=0.6, label="Genes (n = {})".format(len(gen)),
               zorder=4)
    return gen[gen.locus == "ACTB"].iloc[0]


def fig_s1():
    d = pd.read_csv(SRC["s1"])
    labels, colours = [], []
    for r in d.itertuples():
        changed = [k for k, v in BASELINE.items() if not np.isclose(getattr(r, k), v)]
        if not changed:
            labels.append("Baseline"); colours.append(ORANGE)
        else:
            k = changed[0]
            f = getattr(r, k) / BASELINE[k]
            labels.append(PNAME[k] + (r" $\times$0.5" if np.isclose(f, 0.5) else r" $\times${:g}".format(f)))
            colours.append(BLUE)
    y = -np.log10(d.dwell_time_p.to_numpy())
    fig = plt.figure(figsize=(120 * MM, 66 * MM))
    ax = fig.add_axes([0.13, 0.2, 0.84, 0.74])
    ax.bar(np.arange(len(y)), y, width=0.62, color=colours, edgecolor="none", zorder=2)
    thr = -np.log10(0.05)
    ax.axhline(thr, color=INK2, lw=0.8, ls="--", zorder=1)
    free = int(np.argmin(np.where(y < thr, y, np.inf))) if (y < thr).any() else len(y) - 1   # a bar below the line
    ax.text(free, thr + 0.08, "p = 0.05", ha="center", va="bottom", fontsize=6, color=INK2)
    ax.set_xticks(np.arange(len(y)))
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.6, len(y) - 0.4)
    ax.set_ylim(0, max(y) * 1.12)
    ax.set_ylabel(r"$-\log_{10}p$, MYC dwell time," + "\nK562 vs GM12878")
    save(fig, "s1_fig_myc_sensitivity")


def fig_s2():
    d = pd.read_csv(SRC["s2"])
    fig = plt.figure(figsize=(100 * MM, 82 * MM))
    ax = fig.add_axes([0.17, 0.2, 0.79, 0.76])
    a = points(ax, d, "center_concentration", "baseline_residual")
    ring_actb(ax, a.center_concentration, a.baseline_residual, dx=0.012, dy=0.003)
    mf.zero_line(ax, vertical=False)
    ax.set_xlabel("Centre concentration of the methylation difference\n(0, at the start position; 1, at the window edges)")
    ax.set_ylabel("Residual from the control-panel baseline (s)")
    ax.legend(frameon=False, loc="upper right", handletextpad=0.2)
    save(fig, "s2_fig_concentration")


def fig_s3():
    d = pd.read_csv(SRC["s3"])
    fig = plt.figure(figsize=(178 * MM, 68 * MM))
    gs = fig.add_gridspec(1, 2, wspace=0.18, left=0.1, right=0.985, bottom=0.2, top=0.9)
    for i, (col, cell) in enumerate([("n_cpg_k562", "K562"), ("n_cpg_gm12878", "GM12878")]):
        ax = fig.add_subplot(gs[i])
        a = points(ax, d, col, "baseline_residual")
        ring_actb(ax, a[col], a.baseline_residual, dx=22, dy=0.003)
        mf.zero_line(ax, vertical=False)
        ax.set_xlabel("Measured CpGs in the window, {}".format(cell))
        if i == 0:
            ax.set_ylabel("Residual from the control-panel\nbaseline (s)")
            ax.legend(frameon=False, loc="upper right", handletextpad=0.2)
        mf.panel_label(ax, "AB"[i])
    save(fig, "s3_fig_cpg_confound")


def fig_s4():
    d = pd.read_csv(SRC["s4"])
    fig = plt.figure(figsize=(100 * MM, 94 * MM))
    ax = fig.add_axes([0.14, 0.13, 0.82, 0.83])
    hi = float(np.ceil(max(d.access_k562.max(), d.access_gm12878.max()) + 0.2))
    ax.plot([0, hi], [0, hi], color=INK2, lw=0.8, ls="--", zorder=1, label="y = x (equal accessibility)")
    a = points(ax, d, "access_k562", "access_gm12878")
    ring_actb(ax, a.access_k562, a.access_gm12878, dx=0.15, dy=0.12)
    ax.set_xlim(-0.1, hi)
    ax.set_ylim(-0.1, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("K562 accessibility (raw peak signal density)")
    ax.set_ylabel("GM12878 accessibility (raw peak signal density)")
    ax.legend(frameon=False, loc="upper left", handletextpad=0.2)
    save(fig, "s4_fig_accessibility_scatter")


def fig_s6():
    d = pd.read_csv(SRC["s6a"])
    t = pd.read_csv(SRC["s6b"])
    x, y = "methylation_difference_k562_minus_gm", "dwell_time_difference_k562_minus_gm_s"
    ctl, gen = d[d.role != "gene"], d[d.role == "gene"]
    xc, yc = ctl[x].to_numpy(), ctl[y].to_numpy()
    n = len(xc)
    xbar, sxx = xc.mean(), np.sum((xc - xc.mean()) ** 2)
    b = np.sum((xc - xbar) * (yc - yc.mean())) / sxx
    a0 = yc.mean() - b * xbar
    s = np.sqrt(np.sum((yc - (a0 + b * xc)) ** 2) / (n - 2))
    xl = np.linspace(d[x].min(), d[x].max(), 100)
    half = stats.t.ppf(0.975, n - 2) * s * np.sqrt(1 + 1 / n + (xl - xbar) ** 2 / sxx)
    inside = np.abs(gen[y].to_numpy() - (a0 + b * gen[x].to_numpy())) <= \
        stats.t.ppf(0.975, n - 2) * s * np.sqrt(1 + 1 / n + (gen[x].to_numpy() - xbar) ** 2 / sxx)

    fig = plt.figure(figsize=(178 * MM, 74 * MM))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=0.3, left=0.075, right=0.985, bottom=0.17, top=0.88)
    ax = fig.add_subplot(gs[0])
    ax.fill_between(xl, a0 + b * xl - half, a0 + b * xl + half, color=GREY, alpha=0.25, lw=0,
                    label="95% prediction band", zorder=1)
    ax.plot(xl, a0 + b * xl, color=INK2, lw=1.0, zorder=2)
    ax.scatter(xc, yc, s=14, marker="^", color=GREY, lw=0, label="Controls (n = {})".format(n), zorder=3)
    ax.scatter(gen[x], gen[y], s=30, color=BLUE, edgecolor="white", lw=0.7, label="Genes (n = 6)", zorder=4)
    offs = {"MYC": (-0.13, -0.005), "MPO": (0.0, 0.065), "SOCS1": (0.09, 0.05), "ACTB": (-0.10, -0.06),
            "GAPDH": (0.13, 0.03), "CD19": (-0.10, -0.07)}
    for r in gen.itertuples():
        gx, gy = getattr(r, x), getattr(r, y)
        dx, dy = offs.get(r.locus, (0.03, 0.03))
        col = ORANGE if r.locus == "ACTB" else BLUE
        ax.annotate(r.locus, (gx, gy), (gx + dx, gy + dy), fontsize=6, color=col, fontstyle="italic",
                    fontweight="bold" if r.locus == "ACTB" else "normal", ha="center", va="center",
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.5, shrinkA=0, shrinkB=3))
    r = gen[gen.locus == "ACTB"].iloc[0]
    ring_actb(ax, r[x], r[y], label=False)
    mf.zero_line(ax)
    mf.zero_line(ax, vertical=False)
    ax.set_xlabel("Methylation difference, K562 − GM12878")
    ax.set_ylabel("Simulated dwell-time difference (s)")
    ax.set_title("Control-panel baseline (n = {})".format(n), loc="left", color=INK)
    ax.legend(frameon=False, loc="upper right", handletextpad=0.2, fontsize=5.8)
    mf.panel_label(ax, "A")

    ax = fig.add_subplot(gs[1])
    ly = -np.log10(t.p_value.to_numpy())
    thr = -np.log10(0.05 / 6)
    ax.axhline(thr, color=INK2, lw=0.8, ls="--")
    ax.text(t.n_controls.max() + 2, thr - 0.04, r"Bonferroni, $\alpha$ = 0.05/6", ha="right", va="top",
            fontsize=6, color=INK2)
    ax.plot(t.n_controls, ly, color=ORANGE, lw=1.2, marker="o", ms=5, mec="white", mew=0.6, zorder=3)
    for nc, v, p in zip(t.n_controls, ly, t.p_value):
        ax.annotate("p = {:.3f}".format(p), (nc, v), (0, -8), textcoords="offset points", ha="center", va="top",
                    fontsize=6, color=INK)
    ax.set_xticks(t.n_controls)
    ax.set_xlim(t.n_controls.min() - 6, t.n_controls.max() + 6)
    ax.set_ylim(min(ly.min(), thr) - 0.25, thr + 0.25)
    ax.set_xlabel("Control loci in the baseline")
    ax.set_ylabel(r"$-\log_{10}p$, ACTB residual")
    ax.set_title("ACTB as the control panel grew", loc="left", color=INK)
    mf.panel_label(ax, "B")
    save(fig, "fig2_actb_outlier")
    return inside


def main():
    missing = [p for p in SRC.values() if not os.path.exists(p)]
    if missing:
        sys.exit("Missing source data: {} (run generate_si_figures.py and generate_publication_figures.py once)".format(
            ", ".join(missing)))
    print("Supplementary Figures at {} dpi:".format(DPI))
    fig_s1(); fig_s2(); fig_s3(); fig_s4()
    inside = fig_s6()
    print("  check: genes inside the 95% prediction band in S6A: {}/6".format(int(inside.sum())))


if __name__ == "__main__":
    main()
