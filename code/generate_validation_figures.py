#!/usr/bin/env python3
"""
generate_validation_figures.py -- Figure 4 of the paper (accessibility).

  fig4_accessibility_v2.png/.pdf  accessibility: positive control, window scale, mechanism
  figure_ctcf() draws the first, superseded 80-site CTCF figure (fig_ctcf_80sites_first_version.png/.pdf)
  and is not run by default: Figure 5 of the paper is drawn by ctcf_scale_followup.py.

Reads only result files already produced (run in meth-data):
  accessibility_v2_summary.json, accessibility_v2_tests.csv, followup_window_scale.csv,
  ctcf_anchored_scan.csv, ctcf_anchored_sim.csv
Writes PNG (600 dpi) + PDF, width 178 mm (NAR double column).
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5,
    "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "lines.linewidth": 1.2, "savefig.dpi": 600,
})
MM = 1 / 25.4
SEED = 20261103


def spearman_ci(rho, n):
    """Fisher-z CI for Spearman rho with the Fieller et al. SE 1.06/sqrt(n-3)."""
    z, se = np.arctanh(rho), 1.06 / np.sqrt(n - 3)
    return np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)


def panel_label(ax, s):
    ax.text(-0.02, 1.06, s, transform=ax.transAxes, fontsize=9, fontweight="bold",
            ha="right", va="bottom", color=INK)


def zero_line(ax, vertical=True):
    (ax.axvline if vertical else ax.axhline)(0, color=INK2, lw=0.6, zorder=0)


# =====================================================================
# Figure 4: accessibility
# =====================================================================
def figure_accessibility():
    summ = json.load(open("accessibility_v2_summary.json"))["genomewide_positive_control"]
    tests = pd.read_csv("accessibility_v2_tests.csv")
    ws = pd.read_csv("followup_window_scale.csv")

    fig = plt.figure(figsize=(178 * MM, 76 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.15, 0.9], wspace=0.8,
                          left=0.115, right=0.975, bottom=0.33, top=0.9)

    # ---- A: genome-wide positive control --------------------------------
    ax = fig.add_subplot(gs[0])
    groups = [("all_promoters", "All promoters"), ("CGI_promoters", "CpG-island"),
              ("nonCGI_promoters", "Other")]
    comps = [("within_K562", "Within K562", BLUE, "o"),
             ("within_GM12878", "Within GM12878", ORANGE, "s"),
             ("between_delta", "K562 − GM12878", AQUA, "D")]
    for gi, (gk, gl) in enumerate(groups):
        for ci, (ck, cl, col, mk) in enumerate(comps):
            rho = summ[gk][ck][0]
            y = gi + (ci - 1) * 0.22
            ax.plot([0, rho], [y, y], color=col, lw=1.0, zorder=1)
            ax.scatter(rho, y, s=22, color=col, marker=mk, edgecolor="white", lw=0.6,
                       zorder=2, label=cl if gi == 0 else None)
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels([f"{gl}\n(n = {summ[gk]['n']:,})" for gk, gl in groups])
    ax.invert_yaxis()
    ax.set_xlim(-0.75, 0.08)
    zero_line(ax)
    ax.set_xlabel("Spearman ρ, promoter methylation\nvs accessibility (TSS ± 1 kb)")
    ax.set_title("Genome-wide positive control", loc="left", color=INK)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.3), handletextpad=0.3)
    panel_label(ax, "A")

    # ---- B: window scale, Test 1 vs Test 2 -------------------------------
    ax = fig.add_subplot(gs[1])
    t = tests[(tests.method == "spearman") & (tests.subset == "all184")]
    wins = [("W10k", "10-kb window"), ("C1k", "Centre ± 1 kb"), ("TSS1k", "TSS ± 1 kb")]
    rows = []
    for wk, wl in wins:
        t1 = t[(t.window == wk) & t.test.str.startswith("T1") & (t.meth_measure == "d_meth_" + wk)].iloc[0]
        t2 = t[(t.window == wk) & t.test.str.startswith("T2")].iloc[0]
        rows.append((wl, t1, t2))
    for i, (wl, t1, t2) in enumerate(rows):
        for off, rr, col, mk in [(-0.16, t1, INK2, "o"), (0.16, t2, BLUE, "s")]:
            lo, hi = spearman_ci(rr.r, rr.n)
            y = i + off
            ax.plot([lo, hi], [y, y], color=col, lw=1.2, solid_capstyle="round")
            ax.scatter(rr.r, y, s=24, color=col, marker=mk, edgecolor="white", lw=0.6, zorder=3)
    ax.axvspan(0, 0.6, color=BLUE, alpha=0.06, lw=0, zorder=0)
    ax.text(0.58, -0.62, "model predicts\nTest 2 here", ha="right", va="top",
            fontsize=6, color=BLUE)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{wl}\n(n = {int(t2.n)})" for wl, _, t2 in rows])
    ax.invert_yaxis()
    ax.set_ylim(len(rows) - 0.5, -0.85)
    ax.set_xlim(-0.6, 0.6)
    zero_line(ax)
    ax.set_xlabel("Spearman ρ (95% CI), K562 − GM12878 differences")
    ax.set_title("Panel loci, by readout window", loc="left", color=INK)
    ax.legend(handles=[Line2D([], [], color=INK2, marker="o", lw=1.2, ms=4.5, mec="white",
                              label="Test 1: methylation vs accessibility"),
                       Line2D([], [], color=BLUE, marker="s", lw=1.2, ms=4.5, mec="white",
                              label="Test 2: accessibility vs simulated dwell")],
              frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.3), ncol=1)
    panel_label(ax, "B")

    # ---- C: mechanism at TSS loci -----------------------------------------
    ax = fig.add_subplot(gs[2])
    d = ws[["d_access_tss", "d_meth_tss", "d_meth_rest"]].dropna()
    r = d.rank()
    r = (r - r.mean()) / r.std()
    fit = smf.ols("d_access_tss ~ d_meth_tss + d_meth_rest", data=r).fit()
    ci = fit.conf_int()
    labs = [("d_meth_tss", "Promoter\nmethylation", INK2, "o"),
            ("d_meth_rest", "Flanking\nmethylation", ORANGE, "s")]
    for i, (k, l, col, mk) in enumerate(labs):
        b = fit.params[k]
        ax.plot([ci.loc[k, 0], ci.loc[k, 1]], [i, i], color=col, lw=1.2)
        ax.scatter(b, i, s=26, color=col, marker=mk, edgecolor="white", lw=0.6, zorder=3)
        p = fit.pvalues[k]
        mant, expo = f"{p:.0e}".split("e")
        ax.text(b, i - 0.22, f"β = {b:+.2f}".replace("-", "−") + "\n" + rf"p = ${mant}\times10^{{{int(expo)}}}$",
                ha="center", va="bottom", fontsize=6, color=INK)
    rho_t = stats.spearmanr(ws.d_meth_dense10k, ws.d_meth_tss, nan_policy="omit")[0]
    rho_r = stats.spearmanr(ws.d_meth_dense10k, ws.d_meth_rest, nan_policy="omit")[0]
    ax.set_yticks([0, 1])
    ax.set_yticklabels([l for _, l, _, _ in labs])
    ax.set_ylim(1.6, -0.75)
    ax.set_xlim(-0.75, 0.75)
    zero_line(ax)
    ax.set_xlabel("Effect on accessibility\n(rank β, 95% CI)")
    ax.set_title(f"TSS loci (n = {len(d)})", loc="left", color=INK)
    panel_label(ax, "C")

    for ext in ("png", "pdf"):
        fig.savefig(f"fig4_accessibility_v2.{ext}")
    plt.close(fig)
    return fit


# =====================================================================
# Figure 5: CTCF sites
# =====================================================================
def figure_ctcf():
    scan = pd.read_csv("ctcf_anchored_scan.csv")
    mc = scan[scan.motif_has_cpg & scan.motif_meth_K562.notna() & scan.motif_meth_GM12878.notna()].copy()
    mc["d_meth"] = mc.motif_meth_K562 - mc.motif_meth_GM12878
    sel = pd.concat([mc[mc.cls == k].sample(n=n, random_state=SEED)
                     for k, n in [("K562_up", 30), ("GM12878_up", 30), ("shared", 20)]])
    want = {f"{r.chrom}:{int(r.motif_center)}" for r in sel.itertuples()}
    sim = pd.read_csv("ctcf_anchored_sim.csv")
    sim = sim[sim.site.isin(want)].copy()

    fig = plt.figure(figsize=(178 * MM, 78 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05], wspace=0.6,
                          left=0.075, right=0.975, bottom=0.33, top=0.9)
    cls_style = {"K562_up": ("K562-higher", BLUE, "o"),
                 "GM12878_up": ("GM12878-higher", ORANGE, "s"),
                 "shared": ("Shared", AQUA, "D")}

    # ---- A: positive control, binned ------------------------------------
    ax = fig.add_subplot(gs[0])
    ax.scatter(mc.d_meth, mc.log2_ratio, s=3, color=INK2, alpha=0.18, lw=0, rasterized=True)
    nz = mc[mc.d_meth.abs() > 1e-9]
    bins = np.quantile(nz.d_meth, np.linspace(0, 1, 9))
    nz = nz.assign(b=pd.cut(nz.d_meth, bins, include_lowest=True))
    g = nz.groupby("b", observed=True)
    xm, ym = g.d_meth.median(), g.log2_ratio.median()
    q1, q3 = g.log2_ratio.quantile(0.25), g.log2_ratio.quantile(0.75)
    ax.vlines(xm, q1, q3, color=BLUE, lw=1.2)
    ax.plot(xm, ym, color=BLUE, lw=1.4, marker="o", ms=4, mec="white", mew=0.6)
    rho, p = stats.spearmanr(mc.d_meth, mc.log2_ratio)
    ax.text(0.97, 0.97, f"ρ = {rho:.2f}\nn = {len(mc):,}", transform=ax.transAxes,
            ha="right", va="top", fontsize=6.5, color=INK)
    zero_line(ax); zero_line(ax, vertical=False)
    ax.set_xlabel("Motif methylation, K562 − GM12878")
    ax.set_ylabel("CTCF ChIP-seq, log$_2$(K562 / GM12878)")
    ax.set_title("Data-only positive control", loc="left", color=INK)
    panel_label(ax, "A")

    # ---- B: model local occupancy vs ChIP --------------------------------
    ax = fig.add_subplot(gs[1])
    occ = sim.local_occ_diff * 100
    for k, (l, col, mk) in cls_style.items():
        s = sim[sim.cls == k]
        ax.scatter(s.local_occ_diff * 100, s.log2_ratio, s=16, color=col, marker=mk,
                   edgecolor="white", lw=0.5, label=f"{l} (n = {len(s)})", zorder=3)
    rho, p = stats.spearmanr(sim.local_occ_diff, sim.log2_ratio)
    ax.set_title(f"Model vs ChIP-seq (ρ = {rho:+.2f})", loc="left", color=INK)
    zero_line(ax); zero_line(ax, vertical=False)
    ax.set_xlabel("Simulated local occupancy,\nK562 − GM12878 (% of time)")
    ax.set_ylabel("CTCF ChIP-seq, log$_2$(K562 / GM12878)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.31), ncol=1,
              handletextpad=0.2, labelspacing=0.3)
    panel_label(ax, "B")

    # ---- C: what predicts occupancy ----------------------------------------
    ax = fig.add_subplot(gs[2])
    rng = np.random.default_rng(1)

    def boot(x, y):
        v = sim[[x, y]].values
        return np.percentile([stats.spearmanr(*v[rng.integers(0, len(v), len(v))].T)[0]
                              for _ in range(5000)], [2.5, 97.5])

    def partial(x, y, z):
        rk = sim[[x, y, z]].rank()
        rx = smf.ols(f"{x}~{z}", rk).fit().resid
        ry = smf.ols(f"{y}~{z}", rk).fit().resid
        return stats.pearsonr(rx, ry)

    def boot_partial(x, y, z):
        out = []
        for _ in range(2000):
            idx = rng.integers(0, len(sim), len(sim))
            rk = sim.iloc[idx][[x, y, z]].rank()
            rx = smf.ols(f"{x}~{z}", rk).fit().resid
            ry = smf.ols(f"{y}~{z}", rk).fit().resid
            out.append(stats.pearsonr(rx, ry)[0])
        return np.percentile(out, [2.5, 97.5])

    items = []
    r_m = stats.spearmanr(sim.motif_meth_diff, sim.log2_ratio)[0]
    lo, hi = boot("motif_meth_diff", "log2_ratio")
    items.append(("Motif methylation\n(sign reversed)", -r_m, -hi, -lo, INK2, "o"))
    r_l = stats.spearmanr(sim.local_occ_diff, sim.log2_ratio)[0]
    lo, hi = boot("local_occ_diff", "log2_ratio")
    items.append(("Simulated local\noccupancy", r_l, lo, hi, BLUE, "s"))
    r_d = stats.spearmanr(sim.dwell_diff, sim.log2_ratio)[0]
    lo, hi = boot("dwell_diff", "log2_ratio")
    items.append(("Simulated window\ndwell time", r_d, lo, hi, BLUE, "^"))
    r_p, _ = partial("local_occ_diff", "log2_ratio", "motif_meth_diff")
    lo, hi = boot_partial("local_occ_diff", "log2_ratio", "motif_meth_diff")
    items.append(("Local occupancy,\nmotif methylation\nheld fixed", r_p, lo, hi, ORANGE, "D"))
    for i, (l, r_, lo, hi, col, mk) in enumerate(items):
        ax.plot([lo, hi], [i, i], color=col, lw=1.2)
        ax.scatter(r_, i, s=26, color=col, marker=mk, edgecolor="white", lw=0.6, zorder=3)
        ax.text(hi + 0.03, i, f"{r_:+.2f}", va="center", fontsize=6, color=INK)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([it[0] for it in items])
    ax.invert_yaxis()
    ax.set_xlim(-0.3, 0.7)
    zero_line(ax)
    ax.set_xlabel("Spearman ρ with ChIP-seq\n(bootstrap 95% CI)")
    ax.set_title("What predicts CTCF occupancy", loc="left", color=INK)
    panel_label(ax, "C")

    for ext in ("png", "pdf"):
        fig.savefig(f"fig_ctcf_80sites_first_version.{ext}")   # superseded; Figure 5: ctcf_scale_followup.py
    plt.close(fig)
    return items


if __name__ == "__main__":
    f = figure_accessibility()
    print("Fig 4 C coefficients:", f.params.round(3).to_dict(), f.pvalues.to_dict())
    # figure_ctcf() (superseded 80-site CTCF figure) is not run: Figure 5 comes from ctcf_scale_followup.py
    print("Saved fig4_accessibility_v2.png/pdf")
