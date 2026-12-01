#!/usr/bin/env python3
"""
make_figures_v3.py -- figures for the final revision.

  fig2_genes_vs_controls.png/.pdf  new Figure 2 (replaces fig1_dose_response.png and fig6_genomewide_extension.png)
  fig3_equilibrium.png/.pdf        new Figure 3 (exact closed form vs simulation; sparse landscape)
  fig_ctcf_80sites_superseded.png/.pdf  earlier 3-panel CTCF figure (80 simulated sites); kept for the record.
                                   Figure 5 of the paper is drawn by ctcf_scale_followup.py (fig5_ctcf_sites.png).
  fig_meanfield_check.png/.pdf     Supplementary Figure S5: absolute dwell times vs tau_eq and tau_flat

Reads only result files you already have (run in meth-data):
  genomewide_full_panel_results.csv, meanfield_exact.csv,
  perworker_interp_locus_summary.csv, perworker_sparse_locus_summary.csv,
  ctcf_anchored_scan.csv, ctcf_anchored_sim.csv
PNG at 600 dpi and PDF, 178 mm wide (NAR double column), same style as fig4/fig5.
"""
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GREY, GRID = "#191919", "#666666", "#a6a6a6", "#d9d9d9"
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
K_ON = 4.0


def panel_label(ax, s):
    ax.text(-0.02, 1.06, s, transform=ax.transAxes, fontsize=9, fontweight="bold",
            ha="right", va="bottom", color=INK)


def zero_line(ax, vertical=True):
    (ax.axvline if vertical else ax.axhline)(0, color=INK2, lw=0.6, zorder=0)


def identity(ax, lo, hi):
    ax.plot([lo, hi], [lo, hi], ls="--", color=INK2, lw=0.8, zorder=1)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)


def pearson_ci(x, y):
    r = stats.pearsonr(x, y)[0]
    se = 1 / np.sqrt(len(x) - 3)
    z = np.arctanh(r)
    return r, np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)


def load():
    gw = pd.read_csv("genomewide_full_panel_results.csv")
    mf = pd.read_csv("meanfield_exact.csv")
    it = pd.read_csv("perworker_interp_locus_summary.csv")
    sp = pd.read_csv("perworker_sparse_locus_summary.csv")
    d = gw.merge(mf[["locus", "interp_tau_eq_K562", "interp_tau_eq_GM12878", "interp_tau_flat_K562",
                     "interp_tau_flat_GM12878", "sparse_tau_eq_K562", "sparse_tau_eq_GM12878",
                     "sparse_mean_f_K562", "sparse_mean_f_GM12878", "sim_dwell_K562", "sim_dwell_GM12878"]],
                 on="locus")
    d = d.merge(it[["locus", "dwell_diff", "ci95_lo", "ci95_hi"]].rename(
        columns={"dwell_diff": "it_diff", "ci95_lo": "it_lo", "ci95_hi": "it_hi"}), on="locus")
    d = d.merge(sp[["locus", "dwell_diff", "ci95_lo", "ci95_hi"]].rename(
        columns={"dwell_diff": "sp_diff", "ci95_lo": "sp_lo", "ci95_hi": "sp_hi"}), on="locus")
    d["gene"] = d.tier == "gene"
    d["dm"] = d.meth_diff_k562_minus_gm
    d["dtau_sim"] = d.dwell_diff_k562_minus_gm
    d["dtau_eq"] = d.interp_tau_eq_K562 - d.interp_tau_eq_GM12878
    d["dtau_eq_sp"] = d.sparse_tau_eq_K562 - d.sparse_tau_eq_GM12878
    d["dm_sp"] = d.sparse_mean_f_K562 - d.sparse_mean_f_GM12878
    d["name"] = d.locus.str.replace("GW_GW_", "GW_", regex=False)
    return d


# =====================================================================
# Figure 2: genes behave like blind controls
# =====================================================================
def figure_genes_vs_controls(d):
    fig = plt.figure(figsize=(178 * MM, 70 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 0.95, 1.05], wspace=0.42,
                          left=0.07, right=0.985, bottom=0.2, top=0.88)
    ctl = d[~d.gene]
    old = ctl[ctl.chromosome_scope == "original_6chr"]
    new = ctl[ctl.chromosome_scope != "original_6chr"]
    gen = d[d.gene]

    # ---- A: dwell-time difference vs methylation difference ----------------
    ax = fig.add_subplot(gs[0])
    ax.scatter(new.dm, new.dtau_sim, s=10, marker="D", color=AQUA, alpha=0.75, lw=0,
               label="Controls, other chr. (n = {})".format(len(new)), zorder=2)
    ax.scatter(old.dm, old.dtau_sim, s=13, marker="^", color=GREY, lw=0,
               label="Controls, gene chr. (n = {})".format(len(old)), zorder=2)
    ax.scatter(gen.dm, gen.dtau_sim, s=30, color=BLUE, edgecolor="white", lw=0.7,
               label="Genes (n = {})".format(len(gen)), zorder=4)
    xs = np.linspace(d.dm.min() - 0.02, d.dm.max() + 0.02, 50)
    b, a = np.polyfit(ctl.dm, ctl.dtau_sim, 1)
    ax.plot(xs, a + b * xs, color=INK2, lw=1.0, zorder=3)
    bg, ag = np.polyfit(gen.dm, gen.dtau_sim, 1)
    xg = np.linspace(gen.dm.min() - 0.03, gen.dm.max() + 0.03, 20)
    ax.plot(xg, ag + bg * xg, color=BLUE, lw=1.0, ls="--", zorder=3)
    offs = {"MYC": (-0.13, -0.005), "MPO": (0.0, 0.065), "SOCS1": (0.09, 0.05), "ACTB": (-0.10, -0.06),
            "GAPDH": (0.13, 0.03), "CD19": (-0.10, -0.07)}
    for r in gen.itertuples():
        dx, dy = offs.get(r.locus, (0.03, 0.03))
        ax.annotate(r.locus, (r.dm, r.dtau_sim), (r.dm + dx, r.dtau_sim + dy), fontsize=6, color=BLUE,
                    fontstyle="italic", ha="center", va="center",
                    arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.5, shrinkA=0, shrinkB=2))
    zero_line(ax)
    zero_line(ax, vertical=False)
    ax.set_xlabel("Methylation difference, K562 − GM12878")
    ax.set_ylabel("Simulated dwell-time difference (s)")
    ax.set_title("Same relation at genes and controls", loc="left", color=INK)
    ax.legend(frameon=False, loc="upper right", handletextpad=0.2, borderaxespad=0.1, fontsize=5.8)
    panel_label(ax, "A")

    # ---- B: where the genes fall in the control distribution ---------------
    ax = fig.add_subplot(gs[1])
    lo_b = np.floor(d.dm.min() * 20) / 20
    hi_b = np.ceil(d.dm.max() * 20) / 20
    bins = np.arange(lo_b, hi_b + 1e-9, 0.05)
    ax.hist(ctl.dm, bins=bins, color=GREY, edgecolor="white", lw=0.5, zorder=2)
    top = np.histogram(ctl.dm, bins=bins)[0].max()
    order = gen.sort_values("dm")
    for r in order.itertuples():
        ax.plot([r.dm, r.dm], [0, top * 1.08], color=BLUE, lw=0.9, zorder=3)
    ax.set_ylim(0, top * 1.85)
    def ordinal(v):
        n = int(round(v))
        return "{}{}".format(n, "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th"))

    lines = ["{} {}".format(r.locus, ordinal(stats.percentileofscore(ctl.dm, r.dm))) for r in order.itertuples()]
    ax.text(0.02, 0.98, "Gene percentiles\namong controls:\n" + "\n".join(lines), transform=ax.transAxes,
            ha="left", va="top", fontsize=5.8, color=BLUE, linespacing=1.05)
    ax.plot([0, 0], [0, top * 1.08], color=INK2, lw=0.6, zorder=1)   # zero line stops below the text
    frac = (ctl.dm < 0).mean()
    ax.text(0.98, 0.98, "K562 lower at\n{:.0f}% of controls".format(100 * frac), transform=ax.transAxes,
            ha="right", va="top", fontsize=6, color=INK)
    ax.set_xlabel("Methylation difference, K562 − GM12878")
    ax.set_ylabel("Control loci")
    ax.set_title("Genes are typical loci", loc="left", color=INK)
    panel_label(ax, "B")

    # ---- C: correlation by group, simulated and exact ------------------------
    ax = fig.add_subplot(gs[2])
    groups = [("Genes", gen), ("Controls, gene\nchromosomes", old), ("Controls, 17 other\nchromosomes", new),
              ("All controls", ctl)]
    for i, (lab, g) in enumerate(groups):
        r1, l1, h1 = pearson_ci(g.dm, g.dtau_sim)
        r2, l2, h2 = pearson_ci(g.dm, g.dtau_eq)
        col = BLUE if lab == "Genes" else INK2
        ax.plot([l1, h1], [i - 0.13] * 2, color=col, lw=1.2)
        ax.scatter(r1, i - 0.13, s=24, color=col, edgecolor="white", lw=0.6, zorder=3)
        ax.plot([l2, h2], [i + 0.13] * 2, color=col, lw=1.2)
        ax.scatter(r2, i + 0.13, s=24, facecolor="white", edgecolor=col, lw=1.0, zorder=3)
        matched = int((np.sign(g.dtau_sim) == -np.sign(g.dm)).sum())
        ax.text(0.0, i, "{}/{}".format(matched, len(g)), va="center", ha="right", fontsize=6, color=INK)
    ax.text(0.0, -0.75, "direction\nmatched", va="center", ha="right", fontsize=5.6, color=INK2)
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels([g[0] for g in groups])
    ax.set_ylim(len(groups) - 0.5, -1.2)
    ax.set_xlim(-1.02, 0.02)
    ax.set_xlabel("Pearson r, dwell-time vs methylation\ndifference (95% CI)")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=INK2, mec="white", ms=5, label="simulated"),
                       Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, ms=5, label="exact")],
              frameon=False, loc="center", bbox_to_anchor=(0.55, 0.5), handletextpad=0.1, borderaxespad=0.1)
    ax.set_title("Correlation by group", loc="left", color=INK)
    panel_label(ax, "C")
    for ext in ("png", "pdf"):
        fig.savefig("fig2_genes_vs_controls." + ext)
    plt.close(fig)


# =====================================================================
# Figure 3: exact closed form vs simulation; sparse landscape
# =====================================================================
def figure_equilibrium(d):
    fig = plt.figure(figsize=(178 * MM, 66 * MM))
    gs = fig.add_gridspec(1, 3, wspace=0.42, left=0.07, right=0.985, bottom=0.2, top=0.88)

    # ---- A: dwell-time difference, simulated vs exact -------------------------
    ax = fig.add_subplot(gs[0])
    ax.errorbar(d.dtau_eq, d.it_diff, yerr=[d.it_diff - d.it_lo, d.it_hi - d.it_diff], fmt="none",
                ecolor=GRID, elinewidth=0.6, zorder=1)
    ax.scatter(d.dtau_eq, d.it_diff, s=8, color=INK2, lw=0, zorder=2)
    a = d[d.locus == "ACTB"].iloc[0]
    ax.scatter(a.dtau_eq, a.it_diff, s=26, color=BLUE, edgecolor="white", lw=0.6, zorder=3)
    ax.annotate("ACTB", (a.dtau_eq, a.it_diff), (a.dtau_eq + 0.09, a.it_diff - 0.07), fontsize=6, color=BLUE,
                fontstyle="italic", arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.5, shrinkB=2))
    identity(ax, -0.2, 0.33)
    r = stats.pearsonr(d.dtau_eq, d.it_diff)[0]
    inside = ((d.dtau_eq >= d.it_lo) & (d.dtau_eq <= d.it_hi)).mean()
    ax.text(0.03, 0.97, "r = {:.3f}\nexact value inside the\nsimulated 95% CI at {:.1f}%\nof {} loci".format(
        r, 100 * inside, len(d)), transform=ax.transAxes, ha="left", va="top", fontsize=6, color=INK)
    ax.set_xlabel("Exact dwell-time difference, τ$_{eq}$ (s)")
    ax.set_ylabel("Simulated dwell-time difference (s)")
    ax.set_title("Dwell time: simulation = closed form", loc="left", color=INK)
    panel_label(ax, "A")

    # ---- B: bound fraction, simulated vs exact --------------------------------
    ax = fig.add_subplot(gs[1])
    txt = []
    for cell, col, mk, fb in [("K562", BLUE, "o", "fraction_bound_k562"),
                              ("GM12878", ORANGE, "s", "fraction_bound_gm12878")]:
        te = d["interp_tau_eq_" + cell]
        exact = te / (te + 1 / K_ON)
        ax.scatter(exact, d[fb], s=9, color=col, marker=mk, lw=0, alpha=0.8, label=cell, zorder=2)
        txt.append("{}: median ratio {:.3f}".format(cell, np.median(d[fb] / exact)))
    identity(ax, 0.32, 0.70)
    ax.text(0.97, 0.03, "\n".join(txt), transform=ax.transAxes, ha="right", va="bottom", fontsize=6, color=INK)
    ax.set_xlabel("Exact bound fraction, τ$_{eq}$/(τ$_{eq}$ + 1/k$_{on}$)")
    ax.set_ylabel("Simulated fraction of time bound")
    ax.set_title("Bound fraction: same identity", loc="left", color=INK)
    ax.legend(frameon=False, loc="upper left", handletextpad=0.1, borderaxespad=0.1)
    panel_label(ax, "B")

    # ---- C: sparse vs interpolated landscape, exact ---------------------------
    ax = fig.add_subplot(gs[2])
    half = float(np.median((d.sp_hi - d.sp_lo) / 2)) * 1000
    ax.axhspan(-half, half, color=GRID, alpha=0.6, lw=0, zorder=0)
    ax.text(0.02, half + 2, "simulation 95% CI half-width (±{:.0f} ms)".format(half), fontsize=5.6, color=INK2,
            transform=ax.get_yaxis_transform(), va="bottom")
    ax.scatter(d.dtau_eq * 1000, d.dtau_eq_sp * 1000, s=9, color=ORANGE, lw=0, alpha=0.85, zorder=2)
    g = d[d.gene]
    ax.scatter(g.dtau_eq * 1000, g.dtau_eq_sp * 1000, s=24, color=BLUE, edgecolor="white", lw=0.6, zorder=3)
    zero_line(ax)
    zero_line(ax, vertical=False)
    ax.set_ylim(-60, 60)
    m1, m2 = d.dtau_eq.abs().median() * 1000, d.dtau_eq_sp.abs().median() * 1000
    r_sp = stats.pearsonr(d.dm_sp, d.dtau_eq_sp)[0]
    ax.text(0.97, 0.03, ("median |Δτ|: {:.0f} → {:.1f} ms\nr with own Δm = {:.3f}\n(blue: genes)".format(m1, m2, r_sp)).replace("-", "−"),
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6, color=INK)
    ax.set_xlabel("Exact Δτ, interpolated landscape (ms)")
    ax.set_ylabel("Exact Δτ, sparse landscape (ms)")
    ax.set_title("Sparse landscape: effects shrink", loc="left", color=INK)
    panel_label(ax, "C")
    for ext in ("png", "pdf"):
        fig.savefig("fig3_equilibrium." + ext)
    plt.close(fig)


# =====================================================================
# Supplementary Figure S5: absolute dwell times vs tau_eq and tau_flat
# =====================================================================
def figure_s5(d):
    fig = plt.figure(figsize=(178 * MM, 74 * MM))
    gs = fig.add_gridspec(1, 2, wspace=0.3, left=0.08, right=0.98, bottom=0.17, top=0.88)
    for k, (key, lab, title) in enumerate([("interp_tau_eq_", "Exact τ$_{eq}$ = ⟨e$^{-U}$⟩/k$_{off,0}$ (s)",
                                            "Equilibrium closed form (exact)"),
                                           ("interp_tau_flat_", "Flat-window τ$_{flat}$ = e$^{-U_{max}\\bar m}$/k$_{off,0}$ (s)",
                                            "Flat-window approximation")]):
        ax = fig.add_subplot(gs[k])
        txt = []
        for cell, col, mk in [("K562", BLUE, "o"), ("GM12878", ORANGE, "s")]:
            x, y = d[key + cell], d["sim_dwell_" + cell]
            ax.scatter(x, y, s=10, color=col, marker=mk, lw=0, alpha=0.8, label=cell, zorder=2)
            txt.append("{}: r = {:.3f}, median ratio {:.3f}".format(cell, stats.pearsonr(x, y)[0], np.median(y / x)))
        identity(ax, 0.1, 0.55)
        ax.text(0.97, 0.03, "\n".join(txt), transform=ax.transAxes, ha="right", va="bottom", fontsize=6, color=INK)
        ax.set_xlabel(lab)
        ax.set_ylabel("Simulated mean dwell time (s)")
        ax.set_title(title, loc="left", color=INK)
        ax.legend(frameon=False, loc="upper left", handletextpad=0.1)
        panel_label(ax, "AB"[k])
    for ext in ("png", "pdf"):
        fig.savefig("fig_meanfield_check." + ext)
    plt.close(fig)


# =====================================================================
# Figure 5 (CTCF): panel C CIs computed exactly as in Table S14
# =====================================================================
def figure_ctcf():
    sc = pd.read_csv("ctcf_anchored_scan.csv")
    mc = sc[sc.motif_has_cpg.astype(bool) & sc.motif_meth_K562.notna() & sc.motif_meth_GM12878.notna()].copy()
    mc["d_meth"] = mc.motif_meth_K562 - mc.motif_meth_GM12878
    sel = pd.concat([mc[mc.cls == k].sample(n=n, random_state=SEED)
                     for k, n in [("K562_up", 30), ("GM12878_up", 30), ("shared", 20)]])
    want = {"{}:{}".format(r.chrom, int(r.motif_center)) for r in sel.itertuples()}
    sim = pd.read_csv("ctcf_anchored_sim.csv")
    sim = sim[sim.site.isin(want)].copy()
    cis = table_s14_cis(sim)

    fig = plt.figure(figsize=(178 * MM, 78 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05], wspace=0.6,
                          left=0.075, right=0.975, bottom=0.33, top=0.9)
    cls_style = {"K562_up": ("K562-higher", BLUE, "o"),
                 "GM12878_up": ("GM12878-higher", ORANGE, "s"),
                 "shared": ("Shared", AQUA, "D")}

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
    rho = stats.spearmanr(mc.d_meth, mc.log2_ratio)[0]
    ax.text(0.97, 0.97, "ρ = {:.2f}\nn = {:,}".format(rho, len(mc)).replace("-", "−"), transform=ax.transAxes,
            ha="right", va="top", fontsize=6.5, color=INK)
    zero_line(ax)
    zero_line(ax, vertical=False)
    ax.set_xlabel("Motif methylation, K562 − GM12878")
    ax.set_ylabel("CTCF ChIP-seq, log$_2$(K562 / GM12878)")
    ax.set_title("Data-only positive control", loc="left", color=INK)
    panel_label(ax, "A")

    ax = fig.add_subplot(gs[1])
    for k, (l, col, mk) in cls_style.items():
        s = sim[sim.cls == k]
        ax.scatter(s.local_occ_diff * 100, s.log2_ratio, s=16, color=col, marker=mk,
                   edgecolor="white", lw=0.5, label="{} (n = {})".format(l, len(s)), zorder=3)
    rho = stats.spearmanr(sim.local_occ_diff, sim.log2_ratio)[0]
    ax.set_title("Model vs ChIP-seq (ρ = {:+.2f})".format(rho), loc="left", color=INK)
    zero_line(ax)
    zero_line(ax, vertical=False)
    ax.set_xlabel("Simulated local occupancy,\nK562 − GM12878 (% of time)")
    ax.set_ylabel("CTCF ChIP-seq, log$_2$(K562 / GM12878)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.31), ncol=1,
              handletextpad=0.2, labelspacing=0.3)
    panel_label(ax, "B")

    ax = fig.add_subplot(gs[2])
    items = [("Motif methylation\n(sign reversed)", -cis["mm"][0], -cis["mm"][2], -cis["mm"][1], INK2, "o"),
             ("Simulated local\noccupancy", *cis["lo"], BLUE, "s"),
             ("Simulated window\ndwell time", *cis["dw"], BLUE, "^"),
             ("Local occupancy,\nmotif methylation\nheld fixed", *cis["partial"], ORANGE, "D")]
    for i, (l, r_, lo, hi, col, mk) in enumerate(items):
        ax.plot([lo, hi], [i, i], color=col, lw=1.2)
        ax.scatter(r_, i, s=26, color=col, marker=mk, edgecolor="white", lw=0.6, zorder=3)
        ax.text(hi + 0.03, i, "{:+.2f}".format(r_), va="center", fontsize=6, color=INK)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([it[0] for it in items])
    ax.invert_yaxis()
    ax.set_xlim(-0.3, 0.7)
    zero_line(ax)
    ax.set_xlabel("Spearman ρ with ChIP-seq\n(bootstrap 95% CI)")
    ax.set_title("What predicts CTCF occupancy", loc="left", color=INK)
    panel_label(ax, "C")
    for ext in ("png", "pdf"):
        fig.savefig("fig_ctcf_80sites_superseded." + ext)
    plt.close(fig)
    return cis


def table_s14_cis(c):
    """Same random stream and call order as make_supp_tables_v2.py (Table S14), plus the
    partial-correlation CI from its own stream, so figure, table and text agree."""
    rng = np.random.default_rng(1)

    def boot(x, y):
        v = c[[x, y]].values
        return np.percentile([stats.spearmanr(*v[rng.integers(0, len(v), len(v))].T)[0]
                              for _ in range(5000)], [2.5, 97.5])

    out = {}
    for key, x, y in [("mm", "motif_meth_diff", "log2_ratio"), ("lo_mm", "local_occ_diff", "motif_meth_diff"),
                      ("lo", "local_occ_diff", "log2_ratio"), ("dw", "dwell_diff", "log2_ratio")]:
        r = stats.spearmanr(c[x], c[y])[0]
        lo, hi = boot(x, y)
        out[key] = (r, lo, hi)

    def part(df):
        rk = df[["local_occ_diff", "log2_ratio", "motif_meth_diff"]].rank()
        rx = smf.ols("local_occ_diff~motif_meth_diff", rk).fit().resid
        ry = smf.ols("log2_ratio~motif_meth_diff", rk).fit().resid
        return stats.pearsonr(rx, ry)[0]

    rng2 = np.random.default_rng(1)
    vals = [part(c.iloc[rng2.integers(0, len(c), len(c))]) for _ in range(5000)]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    out["partial"] = (part(c), lo, hi)
    return out


if __name__ == "__main__":
    d = load()
    figure_genes_vs_controls(d)
    figure_equilibrium(d)
    figure_s5(d)
    cis = figure_ctcf()
    print("Figures written: fig2_genes_vs_controls, fig3_equilibrium, fig_meanfield_check, "
          "fig_ctcf_80sites_superseded (.png, .pdf); Figure 5 comes from ctcf_scale_followup.py")
    for k, (r, lo, hi) in cis.items():
        print("  CTCF {:8s} rho = {:+.3f}  95% CI [{:+.3f}, {:+.3f}]".format(k, r, lo, hi))
