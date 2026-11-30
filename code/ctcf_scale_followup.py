#!/usr/bin/env python3
"""
ctcf_scale_followup.py -- what carries the CTCF signal: motif CpGs, nearby methylation, or the model?

The exact closed form at all 2,093 CTCF sites gave local occupancy rho = +0.38 with ChIP-seq,
better than motif methylation (rho = -0.30), with a partial rho of +0.25 after holding motif
methylation fixed. In this model local occupancy is a Boltzmann average of methylation within
50 bp of the motif, so the extra information must be methylation near the motif. This script
tests that directly and asks at which scale methylation best predicts CTCF occupancy:

  1. Plain methylation averages (no model) over motif centre +/- w bp, w = 25 ... 5,000 bp,
     next to the published motif-CpG methylation.
  2. The model's exact local occupancy over the same half-widths w (w = 50 is the published readout).
  3. Partial correlations: model vs plain +/-50 bp methylation, each with the other held fixed.
  4. A new Figure 5 (2 x 2) and Supplementary Table S17.

Run in meth-data after closed_form_checks.py (it reuses wgbs_extract_*.csv.gz and
ctcf_closed_form_sites.csv; no simulation, about 1-4 minutes on one core):
    python3 ctcf_scale_followup.py 2>&1 | tee ctcf_followup_console.txt

Version 2 (30 Nov 2026): same numbers; Figure 5 layout fixed (panel D labels sit inside the
panel instead of running into panel C; plainer tick labels in A and B) and the per-site values
are written to ctcf_scale_sites.csv (Supplementary Data S18).
"""
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

import closed_form_checks as cf          # same landscape, closed form and statistics as Tables S15-S16
import make_figures_v3 as mf             # same figure style

WIDTHS = [25, 50, 100, 250, 500, 1000, 2500, 5000]   # +/-25 bp already contains every motif CpG
N_BOOT = 2000
SEED = 20261130


def need(path):
    if not os.path.exists(path):
        sys.exit("Missing {} -- run closed_form_checks.py first, in this folder.".format(path))
    return path


def site_measures(mc, idx):
    rows, t0 = [], time.time()
    for k, r in enumerate(mc.itertuples()):
        c = r.motif_center
        s, e = c - cf.HALF_WIN, c + cf.HALF_WIN
        rec = {"site": r.site, "log2_ratio": r.log2_ratio, "cls": r.cls}
        for cell in ["K562", "GM12878"]:
            rec["motif_" + cell] = cf.motif_meth(idx[cell], r.chrom, r.motif_start, 0)
            raw = cf.raw_window(idx[cell], r.chrom, s, e, 0)
            if raw is None or len(raw) < 2:
                continue
            land = cf.build("interp", raw, s, e)
            pos = land["pos"].to_numpy()
            f = land["smooth_meth"].to_numpy()
            w8 = np.exp(-land["U_x"].to_numpy())
            tau = w8.mean() / cf.K_OFF0
            norm = (cf.K_ON / cf.K_OFF0) / len(w8) / (1.0 + cf.K_ON * tau)
            rec["tau_" + cell] = tau
            rp, rm = raw["pos"].to_numpy(), raw["meth_fraction"].to_numpy()
            for w in WIDTHS:
                sel = np.abs(pos - c) <= w
                rec["occ{}_{}".format(w, cell)] = float(w8[sel].sum() * norm)       # model: exact occupancy within +/- w
                rec["land{}_{}".format(w, cell)] = float(f[sel].mean())            # model input averaged over +/- w
                rs = np.abs(rp - c) <= w
                rec["raw{}_{}".format(w, cell)] = float(rm[rs].mean()) if rs.any() else np.nan   # plain CpG average
        rows.append(rec)
        if (k + 1) % 500 == 0:
            print("    {}/{} sites ({:.0f} s)".format(k + 1, len(mc), time.time() - t0))
    d = pd.DataFrame(rows)
    d["d_motif"] = d.motif_K562 - d.motif_GM12878
    d["d_tau"] = d.tau_K562 - d.tau_GM12878
    for w in WIDTHS:
        for kind in ["occ", "land", "raw"]:
            d["d_{}{}".format(kind, w)] = d["{}{}_K562".format(kind, w)] - d["{}{}_GM12878".format(kind, w)]
    return d


def main():
    for f in ["wgbs_extract_K562.csv.gz", "wgbs_extract_GM12878.csv.gz", "ctcf_closed_form_sites.csv"]:
        need(f)
    t0 = time.time()
    _, _, mc = cf.load_inputs()
    idx = {cell: cf.index_extract(pd.read_csv("wgbs_extract_{}.csv.gz".format(cell))) for cell in ["K562", "GM12878"]}
    print("Sites: {}".format(len(mc)))
    print("[1] Methylation averages and exact occupancy at {} half-widths".format(len(WIDTHS)))
    d = site_measures(mc, idx)

    prev = pd.read_csv("ctcf_closed_form_sites.csv")[["site", "dlo_interp_c0"]]
    chk = d.merge(prev, on="site")
    dev = float(np.nanmax(np.abs(chk["d_occ50"] - chk["dlo_interp_c0"])))
    print("  check: +/-50 bp occupancy vs ctcf_closed_form_sites.csv, max |difference| = {:.1e}".format(dev))

    cols = ["d_motif", "d_tau"] + ["d_{}{}".format(k, w) for k in ["raw", "land", "occ"] for w in WIDTHS]
    d = d.dropna(subset=cols + ["log2_ratio"]).reset_index(drop=True)
    d[["site", "cls", "log2_ratio"] + cols].to_csv("ctcf_scale_sites.csv", index=False, float_format="%.6g")
    n = len(d)
    occ = d["log2_ratio"].to_numpy()
    print("  complete sites: {}".format(n))

    print("[2] Spearman correlations with ChIP-seq occupancy (bootstrap {} resamples, shared indices)".format(N_BOOT))
    rng = np.random.default_rng(SEED)
    boot_idx = rng.integers(0, n, size=(N_BOOT, n))

    def rho_ci(x):
        r = stats.spearmanr(x, occ)[0]
        bs = np.array([stats.spearmanr(x[i], occ[i])[0] for i in boot_idx])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return float(r), float(lo), float(hi), bs

    profile, boots = [], {}
    for col, measure, w, sign in ([("d_motif", "motif CpGs", 2, -1)] +
                                  [("d_raw{}".format(w), "CpG average", w, -1) for w in WIDTHS] +
                                  [("d_land{}".format(w), "landscape average", w, -1) for w in WIDTHS] +
                                  [("d_occ{}".format(w), "model occupancy", w, +1) for w in WIDTHS] +
                                  [("d_tau", "model dwell time (10 kb)", 5000, +1)]):
        r, lo, hi, bs = rho_ci(d[col].to_numpy())
        boots[col] = bs
        agree = sign * r
        a_lo, a_hi = sorted([sign * lo, sign * hi])
        profile.append({"column": col, "measure": measure, "half_width_bp": w, "n": n, "rho": r,
                        "ci_lo": lo, "ci_hi": hi, "agreement": agree, "agree_lo": a_lo, "agree_hi": a_hi})
        print("  {:<26} +/-{:>5} bp  rho = {:+.3f} [{:+.3f}, {:+.3f}]".format(measure, w, r, lo, hi))
    prof = pd.DataFrame(profile)
    prof.to_csv("ctcf_scale_profile.csv", index=False)

    best_raw = prof[prof.measure == "CpG average"].sort_values("agreement", ascending=False).iloc[0]
    best_occ = prof[prof.measure == "model occupancy"].sort_values("agreement", ascending=False).iloc[0]
    diff_bs = boots["d_occ50"] - (-boots["d_raw50"])
    diff = {"model50_minus_raw50": float(np.median(diff_bs)),
            "ci": [float(v) for v in np.percentile(diff_bs, [2.5, 97.5])]}
    diff_bs2 = boots["d_occ50"] - (-boots["d_motif"])
    diff2 = {"model50_minus_motif": float(np.median(diff_bs2)),
             "ci": [float(v) for v in np.percentile(diff_bs2, [2.5, 97.5])]}
    print("  best plain average: +/-{} bp (agreement {:+.3f}); best model readout: +/-{} bp ({:+.3f})".format(
        int(best_raw.half_width_bp), best_raw.agreement, int(best_occ.half_width_bp), best_occ.agreement))
    print("  model(+/-50) minus plain(+/-50): {:+.3f} [{:+.3f}, {:+.3f}]".format(diff["model50_minus_raw50"], *diff["ci"]))
    print("  model(+/-50) minus motif CpGs:  {:+.3f} [{:+.3f}, {:+.3f}]".format(diff2["model50_minus_motif"], *diff2["ci"]))

    print("[3] Partial Spearman correlations with occupancy (bootstrap {} resamples)".format(N_BOOT))
    partials = []
    for lab, x, z in [("model occupancy | motif CpGs", "d_occ50", ["d_motif"]),
                      ("model occupancy | CpG average +/-50 bp", "d_occ50", ["d_raw50"]),
                      ("model occupancy | landscape average +/-50 bp", "d_occ50", ["d_land50"]),
                      ("CpG average +/-50 bp | motif CpGs", "d_raw50", ["d_motif"]),
                      ("motif CpGs | CpG average +/-50 bp", "d_motif", ["d_raw50"]),
                      ("model occupancy | motif CpGs, 10-kb mean", "d_occ50", ["d_motif", "d_land5000"])]:
        xv, zv = d[x].to_numpy(), [d[c].to_numpy() for c in z]
        r, p = cf.partial_spearman(xv, occ, zv)
        bs = [cf.partial_spearman(xv[i], occ[i], [v[i] for v in zv])[0] for i in boot_idx]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        partials.append({"label": lab, "rho": r, "p": p, "ci": [float(lo), float(hi)]})
        print("  {:<46} partial rho = {:+.3f} [{:+.3f}, {:+.3f}]  p = {:.2g}".format(lab, r, lo, hi, p))

    summary = {"n_sites": n, "check_max_abs_dev_occ50": dev, "profile": profile, "partials": partials,
               "best_plain_average": {"half_width_bp": int(best_raw.half_width_bp), "agreement": float(best_raw.agreement)},
               "best_model_readout": {"half_width_bp": int(best_occ.half_width_bp), "agreement": float(best_occ.agreement)},
               "difference_model50_vs_raw50": diff, "difference_model50_vs_motif": diff2,
               "n_boot": N_BOOT, "seed": SEED}
    with open("ctcf_scale_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)
    write_table(prof, partials, n)
    if os.path.exists("fig5_ctcf_sites.png") and not os.path.exists("fig5_ctcf_sites_v3.png"):
        shutil.copy("fig5_ctcf_sites.png", "fig5_ctcf_sites_v3.png")
        if os.path.exists("fig5_ctcf_sites.pdf"):
            shutil.copy("fig5_ctcf_sites.pdf", "fig5_ctcf_sites_v3.pdf")
    make_figure(mc, d, prof, partials)
    print("\nWrote ctcf_scale_sites.csv, ctcf_scale_profile.csv, ctcf_scale_summary.json, supp_tables_v4.tex "
          "(Table S17), fig5_ctcf_sites.png/.pdf (previous version kept as fig5_ctcf_sites_v3.*). {:.0f} s.".format(
              time.time() - t0))


def write_table(prof, partials, n):
    def f3(v):
        return "{:+.3f}".format(v).replace("+", "$+$").replace("-", "$-$")

    def ci(lo, hi):
        return "[{:+.2f}, {:+.2f}]".format(lo, hi).replace("+", "$+$").replace("-", "$-$")

    L = [r"\begin{table*}[!t]",
         r"\caption{\textbf{Where the CTCF signal lies: methylation scale and the model's readout.} Spearman $\rho$ "
         r"between K562-minus-GM12878 differences and the ChIP-seq occupancy ratio at the " + "{:,}".format(n) +
         r" CTCF sites with a measured motif CpG. CpG average: mean methylation of the measured CpGs within $\pm w$ of "
         r"the motif centre (no model). Landscape average: the model's input landscape averaged over $\pm w$. Model "
         r"occupancy: exact fraction of time bound within $\pm w$ (Section~S1.5; $w=50$~bp is the readout of "
         r"Table~S16). Bottom: partial $\rho$ with occupancy, the variable after the bar held fixed. 95\% CIs from "
         r"2,000 bootstrap resamples.}",
         r"\label{tab:s17}", r"\centering\small", r"\begin{tabular}{rrrr}", r"\toprule",
         r"$\pm w$ (bp) & CpG average $\rho$ & landscape average $\rho$ & model occupancy $\rho$ \\", r"\midrule"]
    mot = prof[prof.measure == "motif CpGs"].iloc[0]
    L.append(r"motif CpGs & {} {} & & \\".format(f3(mot.rho), ci(mot.ci_lo, mot.ci_hi)))
    for w in WIDTHS:
        a = prof[(prof.measure == "CpG average") & (prof.half_width_bp == w)].iloc[0]
        b = prof[(prof.measure == "landscape average") & (prof.half_width_bp == w)].iloc[0]
        c = prof[(prof.measure == "model occupancy") & (prof.half_width_bp == w)].iloc[0]
        L.append(r"{:,} & {} {} & {} {} & {} {} \\".format(w, f3(a.rho), ci(a.ci_lo, a.ci_hi), f3(b.rho),
                                                            ci(b.ci_lo, b.ci_hi), f3(c.rho), ci(c.ci_lo, c.ci_hi)))
    t = prof[prof.measure == "model dwell time (10 kb)"].iloc[0]
    L.append(r"10-kb dwell time & & & {} {} \\".format(f3(t.rho), ci(t.ci_lo, t.ci_hi)))
    L += [r"\midrule", r"\multicolumn{3}{l}{Partial correlation with occupancy} & partial $\rho$ [95\% CI] \\", r"\midrule"]
    for p in partials:
        L.append(r"\multicolumn{3}{l}{" + p["label"].replace("+/-", r"$\pm$").replace("|", r"$\mid$") + r"} & " +
                 "{} {}".format(f3(p["rho"]), ci(*p["ci"])) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    with open("supp_tables_v4.tex", "w") as f:
        f.write("\n".join(L) + "\n")


def binned(ax, x, y, color):
    nz = pd.DataFrame({"x": x, "y": y})
    nz = nz[nz.x.abs() > 1e-12]
    bins = np.unique(np.quantile(nz.x, np.linspace(0, 1, 9)))
    nz = nz.assign(b=pd.cut(nz.x, bins, include_lowest=True))
    g = nz.groupby("b", observed=True)
    xm, ym = g.x.median(), g.y.median()
    ax.vlines(xm, g.y.quantile(0.25), g.y.quantile(0.75), color=color, lw=1.2)
    ax.plot(xm, ym, color=color, lw=1.4, marker="o", ms=4, mec="white", mew=0.6)


def make_figure(mc, d, prof, partials):
    from matplotlib.ticker import MaxNLocator
    plt = mf.plt
    fig = plt.figure(figsize=(178 * mf.MM, 150 * mf.MM))
    gs = fig.add_gridspec(2, 2, wspace=0.32, hspace=0.52, left=0.105, right=0.98, bottom=0.085, top=0.95)

    # ---- A: data-only positive control (as before) -------------------------
    ax = fig.add_subplot(gs[0, 0])
    ax.scatter(d.d_motif, d.log2_ratio, s=3, color=mf.INK2, alpha=0.18, lw=0, rasterized=True)
    binned(ax, d.d_motif, d.log2_ratio, mf.BLUE)
    rho = stats.spearmanr(d.d_motif, d.log2_ratio)[0]
    ax.text(0.97, 0.97, ("ρ = {:.2f}\nn = {:,}".format(rho, len(d))).replace("-", "−"), transform=ax.transAxes,
            ha="right", va="top", fontsize=6.5, color=mf.INK)
    mf.zero_line(ax)
    mf.zero_line(ax, vertical=False)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax.set_xlabel("Motif methylation, K562 − GM12878")
    ax.set_ylabel("CTCF ChIP-seq, log$_2$(K562 / GM12878)")
    ax.set_title("Data-only positive control", loc="left", color=mf.INK)
    mf.panel_label(ax, "A")

    # ---- B: exact model occupancy at all sites ------------------------------
    ax = fig.add_subplot(gs[0, 1])
    x = d.d_occ50 * 100
    ax.scatter(x, d.log2_ratio, s=3, color=mf.INK2, alpha=0.18, lw=0, rasterized=True)
    binned(ax, x, d.log2_ratio, mf.ORANGE)
    rho = stats.spearmanr(d.d_occ50, d.log2_ratio)[0]
    ax.text(0.03, 0.97, ("ρ = {:+.2f}\nn = {:,}".format(rho, len(d))).replace("-", "−"), transform=ax.transAxes,
            ha="left", va="top", fontsize=6.5, color=mf.INK)
    mf.zero_line(ax)
    mf.zero_line(ax, vertical=False)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax.set_xlabel("Exact local occupancy (±50 bp),\nK562 − GM12878 (% of time)")
    ax.set_ylabel("CTCF ChIP-seq, log$_2$(K562 / GM12878)")
    ax.set_title("Model readout at the binding site", loc="left", color=mf.INK)
    mf.panel_label(ax, "B")

    # ---- C: scale profile ---------------------------------------------------
    ax = fig.add_subplot(gs[1, 0])
    for measure, col, mk, lab in [("CpG average", mf.INK2, "o", "CpG methylation average (no model)"),
                                  ("model occupancy", mf.ORANGE, "s", "Model occupancy of the region (exact)")]:
        p = prof[prof.measure == measure].sort_values("half_width_bp")
        ax.fill_between(p.half_width_bp, p.agree_lo, p.agree_hi, color=col, alpha=0.15, lw=0)
        ax.plot(p.half_width_bp, p.agreement, color=col, marker=mk, ms=4, mec="white", mew=0.5, lw=1.2, label=lab)
    m = prof[prof.measure == "motif CpGs"].iloc[0]
    ax.errorbar([4], [m.agreement], yerr=[[m.agreement - m.agree_lo], [m.agree_hi - m.agreement]], fmt="D",
                color=mf.BLUE, ms=4.5, mec="white", mew=0.5, elinewidth=1, label="Motif CpGs only")
    t = prof[prof.measure == "model dwell time (10 kb)"].iloc[0]
    ax.errorbar([5000 * 1.35], [t.agreement], yerr=[[t.agreement - t.agree_lo], [t.agree_hi - t.agreement]], fmt="^",
                color=mf.ORANGE, ms=4.5, mec="white", mew=0.5, elinewidth=1, label="Model 10-kb dwell time")
    ax.set_xscale("log")
    ax.set_xticks([4, 25, 50, 100, 500, 1000, 5000])
    ax.set_xticklabels(["motif", "25", "50", "100", "500", "1k", "5k"])
    ax.minorticks_off()
    ax.axvline(50, color=mf.GRID, lw=0.8, zorder=0)
    ax.set_xlabel("Half-width around the motif centre (bp, log scale)")
    ax.set_ylabel("Agreement with ChIP-seq, Spearman ρ\n(sign reversed for methylation)")
    ax.set_title("Scale of the methylation signal", loc="left", color=mf.INK)
    ax.legend(frameon=False, loc="best", handletextpad=0.3, fontsize=5.8)
    mf.panel_label(ax, "C")

    # ---- D: partial correlations, labels inside the panel --------------------
    ax = fig.add_subplot(gs[1, 1])
    show = [("model occupancy | motif CpGs", "Model occupancy, motif CpGs held fixed", mf.ORANGE),
            ("CpG average +/-50 bp | motif CpGs", "CpG average ±50 bp, motif CpGs held fixed", mf.INK2),
            ("model occupancy | CpG average +/-50 bp", "Model occupancy, CpG average ±50 bp held fixed", mf.ORANGE),
            ("motif CpGs | CpG average +/-50 bp", "Motif CpGs, CpG average ±50 bp held fixed", mf.BLUE)]
    P = {p["label"]: p for p in partials}
    xs_all = []
    for i, (key, lab, col) in enumerate(show):
        p = P[key]
        r = p["rho"]
        lo, hi = p["ci"]
        if not key.startswith("model"):            # methylation measures: show agreement (sign reversed)
            r, lo, hi = -r, -hi, -lo
        ax.plot([lo, hi], [i, i], color=col, lw=1.2)
        ax.scatter(r, i, s=26, color=col, edgecolor="white", lw=0.6, zorder=3,
                   marker="s" if key.startswith("model") else "D")
        xs_all.extend([lo, hi])
        ax.text(max(hi, 0) + 0.015, i, "{:+.2f}".format(r).replace("-", "−"), va="center", fontsize=6, color=mf.INK)
        ax.text(0.02, i - 0.36, lab, transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=6.2, color=mf.INK2, bbox=dict(facecolor="white", edgecolor="none", pad=0.4), zorder=4)
    ax.set_yticks([])
    ax.set_ylim(len(show) - 0.5, -0.8)                # inverted: first row at the top, room for its label
    ax.set_xlim(min(-0.05, min(xs_all) - 0.03), max(xs_all) + 0.1)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    mf.zero_line(ax)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Partial Spearman ρ with ChIP-seq, 95% CI\n(sign reversed for methylation)")
    ax.set_title("What each measure adds", loc="left", color=mf.INK)
    mf.panel_label(ax, "D")
    for ext in ("png", "pdf"):
        fig.savefig("fig5_ctcf_sites." + ext)
    plt.close(fig)


if __name__ == "__main__":
    main()
