#!/usr/bin/env python3
"""
make_fig_reactivation.py -- main-text Figure 6 (fig6_reactivation.png) and Supplementary Tables S23-S30
(supp_tables_v6.tex) from the reactivation-kit result files. Nothing goes online.

Run from meth-data:
    python3 make_fig_reactivation.py                       # reads rk_out/, writes into to_overleaf/
    python3 make_fig_reactivation.py --rk-out DIR --out DIR

Needs numpy and matplotlib. Reads: K562_5aza/R04_cohort.json, R05_solver.json, R06_models.json, R07_shuffle.json,
R08_spacing.json, R14_linear.json; external/<contrast>/R11_external.json and R14_linear.json;
failures/R12_failures.json; reports/R05_solver_scores_K562_5aza.txt.
"""
import argparse
import json
import math
import os
import re

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

EXT = ["HCT116_DKO_Maurano2015", "HCT116_DKO_Spracklin2023", "HCT116_5aza_Spracklin2023",
       "HCT116_DNMT1i_Roseman2025", "K562_DNMT1i_Roseman2025"]
GREY, BLUE, ORANGE, OCC, BLACK, BASE = "#5a5a5a", "#2a78d6", "#e8661f", "#f4a66e", "#1e1e1e", "#9a9a9a"
MS = 4.6


def load(rk):
    J = lambda *p: json.load(open(os.path.join(rk, *p)))  # noqa: E731
    R = {"r04": J("K562_5aza", "R04_cohort.json"), "r05": J("K562_5aza", "R05_solver.json"),
         "r06": J("K562_5aza", "R06_models.json"), "r07": J("K562_5aza", "R07_shuffle.json"),
         "r08": J("K562_5aza", "R08_spacing.json"), "r14": J("K562_5aza", "R14_linear.json"),
         "r12": J("failures", "R12_failures.json"),
         "r11": {c: J("external", c, "R11_external.json") for c in EXT},
         "r14x": {c: J("external", c, "R14_linear.json") for c in EXT},
         "rep05": open(os.path.join(rk, "reports", "R05_solver_scores_K562_5aza.txt")).read()}
    return R


def m(b, k, met="AP"):
    v = b["models"][k][met]
    return v["est"], v["ci"][0], v["ci"][1]


def d(b, k, met="AP"):
    v = b["diffs"][k][met]
    return v["est"], v["ci"][0], v["ci"][1], v.get("p_one_sided")


# ------------------------------------------------------------------------------------------- figure
def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "normal",
                         "xtick.direction": "out", "ytick.direction": "out", "savefig.dpi": 600,
                         "savefig.bbox": "tight", "savefig.pad_inches": 0.01, "pdf.fonttype": 42})


def dot(ax, y, est, lo, hi, color, marker, ms=MS, lw=1.3, z=3):
    ax.plot([lo, hi], [y, y], color=color, lw=lw, solid_capstyle="butt", zorder=z)
    ax.plot([est], [y], marker=marker, ms=ms, color=color, mfc=color,
            mec=color if color != OCC else "#c4581a", mew=1.0, zorder=z + 1, ls="none")


def letter(ax, s):
    ax.text(-0.18, 1.02, s, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="right", va="bottom")


def figure(R, path):
    r06, r07, r08, r14, r11, r14x = R["r06"], R["r07"], R["r08"], R["r14"], R["r11"], R["r14x"]
    b, bl = r06["bootstrap"], r14["bootstrap"]
    style()
    fig = plt.figure(figsize=(7.0, 5.9))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 0.78, 1.0], hspace=0.78, wspace=0.66,
                          left=0.205, right=0.982, top=0.955, bottom=0.085)
    axA, axB = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    axC, axD = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    axE, axF = fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1])
    # A: competing models, K562 held-out chromosomes
    rowsA = [("A", b, "A", GREY, "o"), ("B = A + flank bands", b, "B", BLUE, "o"),
             ("C = B + search time", b, "C", ORANGE, "o"), (r"C$_{\rm occ}$ = B + occupancy", b, "Cocc", OCC, "o"),
             (r"A$_{\rm lin}$", bl, "A_lin", GREY, "s"), (r"B$_{\rm lin}$", bl, "B_lin", BLUE, "s"),
             (r"C$_{\rm lin}$", bl, "C_lin", ORANGE, "s")]
    ysA = [7.6, 6.6, 5.6, 4.6, 2.4, 1.4, 0.4]
    for (lab, bb, k, col, mk), y in zip(rowsA, ysA):
        est, lo, hi = m(bb, k)
        dot(axA, y, est, lo, hi, col, mk)
    axA.set_yticks(ysA)
    axA.set_yticklabels([r[0] for r in rowsA])
    axA.tick_params(axis="y", length=0)
    for yy, txt in ((8.55, "gradient boosting"), (3.35, "L1-logistic")):
        axA.text(-0.03, yy, txt, transform=axA.get_yaxis_transform(), ha="right", va="center", fontsize=8,
                 color=GREY, style="italic")
    axA.set_ylim(-0.3, 9.0)
    axA.set_xlim(0, 0.12)
    axA.set_xlabel("Average precision (95% CI)")
    axA.set_title("Extra features add no accuracy", loc="left")
    # B: paired differences
    rowsB = [(d(b, "B-A"), BLUE, "o", "B − A (flank bands)"), (d(b, "C-B"), ORANGE, "o", "C − B (search time)"),
             (d(b, "Cocc-B"), OCC, "o", r"C$_{\rm occ}$ − B (occupancy)"),
             (d(bl, "B_lin-A_lin"), BLUE, "s", r"B$_{\rm lin}$ − A$_{\rm lin}$ (flank bands)"),
             (d(bl, "C_lin-B_lin"), ORANGE, "s", r"C$_{\rm lin}$ − B$_{\rm lin}$ (search time)"),
             (d(bl, "A_lin-A"), BLACK, "s", r"A$_{\rm lin}$ − A (learner)")]
    ysB = [5.0, 4.0, 3.0, 2.0, 1.0, 0.0]
    axB.axvline(0, color=BASE, lw=0.8, zorder=1)
    for (t, col, mk, lab), y in zip(rowsB, ysB):
        dot(axB, y, t[0], t[1], t[2], col, mk)
    axB.set_yticks(ysB)
    axB.set_yticklabels([r[3] for r in rowsB])
    axB.tick_params(axis="y", length=0)
    axB.set_ylim(-0.6, 5.6)
    axB.set_xlim(-0.022, 0.055)
    axB.set_xlabel("Difference in average precision")
    axB.set_title("Only a change of learner helps", loc="left")
    # C: within-band shuffle test
    st = r07["stacked"]
    null = np.array(st["joint_null"], float)
    axC.plot(null, np.random.default_rng(1).uniform(0.38, 0.80, len(null)), "o", ms=3.6, color=BASE, mec="white",
             mew=0.4, zorder=3)
    axC.axvline(st["real"], color=ORANGE, lw=1.6, zorder=4)
    axC.axvline(st["B_only"], color=BLUE, lw=1.3, ls=(0, (3, 2)), zorder=4)
    axC.set_ylim(0, 1.25)
    axC.set_yticks([])
    axC.spines["left"].set_visible(False)
    axC.set_xlim(0.03985, 0.04095)
    axC.set_xticks([0.0400, 0.0404, 0.0408])
    axC.set_xticklabels(["0.0400", "0.0404", "0.0408"])
    axC.set_xlabel("Average precision, B + search-time score")
    axC.text(st["real"] - 0.00001, 1.0, "real score", color=ORANGE, ha="right", va="bottom", fontsize=8)
    axC.text(st["B_only"] - 0.00001, 1.0, "B alone", color=BLUE, ha="right", va="bottom", fontsize=8)
    axC.text(0.04012, 0.03, "20 shuffles\np = {:.2f}".format(st["p_joint"]), color=GREY, ha="left", va="bottom",
             fontsize=8)
    axC.set_title("Within-band shuffles change nothing", loc="left")
    # D: one band added to A
    prof = r08["profile"]
    bands = ["3-25 bp", "25-50 bp", "50-100 bp", "100-200 bp", "200-400 bp", "400-700 bp", "700-1000 bp",
             "1000-2000 bp", "2000-5000 bp"]
    xl = ["3–25", "25–50", "50–100", "100–200", "200–400", "400–700", "0.7–1k", "1–2k", "2–5k"]
    axD.axhline(0, color=BASE, lw=0.8, zorder=1)
    for i, k in enumerate(bands):
        lo, hi = prof[k]["ci"]
        axD.plot([i, i], [lo, hi], color=BLUE, lw=1.3, zorder=3)
        axD.plot([i], [prof[k]["est"]], "o", ms=MS, color=BLUE, mec=BLUE, zorder=4)
    axD.set_xticks(range(len(bands)))
    axD.set_xticklabels(xl, rotation=40, ha="right", rotation_mode="anchor")
    axD.set_xlim(-0.6, len(bands) - 0.4)
    axD.set_ylim(-0.02, 0.024)
    axD.set_yticks([-0.02, -0.01, 0, 0.01, 0.02])
    axD.set_ylabel("Gain over A")
    axD.set_xlabel("Band added to A (bp from motif edge)")
    axD.set_title("No single band adds to model A", loc="left")
    # E: frozen models in the external contrasts (log scale)
    labels = {"HCT116_DKO_Maurano2015": "HCT116 DKO, Maurano", "HCT116_DKO_Spracklin2023": "HCT116 DKO, Spracklin",
              "HCT116_5aza_Spracklin2023": "HCT116 5-aza, Spracklin",
              "HCT116_DNMT1i_Roseman2025": "HCT116 DNMT1i, Roseman", "K562_DNMT1i_Roseman2025": "K562 DNMT1i, Roseman*"}
    kfmt = lambda n: "{:,}".format(n) if n < 1000 else "{:.1f}k".format(n / 1000)  # noqa: E731
    ysE = [4, 3, 2, 1, 0]
    ylabE = []
    for c, y in zip(EXT, ysE):
        ev = "chromosome_held_out" if c.startswith("K562") else "all"
        bb, L = r11[c]["evaluation"][ev], r14x[c][ev]
        ylabE.append("{}\n{} gained".format(labels[c], kfmt(bb["n_pos"])))
        axE.plot([bb["prevalence"]], [y], marker="|", ms=8, mew=1.6, color=BASE, ls="none", zorder=3)
        est, lo, hi = m(bb, "C")
        dot(axE, y + 0.19, est, lo, hi, ORANGE, "o", ms=4.2)
        est, lo, hi = m(L, "A_lin")
        dot(axE, y - 0.19, est, lo, hi, GREY, "s", ms=4.2)
    axE.set_xscale("log")
    axE.set_xlim(1.5e-5, 0.6)
    axE.set_xticks([1e-4, 1e-3, 1e-2, 1e-1])
    axE.set_xticklabels(["0.01%", "0.1%", "1%", "10%"])
    axE.minorticks_off()
    axE.set_yticks(ysE)
    axE.set_yticklabels(ylabE, linespacing=1.0)
    axE.tick_params(axis="y", length=0)
    axE.set_ylim(-0.6, 5.45)
    axE.set_xlabel("Average precision or base rate (log scale)")
    axE.set_title("Frozen models far exceed base rates", loc="left")
    hE = [Line2D([], [], color=BASE, marker="|", ms=8, mew=1.6, ls="none", label="base rate"),
          Line2D([], [], color=ORANGE, marker="o", ms=MS, ls="-", lw=1.3, label="C, boosting"),
          Line2D([], [], color=GREY, marker="s", ms=MS, ls="-", lw=1.3, label=r"A$_{\rm lin}$")]
    axE.legend(handles=hE, loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=3, frameon=False,
               handletextpad=0.4, columnspacing=0.9, borderaxespad=0.05, fontsize=8)
    # F: what search time and bands add in the external contrasts
    axF.axvline(0, color=BASE, lw=0.8, zorder=1)
    for c, y in zip(EXT, ysE):
        ev = "chromosome_held_out" if c.startswith("K562") else "all"
        t = d(r11[c]["evaluation"][ev], "C-B")
        dot(axF, y + 0.19, t[0], t[1], t[2], ORANGE, "o", ms=4.2)
        t = d(r14x[c][ev], "B_lin-A_lin")
        dot(axF, y - 0.19, t[0], t[1], t[2], BLUE, "s", ms=4.2)
    axF.set_yticks(ysE)
    axF.set_yticklabels([])
    axF.tick_params(axis="y", length=0)
    axF.set_ylim(-0.6, 5.45)
    axF.set_xlim(-0.032, 0.022)
    axF.set_xlabel("Difference in average precision")
    axF.set_title("Search time and bands add nothing", loc="left")
    hF = [Line2D([], [], color=ORANGE, marker="o", ms=MS, ls="-", lw=1.3, label="C − B"),
          Line2D([], [], color=BLUE, marker="s", ms=MS, ls="-", lw=1.3, label=r"B$_{\rm lin}$ − A$_{\rm lin}$")]
    axF.legend(handles=hF, loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False,
               handletextpad=0.4, columnspacing=1.2, borderaxespad=0.05, fontsize=8)
    for ax, s in zip([axA, axB, axC, axD, axE, axF], "ABCDEF"):
        letter(ax, s)
    fig.savefig(path)
    plt.close(fig)


# ------------------------------------------------------------------------------------------- tables
def sg(x, nd=4):
    s = "{:.{}f}".format(abs(x), nd)
    if float(s) == 0:
        return s
    return ("$-$" if x < 0 else "") + s


def sgn(x, nd=4):
    s = "{:.{}f}".format(abs(x), nd)
    if float(s) == 0:
        return s
    return ("$-$" if x < 0 else "$+$") + s


def ci(lo, hi, nd=4, signed=False):
    f_ = sgn if signed else sg
    return "[{}, {}]".format(f_(lo, nd), f_(hi, nd))


def pv(p):
    if p is None:
        return "--"
    if p <= 0.0011:
        return "$\\leq$0.001"
    return "{:.3f}".format(p) if p < 0.995 else "{:.2f}".format(p) if p < 1 else "1"


def mm_(bb, k, met="AP", nd=4):
    v = bb["models"][k][met]
    return "{} {}".format(sg(v["est"], nd), ci(*v["ci"], nd))


def dd_(bb, k, met="AP", nd=4, withp=True):
    v = bb["diffs"][k][met]
    s = "{} {}".format(sgn(v["est"], nd), ci(*v["ci"], nd, signed=True))
    return (s, pv(v.get("p_one_sided"))) if withp else s


def n_(x):
    return "{:,}".format(int(x))


def dshort(bb, k, nd=4):
    v = bb["diffs"][k]["AP"]
    return "{} {}".format(sgn(v["est"], nd), ci(*v["ci"], nd, signed=True))


def table(caption, label, body, size="\\footnotesize", sep="4pt"):
    return ("\\begin{table*}[!t]\n" + caption + "\n\\label{" + label + "}\n\\centering" + size +
            "\\setlength{\\tabcolsep}{" + sep + "}\n" + body + "\\end{table*}\n")


def tabular(cols, header, rows):
    return ("\\begin{tabular}{" + cols + "}\n\\toprule\n" + header + " \\\\\n\\midrule\n" + "\n".join(rows) +
            "\n\\bottomrule\n\\end{tabular}\n")


def tables(R):
    r04, r05, r06, r07, r08, r14, r11, r14x, r12 = (R[k] for k in ("r04", "r05", "r06", "r07", "r08", "r14", "r11",
                                                                    "r14x", "r12"))
    T = []
    ORDER = ["K562_5aza"] + EXT
    NICE = {"K562_5aza": "K562 5-aza", "HCT116_DKO_Maurano2015": "HCT116 DKO", "HCT116_DKO_Spracklin2023": "HCT116 DKO",
            "HCT116_5aza_Spracklin2023": "HCT116 5-aza", "HCT116_DNMT1i_Roseman2025": "HCT116 DNMT1i",
            "K562_DNMT1i_Roseman2025": "K562 DNMT1i"}
    STUDY = {"K562_5aza": "Maurano 2015", "HCT116_DKO_Maurano2015": "Maurano 2015",
             "HCT116_DKO_Spracklin2023": "Spracklin 2023", "HCT116_5aza_Spracklin2023": "Spracklin 2023",
             "HCT116_DNMT1i_Roseman2025": "Roseman 2025", "K562_DNMT1i_Roseman2025": "Roseman 2025"}
    GEO = {"K562_5aza": "GSE50610", "HCT116_DKO_Maurano2015": "GSE50610", "HCT116_DKO_Spracklin2023": "GSE182104",
           "HCT116_5aza_Spracklin2023": "GSE182104", "HCT116_DNMT1i_Roseman2025": "GSE217760",
           "K562_DNMT1i_Roseman2025": "GSE217760"}
    REPS = {"K562_5aza": "3 / 2", "HCT116_DKO_Maurano2015": "3 / 2"}
    att = {"K562_5aza": r04["attrition"]}
    outc = {"K562_5aza": r04["outcomes"][0]}
    for c in EXT:
        att[c] = r11[c]["attrition"]
        outc[c] = r11[c]["outcomes"][0]
    # ---- S23
    lab_att = ["CTCF motif hits (relative score $\\geq$0.80)", "outside the ENCODE blacklist ($\\pm$200~bp)",
               "no untreated peak of the experiment within 200~bp", "no other untreated peak set within 200~bp",
               "untreated ChIP-seq background within $\\pm$500~bp", "untreated signal $\\leq$99th percentile",
               "$\\geq$5 measured CpGs within 1~kb (cohort)"]
    rows = ["GEO series & " + " & ".join(GEO[c] for c in ORDER) + " \\\\",
            "Replicates, untreated / treated & " + " & ".join(REPS.get(c, "2 / 2") for c in ORDER) + " \\\\",
            "\\midrule\n\\multicolumn{7}{l}{\\textit{Cohort of silent motifs}} \\\\"]
    for i, lab in enumerate(lab_att):
        vals = [n_([v for k, v in att[c].items() if not k.startswith("_")][i]) for c in ORDER]
        rows.append(lab + " & " + " & ".join(vals) + " \\\\")
    rows.append("\\quad threshold for untreated signal (reads per million) & " +
                " & ".join("{:.3f}".format(att[c]["_ctrl_signal_threshold_rpm"]) for c in ORDER) + " \\\\")
    rows.append("\\multicolumn{7}{l}{\\textit{Outcome after treatment}} \\\\")
    for key, lab in (("gained", "gained"), ("silent", "silent"), ("ambiguous", "ambiguous (excluded)")):
        rows.append(lab + " & " + " & ".join(n_(outc[c][key]) for c in ORDER) + " \\\\")
    rows.append("base rate (\\%) & " + " & ".join("{:.4f}".format(100 * outc[c]["prevalence"]) for c in ORDER) + " \\\\")
    rows.append("\\multicolumn{7}{l}{\\textit{Gained under alternative definitions (not used for models)}} \\\\")
    for key, lab in (("strict gained", "strict: peak in every treated replicate"),
                     ("lenient gained", "lenient: $\\log_2$ ratio $\\geq$0.58 and one peak"),
                     ("z>=2 gained", "moderated $z\\geq2$ and $\\log_2$ ratio $\\geq$1")):
        rows.append(lab + " & " + " & ".join(n_(outc[c][key]) for c in ORDER) + " \\\\")
    hdr = " & " + " & ".join(NICE[c] for c in ORDER) + " \\\\\n & " + " & ".join(STUDY[c] for c in ORDER)
    cap = ("\\caption{\\textbf{Data sets, cohort attrition and outcomes for the reactivation test (Section~S1.7).} "
           "Each column is one demethylation contrast; K562 5-aza-2$'$-deoxycytidine (5-aza) is the development set, the HCT116 contrasts are the external tests, and K562 cells treated with the DNMT1 inhibitor GSK3484862 (DNMT1i) share the training cell type. "
           "DKO, DNMT1/DNMT3B double-knockout cells against parental HCT116. Rows give the number of motifs left after each filter, in order. "
           "Pre-treatment methylation: pooled K562 ENCODE WGBS replicates (ENCFF660IHA, ENCFF328NMN) or pooled HCT116 WGBS (GSM1465024, GSM3317488); "
           "accessibility: K562 ATAC-seq (ENCFF798GCW) or HCT116 DNase-seq (GSM1224666, GSM1224667); other untreated CTCF peak sets: ENCODE ENCFF042WXA, ENCFF769AUF and ENCFF871HJT (K562) or ENCFF171SNH, ENCFF549PGC and ENCFF463FGL (HCT116). "
           "Gained: a treated peak within 200~bp, pooled $\\log_2$(treated/untreated) $\\geq$1 and $\\geq$0.58 in every treated replicate; silent: no treated peak and pooled ratio $<$0.58. "
           "The base rate is gained/(gained+silent).}")
    T.append(table(cap, "tab:s23", tabular("lrrrrrr", hdr, rows), sep="3.5pt"))
    # ---- S24
    med = {}
    for fval, rest in re.findall(r"f = ([0-9.]+): (.*)", R["rep05"]):
        for d0, v in re.findall(r"D0 ([0-9e+.]+): (-?[0-9.]+)", rest):
            med[(float(fval), float(d0))] = float(v)
    mins = re.search(r"Spearman between variants: min ([0-9.]+)", R["rep05"]).group(1)
    fin = r06["selection"]["final"]["solver_info"]
    pf = r06["selection"]["per_fold"]
    chosen = {}
    for v in pf.values():
        chosen[v["solver"]] = chosen.get(v["solver"], 0) + 1
    rows = []
    for fv in [0.25, 0.5, 0.75, 1.0]:
        for d0 in [1e5, 1e6, 1e7]:
            e = int(round(math.log10(d0)))
            k = "dlogT_f{:.2f}_D1e{}".format(fv, e)
            rows.append("{:.2f} & $10^{}$ & {} & {:.4f} & {} \\\\".format(fv, e, sg(med[(fv, d0)], 3),
                                                                         fin["ap_by_variant"][k], chosen.get(k, 0)))
    fold_chroms = {}
    for ch, fo in r06["fold_map"].items():
        fold_chroms.setdefault(str(fo), []).append(ch)
    ck = lambda c: (0, int(c[3:])) if c[3:].isdigit() else (1, c)  # noqa: E731
    rows2 = []
    n_better = 0
    for k in sorted(pf, key=int):
        v = pf[k]
        s = v["solver"]
        mt = re.match(r"dlogT_f([0-9.]+)_D1e(\d)", s)
        a_s, a_b = v["solver_info"]["ap_by_variant"][s], v["solver_info"]["ap_B_only"]
        n_better += a_s > a_b
        rows2.append("{} & {} & $f={}$, $D_0=10^{}$ & {:.4f} & {:.4f} \\\\".format(
            int(k) + 1, ", ".join(c.replace("chr", "") for c in sorted(fold_chroms[k], key=ck)), mt.group(1), mt.group(2),
            a_s, a_b))
    rel = r05["reliability_rep1_vs_rep2"]
    words = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "all"}
    cap = ("\\caption{\\textbf{Demethylation scenarios for the search-time feature (Section~S1.7).} "
           "Top: for each scenario (every CpG keeps a fraction $1-f$ of its methylation; sliding diffusivity $D_0$ in bp$^2$~s$^{-1}$, other parameters as in main-text Table~1), "
           "the median change in $\\log_2$ search time over the 1,550,660 K562 cohort motifs, and the inner out-of-fold average precision (AP) of model B combined with that score "
           "(logistic model on logit B, the score and its square, inner chromosome folds over all K562 chromosomes; model B alone: " + "{:.4f}".format(fin["ap_B_only"]) + "). "
           "The scenario with the highest inner AP, $f=0.25$, $D_0=10^5$~bp$^2$~s$^{-1}$, was frozen for the external tests. "
           "Last column: number of the five outer training sets that chose the scenario. "
           "Bottom: the scenario chosen inside each outer training set, with its inner AP and that of model B alone; the score did better than B alone in " + words[n_better] + " of five folds. "
           "Spearman correlation between scenarios across sites: at least " + mins + "; between WGBS replicates (3,000 random sites): "
           + "{:.3f}".format(rel["dlogT_f0.50_D1e6"]) + " for the search-time score ($f=0.5$, $D_0=10^6$) and " + "{:.3f}".format(rel["docc_f0.50"]) + " for the occupancy score ($f=0.5$).}")
    T.append(table(cap, "tab:s24", tabular("rrrrr", "$f$ & $D_0$ & median $\\Delta\\log_2 T$ & inner AP, B + score & folds choosing", rows) +
                   "\n\\vspace{2mm}\n" + tabular("rlrrr", "Fold & held-out chromosomes & chosen scenario & inner AP, B + score & inner AP, B alone", rows2), sep="5pt"))
    # ---- S25
    b, bl, rb = r06["bootstrap"], r14["bootstrap"], r08["rules_bootstrap"]
    models = [("A", "motif, signal, accessibility, motif methylation, CpG, GC, depth (35)", "boosting", b, "A"),
              ("B", "A + methylation and measured fraction in 18 flank bands (71)", "boosting", b, "B"),
              ("C", "B + search-time score, scenario chosen in each training set", "boosting", b, "C"),
              ("C$_{\\rm fix}$", "B + search-time score, $f=0.5$, $D_0=10^6$ (published $D_0$)", "boosting", b, "Cfix"),
              ("C$_{\\rm occ}$", "B + exact change in local occupancy", "boosting", b, "Cocc"),
              ("A$_{\\rm lin}$", "as A", "L1-logistic", bl, "A_lin"), ("B$_{\\rm lin}$", "as B", "L1-logistic", bl, "B_lin"),
              ("C$_{\\rm lin}$", "as C", "L1-logistic", bl, "C_lin"),
              ("AS$_{\\rm lin}$", "A + search-time score", "L1-logistic", bl, "AS_lin"),
              ("Sparse rule", "A + band methylation", "L1-logistic", rb, "L1 rule"),
              ("Readable rule", "A + band methylation", "depth-3 tree", rb, "tree rule"),
              ("A$_{\\rm spline}$", "as A", "spline logistic", b, "A_spline"),
              ("B$_{\\rm spline}$", "as B", "spline logistic", b, "B_spline"),
              ("C$_{\\rm spline}$", "as C", "spline logistic", b, "C_spline")]
    rowsM = ["{} & {} & {} & {} & {} \\\\".format(nm, de, lr, mm_(bb, k), mm_(bb, k, "AUC")) for nm, de, lr, bb, k in models]
    diffs = [("B $-$ A", b, "B-A"), ("C $-$ B", b, "C-B"), ("C $-$ A", b, "C-A"), ("C$_{\\rm fix}$ $-$ B", b, "Cfix-B"),
             ("C$_{\\rm occ}$ $-$ B", b, "Cocc-B"), ("B$_{\\rm lin}$ $-$ A$_{\\rm lin}$", bl, "B_lin-A_lin"),
             ("C$_{\\rm lin}$ $-$ B$_{\\rm lin}$", bl, "C_lin-B_lin"), ("C$_{\\rm lin}$ $-$ A$_{\\rm lin}$", bl, "C_lin-A_lin"),
             ("AS$_{\\rm lin}$ $-$ A$_{\\rm lin}$", bl, "AS_lin-A_lin"), ("A$_{\\rm lin}$ $-$ A", bl, "A_lin-A"),
             ("B$_{\\rm lin}$ $-$ B", bl, "B_lin-B"), ("Sparse rule $-$ A", rb, "L1 rule-A"),
             ("Readable rule $-$ A", rb, "tree rule-A"), ("B $-$ sparse rule", rb, "B-L1 rule"),
             ("C $-$ sparse rule", rb, "C-L1 rule"), ("B$_{\\rm spline}$ $-$ A$_{\\rm spline}$", b, "B_spline-A_spline"),
             ("C$_{\\rm spline}$ $-$ B$_{\\rm spline}$", b, "C_spline-B_spline")]
    rowsD = []
    for nm, bb, k in diffs:
        s, p = dd_(bb, k)
        auc = dd_(bb, k, "AUC", withp=False) if "AUC" in bb["diffs"][k] else "--"
        rowsD.append("{} & {} & {} & {} \\\\".format(nm, s, p, auc))
    jk = r06["jackknife"]["diffs"]

    def jk_txt(k):
        est, se = b["diffs"][k]["AP"]["est"], jk[k]["se"]
        return "{} (95\\% interval {} to {})".format(sgn(est), sgn(est - 1.96 * se), sgn(est + 1.96 * se))
    cap = ("\\caption{\\textbf{Competing models in the K562 development set (Section~S1.7).} "
           "1,544,374 silent CTCF motifs, 366 gained after 5-aza-2$'$-deoxycytidine (base rate 0.024\\%); every motif was predicted by models fitted without its chromosome (five chromosome-grouped folds). "
           "Feature counts in parentheses. Average precision (AP) and ROC-AUC with 95\\% percentile intervals from 1,000 resamples of 10-Mb genomic blocks; "
           "$p$ is the one-sided bootstrap probability that the first model does not beat the second. "
           "The L1-logistic models, the sparse rule and the readable rule were added after the first run (Section~S1.7); the spline-logistic models, the pre-specified secondary learner, were poorly regularised and are not used for any conclusion. "
           "Chromosome jackknife (23 chromosomes): B $-$ A " + jk_txt("B-A") + "; C $-$ B " + jk_txt("C-B") + ".}")
    T.append(table(cap, "tab:s25", tabular("lllll", "Model & features & learner & AP [95\\% CI] & ROC-AUC [95\\% CI]", rowsM) +
                   "\n\\vspace{2mm}\n" + tabular("llll", "Comparison & $\\Delta$AP [95\\% CI] & $p$ & $\\Delta$ROC-AUC [95\\% CI]", rowsD)))
    # ---- S26
    st = r07["stacked"]
    nullv = np.array(st["joint_null"], float)
    rowsS = ["All bands, jointly & {} & {:.4f} & {:.4f} $\\pm$ {:.4f} & {} & {:.3f} & {:.3f} \\\\".format(
        len(nullv), st["real"], nullv.mean(), nullv.std(), sgn(st["real"] - nullv.mean()), st["p_joint"], st["p_joint_gauss"])]
    gname = {"near (3-100 bp)": "Near, 3--100~bp", "mid (100-400 bp)": "Mid, 100--400~bp",
             "far (400-1000 bp)": "Far, 0.4--1~kb", "outer (1-5 kb)": "Outer, 1--5~kb"}
    for g, v in r07["groups"].items():
        ap = np.array(v["ap"], float)
        rowsS.append("{} only & {} & {:.4f} & {:.4f} $\\pm$ {:.4f} & {} & {:.3f} & {:.3f} \\\\".format(
            gname[g], len(ap), st["real"], ap.mean(), ap.std(), sgn(v["mean_drop"]), v["p"], v["p_gauss"]))
    rf = r07["refit"]
    rnull = np.array(rf["joint_null"], float)
    rowsS.append("Refitted C (boosting), all bands & {} & {:.4f} & {:.4f} $\\pm$ {:.4f} & {} & {:.3f} & -- \\\\".format(
        len(rnull), rf["real"], rnull.mean(), rnull.std(), sgn(rf["real"] - rnull.mean()), rf["p_joint"]))
    prof, pb = r08["profile"], r08["profile_bootstrap"]
    bl_names = [("3-25 bp", "3--25~bp"), ("25-50 bp", "25--50~bp"), ("50-100 bp", "50--100~bp"),
                ("100-200 bp", "100--200~bp"), ("200-400 bp", "200--400~bp"), ("400-700 bp", "400--700~bp"),
                ("700-1000 bp", "700--1,000~bp"), ("1000-2000 bp", "1--2~kb"), ("2000-5000 bp", "2--5~kb"),
                ("all 5' bands", "all 5$'$ bands"), ("all 3' bands", "all 3$'$ bands"), ("B", "all bands (model B)")]
    rowsP = ["{} & {:.4f} & {} {} & {} \\\\".format(nm, pb["models"][k]["AP"]["est"], sgn(prof[k]["est"]),
                                                    ci(*prof[k]["ci"], signed=True), pv(prof[k]["p_one_sided"]))
             for k, nm in bl_names]
    cap = ("\\caption{\\textbf{Spatial controls in the K562 development set (Section~S1.7).} "
           "Top: within-band shuffle test. Methylation values were permuted among the measured CpG positions inside each flank band, keeping each band's mean, its CpG positions and the motif CpGs, and the search-time score ($f=0.25$, $D_0=10^5$~bp$^2$~s$^{-1}$) was recomputed. "
           "Scores were combined with out-of-fold model B by cross-fitted logistic regression on all 366 gained motifs and 100,000 silent motifs weighted to restore the base rate (average precision of B alone on this set: "
           + "{:.4f}".format(st["B_only"]) + "). "
           "Real: average precision with the unshuffled score; shuffled: mean $\\pm$ standard deviation over the shuffles; $p$: permutation $p$ that shuffling does not lower average precision, and the same from a normal approximation. "
           "The last row refits gradient-boosted C on the same folds with real or shuffled scores (model B with a constant extra column: " + "{:.4f}".format(rf["B_like"]) + "). "
           "Bottom: average precision of model A plus the methylation of one distance band on both sides (gradient boosting, same folds as Table~S25), and its gain over A (" + "{:.4f}".format(pb["models"]["A"]["AP"]["est"]) + "), with block-bootstrap 95\\% intervals and one-sided $p$.}")
    T.append(table(cap, "tab:s26", tabular("lrrrrrr", "Bands shuffled & shuffles & real & shuffled & real $-$ shuffled & permutation $p$ & normal $p$", rowsS) +
                   "\n\\vspace{2mm}\n" + tabular("lrlr", "Added to A & AP & gain over A [95\\% CI] & $p$", rowsP)))
    # ---- S27
    sK, sL = r06["strata"], r14["strata"]

    def within(v):
        e = v["AUC_within"]
        return "{} {}".format(sg(e["est"]), ci(*e["ci"]))

    def within_d(v, met="AUC_within"):
        e = v[met]
        return "{} {}".format(sgn(e["est"]), ci(*e["ci"], signed=True)), pv(e.get("p_one_sided"))
    rowsQ = []
    for src, items in ((sK, [("A", "A"), ("B", "B"), ("C", "C"), ("Cocc", "C$_{\\rm occ}$")]),
                       (sL, [("A_lin", "A$_{\\rm lin}$"), ("B_lin", "B$_{\\rm lin}$"), ("C_lin", "C$_{\\rm lin}$"),
                             ("AS_lin", "AS$_{\\rm lin}$")])):
        for k, nm in items:
            v = src["models"][k]
            rowsQ.append("{} & {} & {:.4f} \\\\".format(nm, within(v), v["AP_within"]["est"]))
    rowsQd = []
    for src, items in ((sK, [("B-A", "B $-$ A"), ("C-B", "C $-$ B"), ("C-A", "C $-$ A")]),
                       (sL, [("B_lin-A_lin", "B$_{\\rm lin}$ $-$ A$_{\\rm lin}$"),
                             ("C_lin-B_lin", "C$_{\\rm lin}$ $-$ B$_{\\rm lin}$"),
                             ("AS_lin-A_lin", "AS$_{\\rm lin}$ $-$ A$_{\\rm lin}$")])):
        for k, nm in items:
            v = src["diffs"][k]
            a, p = within_d(v)
            a2, p2 = within_d(v, "AP_within")
            rowsQd.append("{} & {} & {} & {} & {} \\\\".format(nm, a, p, a2, p2))
    hm, cf, hl = r06["subgroups"]["highly methylated motif (>= 0.7)"], r06["subgroups"]["CpG-free motif"], r14["high_motif_meth"]
    rowsG = []
    for lab, sub, lin in (("Highly methylated motifs ($\\geq$0.7), {:,} motifs, {} gained".format(hm["n"], hm["n_pos"]), hm, hl),
                          ("CpG-free motifs, {:,} motifs, {} gained".format(cf["n"], cf["n_pos"]), cf, None)):
        rowsG.append("\\multicolumn{3}{l}{\\textit{" + lab + "}} \\\\")
        for k, nm in (("A", "A"), ("B", "B"), ("C", "C"), ("Cocc", "C$_{\\rm occ}$")):
            rowsG.append("{} & {} & {} \\\\".format(nm, mm_(sub, k), mm_(sub, k, "AUC")))
        if lin is not None:
            for k, nm in (("A_lin", "A$_{\\rm lin}$"), ("B_lin", "B$_{\\rm lin}$"), ("C_lin", "C$_{\\rm lin}$")):
                rowsG.append("{} & {} & {} \\\\".format(nm, mm_(lin, k), mm_(lin, k, "AUC")))
        for k, nm in (("B-A", "B $-$ A"), ("C-B", "C $-$ B")):
            s, p = dd_(sub, k)
            rowsG.append("{} & {} & $p={}$ \\\\".format(nm, s, p.replace("$\\leq$", "\\leq ")))
        if lin is not None:
            for k, nm in (("B_lin-A_lin", "B$_{\\rm lin}$ $-$ A$_{\\rm lin}$"), ("C_lin-B_lin", "C$_{\\rm lin}$ $-$ B$_{\\rm lin}$")):
                s, p = dd_(lin, k)
                rowsG.append("{} & {} & $p={}$ \\\\".format(nm, s, p))
    ms = r06["matched_strong_weak"]
    rowsW = []
    for k, nm in (("C", "model C"), ("B", "model B"), ("solver", "search-time score alone")):
        v = ms[k]
        rowsW.append("{} & {:.4f} ({}/{}) & {:.4f} ({}/{}) & {:.1f} \\\\".format(
            nm, 100 * v["strong"]["frac"], v["strong"]["n_gained"], n_(v["strong"]["n"]),
            100 * v["weak"]["frac"], v["weak"]["n_gained"], n_(v["weak"]["n"]), v["ratio"]["est"]))
    cap = ("\\caption{\\textbf{Matched strata and subgroups in the K562 development set (Section~S1.7).} "
           "Top: strata cross tertiles of motif score, accessibility and mean methylation within 1~kb with four classes of motif methylation (no motif CpG, $<$0.5, 0.5--0.8, $\\geq$0.8); "
           + "{} strata contain both gained and silent motifs ({:,} motifs, all {} gains). ".format(sK["n_strata_informative"], sK["n_sites_informative"], sK["n_pos_informative"]) +
           "Within-stratum ROC-AUC counts only pairs of a gained and a silent motif from the same stratum; within-stratum AP is the gain-weighted mean of each stratum's average precision. "
           "Middle: pre-defined subgroups, out-of-fold predictions of the full models. "
           "Bottom: fraction of motifs that gained CTCF in the top and bottom thirds of a score within each stratum, so that both thirds have the same composition. "
           "Intervals: 95\\% percentile intervals from 1,000 resamples of 10-Mb genomic blocks; $p$: one-sided bootstrap probability that the first model does not beat the second.}")
    T.append(table(cap, "tab:s27",
                   tabular("lll", "Model & within-stratum ROC-AUC [95\\% CI] & within-stratum AP", rowsQ) + "\n\\vspace{2mm}\n" +
                   tabular("lllll", "Comparison & $\\Delta$ROC-AUC, within & $p$ & $\\Delta$AP, within & $p$", rowsQd) + "\n\\vspace{2mm}\n" +
                   tabular("lll", "Model or comparison & AP [95\\% CI] or $\\Delta$AP & ROC-AUC [95\\% CI]", rowsG) + "\n\\vspace{2mm}\n" +
                   tabular("lrrr", "Ranked by & top third, \\% gained & bottom third, \\% gained & ratio", rowsW)))
    # ---- S28 and S29
    EVN = {"all": "all silent motifs", "unseen_coordinates": "coordinates never in K562 training",
           "chromosome_held_out": "chromosome-held-out fold models"}
    LONG = {"HCT116_DKO_Maurano2015": "HCT116 DKO (Maurano 2015)", "HCT116_DKO_Spracklin2023": "HCT116 DKO (Spracklin 2023)",
            "HCT116_5aza_Spracklin2023": "HCT116 5-aza (Spracklin 2023)",
            "HCT116_DNMT1i_Roseman2025": "HCT116 DNMT1i (Roseman 2025)", "K562_DNMT1i_Roseman2025": "K562 DNMT1i (Roseman 2025)"}
    rows8, rows8b, rows9, rows9s = [], [], [], []
    for c in EXT:
        rows8.append("\\multicolumn{9}{l}{\\textit{" + LONG[c] + "}} \\\\")
        rows9.append("\\multicolumn{7}{l}{\\textit{" + LONG[c] + "}} \\\\")
        for ev in ("all", "unseen_coordinates", "chromosome_held_out"):
            e = r11[c]["evaluation"].get(ev)
            if e is not None:
                rows8.append("\\quad {} & {} & {} & {:.3f} & {:.4f} & {:.4f} & {:.4f} & {} & {} \\\\".format(
                    EVN[ev], n_(e["n"]), n_(e["n_pos"]), 100 * e["prevalence"], e["models"]["A"]["AP"]["est"],
                    e["models"]["B"]["AP"]["est"], e["models"]["C"]["AP"]["est"], dshort(e, "C-B"), dshort(e, "B-A")))
            L = r14x[c].get(ev)
            if L is not None:
                rows9.append("\\quad {} & {:.4f} & {:.4f} & {} & {} & {} & {} \\\\".format(
                    EVN[ev], L["models"]["A_lin"]["AP"]["est"], L["models"]["B_lin"]["AP"]["est"], dshort(L, "B_lin-A_lin"),
                    dshort(L, "C_lin-B_lin"), dshort(L, "AS_lin-A_lin"), dshort(L, "A_lin-A") if "A_lin-A" in L["diffs"] else "--"))
        e = r11[c]["evaluation"]
        if "all" in e:
            a = e["all"]
            s_ = e["strata"]["diffs"]["C-B"]["AUC_within"]
            rows8b.append("{} & {} & {:.4f} & {:.4f} & {} {} & {} \\\\".format(
                LONG[c], dshort(a, "Cocc-B"), a["models"]["L1 rule"]["AP"]["est"], a["models"]["tree rule"]["AP"]["est"],
                sgn(s_["est"]), ci(*s_["ci"], signed=True), dshort(e["high_motif_meth"], "C-B")))
            sd_ = r14x[c]["strata"]["diffs"]
            rows9s.append("{} & {} {} & {} {} \\\\".format(
                LONG[c], sgn(sd_["B_lin-A_lin"]["AUC_within"]["est"]), ci(*sd_["B_lin-A_lin"]["AUC_within"]["ci"], signed=True),
                sgn(sd_["C_lin-B_lin"]["AUC_within"]["est"]), ci(*sd_["C_lin-B_lin"]["AUC_within"]["ci"], signed=True)))
    cap = ("\\caption{\\textbf{Frozen gradient-boosted models in the external contrasts (Section~S1.7).} "
           "Models fitted on all K562 5-aza motifs were applied without refitting. "
           "Each contrast was evaluated on all its silent motifs, on motifs whose coordinates were not in the K562 training cohort, and with the five K562 fold models, each predicting the chromosomes it had not seen; "
           "the K562 DNMT1i contrast shares the training cell type and was evaluated only in the last way. "
           "Base rate in per cent; average precision (AP) of models A, B and C; paired differences with 95\\% intervals from 1,000 resamples of 10-Mb blocks. "
           "Bottom, all silent motifs: C$_{\\rm occ}$ $-$ B; AP of the frozen sparse (L1) and readable (depth-3 tree) rules; within-stratum ROC-AUC difference C $-$ B (strata as in Table~S27); C $-$ B among motifs with motif methylation $\\geq$0.7.}")
    T.append(table(cap, "tab:s28",
                   tabular("lrrrrrrll", "Contrast and evaluation & motifs & gained & base rate & AP A & AP B & AP C & C $-$ B [95\\% CI] & B $-$ A [95\\% CI]", rows8) +
                   "\n\\vspace{2mm}\n" +
                   tabular("llrrll", "Contrast & C$_{\\rm occ}$ $-$ B [95\\% CI] & AP sparse rule & AP readable rule & within-stratum $\\Delta$ROC-AUC, C $-$ B & C $-$ B, motif methylation $\\geq$0.7", rows8b),
                   size="\\scriptsize", sep="3pt"))
    cap = ("\\caption{\\textbf{Frozen L1-logistic models in the external contrasts (Section~S1.7).} "
           "As Table~S28, for the same-learner ladder: A$_{\\rm lin}$ (features of A), B$_{\\rm lin}$ (features of B), C$_{\\rm lin}$ (B plus the search-time score) and AS$_{\\rm lin}$ (A plus the search-time score), each fitted by L1-regularised logistic regression on all K562 5-aza motifs and frozen. "
           "C$_{\\rm lin}$ $-$ B$_{\\rm lin}$ is close to zero everywhere because the penalty removed the search-time term. "
           "Last column: gain of A$_{\\rm lin}$ over gradient-boosted A on the same motifs. "
           "Bottom: within-stratum ROC-AUC differences on all silent motifs.}")
    T.append(table(cap, "tab:s29",
                   tabular("lrrllll", "Contrast and evaluation & AP A$_{\\rm lin}$ & AP B$_{\\rm lin}$ & B$_{\\rm lin}$ $-$ A$_{\\rm lin}$ & C$_{\\rm lin}$ $-$ B$_{\\rm lin}$ & AS$_{\\rm lin}$ $-$ A$_{\\rm lin}$ & A$_{\\rm lin}$ $-$ A", rows9) +
                   "\n\\vspace{2mm}\n" +
                   tabular("lll", "Contrast & within-stratum $\\Delta$ROC-AUC, B$_{\\rm lin}$ $-$ A$_{\\rm lin}$ & C$_{\\rm lin}$ $-$ B$_{\\rm lin}$", rows9s),
                   size="\\scriptsize", sep="2.4pt"))
    # ---- S30
    rows10, rows10o = [], []
    for c in ("HCT116_DKO_Maurano2015", "HCT116_DKO_Spracklin2023"):
        F = r12[c]
        rows10.append("\\multicolumn{6}{l}{\\textit{" + LONG[c] + ": top " + n_(F["k"]) + " motifs by model C}} \\\\")
        for g in ("predicted and gained", "predicted, stayed silent", "missed gain", "correctly silent"):
            if g in F["groups"]:
                v = F["groups"][g]
                rows10.append("\\quad {} & {} & {:.2f} & {:.2f} & {:.2f} & {:.0f} [{:.0f}, {:.0f}] \\\\".format(
                    g, n_(v["n"]), v["pre_100"], v["post_100"], v["kept_median"], 100 * v["barely_frac"],
                    100 * v["barely_ci"][0], 100 * v["barely_ci"][1]))
        o = F["oracle"]
        dv = o["diffs"]["C + post-treatment methylation-C"]["AP"]
        rows10o.append("{} & {:.4f} & {:.4f} & {} {} & {} \\\\".format(
            LONG[c], o["models"]["C"]["AP"]["est"], o["models"]["C + post-treatment methylation"]["AP"]["est"],
            sgn(dv["est"]), ci(*dv["ci"], signed=True), pv(dv["p_one_sided"])))
    cap = ("\\caption{\\textbf{Where model C fails, judged by methylation after treatment (Section~S1.7).} "
           "Post-treatment WGBS of DNMT1/DNMT3B double-knockout HCT116 cells (DKO1; GSM1465025, GEO GSE60106) was available for the two knockout contrasts. "
           "At the operating point where model C predicts as many gains as occurred, motifs with post-treatment methylation measured were grouped by prediction and outcome. "
           "Methylation is the mean over measured CpGs within 100~bp of the motif centre before and after treatment; kept is the post-treatment fraction of the pre-treatment value; "
           "barely demethylated means at least 60\\% kept (95\\% interval by bootstrap). "
           "Bottom: average precision of model C and of model C with the post-treatment methylation features added (oracle), on all silent motifs.}")
    T.append(table(cap, "tab:s30",
                   tabular("lrrrrr", "Group & motifs & methylation before & after & kept (median) & barely demethylated, \\%", rows10) +
                   "\n\\vspace{2mm}\n" +
                   tabular("lrrlr", "Contrast & AP, C & AP, C + post-treatment methylation & difference [95\\% CI] & $p$", rows10o)))
    return ("% supp_tables_v6.tex -- reactivation test (Section S1.7), Tables S23--S30.\n"
            "% Generated by make_fig_reactivation.py from the reactivation-kit result files. Do not edit by hand.\n\n" + "\n".join(T))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rk-out", default="rk_out", help="reactivation-kit output folder (default rk_out)")
    ap.add_argument("--out", default="to_overleaf", help="where to write the figure and the table file")
    a = ap.parse_args()
    R = load(a.rk_out)
    os.makedirs(a.out, exist_ok=True)
    figure(R, os.path.join(a.out, "fig6_reactivation.png"))
    with open(os.path.join(a.out, "supp_tables_v6.tex"), "w") as fh:
        fh.write(tables(R))
    print("wrote {}/fig6_reactivation.png and {}/supp_tables_v6.tex".format(a.out, a.out))


if __name__ == "__main__":
    main()
