#!/usr/bin/env python3
"""
generate_fig6.py
==================

Generates Figure 6 ("The methylation-kinetics baseline extends to
chromosomes outside the original six-chromosome panel") for Results 3.6,
from the real genome-wide extension results (Track B, Task 9).

Two panels:
  (A) Scatter of real methylation difference vs. simulated dwell-time
      difference, as in Fig. 2, split by chromosome scope (original 6-chr
      controls vs. new 17-chr controls) with separate linear fits, plus the
      unchanged 6-gene panel overlaid.
  (B) Forest-style summary of the three Pearson r estimates (original-only,
      new-only, combined) with 95% CI (Fisher z-transform) and
      direction-matched counts.

INPUT FILES (must be in the same directory, or pass --results-dir)
--------------------------------------------------------------------------
    genomewide_full_panel_results_FIXED.csv   (preferred -- correct locus
                                                names; falls back to the
                                                unfixed genomewide_full_
                                                panel_results.csv with a
                                                warning if the FIXED version
                                                isn't present -- run
                                                fix_genomewide_locus_names.py
                                                first if you see that warning)
    genomewide_correlation_summary.json       (written by run_genomewide_
                                                panel.py; supplies the exact
                                                r/p/n/direction-matched
                                                numbers used in the titles
                                                and forest panel, so the
                                                figure numbers are guaranteed
                                                to match the manuscript text
                                                exactly, not recomputed
                                                independently and liable to
                                                drift from it)

USAGE
-----
    python3 generate_fig6.py
    python3 generate_fig6.py --results-dir /path/to/your/data

OUTPUT
------
    fig6_genomewide_extension.pdf   (vector, for the manuscript)
    fig6_genomewide_extension.png   (raster, for quick preview)
"""

import os
import json
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_inputs(results_dir):
    fixed_path = os.path.join(results_dir, "genomewide_full_panel_results_FIXED.csv")
    raw_path = os.path.join(results_dir, "genomewide_full_panel_results.csv")
    if os.path.exists(fixed_path):
        results_path = fixed_path
    elif os.path.exists(raw_path):
        results_path = raw_path
        print("WARNING: using unfixed '{}' (locus names contain the GW_GW_ double-prefix".format(raw_path))
        print("bug -- cosmetic only, does not affect this figure's numbers, but run")
        print("fix_genomewide_locus_names.py first if you want the _FIXED file used instead.)")
    else:
        raise FileNotFoundError(
            "Neither genomewide_full_panel_results_FIXED.csv nor genomewide_full_panel_results.csv "
            "found in '{}'. Run run_genomewide_panel.py first.".format(results_dir))

    df = pd.read_csv(results_path)

    summary_path = os.path.join(results_dir, "genomewide_correlation_summary.json")
    if not os.path.exists(summary_path):
        raise FileNotFoundError(
            "genomewide_correlation_summary.json not found in '{}'. This figure reads its "
            "r/p/n/direction numbers from that file (written by run_genomewide_panel.py) "
            "rather than recomputing them, so the figure can never silently drift from the "
            "manuscript text's numbers.".format(results_dir))
    with open(summary_path) as f:
        summary = json.load(f)

    return df, summary


def make_figure(df, summary, out_dir):
    genes = df[df.tier == "gene"]
    ctrl_orig = df[(df.tier != "gene") & (df.chromosome_scope == "original_6chr")]
    ctrl_new = df[(df.tier != "gene") & (df.chromosome_scope == "genomewide_extension")]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.35, 1]})

    # ---- Panel A: scatter ----
    ax = axes[0]
    ax.scatter(ctrl_orig["meth_diff_k562_minus_gm"], ctrl_orig["dwell_diff_k562_minus_gm"],
               marker="^", s=34, facecolor="0.6", edgecolor="0.35", linewidth=0.5,
               label="Original 6-chr controls (n={})".format(len(ctrl_orig)), zorder=2)
    ax.scatter(ctrl_new["meth_diff_k562_minus_gm"], ctrl_new["dwell_diff_k562_minus_gm"],
               marker="D", s=30, facecolor="#3f9e8f", edgecolor="#256b60", linewidth=0.5,
               label="New-chromosome controls (n={})".format(len(ctrl_new)), zorder=2)
    ax.scatter(genes["meth_diff_k562_minus_gm"], genes["dwell_diff_k562_minus_gm"],
               marker="o", s=55, facecolor="#1f5fa8", edgecolor="black", linewidth=0.7,
               label="Gene panel (n={})".format(len(genes)), zorder=3)

    for sub, color, ls in [(ctrl_orig, "0.35", "--"), (ctrl_new, "#256b60", "-")]:
        x = sub["meth_diff_k562_minus_gm"].values
        y = sub["dwell_diff_k562_minus_gm"].values
        b, a = np.polyfit(x, y, 1)
        xs = np.linspace(df["meth_diff_k562_minus_gm"].min(), df["meth_diff_k562_minus_gm"].max(), 50)
        ax.plot(xs, a + b * xs, color=color, linestyle=ls, linewidth=1.4, zorder=1)

    ax.axhline(0, color="0.85", linewidth=0.8, zorder=0)
    ax.axvline(0, color="0.85", linewidth=0.8, zorder=0)
    ax.set_xlabel("Methylation difference (K562\u2212GM12878)")
    ax.set_ylabel("Simulated 1D dwell-time difference (K562\u2212GM12878, s)")

    tw = summary["three_way_correlation"]
    ax.set_title(
        "Original: r={:.3f}, p={:.1e} (n={})\nNew chromosomes: r={:.3f}, p={:.1e} (n={})".format(
            tw["original_6chr"]["pearson_r"], tw["original_6chr"]["pearson_p"], len(ctrl_orig),
            tw["genomewide_extension"]["pearson_r"], tw["genomewide_extension"]["pearson_p"], len(ctrl_new)),
        fontsize=9.5)
    ax.legend(fontsize=7.5, loc="upper right", frameon=False)

    # ---- Panel B: forest-style summary ----
    ax2 = axes[1]
    rows = [
        ("Original\n6 chromosomes\n(n={})".format(tw["original_6chr"]["n"]), "original_6chr", "0.4"),
        ("New\n17 chromosomes\n(n={})".format(tw["genomewide_extension"]["n"]), "genomewide_extension", "#256b60"),
        ("Combined\n23 chromosomes\n(n={})".format(tw["combined_23chr"]["n"]), "combined_23chr", "#1f5fa8"),
    ]
    ypos = np.arange(len(rows))[::-1]
    for y, (label, key, color) in zip(ypos, rows):
        d = tw[key]
        r, n = d["pearson_r"], d["n"]
        z = np.arctanh(r)
        se = 1 / np.sqrt(n - 3)
        lo, hi = np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)
        ax2.errorbar(r, y, xerr=[[r - lo], [hi - r]], fmt="o", color=color, capsize=3, markersize=7)
        ax2.text(r, y + 0.18, "r={:.3f}".format(r), ha="center", fontsize=8)

    ax2.set_yticks(ypos)
    ax2.set_yticklabels([lab for lab, _, _ in rows], fontsize=8)
    ax2.axvline(0, color="0.85", linewidth=0.8)
    ax2.set_xlim(-1.05, 0.1)
    ax2.set_xlabel("Pearson r (control panel,\nmethylation vs. dwell-time diff.)")
    ax2.set_title("Direction-matched:\n{}/{}, {}/{}, {}/{}".format(
        tw["original_6chr"]["direction_matched"], tw["original_6chr"]["direction_total"],
        tw["genomewide_extension"]["direction_matched"], tw["genomewide_extension"]["direction_total"],
        tw["combined_23chr"]["direction_matched"], tw["combined_23chr"]["direction_total"]), fontsize=8.5)

    fig.suptitle("The methylation\u2013kinetics baseline extends to chromosomes outside the original panel",
                 fontsize=10.5, y=1.03)
    fig.tight_layout()

    pdf_path = os.path.join(out_dir, "fig6_genomewide_extension.pdf")
    png_path = os.path.join(out_dir, "fig6_genomewide_extension.png")
    fig.savefig(pdf_path, bbox_inches="tight", dpi=1200)
    fig.savefig(png_path, bbox_inches="tight", dpi=1200)
    return pdf_path, png_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default=".",
                         help="Directory containing the genomewide_* result/summary files.")
    args = parser.parse_args()

    df, summary = load_inputs(args.results_dir)
    pdf_path, png_path = make_figure(df, summary, args.results_dir)
    print("Saved {}".format(pdf_path))
    print("Saved {}".format(png_path))


if __name__ == "__main__":
    main()
