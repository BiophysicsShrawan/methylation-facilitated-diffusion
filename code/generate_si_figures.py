#!/usr/bin/env python3
"""
Supplementary-figure generation for the Supporting Information document
============================================================================

WHY THIS EXISTS
-----------------
Generates the four supplementary figures referenced in supplementary.tex
(Figs. S1-S4), each paired with a CSV of exactly the data plotted, the same
way generate_publication_figures.py does for the three main-text figures.
This was previously done as one-off inline code in this project's own
development; this script formalizes that into something you can rerun
after any future analysis update without needing to ask for it again.

Like the main-text figure script, output is PLOS-submission-spec TIFF
(RGB, 300 dpi -- within PLOS's required 300-600 dpi window; PLOS does not
accept PNG/JPG/PDF for final published figures) alongside PNG for quick
viewing, and every figure's exact source data as its own CSV.

This script does NOT re-run any simulation. It reads the result files your
existing pipeline already produced:
    multi_locus_results_with_accessibility.csv   (or _results.csv, falls back)
    multi_locus_center_concentration.csv
    MYC_sensitivity_sweep.json

FIGURES PRODUCED
------------------
Fig S1 (s1_fig_myc_sensitivity.tiff/.png + .csv)
    -log10(p) for the MYC-only K562-vs-GM12878 dwell-time comparison across
    all seven parameter conditions (baseline + six one-at-a-time
    perturbations). Supports the main text's general-trend robustness claim
    (Methods 2.2 / Limitations) and Supplementary Methods S1.3.

Fig S2 (s2_fig_concentration.tiff/.png + .csv)
    Positional concentration vs. residual, all 53 loci -- the full scatter
    behind the null result reported in Results 3.2 of the main text.

Fig S3 (s3_fig_cpg_confound.tiff/.png + .csv)
    CpG count (K562 and GM12878) vs. residual, all 53 loci -- a confound
    check for whether ACTB's anomaly could be explained by unusual CpG
    density rather than genuine kinetic behavior.

Fig S4 (s4_fig_accessibility_scatter.tiff/.png + .csv)
    Raw accessibility, K562 vs. GM12878, all 53 loci -- the full scatter
    behind the assay-depth discussion in Results 3.3 of the main text.

USAGE
-----
    python3 generate_si_figures.py
"""

import json
import os

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42

DPI = 600  # within PLOS's required 300-600 dpi window
RESULTS_CSV_CANDIDATES = ["multi_locus_results_with_accessibility.csv", "multi_locus_results.csv"]
CONCENTRATION_CSV = "multi_locus_center_concentration.csv"
MYC_SWEEP_JSON = "MYC_sensitivity_sweep.json"
OUT_DIR = "si_figures"

GENE_COLOR = "#2b5c8f"
CTRL_COLOR = "#999999"
HIGHLIGHT_COLOR = "#d62728"


def savefig_both(fig, name):
    """Same RGB-flattening approach as generate_publication_figures.py --
    matplotlib's TIFF writer defaults to RGBA, which PLOS does not accept;
    flatten onto white before writing the final TIFF."""
    os.makedirs(OUT_DIR, exist_ok=True)
    png_path = os.path.join(OUT_DIR, name + ".png")
    tiff_path = os.path.join(OUT_DIR, name + ".tiff")
    fig.savefig(png_path, dpi=DPI, bbox_inches="tight")
    from PIL import Image
    import io
    buf = io.BytesIO()
    fig.savefig(buf, dpi=DPI, bbox_inches="tight", format="png", facecolor="white")
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    img.save(tiff_path, format="TIFF", dpi=(DPI, DPI), compression="tiff_lzw")
    print("  saved {} and {}".format(png_path, tiff_path))


def load_results_csv():
    for candidate in RESULTS_CSV_CANDIDATES:
        if os.path.exists(candidate):
            print("Loading {}".format(candidate))
            return pd.read_csv(candidate)
    raise FileNotFoundError(
        "Neither multi_locus_results_with_accessibility.csv nor multi_locus_results.csv "
        "found in the current directory. Run multi_locus_methylation_kinetics.py "
        "(and, ideally, validate_accessibility.py) first.")


def annotate_actb(ax, df_or_row, xcol, ycol, label="ACTB"):
    """Rings and labels the ACTB point on a given axis -- shared across
    several of these figures."""
    row = df_or_row[df_or_row["locus"] == "ACTB"]
    if row.empty:
        return
    x, y = row[xcol].values[0], row[ycol].values[0]
    ax.scatter([x], [y], facecolors="none", edgecolors=HIGHLIGHT_COLOR, s=150, linewidths=2, zorder=4)
    ax.annotate(label, (x, y), textcoords="offset points", xytext=(8, 4),
                color=HIGHLIGHT_COLOR, fontweight="bold", fontsize=8)


# ============================================================================
# Fig S1: MYC single-locus parameter sensitivity (7 conditions)
# ============================================================================

def make_fig_s1():
    print("\nFig S1: MYC single-locus parameter sensitivity...")
    if not os.path.exists(MYC_SWEEP_JSON):
        print("  {} not found -- skipping Fig S1.".format(MYC_SWEEP_JSON))
        return
    d = json.load(open(MYC_SWEEP_JSON))
    conds = d["conditions"]
    labels = [c["label"] for c in conds]
    neg_log_p = [-np.log10(c["dwell_time_p"]) for c in conds]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = [HIGHLIGHT_COLOR if l == "baseline" else GENE_COLOR for l in labels]
    ax.bar(range(len(labels)), neg_log_p, color=colors)
    ax.axhline(-np.log10(0.05), color="gray", linestyle="--", linewidth=1, label=r"$\alpha$=0.05")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel(r"$-\log_{10}(p)$, MYC dwell-time K562 vs. GM12878")
    ax.set_title("MYC single-locus parameter sensitivity (7 conditions)", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    savefig_both(fig, "s1_fig_myc_sensitivity")
    plt.close(fig)

    out = pd.DataFrame(conds)[["label", "U_MAX_KT", "K_OFF_0_PER_S", "K_ON_PER_S",
                                "dwell_time_p", "dwell_time_significant", "dwell_time_direction_preserved"]]
    csv_path = os.path.join(OUT_DIR, "s1_fig_data.csv")
    out.to_csv(csv_path, index=False)
    print("  saved {}".format(csv_path))


# ============================================================================
# Fig S2: positional concentration vs. residual, all loci
# ============================================================================

def make_fig_s2():
    print("\nFig S2: positional concentration vs. residual...")
    if not os.path.exists(CONCENTRATION_CSV):
        print("  {} not found -- skipping Fig S2.".format(CONCENTRATION_CSV))
        return
    df_conc = pd.read_csv(CONCENTRATION_CSV)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    for panel_name, color, marker in [("gene", GENE_COLOR, "o"), ("random_control", CTRL_COLOR, "^")]:
        sub = df_conc[df_conc["panel"] == panel_name]
        ax.scatter(sub["center_concentration"], sub["baseline_residual"], c=color, marker=marker, s=45,
                   label="Gene panel" if panel_name == "gene" else "Control panel", zorder=3)
    annotate_actb(ax, df_conc, "center_concentration", "baseline_residual")
    ax.axhline(0, color="lightgray", linewidth=0.7)
    ax.set_xlabel("Center concentration (0=concentrated at start point, 1=at edges)")
    ax.set_ylabel("Residual from control-panel baseline (s)")
    r, p = stats.pearsonr(df_conc["center_concentration"], df_conc["baseline_residual"])
    ax.set_title("Positional concentration vs. baseline residual, all {} loci\n"
                  "(r={:.3f}, p={:.3f})".format(len(df_conc), r, p), fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    savefig_both(fig, "s2_fig_concentration")
    plt.close(fig)

    csv_path = os.path.join(OUT_DIR, "s2_fig_data.csv")
    df_conc[["locus", "panel", "center_concentration", "baseline_residual"]].to_csv(csv_path, index=False)
    print("  saved {}".format(csv_path))


# ============================================================================
# Fig S3: CpG count vs. residual (confound check)
# ============================================================================

def make_fig_s3(df):
    print("\nFig S3: CpG count vs. residual (confound check)...")
    if "baseline_residual" not in df.columns:
        print("  'baseline_residual' column not found -- skipping Fig S3.")
        return
    df_gene = df[df["panel"] == "gene"]
    df_ctrl = df[df["panel"] != "gene"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, col, title in [(ax1, "n_cpg_k562", "K562 CpG count"), (ax2, "n_cpg_gm12878", "GM12878 CpG count")]:
        ax.scatter(df_ctrl[col], df_ctrl["baseline_residual"], c=CTRL_COLOR, marker="^", s=35,
                   alpha=0.7, label="Control panel")
        ax.scatter(df_gene[col], df_gene["baseline_residual"], c=GENE_COLOR, marker="o", s=45, label="Gene panel")
        annotate_actb(ax, df_gene, col, "baseline_residual")
        ax.axhline(0, color="lightgray", linewidth=0.7)
        ax.set_xlabel(title)
        ax.set_ylabel("Residual from control-panel baseline (s)")

    valid = df.dropna(subset=["baseline_residual"])
    r, p = stats.pearsonr(valid["n_cpg_k562"], valid["baseline_residual"])
    fig.suptitle("CpG count vs. residual, all {} loci (confound check, whole-panel r={:.3f}, p={:.3f})".format(
        len(valid), r, p), fontsize=9)
    fig.tight_layout()
    savefig_both(fig, "s3_fig_cpg_confound")
    plt.close(fig)

    csv_path = os.path.join(OUT_DIR, "s3_fig_data.csv")
    df[["locus", "panel", "n_cpg_k562", "n_cpg_gm12878", "baseline_residual"]].to_csv(csv_path, index=False)
    print("  saved {}".format(csv_path))


# ============================================================================
# Fig S4: raw accessibility scatter, K562 vs. GM12878, all loci
# ============================================================================

def make_fig_s4(df):
    print("\nFig S4: raw accessibility scatter...")
    if "access_k562" not in df.columns:
        print("  accessibility columns not found -- run validate_accessibility.py first. Skipping Fig S4.")
        return

    fig, ax = plt.subplots(figsize=(6, 5.5))
    for panel_name, color, marker in [("gene", GENE_COLOR, "o"), ("random_control", CTRL_COLOR, "^")]:
        sub = df[df["panel"] == panel_name]
        ax.scatter(sub["access_k562"], sub["access_gm12878"], c=color, marker=marker, s=40,
                   label="Gene panel" if panel_name == "gene" else "Control panel", zorder=3)
    annotate_actb(ax, df, "access_k562", "access_gm12878")

    lims = [0, max(df["access_k562"].max(), df["access_gm12878"].max()) * 1.05]
    ax.plot(lims, lims, color="gray", linestyle="--", linewidth=1, label="y=x (equal accessibility)")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("K562 accessibility (raw signal density)")
    ax.set_ylabel("GM12878 accessibility (raw signal density)")
    ax.set_title("Raw accessibility, K562 vs. GM12878, all {} loci".format(len(df)), fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    savefig_both(fig, "s4_fig_accessibility_scatter")
    plt.close(fig)

    csv_path = os.path.join(OUT_DIR, "s4_fig_data.csv")
    df[["locus", "panel", "access_k562", "access_gm12878"]].to_csv(csv_path, index=False)
    print("  saved {}".format(csv_path))


if __name__ == "__main__":
    df = load_results_csv()

    make_fig_s1()
    make_fig_s2()
    make_fig_s3(df)
    make_fig_s4(df)

    print("\nAll available SI figures and source-data CSVs written to ./{}/".format(OUT_DIR))
    print("TIFF files are PLOS-submission-ready (RGB, {} dpi). PNG files are for quick viewing "
          "and for embedding in supplementary.tex while drafting.".format(DPI))
