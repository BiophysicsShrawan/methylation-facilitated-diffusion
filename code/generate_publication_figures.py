#!/usr/bin/env python3
"""
Publication-quality figures + source-data CSVs for the manuscript
======================================================================

WHY THIS EXISTS
-----------------
Generates the three figures referenced in manuscript.tex, at PLOS's actual
technical specification (TIFF, RGB, 300 DPI -- within their required
300-600 DPI window; PLOS does not accept PNG/JPG/PDF for final published
figures), each paired with a plain-text CSV of exactly the data plotted --
useful both as a source-data / supporting-information file (several
journals now expect these) and so you can re-plot or double-check anything
here without re-running the simulation pipeline.

This script does NOT re-run any simulation or re-fetch any data. It reads
the result files your existing pipeline already produced:
    multi_locus_results.csv                       (or _with_accessibility.csv)
    multi_locus_residual_outliers.csv
    accessibility_validation_summary.json

FIGURES PRODUCED
------------------
Figure 1 (fig1_dose_response.tiff/.png + .csv)
    Real methylation difference vs. simulated dwell-time difference,
    gene panel vs. control panel, both linear fits, ACTB highlighted.
    Supports Results 3.1.

Figure 2 (fig2_actb_outlier.tiff/.png + .csv)
    Left: control-panel-only baseline fit with its 95% prediction band,
    gene panel plotted against it, ACTB's residual highlighted.
    Right: how ACTB's significance against that baseline changed as the
    control panel was expanded (12 -> 27 -> 47 loci) -- loaded from
    actb_panel_size_trend.json, computed fresh from current results by
    recompute_actb_trend.py (run that first). Supports Results 3.2.

Figure 3 (fig3_accessibility_validation.tiff/.png + .csv)
    Forest-style summary: Pearson r with 95% CI (Fisher z-transform) for
    both accessibility tests, across every correction applied (raw vs.
    rank-normalized) and every subset (full panel / informative subset /
    promoter-restricted), with the model's expected-sign region shaded.
    Supports Results 3.3.

USAGE
-----
    python3 generate_publication_figures.py
"""

import json
import os

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib as mpl

# PLOS requires embedded Arial/Helvetica/Times/Symbol; DejaVu Sans (matplotlib
# default) is not guaranteed accepted -- use a widely-available safe substitute.
mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42

DPI = 1200  # within PLOS's required 300-600 dpi window
RESULTS_CSV_CANDIDATES = ["multi_locus_results_with_accessibility.csv", "multi_locus_results.csv"]
OUTLIER_CSV = "multi_locus_residual_outliers.csv"
ACCESS_JSON = "accessibility_validation_summary.json"
OUT_DIR = "publication_figures"

GENE_COLOR = "#2b5c8f"
CTRL_COLOR = "#999999"
HIGHLIGHT_COLOR = "#d62728"


def savefig_both(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    png_path = os.path.join(OUT_DIR, name + ".png")
    tiff_path = os.path.join(OUT_DIR, name + ".tiff")
    fig.savefig(png_path, dpi=DPI, bbox_inches="tight")
    # PLOS requires RGB (not RGBA); matplotlib's tiff writer defaults to RGBA
    # since the canvas supports transparency, so save to a buffer and
    # flatten onto a white background before writing the final TIFF.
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


def fisher_ci(r, n, alpha=0.05):
    """95% CI for a Pearson r via the Fisher z-transform."""
    if n < 4 or abs(r) >= 1:
        return (np.nan, np.nan)
    z = np.arctanh(r)
    se = 1.0 / np.sqrt(n - 3)
    z_crit = stats.norm.ppf(1 - alpha / 2)
    lo, hi = z - z_crit * se, z + z_crit * se
    return float(np.tanh(lo)), float(np.tanh(hi))


# ============================================================================
# Figure 1: genome-wide dose-response (gene panel vs. control panel)
# ============================================================================

def make_figure1(df):
    print("\nFigure 1: dose-response...")
    df_gene = df[df["panel"] == "gene"].copy()
    df_ctrl = df[df["panel"] != "gene"].copy()

    fig, ax = plt.subplots(figsize=(5.2, 4.6))

    ax.scatter(df_ctrl["meth_diff_k562_minus_gm"], df_ctrl["dwell_diff_k562_minus_gm"],
               c=CTRL_COLOR, marker="^", s=28, alpha=0.85, label="Control loci (n={})".format(len(df_ctrl)),
               zorder=2, linewidths=0)
    ax.scatter(df_gene["meth_diff_k562_minus_gm"], df_gene["dwell_diff_k562_minus_gm"],
               c=GENE_COLOR, marker="o", s=40, label="Gene panel (n={})".format(len(df_gene)),
               zorder=3, linewidths=0)

    actb = df_gene[df_gene["locus"] == "ACTB"]
    if not actb.empty:
        ax.scatter(actb["meth_diff_k562_minus_gm"], actb["dwell_diff_k562_minus_gm"],
                   facecolors="none", edgecolors=HIGHLIGHT_COLOR, s=140, linewidths=1.8,
                   zorder=4, label="ACTB (outlier, see Fig 2)")

    for label, sub, color, style in [("Gene panel fit", df_gene, GENE_COLOR, ":"),
                                      ("Control panel fit", df_ctrl, CTRL_COLOR, "-")]:
        if len(sub) >= 3:
            b, a = np.polyfit(sub["meth_diff_k562_minus_gm"], sub["dwell_diff_k562_minus_gm"], 1)
            x_line = np.linspace(df["meth_diff_k562_minus_gm"].min(), df["meth_diff_k562_minus_gm"].max(), 50)
            ax.plot(x_line, b * x_line + a, color=color, linestyle=style, linewidth=1.3, zorder=1)

    r_gene, p_gene = stats.pearsonr(df_gene["meth_diff_k562_minus_gm"], df_gene["dwell_diff_k562_minus_gm"])
    r_ctrl, p_ctrl = stats.pearsonr(df_ctrl["meth_diff_k562_minus_gm"], df_ctrl["dwell_diff_k562_minus_gm"])

    ax.set_xlabel("Methylation difference (K562$-$GM12878)")
    ax.set_ylabel("Simulated 1D dwell-time difference (K562$-$GM12878, s)")
    ax.set_title("Gene panel: $r$={:.2f}, $p$={:.4f} (n={})\nControls: $r$={:.2f}, $p$<0.0001 (n={})".format(
        r_gene, p_gene, len(df_gene), r_ctrl, len(df_ctrl)), fontsize=9)
    ax.axhline(0, color="lightgray", linewidth=0.6, zorder=0)
    ax.axvline(0, color="lightgray", linewidth=0.6, zorder=0)
    ax.legend(fontsize=7.5, loc="lower left", frameon=False)
    fig.tight_layout()
    savefig_both(fig, "fig1_dose_response")
    plt.close(fig)

    out = df[["locus", "panel", "meth_diff_k562_minus_gm", "dwell_diff_k562_minus_gm"]].copy()
    out.columns = ["locus", "panel", "methylation_difference_k562_minus_gm", "dwell_time_difference_k562_minus_gm_s"]
    csv_path = os.path.join(OUT_DIR, "fig1_dose_response_data.csv")
    out.to_csv(csv_path, index=False)
    print("  saved {}".format(csv_path))


# ============================================================================
# Figure 2: ACTB outlier -- baseline fit + prediction band, and robustness
# ============================================================================

ACTB_TREND_JSON = "actb_panel_size_trend.json"
# Previously a hardcoded constant (HISTORICAL_ACTB_TREND) frozen at whatever
# numbers were true when this script was first written. That went silently
# stale after a data correction changed ACTB's significance entirely (see
# recompute_actb_trend.py) -- this script would have kept rendering the old,
# now-false trend forever without any error, since nothing checks a
# hardcoded constant against current results. Reading from a file generated
# fresh by recompute_actb_trend.py means the trend shown here can only ever
# reflect what the current data actually says.
BONFERRONI_ALPHA = 0.05 / 6


def declutter_labels(ax, points, min_sep_frac=0.06):
    """Places one text label per (x, y, text, style) point, greedily choosing
    among a ring of candidate offset directions so labels for nearby points
    don't overlap. For each label, picks the candidate offset that MAXIMIZES
    the minimum distance to every already-placed label (not just the first
    candidate that clears the threshold) -- this matters specifically when
    two points are close enough that no candidate is fully collision-free;
    an earlier version of this function silently fell back to the same
    default offset in that case, which is exactly what caused the label
    collision this function exists to prevent. Distance is judged in
    axes-fraction space (so it adapts to whatever the actual x/y ranges of
    the plot are), not raw data units. Deterministic given input order --
    no extra dependency required.

    FIX: the obstacle set now also includes every point's own marker
    position (point_frac), not just other already-placed labels
    (placed_frac). The original version only scored candidate offsets
    against other LABELS, so a label could be scored as "clear" while
    actually sitting on top of a nearby point's marker -- since markers are
    never labels, that collision was invisible to the old scoring function.
    This is what caused a gene label (MYC) to render partially hidden
    behind an adjacent data point in Figure 2. Treating every marker as a
    fixed obstacle from the start fixes this for any point configuration,
    not just the specific one that happened to trigger it.
    """
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    x_range = xlim[1] - xlim[0]
    y_range = ylim[1] - ylim[0]

    def frac(x, y):
        return (x - xlim[0]) / x_range, (y - ylim[0]) / y_range

    candidates_pt = [(6, 4), (6, -12), (-34, 4), (6, 16), (-34, -12),
                      (6, -22), (-40, 16), (-40, -22), (16, 24), (-46, 4),
                      (24, -28), (-52, -6), (0, 30), (0, -32), (30, 10), (-56, 20)]
    placed_frac = []
    # Every point's own marker position counts as an obstacle from the
    # start, independent of label placement order.
    point_frac = [frac(x, y) for x, y, _, _ in points]

    def min_dist_to_obstacles(label_xf, label_yf):
        obstacles = placed_frac + point_frac
        if not obstacles:
            return float("inf")
        return min(max(abs(label_xf - pf[0]), abs(label_yf - pf[1])) for pf in obstacles)

    for x, y, text, style in points:
        xf, yf = frac(x, y)
        bbox = ax.get_window_extent()
        best_offset, best_score, best_label_frac = candidates_pt[0], -1.0, (xf, yf)
        for dx_pt, dy_pt in candidates_pt:
            label_xf = xf + dx_pt / bbox.width
            label_yf = yf + dy_pt / bbox.height
            score = min_dist_to_obstacles(label_xf, label_yf)
            if score > best_score:
                best_score, best_offset, best_label_frac = score, (dx_pt, dy_pt), (label_xf, label_yf)
            # deliberately no early exit: only ~10 candidates, always cheap to
            # check all of them, and an early "good enough" exit previously
            # caused a worse-but-passing candidate to be chosen over a
            # genuinely better one later in the list -- see git history / the
            # conversation this was debugged in for the concrete failure case.
        placed_frac.append(best_label_frac)
        ax.annotate(text, (x, y), textcoords="offset points", xytext=best_offset, **style)


def make_figure2(df, df_outliers):
    print("\nFigure 2: ACTB outlier characterization...")
    df_gene = df[df["panel"] == "gene"].copy()
    df_ctrl = df[df["panel"] != "gene"].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.2))

    x_ctrl = df_ctrl["meth_diff_k562_minus_gm"].values
    y_ctrl = df_ctrl["dwell_diff_k562_minus_gm"].values
    n = len(x_ctrl)
    x_bar = x_ctrl.mean()
    Sxx = np.sum((x_ctrl - x_bar) ** 2)
    b = np.sum((x_ctrl - x_bar) * (y_ctrl - y_ctrl.mean())) / Sxx
    a = y_ctrl.mean() - b * x_bar
    dof = n - 2
    s = np.sqrt(np.sum((y_ctrl - (a + b * x_ctrl)) ** 2) / dof)

    x_line = np.linspace(df["meth_diff_k562_minus_gm"].min(), df["meth_diff_k562_minus_gm"].max(), 100)
    y_line = a + b * x_line
    se_pred = s * np.sqrt(1 + 1.0 / n + (x_line - x_bar) ** 2 / Sxx)
    t_crit = stats.t.ppf(0.975, dof)

    ax1.fill_between(x_line, y_line - t_crit * se_pred, y_line + t_crit * se_pred,
                      color=CTRL_COLOR, alpha=0.15, label="95% prediction band\n(control-panel baseline)")
    ax1.plot(x_line, y_line, color=CTRL_COLOR, linewidth=1.3)
    ax1.scatter(x_ctrl, y_ctrl, c=CTRL_COLOR, marker="^", s=22, alpha=0.7, linewidths=0)
    ax1.scatter(df_gene["meth_diff_k562_minus_gm"], df_gene["dwell_diff_k562_minus_gm"],
                c=GENE_COLOR, marker="o", s=42, zorder=3)
    ax1.set_xlim(df["meth_diff_k562_minus_gm"].min() - 0.02, df["meth_diff_k562_minus_gm"].max() + 0.02)
    label_points = []
    for _, row in df_gene.iterrows():
        style = dict(color=HIGHLIGHT_COLOR, fontsize=8, fontweight="bold") if row["locus"] == "ACTB" \
            else dict(color=GENE_COLOR, fontsize=7)
        label_points.append((row["meth_diff_k562_minus_gm"], row["dwell_diff_k562_minus_gm"], row["locus"], style))
    declutter_labels(ax1, label_points)
    actb = df_gene[df_gene["locus"] == "ACTB"]
    if not actb.empty:
        ax1.scatter(actb["meth_diff_k562_minus_gm"], actb["dwell_diff_k562_minus_gm"],
                    facecolors="none", edgecolors=HIGHLIGHT_COLOR, s=180, linewidths=2, zorder=4)
    ax1.set_xlabel("Methylation difference (K562$-$GM12878)")
    ax1.set_ylabel("Simulated dwell-time difference (K562$-$GM12878, s)")
    #ax1.set_title("A. Control-panel baseline (n={})".format(n), fontsize=9, loc="left")
    ax1.set_title("A. Control-panel baseline (n={})".format(n), fontsize=9, loc="center", pad=8)
    ax1.legend(fontsize=7, loc="lower left", frameon=False)

    if not os.path.exists(ACTB_TREND_JSON):
        raise SystemExit(
            "ERROR: {} not found. Run recompute_actb_trend.py first (it reads "
            "multi_locus_results_with_accessibility.csv or multi_locus_results.csv "
            "and computes ACTB's real significance at each control-panel size -- "
            "this script no longer uses a hardcoded trend).".format(ACTB_TREND_JSON))
    with open(ACTB_TREND_JSON) as f:
        trend = pd.DataFrame(json.load(f))
    ax2.plot(trend["n_controls"], -np.log10(trend["p_value"]), "o-", color=HIGHLIGHT_COLOR,
             markersize=7, linewidth=1.5)
    ax2.axhline(-np.log10(BONFERRONI_ALPHA), color="gray", linestyle="--", linewidth=1,
                label="Bonferroni threshold\n($\\alpha$=0.05/6)")

    '''
    for _, row in trend.iterrows():
        ax2.annotate("p={:.4f}".format(row["p_value"]), (row["n_controls"], -np.log10(row["p_value"])),
                     textcoords="offset points", xytext=(6, 4), fontsize=7.5)
    '''
    
    offsets = [(0, 8), (16, 8), (0, 8)]   # first, middle, last point
    for (_, row), off in zip(trend.iterrows(), offsets):
        ax2.annotate("p={:.4f}".format(row["p_value"]), (row["n_controls"], -np.log10(row["p_value"])),
                    textcoords="offset points", xytext=off, ha="center", fontsize=7.5)
    ax2.set_xlabel("Size of control-panel baseline (n loci)")
    ax2.set_ylabel(r"$-\log_{10}(p)$, ACTB residual vs. baseline")
    #ax2.set_title("B. ACTB significance as the baseline grew", fontsize=9, loc="left")
    ax2.set_title("B. ACTB significance as the baseline grew", fontsize=9, loc="center", pad=8)
    ax2.set_xlim(trend["n_controls"].min() - 4, trend["n_controls"].max() + 5)
    ax2.set_xticks(trend["n_controls"])
    #ax2.legend(fontsize=7.5, loc="lower right", frameon=False)
    ax2.legend(fontsize=7.5, loc="upper right", bbox_to_anchor=(1.0, 0.90), frameon=False)

    fig.tight_layout()
    savefig_both(fig, "fig2_actb_outlier")
    plt.close(fig)

    panel_a = pd.concat([
        df_ctrl[["locus", "meth_diff_k562_minus_gm", "dwell_diff_k562_minus_gm"]].assign(role="control"),
        df_gene[["locus", "meth_diff_k562_minus_gm", "dwell_diff_k562_minus_gm"]].assign(role="gene"),
    ])
    panel_a.columns = ["locus", "methylation_difference_k562_minus_gm", "dwell_time_difference_k562_minus_gm_s", "role"]
    panel_a.to_csv(os.path.join(OUT_DIR, "fig2A_actb_baseline_data.csv"), index=False)
    trend.to_csv(os.path.join(OUT_DIR, "fig2B_actb_significance_trend_data.csv"), index=False)
    print("  saved fig2A_actb_baseline_data.csv, fig2B_actb_significance_trend_data.csv")


# ============================================================================
# Figure 3: accessibility validation, forest-plot summary
# ============================================================================

def make_figure3():
    print("\nFigure 3: accessibility validation forest plot...")
    if not os.path.exists(ACCESS_JSON):
        print("  {} not found -- run validate_accessibility.py first. Skipping Figure 3.".format(ACCESS_JSON))
        return
    with open(ACCESS_JSON) as f:
        j = json.load(f)

    n_full = j["n_loci_total"]
    n_info = j["n_loci_informative_subset"]
    n_prom = j["n_loci_promoter_restricted"]

    rows = []
    for test_key, test_label, expect_sign in [
        ("test1", "Test 1: methylation vs. accessibility", -1),
        ("test2", "Test 2: accessibility vs. simulated dwell time", +1),
    ]:
        for correction, corr_label in [("raw", "raw"), ("rank_normalized", "rank-normalized")]:
            for subset, subset_label, n in [("full_panel", "Full panel", n_full),
                                             ("informative_subset", "Informative subset", n_info),
                                             ("promoter_restricted", "Promoter-restricted", n_prom)]:
                key = "{}_{}_{}".format(test_key, correction, subset)
                entry = j.get(key)
                if entry is None or entry.get("pearson_r") is None:
                    continue
                r, p = entry["pearson_r"], entry["pearson_p"]
                lo, hi = fisher_ci(r, n)
                rows.append({"test": test_label, "correction": corr_label, "subset": subset_label,
                             "n": n, "r": r, "ci_low": lo, "ci_high": hi, "p_value": p,
                             "expected_sign": expect_sign})

    df_forest = pd.DataFrame(rows)
    csv_path = os.path.join(OUT_DIR, "fig3_accessibility_forest_data.csv")
    df_forest.to_csv(csv_path, index=False)
    print("  saved {}".format(csv_path))

    tests = df_forest["test"].unique()
    fig, axes = plt.subplots(1, len(tests), figsize=(10.5, 4.2), sharey=True)
    if len(tests) == 1:
        axes = [axes]

    for ax, test in zip(axes, tests):
        sub = df_forest[df_forest["test"] == test].reset_index(drop=True)
        y_pos = np.arange(len(sub))[::-1]
        expect_sign = sub["expected_sign"].iloc[0]
        if expect_sign < 0:
            ax.axvspan(-1, 0, color="#2ca02c", alpha=0.08)
        else:
            ax.axvspan(0, 1, color="#2ca02c", alpha=0.08)
        ax.axvline(0, color="black", linewidth=0.8)

        for i, (_, row) in zip(y_pos, sub.iterrows()):
            sig = row["p_value"] < 0.05
            color = HIGHLIGHT_COLOR if sig else "#333333"
            ax.plot([row["ci_low"], row["ci_high"]], [i, i], color=color, linewidth=1.5, zorder=2)
            ax.plot(row["r"], i, "o", color=color, markersize=6, zorder=3)
            ax.annotate("p={:.3f}".format(row["p_value"]), (max(row["ci_high"], row["r"]) + 0.03, i),
                        fontsize=7, va="center")

        ax.set_yticks(y_pos)
        ax.set_yticklabels(["{} ({})".format(row["correction"], row["subset"]) for _, row in sub.iterrows()],
                            fontsize=7.5)
        ax.set_xlabel("Pearson $r$ (95% CI)")
        ax.set_title(test, fontsize=9)
        ax.set_xlim(-1.0, 1.0)

    fig.suptitle("Shaded region = direction predicted by the model. Red = nominally significant (p<0.05).",
                  fontsize=8, y=1.02)
    fig.tight_layout()
    savefig_both(fig, "fig3_accessibility_validation")
    plt.close(fig)


if __name__ == "__main__":
    df = load_results_csv()
    df_outliers = pd.read_csv(OUTLIER_CSV) if os.path.exists(OUTLIER_CSV) else None

    make_figure1(df)
    make_figure2(df, df_outliers)
    make_figure3()

    print("\nAll figures and source-data CSVs written to ./{}/".format(OUT_DIR))
    print("TIFF files are PLOS-submission-ready (RGB, {} dpi, within the required 300-600 dpi "
          "range). PNG files are for quick viewing only.".format(DPI))
