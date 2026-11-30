#!/usr/bin/env python3
"""
Orthogonal validation: does real chromatin accessibility agree with the model?
==================================================================================

WHY THIS EXISTS
-----------------
Every result so far is self-referential: real methylation goes into the
model, simulated kinetics come out, and everything is checked against other
things this same pipeline produced. This script brings in an INDEPENDENT
real measurement -- ENCODE DNase-seq/ATAC-seq accessibility peaks -- that
was never used to build the model, and tests two things:

  1. Does real accessibility difference (K562-GM12878) correlate with real
     methylation difference the way textbook biology says it should (more
     methylation -> less accessible)? This is a sanity check on the DATA,
     independent of the simulation entirely.
  2. Does real accessibility difference correlate with the SIMULATED
     dwell-time/fraction-bound difference this pipeline already produced?
     This is the actual validation: if the model's kinetic predictions line
     up with a real, independently-measured, biologically established
     accessibility signal, that is evidence the model is capturing
     something real, not just being internally consistent with itself.

This script does NOT re-run any simulation. It reads the per-locus results
you already have in multi_locus_results.csv and joins in newly fetched real
accessibility data.

REQUIRES
--------
    multi_locus_results.csv          (from multi_locus_methylation_kinetics.py)
    K562_accessibility_peaks.bed.gz  (from fetch_encode_accessibility.py)
    GM12878_accessibility_peaks.bed.gz

USAGE
-----
    python3 validate_accessibility.py
"""

import json

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

K562_PEAKS_FILE = "K562_accessibility_peaks.bed.gz"
GM12878_PEAKS_FILE = "GM12878_accessibility_peaks.bed.gz"
RESULTS_CSV = "multi_locus_results.csv"

# narrowPeak (BED6+4): chrom, start, end, name, score, strand, signalValue, pValue, qValue, peak
NARROWPEAK_COLS = ["chrom", "start", "end", "name", "score", "strand",
                    "signalValue", "pValue", "qValue", "peak"]


def load_narrowpeak(path):
    df = pd.read_csv(path, sep="\t", header=None, compression="infer")
    df = df.iloc[:, :10]
    df.columns = NARROWPEAK_COLS
    df["signalValue"] = pd.to_numeric(df["signalValue"], errors="coerce")
    df = df.dropna(subset=["signalValue"])
    return df.sort_values(["chrom", "start"]).reset_index(drop=True)


def accessibility_score(peaks_df, chrom, start, end):
    """Signal-weighted peak coverage density within [start, end): sum of
    (overlap length * signalValue) across all overlapping peaks, divided by
    window size. Zero if no peaks overlap -- a real, meaningful zero (no
    detected accessibility), not a missing-data placeholder.
    """
    sub = peaks_df[(peaks_df["chrom"] == chrom) &
                   (peaks_df["end"] > start) & (peaks_df["start"] < end)]
    if sub.empty:
        return 0.0
    overlap = np.minimum(sub["end"].values, end) - np.maximum(sub["start"].values, start)
    overlap = np.clip(overlap, 0, None)
    score = float(np.sum(overlap * sub["signalValue"].values))
    return score / (end - start)


if __name__ == "__main__":
    print("Loading real ENCODE accessibility peak calls...")
    k562_peaks = load_narrowpeak(K562_PEAKS_FILE)
    gm_peaks = load_narrowpeak(GM12878_PEAKS_FILE)
    print("  K562: {} peaks".format(len(k562_peaks)))
    print("  GM12878: {} peaks".format(len(gm_peaks)))

    print("Loading simulation results from {}...".format(RESULTS_CSV))
    df = pd.read_csv(RESULTS_CSV)

    df["access_k562"] = df.apply(
        lambda r: accessibility_score(k562_peaks, r["chrom"], r["start"], r["end"]), axis=1)
    df["access_gm12878"] = df.apply(
        lambda r: accessibility_score(gm_peaks, r["chrom"], r["start"], r["end"]), axis=1)
    df["access_diff_k562_minus_gm"] = df["access_k562"] - df["access_gm12878"]

    # RAW accessibility scores from two different ENCODE experiments are not
    # guaranteed to be on a comparable scale -- one assay may simply have
    # been sequenced deeper / called more peaks overall, which would show up
    # as a near-universal "K562 lower than GM12878" pattern that has nothing
    # to do with any individual locus. Percentile-rank each cell line's
    # scores against its OWN distribution across this panel before taking
    # the difference: this is standard practice for comparing signal across
    # samples/batches with different depth (same idea as quantile
    # normalization), and it cancels out any global per-experiment offset,
    # leaving only each locus's RELATIVE openness within its own assay.
    df["access_k562_rank"] = df["access_k562"].rank(pct=True)
    df["access_gm12878_rank"] = df["access_gm12878"].rank(pct=True)
    df["access_diff_rank_normalized"] = df["access_k562_rank"] - df["access_gm12878_rank"]

    print("\n" + "=" * 70)
    print("PER-LOCUS ACCESSIBILITY")
    print("=" * 70)
    for _, row in df.iterrows():
        print("  {:<14s} access K562={:.4f} GM12878={:.4f} raw_diff={:+.4f}  "
              "rank_diff={:+.3f}".format(
                  row["locus"], row["access_k562"], row["access_gm12878"],
                  row["access_diff_k562_minus_gm"], row["access_diff_rank_normalized"]))

    n_k562_lower = int((df["access_diff_k562_minus_gm"] < 0).sum())
    n_k562_higher = int((df["access_diff_k562_minus_gm"] > 0).sum())
    print("\nDirection check: K562 < GM12878 (raw) at {} loci, K562 > GM12878 at {} loci.".format(
        n_k562_lower, n_k562_higher))
    print("If this is heavily one-sided, the raw difference is likely dominated by a")
    print("global assay-depth difference between the two experiments -- trust the")
    print("rank-normalized numbers below over the raw ones in that case.")

    # Accessibility peaks are sparse (concentrated at real regulatory
    # elements), unlike methylation which is measured genome-wide. A locus
    # with ZERO detected peaks in BOTH cell lines contributes a degenerate
    # (0, 0) point -- not evidence of "no difference", just "no signal
    # detected here at all". Report both the full panel and the informative
    # subset (at least one cell line has nonzero accessibility) so a sparse
    # random-control panel doesn't quietly dilute the correlation.
    has_signal = (df["access_k562"] != 0) | (df["access_gm12878"] != 0)
    n_zero = int((~has_signal).sum())
    print("\n{} of {} loci have ZERO detected accessibility peaks in BOTH cell "
          "lines (no signal, not 'no difference') -- excluded from the".format(
              n_zero, len(df)))
    print("'informative subset' correlations below, but still shown in the full-panel ones.")
    df_signal = df[has_signal].copy()

    # Promoter-restricted subset: real gene promoters (the gene panel) plus
    # PROM_-prefixed controls (real TSS, accessibility-confirmed -- see
    # multi_locus_methylation_kinetics.py). Tests whether the methylation<->
    # accessibility relationship, established mainly at promoter CpG islands
    # in the literature, is stronger here than across the general mixed
    # panel (which includes blind random windows and peak-anchored windows
    # of unknown regulatory-element type).
    is_promoter = (df["panel"] == "gene") | (df["locus"].str.startswith("PROM_"))
    df_promoter = df[is_promoter & has_signal].copy()
    n_promoter_total = int(is_promoter.sum())
    print("{} of {} total loci are promoters (gene panel + PROM_ controls); "
          "{} of those have detected accessibility signal.".format(
              n_promoter_total, len(df), len(df_promoter)))

    def report_correlation(label, xcol, ycol, expect):
        print("\n  Full panel (n={}):".format(len(df)))
        r_full, p_full = stats.pearsonr(df[xcol], df[ycol])
        print("    r={:.3f}, p={:.4f}".format(r_full, p_full))
        if len(df_signal) >= 4:
            r_sig, p_sig = stats.pearsonr(df_signal[xcol], df_signal[ycol])
            print("  Informative subset only (n={}, excludes zero-zero loci):".format(len(df_signal)))
            print("    r={:.3f}, p={:.4f}".format(r_sig, p_sig))
        else:
            r_sig, p_sig = None, None
            print("  Informative subset too small (n={}) to report separately.".format(len(df_signal)))
        if len(df_promoter) >= 4:
            r_prom, p_prom = stats.pearsonr(df_promoter[xcol], df_promoter[ycol])
            print("  Promoter-restricted subset (n={}, gene panel + real TSS controls):".format(len(df_promoter)))
            print("    r={:.3f}, p={:.4f}".format(r_prom, p_prom))
        else:
            r_prom, p_prom = None, None
            print("  Promoter-restricted subset too small (n={}) to report separately.".format(len(df_promoter)))
        print("  Expect {}.".format(expect))
        return (r_full, p_full), (r_sig, p_sig), (r_prom, p_prom)

    # --- Test 1: does accessibility difference track methylation difference? ---
    print("\n" + "=" * 70)
    print("TEST 1: real accessibility vs. real methylation (data sanity check)")
    print("=" * 70)
    print("-- raw accessibility difference --")
    (r1, p1), (r1s, p1s), (r1p, p1p) = report_correlation(
        "test1", "meth_diff_k562_minus_gm", "access_diff_k562_minus_gm",
        "NEGATIVE r: more K562 methylation should mean less K562 accessibility, "
        "independent of anything this simulation pipeline did")
    print("\n-- rank-normalized accessibility difference (corrects for possible "
          "assay-depth mismatch) --")
    (r1n, p1n), (r1ns, p1ns), (r1pn, p1pn) = report_correlation(
        "test1_ranknorm", "meth_diff_k562_minus_gm", "access_diff_rank_normalized",
        "NEGATIVE r (same direction as the raw version, but not distorted by a "
        "global per-experiment scale difference)")

    # --- Test 2: does accessibility difference track SIMULATED kinetics? ---
    print("\n" + "=" * 70)
    print("TEST 2: real accessibility vs. SIMULATED dwell-time difference")
    print("=" * 70)
    print("-- raw accessibility difference --")
    (r2, p2), (r2s, p2s), (r2p, p2p) = report_correlation(
        "test2", "access_diff_k562_minus_gm", "dwell_diff_k562_minus_gm",
        "POSITIVE r: less K562 accessibility should correspond to less K562 1D "
        "dwell time -- i.e. real accessibility agrees with what the model predicted")
    print("\n-- rank-normalized accessibility difference --")
    (r2n, p2n), (r2ns, p2ns), (r2pn, p2pn) = report_correlation(
        "test2_ranknorm", "access_diff_rank_normalized", "dwell_diff_k562_minus_gm",
        "POSITIVE r (same direction as the raw version, but not distorted by a "
        "global per-experiment scale difference)")

    if "fraction_bound_diff_k562_minus_gm" in df.columns:
        r3, p3 = stats.pearsonr(df["access_diff_k562_minus_gm"], df["fraction_bound_diff_k562_minus_gm"])
        r3n, p3n = stats.pearsonr(df["access_diff_rank_normalized"], df["fraction_bound_diff_k562_minus_gm"])
        print("\n  (secondary, full panel) access_diff vs. fraction_bound_diff:")
        print("    raw: r={:.3f}, p={:.4f}   rank-normalized: r={:.3f}, p={:.4f}".format(
            r3, p3, r3n, p3n))

    # --- Is ACTB's accessibility itself unusual? (only meaningful if the
    #     residual-outlier columns from the main pipeline are present) ---
    if "baseline_residual" in df.columns and "panel" in df.columns:
        print("\n" + "=" * 70)
        print("Is the ACTB (or other flagged) residual explained by accessibility?")
        print("=" * 70)
        ctrl_access = df.loc[df["panel"] == "random_control", "access_diff_k562_minus_gm"]
        for _, row in df[df["panel"] == "gene"].iterrows():
            pct = float((ctrl_access < row["access_diff_k562_minus_gm"]).mean() * 100)
            print("  {:<10s} access_diff={:+.4f}  ({:.0f}th percentile among {} random controls)".format(
                row["locus"], row["access_diff_k562_minus_gm"], pct, len(ctrl_access)))
        if len(df) >= 4:
            r4, p4 = stats.pearsonr(df["access_diff_k562_minus_gm"], df["baseline_residual"])
            print("  Whole-panel correlation: access_diff vs. baseline_residual: "
                  "r={:.3f}, p={:.4f} (n={})".format(r4, p4, len(df)))

    # --- Plots ---
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(13, 11))
    for ax, xcol, ycol, xlabel, ylabel, title in [
        (ax1, "meth_diff_k562_minus_gm", "access_diff_k562_minus_gm",
         "Methylation difference (K562-GM12878)", "Accessibility difference, raw (K562-GM12878)",
         "Test 1 (raw): methylation vs. real accessibility\n(expect negative)"),
        (ax2, "access_diff_k562_minus_gm", "dwell_diff_k562_minus_gm",
         "Accessibility difference, raw (K562-GM12878)", "Simulated dwell-time diff (K562-GM12878, s)",
         "Test 2 (raw): real accessibility vs. simulated kinetics\n(expect positive)"),
        (ax3, "meth_diff_k562_minus_gm", "access_diff_rank_normalized",
         "Methylation difference (K562-GM12878)", "Accessibility difference, rank-normalized",
         "Test 1 (rank-normalized): corrects for assay-depth mismatch\n(expect negative)"),
        (ax4, "access_diff_rank_normalized", "dwell_diff_k562_minus_gm",
         "Accessibility difference, rank-normalized", "Simulated dwell-time diff (K562-GM12878, s)",
         "Test 2 (rank-normalized): corrects for assay-depth mismatch\n(expect positive)"),
    ]:
        colors = df["panel"].map({"gene": "#2b5c8f", "random_control": "#999999"}) if "panel" in df.columns else "#2b5c8f"
        is_prom = df["locus"].str.startswith("PROM_")
        ax.scatter(df.loc[~is_prom, xcol], df.loc[~is_prom, ycol],
                   c=colors[~is_prom], s=50, zorder=3)
        ax.scatter(df.loc[is_prom, xcol], df.loc[is_prom, ycol],
                   c="#999999", marker="D", s=45, zorder=3, edgecolors="black", linewidths=0.5,
                   label="promoter-anchored" if ax is ax1 else None)
        for _, row in df.iterrows():
            ax.annotate(row["locus"], (row[xcol], row[ycol]), textcoords="offset points",
                        xytext=(5, 5), fontsize=6)
        ax.axhline(0, color="gray", linewidth=0.7, linestyle="--")
        ax.axvline(0, color="gray", linewidth=0.7, linestyle="--")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
    plt.tight_layout()
    plt.savefig("accessibility_validation.png", dpi=300)
    plt.close(fig)
    print("\nSaved accessibility_validation.png (top row: raw, bottom row: rank-normalized)")

    df.to_csv("multi_locus_results_with_accessibility.csv", index=False)
    with open("accessibility_validation_summary.json", "w") as f:
        json.dump({
            "n_loci_total": len(df), "n_loci_zero_signal_both_lines": n_zero,
            "n_loci_informative_subset": len(df_signal),
            "n_loci_promoter_restricted": len(df_promoter),
            "n_loci_k562_lower_raw": n_k562_lower, "n_loci_k562_higher_raw": n_k562_higher,
            "test1_raw_full_panel": {"pearson_r": r1, "pearson_p": p1},
            "test1_raw_informative_subset": {"pearson_r": r1s, "pearson_p": p1s},
            "test1_raw_promoter_restricted": {"pearson_r": r1p, "pearson_p": p1p},
            "test1_rank_normalized_full_panel": {"pearson_r": r1n, "pearson_p": p1n},
            "test1_rank_normalized_informative_subset": {"pearson_r": r1ns, "pearson_p": p1ns},
            "test1_rank_normalized_promoter_restricted": {"pearson_r": r1pn, "pearson_p": p1pn},
            "test2_raw_full_panel": {"pearson_r": r2, "pearson_p": p2},
            "test2_raw_informative_subset": {"pearson_r": r2s, "pearson_p": p2s},
            "test2_raw_promoter_restricted": {"pearson_r": r2p, "pearson_p": p2p},
            "test2_rank_normalized_full_panel": {"pearson_r": r2n, "pearson_p": p2n},
            "test2_rank_normalized_informative_subset": {"pearson_r": r2ns, "pearson_p": p2ns},
            "test2_rank_normalized_promoter_restricted": {"pearson_r": r2pn, "pearson_p": p2pn},
        }, f, indent=2)
    print("Saved multi_locus_results_with_accessibility.csv, accessibility_validation_summary.json")
