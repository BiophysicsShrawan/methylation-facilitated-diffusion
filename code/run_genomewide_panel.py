#!/usr/bin/env python3
"""
run_genomewide_panel.py
=========================

Track B, Task 9, phase 2. Consumes the manifest written by
generate_genomewide_control_panel.py and runs the actual facilitated-
diffusion simulation for every NEW locus (the 133 loci tagged
"genomewide_extension" -- chr1-6, chr10-11, chr13-15, chr18-22, chrX). It
then merges those results with your EXISTING original-panel results (read
from disk, not resimulated) to answer the question Discussion 4.5 poses:
does the "broad, non-locus-specific" baseline effect (Results 3.1) extend
beyond the six chromosomes the gene panel happens to sit on?

WHAT THIS SCRIPT DOES NOT DO
--------------------------------------------------------------------------
It does NOT resimulate the original 54 loci (7 genes + 47 controls). Those
results already exist on disk (default: multi_locus_results.csv, the direct
output of multi_locus_methylation_kinetics.py's own __main__ block) and are
loaded, sanity-checked, and reused as-is. This keeps Results 3.1-3.5 and
Tables S1-S4 exactly as already reported -- nothing here can silently change
those numbers, because nothing here recomputes them.

THREE-WAY CORRELATION SPLIT (the actual point of this script)
--------------------------------------------------------------------------
A single pooled 180-control-locus correlation would be the wrong summary
statistic for the question being asked here -- it could look strong even if
the new 17 chromosomes contribute nothing (dominated by the original 47) or
even if they contribute something DIFFERENT from the original six. This
script instead computes and reports THREE separate control-panel
correlations:
  1. original_6chr   (n≈47)  -- sanity check; MUST reproduce r≈-0.960,
                                 p<0.0001 from Results 3.1 exactly, since
                                 this is literally the same already-run data,
                                 just re-loaded. If this doesn't match, stop
                                 and investigate before trusting anything
                                 else this script produces.
  2. genomewide_extension (n≈133) -- the actual new evidence: does the same
                                 relationship hold on chromosomes that had
                                 ZERO influence on discovering it?
  3. combined, all 23 chromosomes (n≈180) -- the number that would support
                                 (or not) reverting the title back toward
                                 "genome-wide" framing.
A residual-outlier test (genes vs. the FULL combined baseline) is also
recomputed -- an update to the Results 3.2 / Table S1 logic using the larger
baseline, NOT a replacement for it (the six genes and their own simulated
dwell times are unchanged; only the control-panel baseline they're compared
against grows).

USAGE
-----
    python3 run_genomewide_panel.py [--original-csv PATH] [--manifest PATH] [--dry-run]

    --original-csv   path to the existing original-panel results CSV
                      (default: multi_locus_results.csv)
    --manifest       path to the manifest from generate_genomewide_control_
                      panel.py (default: genomewide_control_panel.json)
    --dry-run        print the run plan (loci count, chromosomes needing
                      fresh WGBS caches, estimated new cache-build cost) and
                      exit WITHOUT simulating anything -- use this first.

Requires ENCFF660IHA.bed.gz / GM12878_wgbs_methylation.bed.gz to be present
(same as multi_locus_methylation_kinetics.py) -- this script builds NEW
chromosome-level WGBS caches for the 17 new chromosomes on first run (the
same one-time cost multi_locus_methylation_kinetics.py's own first run paid
for its six chromosomes; expect this to take a while the first time, fast
on every rerun after).

OUTPUT
------
    genomewide_locus_cache/                  -- new WGBS chromosome caches
                                                 (separate directory from
                                                 the original locus_cache/,
                                                 so a failed/interrupted run
                                                 here can never corrupt the
                                                 caches the original 53-locus
                                                 results depend on)
    genomewide_extension_results.csv         -- the 133 NEW loci only
    genomewide_extension_failures.csv        -- any new loci that failed
                                                 (e.g. zero-CpG coverage
                                                 gaps, same as CDKN2A)
    genomewide_full_panel_results.csv        -- original (loaded, unchanged)
                                                 + new, combined, tagged with
                                                 chromosome_scope and tier
    genomewide_correlation_summary.json      -- the three-way correlation
                                                 split described above, plus
                                                 the updated residual-outlier
                                                 test against the full
                                                 combined baseline
"""

import os
import sys
import json
import time
import argparse

import numpy as np
import pandas as pd
from scipy import stats

import multi_locus_methylation_kinetics as mlk
import myc_facilitated_diffusion as m

# Separate cache directory from mlk.CACHE_DIR ("locus_cache/") -- see OUTPUT
# note above. multi_locus_methylation_kinetics.cache_path() derives its
# path from mlk.CACHE_DIR, so pointing that at a new directory for the
# duration of this script's caching step is enough; it is restored
# afterward so nothing else in mlk is left in a modified state.
GENOMEWIDE_CACHE_DIR = "genomewide_locus_cache"


def load_manifest(path):
    with open(path) as f:
        manifest = json.load(f)
    loci = manifest["loci"]
    new_loci = [loc for loc in loci if loc["chromosome_scope"] == "genomewide_extension"]
    original_loci_in_manifest = [loc for loc in loci if loc["chromosome_scope"] == "original_6chr"]
    print("Loaded manifest: {} total loci ({} new, {} original-scope).".format(
        len(loci), len(new_loci), len(original_loci_in_manifest)))
    return new_loci, original_loci_in_manifest, manifest


def load_original_results(path, original_loci_in_manifest):
    if not os.path.exists(path):
        print("ERROR: original results file not found at '{}'.".format(path))
        print("This script does not resimulate the original panel -- point --original-csv")
        print("at the CSV multi_locus_methylation_kinetics.py's own __main__ block already")
        print("wrote (default name: multi_locus_results.csv) before running this.")
        sys.exit(1)

    df = pd.read_csv(path)
    required_cols = {"locus", "chrom", "meth_diff_k562_minus_gm", "dwell_diff_k562_minus_gm"}
    missing = required_cols - set(df.columns)
    if missing:
        print("ERROR: '{}' is missing expected column(s): {}".format(path, missing))
        print("Is this really the output of multi_locus_methylation_kinetics.py?")
        sys.exit(1)

    # Sanity check: every locus name in this CSV should also appear in the
    # manifest's original_6chr scope (guards against accidentally pointing
    # --original-csv at a stale or unrelated results file).
    manifest_names = {loc["name"] for loc in original_loci_in_manifest}
    csv_names = set(df["locus"])
    unexpected = csv_names - manifest_names
    if unexpected:
        print("WARNING: '{}' contains {} locus name(s) not present in the manifest's "
              "original_6chr scope: {}".format(path, len(unexpected), sorted(unexpected)[:10]))
        print("This may be fine (e.g. CDKN2A succeeded here but is excluded elsewhere), but")
        print("verify this is really the panel you think it is before trusting downstream results.")

    def _tier_from_name(name):
        if name.startswith("RANDOM_"):
            return "random_control"
        if name.startswith("PEAK_"):
            return "peak_anchored"
        if name.startswith("PROM_"):
            return "promoter_anchored"
        return "gene"

    df = df.copy()
    df["tier"] = df["locus"].map(_tier_from_name)
    df["chromosome_scope"] = "original_6chr"
    print("Loaded {} original-panel results from '{}' ({} genes, {} controls).".format(
        len(df), path, (df["tier"] == "gene").sum(), (df["tier"] != "gene").sum()))
    return df


def run_new_loci(new_loci):
    needed_chroms = sorted({loc["chrom"] for loc in new_loci}, key=mlk.chrom_rank)
    print("\n" + "=" * 70)
    print("Building WGBS chromosome caches for {} NEW chromosomes: {}".format(
        len(needed_chroms), needed_chroms))
    print("(separate cache dir '{}' -- original locus_cache/ untouched)".format(GENOMEWIDE_CACHE_DIR))
    print("First run: expect this to take a while -- it has to stream both WGBS files")
    print("looking for these 17 chromosomes' rows. Cached after this run.")
    print("=" * 70)

    original_cache_dir = mlk.CACHE_DIR
    mlk.CACHE_DIR = GENOMEWIDE_CACHE_DIR
    try:
        mlk.build_chromosome_caches(m.K562_FILE, needed_chroms)
        mlk.build_chromosome_caches(m.GM12878_FILE, needed_chroms)

        results, failures = [], []
        for i, locus in enumerate(new_loci, 1):
            print("\n[{}/{}]".format(i, len(new_loci)), end=" ")
            try:
                r = mlk.run_locus(locus)
                r["tier"] = locus["tier"]
                r["chromosome_scope"] = "genomewide_extension"
                results.append(r)
                print("  meth_diff(K562-GM)={:+.3f}  dwell_diff(K562-GM)={:+.3f}s (p={:.4f})  "
                      "as predicted: {}".format(
                          r["meth_diff_k562_minus_gm"], r["dwell_diff_k562_minus_gm"],
                          r["dwell_p"], r["direction_as_predicted"]))
            except Exception as e:
                print("  SKIPPED {}: {}".format(locus["name"], e))
                print("    diagnosing why (K562 side):")
                mlk.diagnose_empty_window(m.K562_FILE, locus["chrom"], locus["start"], locus["end"])
                print("    diagnosing why (GM12878 side):")
                mlk.diagnose_empty_window(m.GM12878_FILE, locus["chrom"], locus["start"], locus["end"])
                failures.append({"locus": locus["name"], "chrom": locus["chrom"],
                                  "tier": locus["tier"], "error": str(e)})
    finally:
        mlk.CACHE_DIR = original_cache_dir  # restore, even if something above raised

    return results, failures


def three_way_correlation(df_all):
    """Computes the control-panel (non-gene) correlation separately for
    original_6chr, genomewide_extension, and combined -- see module
    docstring for why a single pooled number is the wrong statistic here.
    """
    out = {}
    df_ctrl = df_all[df_all["tier"] != "gene"]
    for scope_label, sub in [
        ("original_6chr", df_ctrl[df_ctrl["chromosome_scope"] == "original_6chr"]),
        ("genomewide_extension", df_ctrl[df_ctrl["chromosome_scope"] == "genomewide_extension"]),
        ("combined_23chr", df_ctrl),
    ]:
        if len(sub) < 3:
            print("  {}: too few loci (n={}) for a correlation.".format(scope_label, len(sub)))
            out[scope_label] = None
            continue
        r, p = stats.pearsonr(sub["meth_diff_k562_minus_gm"], sub["dwell_diff_k562_minus_gm"])
        n_ok = sub["direction_as_predicted"].sum()
        n_tot = sub["direction_as_predicted"].notna().sum()
        print("  {:<22s}: Pearson r={:+.3f}, p={:.4g}  (direction matched: {}/{}, n={})".format(
            scope_label, r, p, n_ok, n_tot, len(sub)))
        out[scope_label] = {"pearson_r": r, "pearson_p": p, "n": len(sub),
                             "direction_matched": int(n_ok), "direction_total": int(n_tot)}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-csv", default="multi_locus_results.csv")
    parser.add_argument("--manifest", default="genomewide_control_panel.json")
    parser.add_argument("--dry-run", action="store_true",
                         help="Print the run plan and exit without simulating anything.")
    args = parser.parse_args()

    t0 = time.time()
    new_loci, original_loci_in_manifest, manifest = load_manifest(args.manifest)
    df_original = load_original_results(args.original_csv, original_loci_in_manifest)

    if args.dry_run:
        needed_chroms = sorted({loc["chrom"] for loc in new_loci}, key=mlk.chrom_rank)
        print("\n" + "=" * 70)
        print("DRY RUN -- no simulation performed")
        print("=" * 70)
        print("  {} new loci would be simulated across {} new chromosomes: {}".format(
            len(new_loci), len(needed_chroms), needed_chroms))
        print("  {} original loci already loaded from '{}' (not resimulated).".format(
            len(df_original), args.original_csv))
        print("  Estimated new compute: {} loci x 14 trajectories x 2 cell lines x 60s".format(
            len(new_loci)))
        print("  (same per-locus cost as the original panel -- see your own prior run's")
        print("  wall-clock time for {} loci as a scaling reference).".format(len(df_original)))
        return

    results, failures = run_new_loci(new_loci)

    if failures:
        pd.DataFrame(failures).to_csv("genomewide_extension_failures.csv", index=False)
        print("\n{} new loci FAILED (saved to genomewide_extension_failures.csv):".format(len(failures)))
        for f in failures:
            print("  {} ({}): {}".format(f["locus"], f["chrom"], f["error"]))

    if not results:
        print("\nNo new loci succeeded -- nothing to merge or correlate. Stopping.")
        sys.exit(1)

    df_new = pd.DataFrame(results)
    df_new.to_csv("genomewide_extension_results.csv", index=False)
    print("\nSaved {} new-locus results to genomewide_extension_results.csv".format(len(df_new)))

    common_cols = [c for c in df_original.columns if c in df_new.columns]
    df_all = pd.concat([df_original[common_cols], df_new[common_cols]], ignore_index=True)
    df_all.to_csv("genomewide_full_panel_results.csv", index=False)
    print("Saved combined {}-locus panel to genomewide_full_panel_results.csv".format(len(df_all)))

    print("\n" + "=" * 70)
    print("THREE-WAY CONTROL-PANEL CORRELATION (does the baseline effect")
    print("extend to chromosomes that had zero influence on discovering it?)")
    print("=" * 70)
    corr_results = three_way_correlation(df_all)

    orig_r = corr_results.get("original_6chr", {}).get("pearson_r") if corr_results.get("original_6chr") else None
    if orig_r is not None and abs(orig_r - (-0.960)) > 0.02:
        print("\n  WARNING: original_6chr correlation (r={:.3f}) does not closely match the".format(orig_r))
        print("  previously reported r=-0.960 (Results 3.1). Since this scope is loaded")
        print("  unchanged from '{}', a mismatch means either that file is not the panel".format(args.original_csv))
        print("  you think it is, or something upstream has changed -- investigate before")
        print("  trusting the genomewide_extension or combined_23chr numbers above.")

    df_gene = df_all[df_all["tier"] == "gene"]
    df_ctrl_all = df_all[df_all["tier"] != "gene"]
    outlier_df, fit_params = (None, None)
    if len(df_ctrl_all) >= 4 and not df_gene.empty:
        print("\n" + "-" * 70)
        print("UPDATED RESIDUAL-OUTLIER TEST (genes vs. FULL {}-locus combined baseline)".format(
            len(df_ctrl_all)))
        print("-" * 70)
        outlier_df, fit_params = mlk.residual_outlier_test(df_ctrl_all, df_gene)
        if outlier_df is not None:
            for _, row in outlier_df.iterrows():
                flag = ""
                if row["outlier_bonferroni"]:
                    flag = "  <- outlier (survives Bonferroni correction)"
                elif row["outlier_p<0.05"]:
                    flag = "  <- outlier at p<0.05 (uncorrected)"
                print("  {:<10s} residual={:+.4f}s  t={:+.2f}  p={:.4f}{}".format(
                    row["locus"], row["residual"], row["t_stat"], row["p_value"], flag))

    with open("genomewide_correlation_summary.json", "w") as f:
        json.dump({
            "n_original_loci": len(df_original),
            "n_new_loci": len(df_new),
            "n_new_failures": len(failures),
            "three_way_correlation": corr_results,
            "residual_outlier_test_vs_full_baseline":
                outlier_df.to_dict(orient="records") if outlier_df is not None else None,
        }, f, indent=2)
    print("\nSaved genomewide_correlation_summary.json")
    print("Total wall time: {:.1f}s".format(time.time() - t0))


if __name__ == "__main__":
    main()
