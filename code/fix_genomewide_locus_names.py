#!/usr/bin/env python3
"""
fix_genomewide_locus_names.py
================================

Fixes a cosmetic naming bug in generate_genomewide_control_panel.py's
blind-random-tier locus generator: generate_random_control_loci_on_chroms()
already builds names as "GW_RANDOM_{i}_{chrom}", and the later
_prefix_gw() helper added a SECOND "GW_" on top of that -- producing names
like "GW_GW_RANDOM_8_chr15" for every one of the 32 random-tier new-chromosome
loci (peak-anchored and promoter-anchored tiers were unaffected; they only
ever got prefixed once).

This bug is COSMETIC ONLY. It never touched coordinates, tier assignment,
chromosome_scope, or any simulated value -- run_genomewide_panel.py uses
each locus's "tier" and "chromosome_scope" fields directly from the
manifest, never parsed from the name string, so nothing about the
correlation results, the residual-outlier test, or Fig. 6 was affected by
it. This script exists purely so the locus names in your saved CSVs read
correctly (e.g. if you ever join on locus name, or just want the files to
look right), WITHOUT rerunning any simulation.

WHAT IT DOES
------------
For each of the three files below, collapses any locus name matching
"GW_GW_..." to "GW_...", and writes a "_FIXED" copy alongside the
original (never overwrites in place, so you always still have the raw
files exactly as your simulation run produced them):

    genomewide_extension_results.csv   -> genomewide_extension_results_FIXED.csv
    genomewide_full_panel_results.csv  -> genomewide_full_panel_results_FIXED.csv
    genomewide_extension_failures.csv  -> genomewide_extension_failures_FIXED.csv

USAGE
-----
    python3 fix_genomewide_locus_names.py

Run this from the directory containing the three raw CSVs (same directory
run_genomewide_panel.py wrote them to). Missing files are skipped with a
warning, not an error, so you can run this even if e.g. no loci failed and
genomewide_extension_failures.csv doesn't exist.

NOTE FOR FUTURE RERUNS
-----------------------
The root cause (the double-prefix in generate_genomewide_control_panel.py)
should also be fixed at the source before generating any NEW panel from
scratch, so this cleanup script doesn't need to be run again. This script
only cleans up files ALREADY produced under the buggy naming.
"""

import os
import sys
import pandas as pd

FILES_TO_FIX = [
    "genomewide_extension_results.csv",
    "genomewide_full_panel_results.csv",
    "genomewide_extension_failures.csv",
]

DOUBLE_PREFIX_PATTERN = r"^GW_GW_"
CORRECT_PREFIX = "GW_"


def fix_file(path):
    if not os.path.exists(path):
        print("  SKIP: '{}' not found in this directory.".format(path))
        return None

    df = pd.read_csv(path)
    if "locus" not in df.columns:
        print("  SKIP: '{}' has no 'locus' column -- not a recognized output file.".format(path))
        return None

    n_before = df["locus"].astype(str).str.startswith("GW_GW_").sum()
    df["locus"] = df["locus"].astype(str).str.replace(DOUBLE_PREFIX_PATTERN, CORRECT_PREFIX, regex=True)
    n_after = df["locus"].astype(str).str.startswith("GW_GW_").sum()

    out_path = path.replace(".csv", "_FIXED.csv")
    df.to_csv(out_path, index=False)

    print("  '{}' -> '{}'".format(path, out_path))
    print("      {} double-prefixed name(s) fixed, {} rows total, {} remaining (should be 0).".format(
        n_before, len(df), n_after))
    if n_after != 0:
        print("      WARNING: some double-prefixed names remain -- inspect manually.")
    return out_path


def main():
    print("=" * 70)
    print("Fixing GW_GW_ double-prefix naming bug (cosmetic only)")
    print("=" * 70)
    fixed_paths = []
    for fname in FILES_TO_FIX:
        result = fix_file(fname)
        if result:
            fixed_paths.append(result)

    if not fixed_paths:
        print("\nNothing fixed -- no matching files found in this directory.")
        sys.exit(1)

    print("\nDone. {} file(s) written:".format(len(fixed_paths)))
    for p in fixed_paths:
        print("  {}".format(p))
    print("\nOriginal (unfixed) files were left untouched, in case you want to compare.")


if __name__ == "__main__":
    main()
