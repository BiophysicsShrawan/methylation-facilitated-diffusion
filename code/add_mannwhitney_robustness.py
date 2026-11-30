#!/usr/bin/env python3
"""
add_mannwhitney_robustness.py
================================
PI Publication Plan, Track A, Task 3: "Add the non-parametric robustness
check the Methods already flag as pending: rerun the K562-vs-GM12878
comparisons with Mann-Whitney U alongside Welch's t-test."

WHY THIS SCRIPT EXISTS AS A SEPARATE FILE
-------------------------------------------
It does NOT modify myc_facilitated_diffusion.py or
multi_locus_methylation_kinetics.py -- both are left completely untouched,
so the existing, already-verified pipeline (and every number already
reported in the manuscript) stays exactly reproducible. This script
imports those two modules unchanged and adds exactly one thing: a
Mann-Whitney U test computed on the SAME per-worker dwell-time arrays
already produced by the existing ensemble run, so this costs no extra
simulation time -- only the extra (cheap) non-parametric test itself.

This duplicates the body of multi_locus_methylation_kinetics.run_locus()
rather than calling it, specifically so it can capture the per-worker
dwell arrays (dw_k, dw_g) that run_locus() computes internally but does
not return. If run_locus()'s internals change, this needs to be updated
to match -- it is a deliberate, documented duplication, not an oversight.

USAGE
-----
    python3 add_mannwhitney_robustness.py

Requires the same data dependencies as multi_locus_methylation_kinetics.py
(K562/GM12878 WGBS bed9+ files, referenced via myc_facilitated_diffusion's
K562_FILE/GM12878_FILE module globals) and will reuse existing chromosome
caches if present. Produces:
    multi_locus_mannwhitney_robustness.csv  -- per-locus Welch's t and
        Mann-Whitney U p-values side by side, for every locus in the full
        53-locus panel (gene panel + all three control tiers).
    multi_locus_mannwhitney_summary.json    -- headline robustness numbers
        (how many loci agree on significance between the two tests, and
        whether any disagreement is concentrated anywhere informative).
"""

import json
import time

import numpy as np
import pandas as pd
from scipy import stats

import myc_facilitated_diffusion as m
import multi_locus_methylation_kinetics as mlk


def run_locus_with_mwu(locus):
    """Exact duplicate of mlk.run_locus()'s body (see module docstring
    above for why), extended with a Mann-Whitney U test on the same
    per-worker dwell-time arrays already used for the Welch's t-test.
    """
    name, chrom, start, end = locus["name"], locus["chrom"], locus["start"], locus["end"]
    print("\n--- {} ({}:{}-{}) [Welch's t + Mann-Whitney U] ---".format(name, chrom, start, end))

    raw_k562 = mlk.extract_from_chromosome_cache(m.K562_FILE, chrom, start, end)
    raw_gm = mlk.extract_from_chromosome_cache(m.GM12878_FILE, chrom, start, end)

    landscape_k562 = m.build_dense_landscape(raw_k562, start, end)
    landscape_gm = m.build_dense_landscape(raw_gm, start, end)

    meth_k562 = landscape_k562["smooth_meth"].mean()
    meth_gm = landscape_gm["smooth_meth"].mean()
    meth_diff = meth_k562 - meth_gm

    results_k562 = m.run_ensemble_parallel(landscape_k562, "{} K562".format(name),
                                            base_seed=mlk.stable_seed(name, "K562"), verbose=False)
    results_gm = m.run_ensemble_parallel(landscape_gm, "{} GM12878".format(name),
                                          base_seed=mlk.stable_seed(name, "GM12878"), verbose=False)

    fb_k, dw_k = m.per_worker_stats(results_k562, m.DT_S)
    fb_g, dw_g = m.per_worker_stats(results_gm, m.DT_S)

    # existing test (unchanged, for direct side-by-side comparison)
    sig_dw = m.compare_conditions("dwell_time", dw_k, dw_g, name_a="K562", name_b="GM12878")

    # new: Mann-Whitney U on the identical per-worker dwell-time arrays
    u_stat, mwu_p = stats.mannwhitneyu(dw_k, dw_g, alternative="two-sided")
    print("Mann-Whitney U [dwell_time]: K562 vs GM12878: U={:.1f}, p={:.4f}{}".format(
        u_stat, mwu_p, "  <- significant at alpha=0.05" if mwu_p < 0.05 else ""))

    dwell_diff = dw_k.mean() - dw_g.mean()
    direction_as_predicted = bool(np.sign(dwell_diff) == -np.sign(meth_diff)) if meth_diff != 0 else None

    return {
        "locus": name, "chrom": chrom, "start": start, "end": end,
        "meth_diff_k562_minus_gm": float(meth_diff),
        "dwell_diff_k562_minus_gm": float(dwell_diff),
        "welch_t_p": float(sig_dw["p_value"]),
        "mannwhitney_u_stat": float(u_stat),
        "mannwhitney_p": float(mwu_p),
        "welch_significant": bool(sig_dw["p_value"] < 0.05),
        "mwu_significant": bool(mwu_p < 0.05),
        "tests_agree_on_significance": bool((sig_dw["p_value"] < 0.05) == (mwu_p < 0.05)),
        "direction_as_predicted": direction_as_predicted,
    }


if __name__ == "__main__":
    t0 = time.time()

    control_loci = mlk.generate_random_control_loci()
    full_panel = mlk.LOCUS_PANEL + control_loci
    needed_chroms = sorted({loc["chrom"] for loc in full_panel}, key=mlk.chrom_rank)

    print("Building/checking chromosome caches ({} needed)...".format(len(needed_chroms)))
    mlk.build_chromosome_caches(m.K562_FILE, needed_chroms)
    mlk.build_chromosome_caches(m.GM12878_FILE, needed_chroms)

    rows, failures = [], []
    for locus in full_panel:
        try:
            rows.append(run_locus_with_mwu(locus))
        except Exception as e:
            print("  SKIPPED {}: {}".format(locus["name"], e))
            failures.append({"locus": locus["name"], "error": str(e)})

    df = pd.DataFrame(rows)
    df.to_csv("multi_locus_mannwhitney_robustness.csv", index=False)
    print("\nSaved multi_locus_mannwhitney_robustness.csv ({} loci, {} skipped)".format(
        len(df), len(failures)))

    n_agree = df["tests_agree_on_significance"].sum()
    n_total = len(df)
    disagreements = df[~df["tests_agree_on_significance"]]

    summary = {
        "n_loci_total": int(n_total),
        "n_loci_agree_on_significance": int(n_agree),
        "pct_agree": float(100 * n_agree / n_total) if n_total else None,
        "n_welch_significant": int(df["welch_significant"].sum()),
        "n_mwu_significant": int(df["mwu_significant"].sum()),
        "disagreement_loci": disagreements["locus"].tolist(),
        "failures": failures,
    }
    with open("multi_locus_mannwhitney_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print("SUMMARY: Welch's t-test vs. Mann-Whitney U agreement")
    print("=" * 70)
    print("{}/{} loci agree on significance at alpha=0.05 ({:.1f}%)".format(
        n_agree, n_total, summary["pct_agree"]))
    print("Welch's t: {}/{} significant.  Mann-Whitney U: {}/{} significant.".format(
        summary["n_welch_significant"], n_total, summary["n_mwu_significant"], n_total))
    if len(disagreements):
        print("Loci where the two tests disagree: {}".format(summary["disagreement_loci"]))
    else:
        print("No loci show disagreement between the two tests.")
    print("\nTotal wall time: {:.1f}s".format(time.time() - t0))
