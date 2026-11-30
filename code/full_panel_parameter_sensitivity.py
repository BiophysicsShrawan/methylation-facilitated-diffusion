#!/usr/bin/env python3
"""
full_panel_parameter_sensitivity.py
======================================
PI Publication Plan, Track A, Task 8: "Expand the one-at-a-time
parameter-sensitivity sweep (currently MYC-only, Fig S1) to the full
53-locus panel, or at least a random subsample of control loci."

WHAT THIS TESTS (and why it's different from the existing MYC sweep)
------------------------------------------------------------------------
Fig S1 / myc_parameter_sensitivity.py already asks: "does MYC's own
K562-vs-GM12878 dwell-time significance survive 2x parameter
perturbation?" That is a single-locus question.

This script asks the panel-level question that Results 3.1-3.2 actually
rest on: under the SAME seven parameter conditions (baseline + six
one-at-a-time halvings/doublings of U_max, k_off0, k_on), do the two
headline, panel-level conclusions still hold?
  (i) genes and blind controls fall on statistically indistinguishable
      correlations (Results 3.1: r=-0.883 genes vs r=-0.960 controls) --
      i.e. the "baseline effect, not locus-specific" interpretation isn't
      an artifact of this one parameter set, and
  (ii) no gene-panel locus is a statistically robust (Bonferroni) outlier
       from the control-panel baseline (Results 3.2) -- i.e. the ACTB
       retraction's "no locus stands out" conclusion isn't fragile to
       parameter choice either.

Reuses run_locus() (unmodified, imported from multi_locus_methylation_
kinetics as mlk) and residual_outlier_test() (same module) exactly as the
main pipeline does, just called once per locus per condition instead of
once per locus at baseline only, and reads real methylation data via
myc_facilitated_diffusion.py exactly as elsewhere in this project.

COMPUTE COST -- read this before running
-------------------------------------------
53 loci x 7 conditions = 371 full locus-runs, each two cell lines x 14
trajectories. This is the full, most rigorous version. If that is too
slow on your machine, pass --subsample N to run only the 6 gene-panel
loci plus a random N-locus subsample of the 47 controls per condition
(still real data, still every condition, just fewer control loci) --
this is the PI's explicitly-stated fallback ("or at least a random
subsample of control loci"), not a shortcut invented here.

USAGE
-----
    python3 full_panel_parameter_sensitivity.py                # full 53-locus panel
    python3 full_panel_parameter_sensitivity.py --subsample 12  # 6 genes + 12 random controls

Produces:
    full_panel_parameter_sensitivity.json  -- per-condition r/p for both
        panels, and the outlier-test outcome, across all 7 conditions.
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy import stats

import myc_facilitated_diffusion as m
import multi_locus_methylation_kinetics as mlk

CONDITIONS = [
    {"label": "baseline",       "u_max_kt": None, "k_off0": None, "k_on": None},
    {"label": "U_max x0.5",     "u_max_kt": m.U_MAX_KT * 0.5, "k_off0": None, "k_on": None},
    {"label": "U_max x2",       "u_max_kt": m.U_MAX_KT * 2.0, "k_off0": None, "k_on": None},
    {"label": "k_off0 x0.5",    "u_max_kt": None, "k_off0": m.K_OFF_0_PER_S * 0.5, "k_on": None},
    {"label": "k_off0 x2",      "u_max_kt": None, "k_off0": m.K_OFF_0_PER_S * 2.0, "k_on": None},
    {"label": "k_on x0.5",      "u_max_kt": None, "k_off0": None, "k_on": m.K_ON_PER_S * 0.5},
    {"label": "k_on x2",        "u_max_kt": None, "k_off0": None, "k_on": m.K_ON_PER_S * 2.0},
]


def run_condition(panel, gene_names, cond):
    """Runs every locus in `panel` under one parameter condition, returns
    (df_all, r_genes, p_genes, r_controls, p_controls, n_outliers_bonf)."""
    rows, failures = [], []
    for locus in panel:
        try:
            r = mlk.run_locus(locus, u_max_kt=cond["u_max_kt"],
                               k_off0=cond["k_off0"], k_on=cond["k_on"])
            r["panel"] = "gene" if r["locus"] in gene_names else "control"
            rows.append(r)
        except Exception as e:
            failures.append({"locus": locus["name"], "error": str(e)})

    df = pd.DataFrame(rows)
    df_genes = df[df["panel"] == "gene"].reset_index(drop=True)
    df_controls = df[df["panel"] == "control"].reset_index(drop=True)

    r_g, p_g = stats.pearsonr(df_genes["meth_diff_k562_minus_gm"], df_genes["dwell_diff_k562_minus_gm"])
    r_c, p_c = stats.pearsonr(df_controls["meth_diff_k562_minus_gm"], df_controls["dwell_diff_k562_minus_gm"])

    dir_match_genes = int((np.sign(df_genes["dwell_diff_k562_minus_gm"])
                            == -np.sign(df_genes["meth_diff_k562_minus_gm"])).sum())
    dir_match_controls = int((np.sign(df_controls["dwell_diff_k562_minus_gm"])
                               == -np.sign(df_controls["meth_diff_k562_minus_gm"])).sum())

    df_resid, _ = mlk.residual_outlier_test(df_controls, df_genes)
    n_outliers_bonf = int(df_resid["outlier_bonferroni"].sum()) if df_resid is not None else None
    outlier_loci = df_resid.loc[df_resid["outlier_bonferroni"], "locus"].tolist() if df_resid is not None else []

    return {
        "condition": cond["label"],
        "n_genes": len(df_genes), "n_controls": len(df_controls),
        "r_genes": float(r_g), "p_genes": float(p_g),
        "direction_matched_genes": "{}/{}".format(dir_match_genes, len(df_genes)),
        "r_controls": float(r_c), "p_controls": float(p_c),
        "direction_matched_controls": "{}/{}".format(dir_match_controls, len(df_controls)),
        "n_bonferroni_outliers": n_outliers_bonf,
        "outlier_loci": outlier_loci,
        "n_failures": len(failures),
        "failures": failures,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--subsample", type=int, default=None,
                         help="Use only N randomly-subsampled control loci per condition "
                              "instead of the full 47 (still all 6 gene-panel loci).")
    parser.add_argument("--seed", type=int, default=20260810,
                         help="Seed for the control-locus subsample, if --subsample is used.")
    args = parser.parse_args()

    t0 = time.time()

    gene_panel = mlk.LOCUS_PANEL
    gene_names = {loc["name"] for loc in gene_panel}
    all_controls = mlk.generate_random_control_loci()

    if args.subsample is not None and args.subsample < len(all_controls):
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(len(all_controls), size=args.subsample, replace=False)
        controls = [all_controls[i] for i in sorted(idx)]
        print("Subsampling {} of {} control loci (seed={}).".format(
            len(controls), len(all_controls), args.seed))
    else:
        controls = all_controls
        print("Using the full {}-locus control panel.".format(len(controls)))

    panel = gene_panel + controls
    needed_chroms = sorted({loc["chrom"] for loc in panel}, key=mlk.chrom_rank)
    print("Building/checking chromosome caches ({} needed)...".format(len(needed_chroms)))
    mlk.build_chromosome_caches(m.K562_FILE, needed_chroms)
    mlk.build_chromosome_caches(m.GM12878_FILE, needed_chroms)

    condition_results = []
    for i, cond in enumerate(CONDITIONS):
        print("\n" + "=" * 70)
        print("CONDITION {}/{}: {}".format(i + 1, len(CONDITIONS), cond["label"]))
        print("=" * 70)
        out = run_condition(panel, gene_names, cond)
        condition_results.append(out)
        print("  r_genes={:+.3f} (p={:.4f}, dir {})  r_controls={:+.3f} (p={:.4f}, dir {})  "
              "Bonferroni outliers: {}".format(
                  out["r_genes"], out["p_genes"], out["direction_matched_genes"],
                  out["r_controls"], out["p_controls"], out["direction_matched_controls"],
                  out["outlier_loci"] if out["outlier_loci"] else "none"))

    print("\n" + "#" * 70)
    print("# ROBUSTNESS SUMMARY across all {} conditions".format(len(CONDITIONS)))
    print("#" * 70)
    n_conditions_no_outlier = sum(1 for c in condition_results if c["n_bonferroni_outliers"] == 0)
    print("Conditions with ZERO Bonferroni-significant gene-panel outliers: {}/{}".format(
        n_conditions_no_outlier, len(CONDITIONS)))
    r_gene_range = (min(c["r_genes"] for c in condition_results),
                     max(c["r_genes"] for c in condition_results))
    r_ctrl_range = (min(c["r_controls"] for c in condition_results),
                     max(c["r_controls"] for c in condition_results))
    print("Gene-panel r range across conditions: {:.3f} to {:.3f}".format(*r_gene_range))
    print("Control-panel r range across conditions: {:.3f} to {:.3f}".format(*r_ctrl_range))

    payload = {
        "subsample_n": args.subsample,
        "subsample_seed": args.seed if args.subsample is not None else None,
        "conditions": condition_results,
        "n_conditions_no_bonferroni_outlier": n_conditions_no_outlier,
        "n_conditions_total": len(CONDITIONS),
        "r_genes_range": r_gene_range,
        "r_controls_range": r_ctrl_range,
    }
    with open("full_panel_parameter_sensitivity.json", "w") as f:
        json.dump(payload, f, indent=2)
    print("\nSaved full_panel_parameter_sensitivity.json")
    print("Total wall time: {:.1f}s".format(time.time() - t0))
