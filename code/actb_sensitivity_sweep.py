#!/usr/bin/env python3
"""
Is ACTB's outlier status robust to the order-of-magnitude parameter uncertainty
already acknowledged for the model in general?
======================================================================================

WHY THIS EXISTS
-----------------
myc_parameter_sensitivity.py already tested whether the general K562-vs-GM12878
kinetic effect (direction and significance) is robust to 2x variation in each of
U_max, k_off0, k_on -- but only at the MYC locus, and only for MYC's own
K562-vs-GM12878 comparison, not for the residual-outlier-vs-control-baseline test
that makes ACTB the paper's central finding. A peer reviewer specifically asked
for this to be extended: does ACTB remain a Bonferroni-significant outlier from
the control-panel baseline under the same parameter perturbations already shown
not to change the *general* trend?

This reuses your already-cached WGBS chromosome data and the exact same locus
panel (same seeds, so the same 47 control loci + 6 genes every time) -- the ONLY
thing that changes across the 7 conditions below is the kinetic parameters. No
new data download needed.

COST WARNING
------------
This reruns the full simulation (6 genes + 47 controls) SEVEN times (baseline +
6 one-at-a-time perturbations), i.e. roughly 7x the wall time of one normal run
of multi_locus_methylation_kinetics.py. Budget accordingly (expect on the order
of 30-40 minutes based on a single run taking ~5 minutes on your hardware).

USAGE
-----
    python3 actb_sensitivity_sweep.py
"""

import json
import time

import numpy as np
import pandas as pd

import myc_facilitated_diffusion as m
import multi_locus_methylation_kinetics as mlk

BONFERRONI_ALPHA = 0.05 / 6

# One-at-a-time perturbations, matching myc_parameter_sensitivity.py's design:
# baseline, then each of U_max/k_off0/k_on individually halved and doubled.
CONDITIONS = [
    {"name": "baseline",     "u_max_kt": None, "k_off0": None, "k_on": None},
    {"name": "U_max x0.5",   "u_max_kt": m.U_MAX_KT * 0.5, "k_off0": None, "k_on": None},
    {"name": "U_max x2",     "u_max_kt": m.U_MAX_KT * 2.0, "k_off0": None, "k_on": None},
    {"name": "k_off0 x0.5",  "u_max_kt": None, "k_off0": m.K_OFF_0_PER_S * 0.5, "k_on": None},
    {"name": "k_off0 x2",    "u_max_kt": None, "k_off0": m.K_OFF_0_PER_S * 2.0, "k_on": None},
    {"name": "k_on x0.5",    "u_max_kt": None, "k_off0": None, "k_on": m.K_ON_PER_S * 0.5},
    {"name": "k_on x2",      "u_max_kt": None, "k_off0": None, "k_on": m.K_ON_PER_S * 2.0},
]


def run_condition(condition, gene_panel, control_panel):
    print("\n" + "=" * 70)
    print("CONDITION: {}  (U_max={}, k_off0={}, k_on={})".format(
        condition["name"],
        condition["u_max_kt"] if condition["u_max_kt"] is not None else m.U_MAX_KT,
        condition["k_off0"] if condition["k_off0"] is not None else m.K_OFF_0_PER_S,
        condition["k_on"] if condition["k_on"] is not None else m.K_ON_PER_S))
    print("=" * 70)

    gene_results, control_results = [], []
    for locus in gene_panel:
        try:
            r = mlk.run_locus(locus, u_max_kt=condition["u_max_kt"],
                               k_off0=condition["k_off0"], k_on=condition["k_on"])
            gene_results.append(r)
        except Exception as e:
            print("  SKIPPED {}: {}".format(locus["name"], e))
    for locus in control_panel:
        try:
            r = mlk.run_locus(locus, u_max_kt=condition["u_max_kt"],
                               k_off0=condition["k_off0"], k_on=condition["k_on"])
            control_results.append(r)
        except Exception as e:
            continue  # control panel failures are expected/handled silently, as in the main pipeline

    df_gene = pd.DataFrame(gene_results)
    df_control = pd.DataFrame(control_results)
    outlier_df, fit_params = mlk.residual_outlier_test(df_control, df_gene)

    actb_row = None
    if outlier_df is not None:
        match = outlier_df[outlier_df["locus"] == "ACTB"]
        if not match.empty:
            actb_row = match.iloc[0].to_dict()

    return {
        "condition": condition["name"],
        "n_genes": len(df_gene), "n_controls": len(df_control),
        "actb_p_value": actb_row["p_value"] if actb_row else None,
        "actb_t_stat": actb_row["t_stat"] if actb_row else None,
        "actb_residual": actb_row["residual"] if actb_row else None,
        "actb_significant_bonferroni": bool(actb_row["p_value"] < BONFERRONI_ALPHA) if actb_row else None,
    }


if __name__ == "__main__":
    t0 = time.time()

    needed_chroms = sorted({loc["chrom"] for loc in mlk.LOCUS_PANEL})
    mlk.build_chromosome_caches(m.K562_FILE, needed_chroms)
    mlk.build_chromosome_caches(m.GM12878_FILE, needed_chroms)

    gene_panel = [loc for loc in mlk.LOCUS_PANEL if loc["name"] != "CDKN2A"]
    control_panel = mlk.generate_random_control_loci()
    print("Gene panel: {} loci. Control panel: {} loci.".format(len(gene_panel), len(control_panel)))
    print("This will run the FULL simulation {} times (once per condition) -- see the".format(len(CONDITIONS)))
    print("cost warning in this script's docstring for expected wall time.\n")

    rows = []
    for condition in CONDITIONS:
        rows.append(run_condition(condition, gene_panel, control_panel))

    df_summary = pd.DataFrame(rows)

    print("\n" + "=" * 70)
    print("SUMMARY: is ACTB's outlier status robust to parameter uncertainty?")
    print("=" * 70)
    for _, row in df_summary.iterrows():
        sig = "SIGNIFICANT (survives Bonferroni)" if row["actb_significant_bonferroni"] else "NOT significant"
        print("  {:<14s} p={:.4f}  t={:.2f}  residual={:+.4f}s  -> {}".format(
            row["condition"], row["actb_p_value"], row["actb_t_stat"], row["actb_residual"], sig))

    n_sig = int(df_summary["actb_significant_bonferroni"].sum())
    n_total = len(df_summary)
    print("\nACTB remained Bonferroni-significant in {}/{} conditions tested.".format(n_sig, n_total))
    if n_sig == n_total:
        print("ROBUST: the outlier finding holds under every parameter perturbation tested.")
    else:
        failing = df_summary.loc[~df_summary["actb_significant_bonferroni"], "condition"].tolist()
        print("NOT FULLY ROBUST: lost significance under: {}".format(", ".join(failing)))
        print("This is a real, important result to report -- do not treat it as a failed run.")

    df_summary.to_csv("actb_parameter_sensitivity.csv", index=False)
    with open("actb_parameter_sensitivity.json", "w") as f:
        json.dump(rows, f, indent=2, default=float)
    print("\nSaved actb_parameter_sensitivity.csv, actb_parameter_sensitivity.json")
    print("Total wall time: {:.1f}s".format(time.time() - t0))
