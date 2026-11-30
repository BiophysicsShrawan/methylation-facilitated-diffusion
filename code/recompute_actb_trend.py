#!/usr/bin/env python3
"""
Recompute ACTB's residual-significance trend as the control panel grows
============================================================================

WHY THIS EXISTS
-----------------
generate_publication_figures.py's Figure 2, panel B ("ACTB significance as
the baseline grew") previously read this trend from a HARDCODED constant,
HISTORICAL_ACTB_TREND, frozen at the original (pre-GM12878-fix) values
[12->p=0.0045, 27->p=0.0014, 47->p=0.0015]. After the GM12878 WGBS
correction (ENCFF910HOG, which was CHG data, replaced with the correct
ENCFF570TIL CpG data), ACTB is no longer a significant outlier at all
(p=0.0614 at n=47) -- so that hardcoded constant is now actively wrong, not
just outdated, and generate_publication_figures.py would have silently
rendered a figure contradicting the rest of the paper.

This script recomputes the real trend from the corrected data instead of
re-simulating anything: the three panel sizes (12 -> 27 -> 47) correspond
exactly to the three control-panel tiers being added cumulatively (12 blind
random, +15 accessibility-anchored [[locus names starting "PEAK_"]], +20
promoter-anchored [["PROM_"]] -- confirmed against multi_locus_results.csv's
actual locus-name prefixes, not assumed). Since every locus's dwell time was
already simulated once by multi_locus_methylation_kinetics.py, this only
needs to refit the baseline regression line against different SUBSETS of
already-computed control points -- no resimulation, no WGBS files, no
myc_facilitated_diffusion import, seconds not minutes.

The regression/t-test math below is intentionally an exact, faithful copy of
residual_outlier_test() in multi_locus_methylation_kinetics.py (not
reimplemented from scratch), so this produces identical numbers to what
that function would give for each subset -- verified by unit test below
against a known case before being trusted on the real data.

USAGE
-----
    python3 recompute_actb_trend.py

Requires: multi_locus_results.csv (from the corrected
multi_locus_methylation_kinetics.py run) in the same directory.

Produces: actb_panel_size_trend.json, in the exact format
generate_publication_figures.py now reads (see the corresponding fix
applied to that script's make_figure2()).
"""

import json
import sys

import numpy as np
import pandas as pd
from scipy import stats

RESULTS_CSV = "multi_locus_results.csv"
BONFERRONI_ALPHA = 0.05 / 6


def residual_outlier_test_actb_only(df_control, df_gene):
    """Faithful copy of multi_locus_methylation_kinetics.py's
    residual_outlier_test(), restricted to returning just ACTB's row (all
    that's needed here), to avoid an import dependency on that module or
    on myc_facilitated_diffusion for this small, standalone recomputation."""
    x_c = df_control["meth_diff_k562_minus_gm"].values
    y_c = df_control["dwell_diff_k562_minus_gm"].values
    n = len(x_c)
    if n < 4:
        return None

    x_bar = x_c.mean()
    Sxx = np.sum((x_c - x_bar) ** 2)
    if Sxx == 0:
        return None
    b = np.sum((x_c - x_bar) * (y_c - y_c.mean())) / Sxx
    a = y_c.mean() - b * x_bar
    dof = n - 2
    s = np.sqrt(np.sum((y_c - (a + b * x_c)) ** 2) / dof)

    actb = df_gene[df_gene["locus"] == "ACTB"]
    if actb.empty:
        return None
    row = actb.iloc[0]
    x0, y0 = row["meth_diff_k562_minus_gm"], row["dwell_diff_k562_minus_gm"]
    y_pred = a + b * x0
    se_pred = s * np.sqrt(1 + 1.0 / n + (x0 - x_bar) ** 2 / Sxx)
    resid = y0 - y_pred
    t_stat = resid / se_pred
    p_val = 2 * (1 - stats.t.cdf(abs(t_stat), df=dof))
    return {"n_controls": n, "residual": resid, "t_stat": t_stat, "p_value": p_val}


def _self_test():
    """Verifies the copied math against a hand-computable toy case before
    trusting it on real data -- a straight line plus one known outlier."""
    rng = np.random.default_rng(0)
    x_c = np.linspace(0, 1, 20)
    y_c = -0.3 * x_c + rng.normal(0, 0.01, size=20)  # near-perfect line, tiny noise
    df_control = pd.DataFrame({"meth_diff_k562_minus_gm": x_c, "dwell_diff_k562_minus_gm": y_c})
    # A gene sitting exactly ON the fitted line should have ~zero residual, large p
    df_gene_on_line = pd.DataFrame({"locus": ["ACTB"], "meth_diff_k562_minus_gm": [0.5],
                                     "dwell_diff_k562_minus_gm": [-0.15]})
    result_on = residual_outlier_test_actb_only(df_control, df_gene_on_line)
    assert result_on["p_value"] > 0.5, "Expected a non-outlier to have a large p-value, got {}".format(result_on)
    # A gene FAR from the line should have a tiny p-value
    df_gene_off_line = pd.DataFrame({"locus": ["ACTB"], "meth_diff_k562_minus_gm": [0.5],
                                      "dwell_diff_k562_minus_gm": [-0.5]})
    result_off = residual_outlier_test_actb_only(df_control, df_gene_off_line)
    assert result_off["p_value"] < 0.001, "Expected a clear outlier to have a tiny p-value, got {}".format(result_off)
    print("Self-test passed: on-line case p={:.3f}, off-line case p={:.2e}".format(
        result_on["p_value"], result_off["p_value"]))


if __name__ == "__main__":
    _self_test()

    print("\nLoading {}...".format(RESULTS_CSV))
    df = pd.read_csv(RESULTS_CSV)
    required = {"locus", "panel", "meth_diff_k562_minus_gm", "dwell_diff_k562_minus_gm"}
    missing = required - set(df.columns)
    if missing:
        sys.exit("ERROR: {} is missing expected columns {} -- is this the right file?".format(
            RESULTS_CSV, missing))

    df_gene = df[df["panel"] == "gene"]
    df_ctrl_all = df[df["panel"] == "random_control"].copy()

    tier_12 = df_ctrl_all[df_ctrl_all["locus"].str.startswith("RANDOM_")]
    tier_27 = df_ctrl_all[df_ctrl_all["locus"].str.startswith(("RANDOM_", "PEAK_"))]
    tier_47 = df_ctrl_all  # RANDOM_ + PEAK_ + PROM_, i.e. everything

    print("Tier sizes found: RANDOM_ only = {}, +PEAK_ = {}, +PROM_ (all) = {}".format(
        len(tier_12), len(tier_27), len(tier_47)))
    if not (len(tier_12) == 12 and len(tier_27) == 27 and len(tier_47) == 47):
        print("WARNING: tier sizes don't match the expected 12/27/47 -- panel composition may")
        print("have changed since this script was written. Check locus-name prefixes in")
        print("{} before trusting the output below.".format(RESULTS_CSV))

    trend = []
    for tier_df, label in [(tier_12, "12 (blind random only)"),
                            (tier_27, "27 (+ accessibility-anchored)"),
                            (tier_47, "47 (+ promoter-anchored, full panel)")]:
        result = residual_outlier_test_actb_only(tier_df, df_gene)
        if result is None:
            print("  n={}: could not compute (too few points or degenerate fit)".format(label))
            continue
        sig = "SIGNIFICANT (Bonferroni)" if result["p_value"] < BONFERRONI_ALPHA else \
              ("nominal only (p<0.05, not Bonferroni)" if result["p_value"] < 0.05 else "not significant")
        print("  n={:<38s} ACTB: residual={:+.4f}s  t={:+.2f}  p={:.4f}  -> {}".format(
            label, result["residual"], result["t_stat"], result["p_value"], sig))
        trend.append({"n_controls": result["n_controls"], "p_value": result["p_value"]})

    with open("actb_panel_size_trend.json", "w") as f:
        json.dump(trend, f, indent=2)
    print("\nSaved actb_panel_size_trend.json")
    print("This is real, current data -- not the old hardcoded HISTORICAL_ACTB_TREND constant.")
