#!/usr/bin/env python3
"""
MYC single-locus parameter sensitivity (7 conditions)
============================================================================

WHY THIS EXISTS / PROVENANCE NOTE
-----------------------------------
The original myc_parameter_sensitivity.py no longer exists on disk (lost at
some point during this project). This is a RECONSTRUCTION, not the original
file recovered -- built from three things that DO still exist and are
internally consistent with each other:
  1. actb_sensitivity_sweep.py's established design (same 7 conditions,
     same one-at-a-time perturbation of U_max/k_off0/k_on, same
     import myc_facilitated_diffusion + multi_locus_methylation_kinetics
     pattern).
  2. multi_locus_methylation_kinetics.py's actual run_locus() interface
     (u_max_kt / k_off0 / k_on keyword overrides, returns a dict including
     "dwell_p" and "direction_as_predicted" -- confirmed by reading that
     function directly, not assumed).
  3. generate_si_figures.py's make_fig_s1(), which already expects a
     specific JSON schema (conditions: [{label, U_MAX_KT, K_OFF_0_PER_S,
     K_ON_PER_S, dwell_time_p, dwell_time_significant,
     dwell_time_direction_preserved}, ...]) -- this script produces exactly
     that schema so it plugs in without modifying generate_si_figures.py.

Unlike actb_sensitivity_sweep.py (which reruns the FULL 53-locus panel
under each condition, to test an outlier-vs-baseline claim), this script
only needs ONE locus (MYC) under each condition, since Fig S1's claim is
simpler: does the general, single-locus K562-vs-GM12878 kinetic effect
(direction and significance of the plain Welch's t-test) survive
two-fold parameter perturbation? That makes this cheap -- one Welch's
t-test per condition, not a 47-locus regression refit.

Because this imports multi_locus_methylation_kinetics (as mlk), it
automatically picks up that module's GM12878_FILE correction (Python
caches myc_facilitated_diffusion as a single shared module object, so the
override applied when mlk is imported applies here too -- this was
verified directly, see the conversation history / actb_sensitivity_sweep.py
verification, not assumed by analogy).

USAGE
-----
    python3 myc_parameter_sensitivity.py

Produces: MYC_sensitivity_sweep.json (consumed by generate_si_figures.py's
Fig S1). Only touches chr8 (MYC's chromosome) -- should be fast if that
chromosome's caches already exist from a prior full-panel run.
"""

import json
import time

import myc_facilitated_diffusion as m
import multi_locus_methylation_kinetics as mlk

# Same baseline-relative perturbations as actb_sensitivity_sweep.py, and
# the same value-based label style as the original Fig S1 (e.g.
# "U_MAX_KT=0.75" rather than "U_max x0.5"), for visual continuity with
# the historical figure this reconstructs.
CONDITIONS = [
    {"label": "baseline",          "u_max_kt": None, "k_off0": None, "k_on": None},
    {"label": "U_MAX_KT=0.75",     "u_max_kt": m.U_MAX_KT * 0.5, "k_off0": None, "k_on": None},
    {"label": "U_MAX_KT=3",        "u_max_kt": m.U_MAX_KT * 2.0, "k_off0": None, "k_on": None},
    {"label": "K_OFF_0_PER_S=1",   "u_max_kt": None, "k_off0": m.K_OFF_0_PER_S * 0.5, "k_on": None},
    {"label": "K_OFF_0_PER_S=4",   "u_max_kt": None, "k_off0": m.K_OFF_0_PER_S * 2.0, "k_on": None},
    {"label": "K_ON_PER_S=2",      "u_max_kt": None, "k_off0": None, "k_on": m.K_ON_PER_S * 0.5},
    {"label": "K_ON_PER_S=8",      "u_max_kt": None, "k_off0": None, "k_on": m.K_ON_PER_S * 2.0},
]

MYC_LOCUS = next(loc for loc in mlk.LOCUS_PANEL if loc["name"] == "MYC")


if __name__ == "__main__":
    t0 = time.time()

    print("Building/checking chr8 chromosome cache (MYC only -- other")
    print("chromosomes not needed for this single-locus sweep)...")
    mlk.build_chromosome_caches(m.K562_FILE, ["chr8"])
    mlk.build_chromosome_caches(m.GM12878_FILE, ["chr8"])

    print("\nRunning MYC under all {} conditions...\n".format(len(CONDITIONS)))
    conditions_out = []
    for cond in CONDITIONS:
        print("=" * 70)
        print("CONDITION: {}  (U_max={}, k_off0={}, k_on={})".format(
            cond["label"],
            cond["u_max_kt"] if cond["u_max_kt"] is not None else m.U_MAX_KT,
            cond["k_off0"] if cond["k_off0"] is not None else m.K_OFF_0_PER_S,
            cond["k_on"] if cond["k_on"] is not None else m.K_ON_PER_S))
        print("=" * 70)

        result = mlk.run_locus(MYC_LOCUS, u_max_kt=cond["u_max_kt"],
                                k_off0=cond["k_off0"], k_on=cond["k_on"])

        u_max_used = cond["u_max_kt"] if cond["u_max_kt"] is not None else m.U_MAX_KT
        k_off0_used = cond["k_off0"] if cond["k_off0"] is not None else m.K_OFF_0_PER_S
        k_on_used = cond["k_on"] if cond["k_on"] is not None else m.K_ON_PER_S

        conditions_out.append({
            "label": cond["label"],
            "U_MAX_KT": u_max_used, "K_OFF_0_PER_S": k_off0_used, "K_ON_PER_S": k_on_used,
            "meth_diff_k562_minus_gm": result["meth_diff_k562_minus_gm"],
            "dwell_diff_k562_minus_gm": result["dwell_diff_k562_minus_gm"],
            "dwell_time_p": result["dwell_p"],
            "dwell_time_significant": bool(result["dwell_p"] < 0.05),
            "dwell_time_direction_preserved": result["direction_as_predicted"],
        })
        print("  -> dwell_p={:.4f}  direction_as_predicted={}".format(
            result["dwell_p"], result["direction_as_predicted"]))

    print("\n" + "=" * 70)
    print("SUMMARY: MYC single-locus effect under parameter perturbation")
    print("=" * 70)
    for c in conditions_out:
        sig = "significant (p<0.05)" if c["dwell_time_significant"] else "NOT significant"
        direction = "direction preserved" if c["dwell_time_direction_preserved"] else "DIRECTION REVERSED"
        print("  {:<16s} p={:.4f}  -> {}, {}".format(c["label"], c["dwell_time_p"], sig, direction))

    n_sig = sum(1 for c in conditions_out if c["dwell_time_significant"])
    n_dir = sum(1 for c in conditions_out if c["dwell_time_direction_preserved"])
    print("\n{}/{} conditions significant at p<0.05.".format(n_sig, len(conditions_out)))
    print("{}/{} conditions preserved the predicted direction.".format(n_dir, len(conditions_out)))

    with open("MYC_sensitivity_sweep.json", "w") as f:
        json.dump({"conditions": conditions_out}, f, indent=2)
    print("\nSaved MYC_sensitivity_sweep.json")
    print("Total wall time: {:.1f}s".format(time.time() - t0))
