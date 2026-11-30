#!/usr/bin/env python3
"""
meanfield_and_sparse.py -- items 4 and 5 of the pre-submission assessment.

MODE 1  (default, fast, no simulation, ~5-10 min):
    python3 meanfield_and_sparse.py
  For all 184 loci and both cell lines, rebuilds the exact per-bp landscape
  the simulation used (m.build_dense_landscape) and computes three
  closed-form dwell-time predictions:
     tau_flat  = exp(-U_max * mean f) / k_off0      (flat window)
     tau_eq    = <exp(-U)>_x / k_off0                (bound walker at Boltzmann
                                                      equilibrium p(x) ~ exp(-U);
                                                      the simulation's drift
                                                      D' - D U' gives exactly
                                                      this stationary density)
     tau_unif  = 1 / (k_off0 <exp(+U)>_x)            (walker sits where it lands,
                                                      landing uniform)
  and compares each with the simulated dwell times already on disk.
  It also builds the SPARSE (mC-only) landscape -- methyl marks only at
  measured CpGs, no interpolation between them -- and reports how different
  it is from the interpolated one (mean U, roughness, predicted dwell).

MODE 2  (simulation, long; resumable):
    python3 meanfield_and_sparse.py --simulate interp   [--loci all|original53]
    python3 meanfield_and_sparse.py --simulate sparse   [--loci all|original53]
  Re-runs the stochastic simulation with identical seeds and parameters,
  but now SAVES every trajectory's dwell time / fraction bound (exact
  per-locus 95% CIs, item 5) and the fraction of time each trajectory
  spends clamped at a window edge (boundary diagnostic for Methods).
  'interp' reproduces the published landscape (checks reproducibility to
  the last digit against genomewide_full_panel_results.csv);
  'sparse' is the physically faithful mC-only landscape (weakness 4).
  Each finished locus is appended to the output CSV immediately; re-running
  the same command skips loci already done.

Outputs:
  meanfield_exact.csv, meanfield_exact_summary.json         (mode 1)
  perworker_<landscape>.csv, perworker_<landscape>_summary.json (mode 2)
"""
import os
import sys
import json
import time
import argparse

import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import gaussian_filter1d

import myc_facilitated_diffusion as m
import multi_locus_methylation_kinetics as mlk
import revision_common as rc

U_MAX = m.U_MAX_KT
K_OFF0 = m.K_OFF_0_PER_S
SIGMA_BP = m.FOOTPRINT_BP / 4.0


# ---------------------------------------------------------------------------
# Landscapes
# ---------------------------------------------------------------------------
def interp_landscape(raw, start, end):
    return m.build_dense_landscape(raw, start, end)          # exactly as published


def sparse_landscape(raw, start, end, u_max_kt=U_MAX, d0=m.D0_BP2_PER_S):
    """Methyl marks only where a CpG was measured: delta(m_i) at each CpG,
    smoothed by the same footprint Gaussian (sigma = footprint/4) and scaled
    so an isolated fully methylated CpG still peaks at f = 1. No value is
    assigned to bases between CpGs."""
    fine = np.arange(start, end + 1)
    spikes = np.zeros(len(fine))
    idx = raw["pos"].to_numpy() - start
    ok = (idx >= 0) & (idx < len(fine))
    np.add.at(spikes, idx[ok], raw["meth_fraction"].to_numpy()[ok])
    f = gaussian_filter1d(spikes, sigma=SIGMA_BP, mode="constant")
    peak_unit = gaussian_filter1d(np.eye(1, 61, 30).ravel(), sigma=SIGMA_BP).max()
    f = np.clip(f / peak_unit, 0.0, 1.0)
    U = f * u_max_kt
    return pd.DataFrame({"pos": fine, "meth_fraction": f, "smooth_meth": f,
                         "U_x": U, "D_x": d0 * np.exp(-U)})


def predictions(land):
    U = land["U_x"].to_numpy()
    return {
        "mean_f": float(land["smooth_meth"].mean()),
        "tau_flat": float(np.exp(-U.mean()) / K_OFF0),
        "tau_eq": float(np.mean(np.exp(-U)) / K_OFF0),
        "tau_unif": float(1.0 / (K_OFF0 * np.mean(np.exp(U)))),
        "U_sd": float(U.std()),
        "U_mean_abs_grad": float(np.mean(np.abs(np.gradient(U)))),
    }


# ---------------------------------------------------------------------------
# Mode 1
# ---------------------------------------------------------------------------
def mode_meanfield():
    panel = rc.load_panel()
    rows = []
    t0 = time.time()
    for i, r in panel.iterrows():
        rec = {"locus": r.locus, "tier": r.tier, "chromosome_scope": r.chromosome_scope}
        for cell, fpath in rc.CELL_FILES.items():
            raw = rc.raw_df(fpath, r.chrom, int(r.start), int(r.end))
            for lname, builder in [("interp", interp_landscape), ("sparse", sparse_landscape)]:
                pr = predictions(builder(raw, int(r.start), int(r.end)))
                for k, v in pr.items():
                    rec["{}_{}_{}".format(lname, k, cell)] = v
        rec["sim_dwell_K562"] = r.dwell_k562
        rec["sim_dwell_GM12878"] = r.dwell_gm12878
        rec["sim_dwell_diff"] = r.dwell_diff_k562_minus_gm
        rec["meth_diff"] = r.meth_diff_k562_minus_gm
        rows.append(rec)
        if (i + 1) % 20 == 0:
            print("  {}/{} loci ({:.0f}s)".format(i + 1, len(panel), time.time() - t0))
    df = pd.DataFrame(rows)
    df.to_csv("meanfield_exact.csv", index=False)

    summ = {}
    print("\nSimulated (interpolated landscape) vs closed-form predictions, {} loci".format(len(df)))
    for k in ["tau_flat", "tau_eq", "tau_unif"]:
        x = df["interp_{}_K562".format(k)] - df["interp_{}_GM12878".format(k)]
        r_diff = stats.pearsonr(x, df.sim_dwell_diff)[0]
        rk = stats.pearsonr(df["interp_{}_K562".format(k)], df.sim_dwell_K562)[0]
        rg = stats.pearsonr(df["interp_{}_GM12878".format(k)], df.sim_dwell_GM12878)[0]
        ratio = np.concatenate([df.sim_dwell_K562 / df["interp_{}_K562".format(k)],
                                df.sim_dwell_GM12878 / df["interp_{}_GM12878".format(k)]])
        rmse = float(np.sqrt(np.mean(np.concatenate([
            (df.sim_dwell_K562 - df["interp_{}_K562".format(k)]) ** 2,
            (df.sim_dwell_GM12878 - df["interp_{}_GM12878".format(k)]) ** 2]))))
        summ[k] = {"r_diff": float(r_diff), "r_abs_K562": float(rk), "r_abs_GM12878": float(rg),
                   "sim_over_pred_median": float(np.median(ratio)), "rmse_abs_s": rmse}
        print("  {:9s} r(diff)={:.4f}  r(abs) K562={:.4f} GM={:.4f}  sim/pred median={:.3f}  "
              "RMSE={:.4f} s".format(k, r_diff, rk, rg, np.median(ratio), rmse))

    print("\nSparse (mC-only) vs interpolated landscape")
    sp = {}
    for cell in ["K562", "GM12878"]:
        sp[cell] = {
            "mean_U_interp_median": float(np.median(df["interp_mean_f_" + cell] * U_MAX)),
            "mean_U_sparse_median": float(np.median(df["sparse_mean_f_" + cell] * U_MAX)),
            "U_sd_interp_median": float(np.median(df["interp_U_sd_" + cell])),
            "U_sd_sparse_median": float(np.median(df["sparse_U_sd_" + cell])),
        }
        print("  {:8s} median mean U: interp {:.3f} kT, sparse {:.3f} kT | median SD(U): "
              "interp {:.3f}, sparse {:.3f}".format(cell, sp[cell]["mean_U_interp_median"],
                                                     sp[cell]["mean_U_sparse_median"],
                                                     sp[cell]["U_sd_interp_median"],
                                                     sp[cell]["U_sd_sparse_median"]))
    xs = df["sparse_tau_eq_K562"] - df["sparse_tau_eq_GM12878"]
    r_sp, p_sp = stats.pearsonr(df.meth_diff, xs)
    r_cross = stats.pearsonr(xs, df.sim_dwell_diff)[0]
    sp["predicted_sparse_diff_vs_meth_diff"] = {"r": float(r_sp), "p": float(p_sp)}
    sp["predicted_sparse_diff_vs_interp_sim_diff"] = {"r": float(r_cross)}
    sp["predicted_sparse_diff_median_abs_s"] = float(np.median(np.abs(xs)))
    sp["interp_sim_diff_median_abs_s"] = float(np.median(np.abs(df.sim_dwell_diff)))
    print("  sparse tau_eq diff vs meth diff: r={:.3f}; vs published sim diff: r={:.3f}".format(r_sp, r_cross))
    print("  median |predicted diff|: sparse {:.4f} s vs published {:.4f} s".format(
        sp["predicted_sparse_diff_median_abs_s"], sp["interp_sim_diff_median_abs_s"]))
    summ["sparse_vs_interp"] = sp
    with open("meanfield_exact_summary.json", "w") as f:
        json.dump(summ, f, indent=2)
    print("\nSaved meanfield_exact.csv, meanfield_exact_summary.json")


# ---------------------------------------------------------------------------
# Mode 2
# ---------------------------------------------------------------------------
def per_worker(results, dt, x_min, x_max):
    """Per trajectory: fraction bound, mean dwell, and fraction of steps the
    walker sits clamped at a window edge (the integrator clamps, it does not
    reflect, so time can pile up at x_min / x_max)."""
    fb, dw = m.per_worker_stats(results, dt)
    edge = []
    for r in results:
        x = r["x"]
        edge.append(float(np.mean((x <= x_min + 0.5) | (x >= x_max - 0.5))))
    return fb, dw, np.array(edge)


def mode_simulate(landscape, loci_sel):
    panel = rc.load_panel()
    if loci_sel == "original53":
        panel = panel[panel.chromosome_scope == "original_6chr"]
    out_csv = "perworker_{}.csv".format(landscape)
    done = set()
    if os.path.exists(out_csv):
        done = set(pd.read_csv(out_csv, usecols=["locus"])["locus"])
        print("Resuming: {} loci already in {}".format(len(done), out_csv))
    builder = interp_landscape if landscape == "interp" else sparse_landscape
    t0 = time.time()
    for k, (_, r) in enumerate(panel.iterrows()):
        if r.locus in done:
            continue
        rows = []
        for cell, fpath in rc.CELL_FILES.items():
            raw = rc.raw_df(fpath, r.chrom, int(r.start), int(r.end))
            land = builder(raw, int(r.start), int(r.end))
            res = rc.run_ensemble(land, base_seed=mlk.stable_seed(r.locus, cell))
            fb, dw, edge = per_worker(res, m.DT_S, int(r.start), int(r.end))
            for w in range(len(fb)):
                rows.append({"locus": r.locus, "tier": r.tier,
                             "chromosome_scope": r.chromosome_scope, "cell": cell,
                             "worker": w, "fraction_bound": fb[w], "dwell_s": dw[w],
                             "edge_fraction": edge[w],
                             "mean_f": float(land["smooth_meth"].mean())})
            del res
        pd.DataFrame(rows).to_csv(out_csv, mode="a", header=not os.path.exists(out_csv),
                                  index=False)
        print("  [{}/{}] {} done ({:.0f} s elapsed)".format(k + 1, len(panel), r.locus,
                                                         time.time() - t0))
    summarise_perworker(landscape, panel)


def summarise_perworker(landscape, panel):
    pw = pd.read_csv("perworker_{}.csv".format(landscape))
    recs = []
    for locus, g in pw.groupby("locus", sort=False):
        a = g[g.cell == "K562"].dwell_s.to_numpy()
        b = g[g.cell == "GM12878"].dwell_s.to_numpy()
        diff = a.mean() - b.mean()
        va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
        se = np.sqrt(va + vb)
        dfw = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
        tc = stats.t.ppf(0.975, dfw)
        mf = g.groupby("cell").mean_f.first()
        recs.append({"locus": locus, "tier": g.tier.iloc[0],
                     "chromosome_scope": g.chromosome_scope.iloc[0],
                     "meth_diff": mf["K562"] - mf["GM12878"],
                     "dwell_K562": a.mean(), "dwell_GM12878": b.mean(),
                     "dwell_diff": diff, "ci95_lo": diff - tc * se, "ci95_hi": diff + tc * se,
                     "welch_df": dfw, "edge_fraction_mean": g.edge_fraction.mean()})
    s = pd.DataFrame(recs)
    s.to_csv("perworker_{}_locus_summary.csv".format(landscape), index=False)
    ctrl, gene = s[s.tier != "gene"], s[s.tier == "gene"]
    out = {"landscape": landscape, "n_loci": int(len(s)),
           "edge_fraction_median": float(s.edge_fraction_mean.median()),
           "edge_fraction_max": float(s.edge_fraction_mean.max())}
    for lab, sub in [("controls", ctrl), ("genes", gene), ("all", s)]:
        if len(sub) > 3:
            r, p = stats.pearsonr(sub.meth_diff, sub.dwell_diff)
            z, se = np.arctanh(r), 1 / np.sqrt(len(sub) - 3)
            out[lab] = {"n": int(len(sub)), "r": float(r),
                        "ci95": [float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))],
                        "p": float(p)}
            print("  {:8s} n={:3d} r={:+.3f} [{:+.3f}, {:+.3f}]".format(
                lab, len(sub), r, *out[lab]["ci95"]))
    if landscape == "interp" and os.path.exists(rc.PANEL_CSV):
        pub = rc.load_panel().set_index("locus")
        j = s.set_index("locus").join(pub[["dwell_diff_k562_minus_gm"]], how="inner")
        out["max_abs_dev_from_published_s"] = float(
            np.max(np.abs(j.dwell_diff - j.dwell_diff_k562_minus_gm)))
        print("  reproducibility vs published CSV: max |delta dwell diff| = {:.2e} s".format(
            out["max_abs_dev_from_published_s"]))
    print("  boundary: median fraction of time at a window edge = {:.4f} (max {:.4f})".format(
        out["edge_fraction_median"], out["edge_fraction_max"]))
    with open("perworker_{}_summary.json".format(landscape), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate", choices=["interp", "sparse"], default=None)
    ap.add_argument("--loci", choices=["all", "original53"], default="all")
    ap.add_argument("--summarise-only", action="store_true")
    a = ap.parse_args()
    if a.simulate is None:
        mode_meanfield()
    elif a.summarise_only:
        summarise_perworker(a.simulate, None)
    else:
        mode_simulate(a.simulate, a.loci)
