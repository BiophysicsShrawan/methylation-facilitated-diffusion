#!/usr/bin/env python3
"""
followup_checks.py -- two questions raised by the step 2-4 results.
No downloads; uses files already produced in this folder.

A. WHY is Test 2 wrong-signed at TSS loci while Test 1 (local) is right?
   Hypothesis: the model only sees the 10-kb mean methylation. At loci with
   a TSS, that mean is dominated by methylation OUTSIDE the promoter
   (flanks / gene body), which in somatic cells rises with transcription,
   i.e. moves opposite to promoter methylation with respect to activity.
   Test: at TSS-containing loci, relate TSS +/- 1 kb accessibility difference
   to (i) TSS +/- 1 kb methylation difference and (ii) methylation difference
   in the rest of the 10-kb window, jointly (rank regression).
   Needs: accessibility_v2_panel.csv (step 3), WGBS caches.

B. Do the dwell-time conclusions survive WGBS biological-replicate noise?
   Uses the closed-form tau_eq = <exp(-U)>/k_off0, which reproduced the
   simulation at r = 0.99 (step 2), to recompute every locus's dwell
   difference for all 4 replicate pairings without re-simulating. Reports
   per-locus SD across pairings, r with methylation per pairing, and the
   gene-vs-control ANCOVA per pairing.
   Needs: wgbs_replicates_summary.json + replicate_cache/ (step 4).

Usage:  python3 -u followup_checks.py 2>&1 | tee revision_logs/9_followup.log
Outputs: followup_window_scale.csv, followup_replicate_tau.csv,
         followup_summary.json
"""
import json
import itertools

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

import myc_facilitated_diffusion as m
import multi_locus_methylation_kinetics as mlk
import revision_common as rc

FLANK = 1000
MIN_CPG = 5
K_OFF0 = m.K_OFF_0_PER_S


def sp(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    r, p = stats.spearmanr(x[ok], y[ok])
    return {"n": int(ok.sum()), "rho": float(r), "p": float(p)}


def outside_mean(fpath, chrom, s, e, a, b):
    pos, meth = rc.cpg_in_window(fpath, chrom, s, e)
    keep = (pos < a) | (pos > b)
    return float(meth[keep].mean()) if keep.sum() >= MIN_CPG else np.nan


def part_a():
    panel = rc.load_panel().set_index("locus")
    acc = pd.read_csv("accessibility_v2_panel.csv")
    t = acc[acc.tss_in_window.notna()].copy()
    rows = []
    for _, r in t.iterrows():
        p = panel.loc[r.locus]
        s, e, tss = int(p.start), int(p.end), int(r.tss_in_window)
        rec = {"locus": r.locus, "tier": r.tier,
               "d_access_tss": r.d_lfe_TSS1k, "d_meth_tss": r.d_meth_TSS1k,
               "d_meth_dense10k": r.meth_diff_dense10k, "sim_dwell_diff": r.sim_dwell_diff}
        mk = outside_mean(rc.K562_FILE, p.chrom, s, e, tss - FLANK, tss + FLANK)
        mg = outside_mean(rc.GM12878_FILE, p.chrom, s, e, tss - FLANK, tss + FLANK)
        rec["d_meth_rest"] = mk - mg
        rows.append(rec)
    d = pd.DataFrame(rows)
    d.to_csv("followup_window_scale.csv", index=False)

    out = {
        "n_tss_loci": int(len(d)),
        "access_vs_meth_tss (expect -)": sp(d.d_meth_tss, d.d_access_tss),
        "access_vs_meth_rest_of_window": sp(d.d_meth_rest, d.d_access_tss),
        "access_vs_meth_dense10k": sp(d.d_meth_dense10k, d.d_access_tss),
        "meth_dense10k_vs_meth_tss": sp(d.d_meth_dense10k, d.d_meth_tss),
        "meth_dense10k_vs_meth_rest": sp(d.d_meth_dense10k, d.d_meth_rest),
        "sim_dwell_vs_access_tss (model expects +)": sp(d.sim_dwell_diff, d.d_access_tss),
    }
    dd = d[["d_access_tss", "d_meth_tss", "d_meth_rest"]].dropna().rank()
    fit = smf.ols("d_access_tss ~ d_meth_tss + d_meth_rest", data=dd).fit()
    out["rank_regression_access_on_tss_and_rest"] = {
        "n": int(len(dd)),
        "beta_tss": float(fit.params["d_meth_tss"]), "p_tss": float(fit.pvalues["d_meth_tss"]),
        "beta_rest": float(fit.params["d_meth_rest"]), "p_rest": float(fit.pvalues["d_meth_rest"]),
    }
    print("A. WINDOW SCALE (loci with a RefSeq TSS in the 10-kb window, n={})".format(len(d)))
    for k, v in out.items():
        if isinstance(v, dict) and "rho" in v:
            print("  {:46s} rho={:+.3f} p={:.3g} n={}".format(k, v["rho"], v["p"], v["n"]))
    rr = out["rank_regression_access_on_tss_and_rest"]
    print("  joint rank regression: TSS meth beta={:+.3f} (p={:.3g}); rest-of-window beta={:+.3f} (p={:.3g})".format(
        rr["beta_tss"], rr["p_tss"], rr["beta_rest"], rr["p_rest"]))
    return out


def tau_eq_window(fpath, chrom, s, e, extra):
    """Returns (tau_eq, window-mean methylation) from the same dense landscape
    the simulation uses."""
    raw = rc.raw_df(fpath, chrom, s, e, extra_dirs=extra)
    land = m.build_dense_landscape(raw, s, e)
    U = land["U_x"].to_numpy()
    return float(np.mean(np.exp(-U)) / K_OFF0), float(land["smooth_meth"].mean())


def part_b():
    summ = json.load(open("wgbs_replicates_summary.json"))
    files = {cell: {rep: "{}_rep{}_{}.bed.gz".format(cell, rep, acc) for rep, acc in reps.items()}
             for cell, reps in summ["files"].items()}
    panel = rc.load_panel()
    rows = []
    for chrom, g in panel.groupby("chrom"):
        for _, r in g.iterrows():
            rec = {"locus": r.locus, "tier": r.tier, "is_gene": int(r.is_gene),
                   "meth_diff_used": r.meth_diff_k562_minus_gm,
                   "sim_dwell_diff": r.dwell_diff_k562_minus_gm}
            for cell, reps in files.items():
                for rep, path in reps.items():
                    try:
                        tau, mm = tau_eq_window(path, r.chrom, int(r.start), int(r.end),
                                                ("replicate_cache",))
                    except ValueError:
                        tau, mm = np.nan, np.nan
                    rec["tau_{}_rep{}".format(cell, rep)] = tau
                    rec["meth_{}_rep{}".format(cell, rep)] = mm
            rows.append(rec)
        rc._CPG_MEMO.clear()
        print("  {} done".format(chrom))
    d = pd.DataFrame(rows)
    kc = [c for c in d if c.startswith("tau_K562")]
    gc = [c for c in d if c.startswith("tau_GM12878")]
    pcols = []
    for a, b in itertools.product(kc, gc):
        col = "dtau_{}__{}".format(a[4:], b[4:])
        d[col] = d[a] - d[b]
        d["dmeth_" + col[5:]] = d["meth_" + a[4:]] - d["meth_" + b[4:]]
        pcols.append(col)
    d["dtau_sd_across_pairings"] = d[pcols].std(axis=1, ddof=1)
    d["dtau_sign_consistent"] = np.sign(d[pcols]).nunique(axis=1) == 1
    eff = pd.read_csv("locus_effect_sizes.csv")[["locus", "dwell_diff_se_approx_s"]]
    d = d.merge(eff, on="locus", how="left")
    d["total_sd_s"] = np.sqrt(d.dwell_diff_se_approx_s ** 2 + d.dtau_sd_across_pairings ** 2)
    d.to_csv("followup_replicate_tau.csv", index=False)

    out = {"pairings": pcols,
           "median_sd_dtau_across_pairings_s": float(d.dtau_sd_across_pairings.median()),
           "median_sim_se_s": float(d.dwell_diff_se_approx_s.median()),
           "median_total_sd_s": float(d.total_sd_s.median()),
           "fraction_sign_consistent": float(d.dtau_sign_consistent.mean()),
           "per_pairing": []}
    print("\nB. REPLICATE PAIRINGS (closed-form tau_eq, {} loci)".format(len(d)))
    for col in pcols:
        xcol = "dmeth_" + col[5:]          # methylation difference of THIS pairing
        sub = d[[xcol, "is_gene", col]].dropna().rename(columns={col: "y", xcol: "x"})
        r_tau = stats.pearsonr(sub.y, sub.x)[0]
        r_sim = stats.pearsonr(d[col].fillna(d[col].mean()), d.sim_dwell_diff)[0]
        fi = smf.ols("y ~ x * is_gene", data=sub).fit()
        fa = smf.ols("y ~ x + is_gene", data=sub).fit()
        rec = {"pairing": col, "r_with_pairing_meth_diff": float(r_tau), "r_with_published_sim": float(r_sim),
               "ancova_slope_p": float(fi.pvalues["x:is_gene"]),
               "ancova_offset_s": float(fa.params["is_gene"]),
               "ancova_offset_p": float(fa.pvalues["is_gene"])}
        out["per_pairing"].append(rec)
        print("  {:42s} r(meth)={:+.3f} r(sim)={:+.3f}  ANCOVA slope p={:.2f}, offset {:+.4f} s p={:.2f}".format(
            col, r_tau, r_sim, rec["ancova_slope_p"], rec["ancova_offset_s"], rec["ancova_offset_p"]))
    print("  median SD of dwell diff across pairings {:.4f} s; simulation SE {:.4f} s; combined {:.4f} s".format(
        out["median_sd_dtau_across_pairings_s"], out["median_sim_se_s"], out["median_total_sd_s"]))
    print("  sign of dwell diff consistent across all pairings: {:.1%} of loci".format(out["fraction_sign_consistent"]))
    return out


if __name__ == "__main__":
    res = {"A_window_scale": part_a(), "B_replicates": part_b()}
    with open("followup_summary.json", "w") as f:
        json.dump(res, f, indent=2)
    print("\nSaved followup_window_scale.csv, followup_replicate_tau.csv, followup_summary.json")
