#!/usr/bin/env python3
"""
revision_stats.py -- reviewer-driven statistics that need NO new simulation
and NO new download. Reads only result files already produced by the pipeline.

Addresses (pre-submission assessment):
  item 3  formal gene-vs-control test (ANCOVA, interaction + intercept shift,
          minimum detectable effect at n = 6 genes)
  item 4  mean-field check, flat-window approximation
          tau_flat(m) = exp(-U_max * m) / k_off0   (m = window-mean methylation)
          (the exact Boltzmann-weighted version needs the per-bp landscape and
           is in meanfield_exact.py, which you run locally on the WGBS caches)
  item 5  effect sizes: Fisher-z 95% CIs for every correlation; approximate
          95% CIs for each locus's dwell-time difference, reconstructed from
          the stored Welch p-value (exact CIs need per-worker values -> see
          README, optional rerun)
  weakness 2  shows numerically that accessibility Test 2 is a sign-flipped
          copy of Test 1, because dwell_diff is ~linear in meth_diff

Inputs (same folder):
  genomewide_full_panel_results.csv          (184 loci: 6 genes + 178 controls)
  multi_locus_results_with_accessibility.csv (53-locus panel, accessibility)

Outputs:
  revision_stats_summary.json
  locus_effect_sizes.csv
  fig_meanfield_check.png / .pdf
  console report (paste it back)

Usage:  python3 revision_stats.py
Needs:  numpy pandas scipy statsmodels matplotlib
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

U_MAX_KT = 1.5        # Table 1
K_OFF0 = 2.0          # Table 1, s^-1
N_WORKERS = 14        # trajectories per condition
RNG_SEED = 20261103

FULL = "genomewide_full_panel_results.csv"
ACC = "multi_locus_results_with_accessibility.csv"


def fisher_ci(r, n, alpha=0.05):
    z = np.arctanh(r)
    se = 1.0 / np.sqrt(n - 3)
    zc = stats.norm.ppf(1 - alpha / 2)
    return float(np.tanh(z - zc * se)), float(np.tanh(z + zc * se))


def corr_block(x, y, label):
    r, p = stats.pearsonr(x, y)
    lo, hi = fisher_ci(r, len(x))
    return {"label": label, "n": int(len(x)), "r": float(r),
            "ci95": [lo, hi], "p": float(p)}


def main():
    out = {}
    d = pd.read_csv(FULL)
    d["is_gene"] = (d["tier"] == "gene").astype(int)
    d["x"] = d["meth_diff_k562_minus_gm"]
    d["y"] = d["dwell_diff_k562_minus_gm"]

    # ------------------------------------------------------------------
    # Item 5a: correlations with Fisher-z CIs (replace bare p-values)
    # ------------------------------------------------------------------
    g = d[d.is_gene == 1]
    c = d[d.is_gene == 0]
    c6 = c[c.chromosome_scope == "original_6chr"]
    cnew = c[c.chromosome_scope == "genomewide_extension"]
    corrs = [corr_block(g.x, g.y, "gene panel"),
             corr_block(c6.x, c6.y, "controls, original 6 chromosomes"),
             corr_block(cnew.x, cnew.y, "controls, 17 new chromosomes"),
             corr_block(c.x, c.y, "controls, all 23 chromosomes")]
    out["correlations"] = corrs

    # ------------------------------------------------------------------
    # Item 3: ANCOVA  y ~ x * is_gene  (OLS, HC3 robust SEs as a check)
    # ------------------------------------------------------------------
    def ancova(df, tag):
        fit = smf.ols("y ~ x * is_gene", data=df).fit()
        fit_r = smf.ols("y ~ x * is_gene", data=df).fit(cov_type="HC3")
        add = smf.ols("y ~ x + is_gene", data=df).fit()
        res = {
            "panel": tag, "n_total": int(len(df)), "n_genes": int(df.is_gene.sum()),
            "control_slope": float(fit.params["x"]),
            "slope_diff_gene_minus_control": float(fit.params["x:is_gene"]),
            "slope_diff_ci95": [float(v) for v in fit.conf_int().loc["x:is_gene"]],
            "slope_diff_p": float(fit.pvalues["x:is_gene"]),
            "slope_diff_p_HC3": float(fit_r.pvalues["x:is_gene"]),
            "intercept_shift_s": float(add.params["is_gene"]),
            "intercept_shift_ci95_s": [float(v) for v in add.conf_int().loc["is_gene"]],
            "intercept_shift_p": float(add.pvalues["is_gene"]),
            "residual_sd_s": float(np.sqrt(fit.scale)),
        }
        return res, fit

    anc_full, fit_full = ancova(d, "6 genes + 178 controls")
    anc_53, _ = ancova(d[d.chromosome_scope == "original_6chr"], "6 genes + 47 controls")
    out["ancova"] = [anc_full, anc_53]

    # Minimum detectable effect (80% power, alpha 0.05) at n = 6 genes, by
    # simulation from the fitted control model: how large a gene-specific
    # intercept shift / slope change would this design have caught?
    rng = np.random.default_rng(RNG_SEED)
    sd = anc_full["residual_sd_s"]
    b0 = fit_full.params["Intercept"]
    b1 = fit_full.params["x"]
    xs = d.x.values
    isg = d.is_gene.values

    def power_for(shift=0.0, slope_mult=1.0, n_rep=1000):
        hits_shift, hits_slope = 0, 0
        for _ in range(n_rep):
            y = b0 + b1 * xs + rng.normal(0, sd, len(xs))
            y = y + isg * (shift + (slope_mult - 1.0) * b1 * xs)
            sim = pd.DataFrame({"x": xs, "y": y, "is_gene": isg})
            if shift != 0.0:
                p = smf.ols("y ~ x + is_gene", data=sim).fit().pvalues["is_gene"]
                hits_shift += p < 0.05
            if slope_mult != 1.0:
                p = smf.ols("y ~ x * is_gene", data=sim).fit().pvalues["x:is_gene"]
                hits_slope += p < 0.05
        return hits_shift / n_rep, hits_slope / n_rep

    shift_grid = np.round(np.arange(0.005, 0.0401, 0.0025), 4)
    shift_power = []
    for s in shift_grid:
        pw, _ = power_for(shift=s, n_rep=400)
        shift_power.append((float(s), float(pw)))
    mde_shift = next((s for s, pw in shift_power if pw >= 0.8), None)

    slope_grid = [1.25, 1.5, 1.75, 2.0, 2.5, 3.0]
    slope_power = []
    for sm in slope_grid:
        _, pw = power_for(slope_mult=sm, n_rep=400)
        slope_power.append((float(sm), float(pw)))
    mde_slope = next((s for s, pw in slope_power if pw >= 0.8), None)
    out["min_detectable_effect"] = {
        "method": "simulation from control-panel fit, 400 reps per grid point, alpha 0.05, power 0.8",
        "intercept_shift_power": shift_power, "mde_intercept_shift_s": mde_shift,
        "slope_multiplier_power": slope_power, "mde_slope_multiplier": mde_slope,
        "median_abs_dwell_diff_controls_s": float(np.median(np.abs(c.y))),
    }

    # ------------------------------------------------------------------
    # Item 4: flat-window mean-field prediction
    # ------------------------------------------------------------------
    for cl in ["k562", "gm12878"]:
        d["tau_flat_" + cl] = np.exp(-U_MAX_KT * d["mean_meth_" + cl]) / K_OFF0
    d["tau_flat_diff"] = d.tau_flat_k562 - d.tau_flat_gm12878
    mf = {}
    for cl in ["k562", "gm12878"]:
        mf[cl] = corr_block(d["tau_flat_" + cl], d["dwell_" + cl],
                            "simulated vs tau_flat, " + cl)
        ratio = d["dwell_" + cl] / d["tau_flat_" + cl]
        mf[cl]["sim_over_flat_median"] = float(ratio.median())
        mf[cl]["sim_over_flat_range"] = [float(ratio.min()), float(ratio.max())]
    mf["difference"] = corr_block(d.tau_flat_diff, d.y, "simulated diff vs tau_flat diff")
    slope, icpt = np.polyfit(d.tau_flat_diff, d.y, 1)
    mf["difference"]["ols_slope"] = float(slope)
    mf["difference"]["ols_intercept_s"] = float(icpt)
    mf["linear_in_meth_diff"] = corr_block(d.x, d.y, "simulated diff vs meth diff (all 184)")
    out["meanfield_flat"] = mf

    # ------------------------------------------------------------------
    # Item 5b: per-locus effect sizes with approximate 95% CIs
    #   SE recovered from the stored two-sided Welch p:  SE = |diff| / t_obs
    #   df: Welch df lies in [13, 26] for n = 14 per arm; we use df = 13
    #   for both t_obs and t_crit (conservative: widest interval).
    # ------------------------------------------------------------------
    df_w = N_WORKERS - 1
    p = d["dwell_p"].clip(1e-300, 1 - 1e-12)
    t_obs = stats.t.ppf(1 - p / 2, df_w)
    se = np.abs(d.y) / t_obs
    tcrit = stats.t.ppf(0.975, df_w)
    eff = d[["locus", "chrom", "start", "end", "tier", "chromosome_scope",
             "meth_diff_k562_minus_gm", "dwell_diff_k562_minus_gm", "dwell_p"]].copy()
    eff["dwell_diff_se_approx_s"] = se
    eff["dwell_diff_ci95_lo_s"] = d.y - tcrit * se
    eff["dwell_diff_ci95_hi_s"] = d.y + tcrit * se
    eff["tau_flat_diff_s"] = d.tau_flat_diff
    eff.to_csv("locus_effect_sizes.csv", index=False)
    out["effect_sizes_note"] = ("approximate CIs reconstructed from Welch p with df=13; "
                                "exact CIs require per-worker values (optional rerun)")
    out["dwell_diff_median_abs_s"] = float(np.median(np.abs(d.y)))
    out["dwell_diff_median_se_s"] = float(np.nanmedian(se))

    # ------------------------------------------------------------------
    # Weakness 2: Test 2 is Test 1 with the sign flipped
    # ------------------------------------------------------------------
    a = pd.read_csv(ACC)
    tt = []
    for col, lab in [("access_diff_k562_minus_gm", "raw"),
                     ("access_diff_rank_normalized", "rank-normalised")]:
        r1, _ = stats.pearsonr(a.meth_diff_k562_minus_gm, a[col])
        r2, _ = stats.pearsonr(a[col], a.dwell_diff_k562_minus_gm)
        tt.append({"accessibility": lab, "n": int(len(a)),
                   "test1_r_meth_vs_access": float(r1),
                   "test2_r_access_vs_dwell": float(r2)})
    rmd, _ = stats.pearsonr(a.meth_diff_k562_minus_gm, a.dwell_diff_k562_minus_gm)
    out["test1_vs_test2"] = {"r_meth_vs_dwell_53": float(rmd), "rows": tt}

    with open("revision_stats_summary.json", "w") as f:
        json.dump(out, f, indent=2)

    # ------------------------------------------------------------------
    # Figure: mean-field check (supplementary candidate)
    # ------------------------------------------------------------------
    fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.9))
    for cl, mk, lab in [("k562", "o", "K562"), ("gm12878", "s", "GM12878")]:
        axs[0].scatter(d["tau_flat_" + cl], d["dwell_" + cl], s=12, marker=mk,
                       alpha=0.75, label=lab)
    lim = [min(d.tau_flat_k562.min(), d.tau_flat_gm12878.min()) * 0.95,
           max(d.dwell_k562.max(), d.dwell_gm12878.max()) * 1.03]
    axs[0].plot(lim, lim, "k--", lw=0.8, label="y = x")
    axs[0].set_xlabel(r"Flat-window prediction  $e^{-U_{max}\bar m}/k_{off,0}$ (s)")
    axs[0].set_ylabel("Simulated mean 1D dwell time (s)")
    axs[0].set_title("A. Absolute dwell time, 184 loci", fontsize=9)
    axs[0].legend(fontsize=7.5, frameon=False)
    cm = d.is_gene == 0
    axs[1].scatter(d.tau_flat_diff[cm], d.y[cm], c="#8aa6a3", s=14, label="Control loci (n=178)")
    axs[1].scatter(d.tau_flat_diff[~cm], d.y[~cm], c="#1f4e79", s=22, label="Gene panel (n=6)")
    axs[1].legend(fontsize=7.5, frameon=False, loc="upper left")
    xx = np.linspace(d.tau_flat_diff.min(), d.tau_flat_diff.max(), 10)
    axs[1].plot(xx, slope * xx + icpt, color="#444", lw=1)
    axs[1].axhline(0, color="#bbb", lw=0.6)
    axs[1].axvline(0, color="#bbb", lw=0.6)
    axs[1].set_xlabel("Flat-window predicted difference, K562 - GM12878 (s)")
    axs[1].set_ylabel("Simulated dwell-time difference (s)")
    axs[1].set_title("B. K562 - GM12878 difference  (r = {:.3f})".format(
        mf["difference"]["r"]), fontsize=9)
    fig.tight_layout()
    fig.savefig("fig_meanfield_check.png", dpi=600)
    fig.savefig("fig_meanfield_check.pdf")

    # ------------------------------------------------------------------
    # Console report
    # ------------------------------------------------------------------
    print("=" * 72)
    print("CORRELATIONS (Fisher-z 95% CI)")
    for cb in corrs:
        print("  {:38s} n={:3d}  r={:+.3f}  [{:+.3f}, {:+.3f}]".format(
            cb["label"], cb["n"], cb["r"], *cb["ci95"]))
    print("\nANCOVA  dwell_diff ~ meth_diff * gene")
    for a_ in out["ancova"]:
        print("  {}: slope diff {:+.3f} [{:+.3f}, {:+.3f}] p={:.3f} (HC3 p={:.3f}); "
              "intercept shift {:+.4f} s [{:+.4f}, {:+.4f}] p={:.3f}; resid SD {:.4f} s".format(
                  a_["panel"], a_["slope_diff_gene_minus_control"], *a_["slope_diff_ci95"],
                  a_["slope_diff_p"], a_["slope_diff_p_HC3"], a_["intercept_shift_s"],
                  *a_["intercept_shift_ci95_s"], a_["intercept_shift_p"], a_["residual_sd_s"]))
    m_ = out["min_detectable_effect"]
    print("  80%-power MDE at n=6 genes: intercept shift {} s; slope x{} "
          "(median |dwell diff| in controls {:.4f} s)".format(
              m_["mde_intercept_shift_s"], m_["mde_slope_multiplier"],
              m_["median_abs_dwell_diff_controls_s"]))
    print("\nMEAN-FIELD (flat window)")
    for k in ["k562", "gm12878", "difference"]:
        print("  {:42s} r={:.4f}".format(mf[k]["label"], mf[k]["r"]))
    print("  simulated/flat ratio: K562 median {:.3f}, GM12878 median {:.3f}".format(
        mf["k562"]["sim_over_flat_median"], mf["gm12878"]["sim_over_flat_median"]))
    print("  OLS: sim_diff = {:.3f} * flat_diff + {:+.4f}".format(slope, icpt))
    print("\nTEST 1 vs TEST 2 (53 loci; r(meth, dwell) = {:.3f})".format(rmd))
    for row in tt:
        print("  {:16s} Test1 r={:+.3f}   Test2 r={:+.3f}".format(
            row["accessibility"], row["test1_r_meth_vs_access"], row["test2_r_access_vs_dwell"]))
    print("\nLOCUS EFFECT SIZES: median |dwell diff| {:.4f} s, median approx SE {:.4f} s".format(
        out["dwell_diff_median_abs_s"], out["dwell_diff_median_se_s"]))
    print("Saved revision_stats_summary.json, locus_effect_sizes.csv, fig_meanfield_check.png/pdf")


if __name__ == "__main__":
    main()
