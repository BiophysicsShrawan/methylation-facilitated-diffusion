#!/usr/bin/env python3
"""
closed_form_checks.py -- exact (closed-form) re-analyses for the final revision.

Run it from your meth-data folder, the same folder that holds
  myc_facilitated_diffusion.py, multi_locus_methylation_kinetics.py,
  revision_common.py, meanfield_and_sparse.py,
  genomewide_full_panel_results.csv, meanfield_exact.csv,
  ctcf_anchored_scan.csv, ctcf_anchored_sim.csv,
  ENCFF660IHA.bed.gz and GM12878_wgbs_methylation.bed.gz (ENCFF570TIL).

Why no simulation is needed: the model obeys detailed balance, so dwell time,
bound fraction and local occupancy have exact closed forms (Supplementary
Section S1.5). Everything below is a few array operations per window, so one
core is enough and the run is light.

Steps
  1. One streaming pass over each WGBS bed.gz keeps chrom, position, read
     count and percent methylation for every CpG inside the 184 panel windows,
     the 2,093 CTCF 10-kb windows and the chr9 region reported lost in K562.
     -> wgbs_extract_K562.csv.gz, wgbs_extract_GM12878.csv.gz (reused on reruns)
  2. Read-depth robustness at the 184 loci: tau_eq with every CpG (as
     published), >= 5 reads and >= 10 reads; correlations, gene-vs-control
     ANCOVA and the residual-outlier test for each.
  3. CTCF: exact local occupancy (fraction of time bound within 50 bp of the
     motif centre) at all 2,093 sites, interpolated and sparse landscapes,
     every CpG and >= 5 reads; Spearman and partial Spearman with bootstrap
     95% CIs; check against the 80 simulated sites.
  4. CDKN2A: CpG counts in the chr9 region reported lost in K562.
  5. Optional (--signal): CTCF occupancy from the ENCODE fold-change bigWigs
     instead of peak signalValue (downloads two bigWigs; needs pyBigWig).

Outputs
  closed_form_checks_summary.json   every number, for checking
  coverage_robustness_loci.csv      per-locus tau_eq at each read-depth filter
  ctcf_closed_form_sites.csv        per-site exact local occupancy
  supp_tables_v3.tex                Supplementary Tables S15 and S16
  text_numbers.txt                  the main-text sentences with the numbers filled in

Usage
  python3 closed_form_checks.py            # steps 1-4 (first run ~15-30 min, mostly reading the bed files)
  python3 closed_form_checks.py --signal   # also step 5
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

try:
    import statsmodels.formula.api as smf
except ImportError:
    sys.exit("pip install --user statsmodels   (then re-run)")

import myc_facilitated_diffusion as m
import revision_common as rc            # also applies the GM12878 CpG-file override
import meanfield_and_sparse as msp

U_MAX = m.U_MAX_KT
K_OFF0 = m.K_OFF_0_PER_S
K_ON = m.K_ON_PER_S
HALF_WIN = 5000                 # CTCF windows: motif centre +/- 5 kb (as simulated)
OCC_FLANK = 50                  # local occupancy: |x - motif centre| <= 50 bp (as simulated)
MOTIF_LEN = 19                  # JASPAR MA0139.1
MOTIF_PAD = 2                   # motif methylation: CpGs in the hit +/- 2 bp (as published)
LOCUS_COVERAGES = [0, 5, 10]    # 0 = every CpG in the file, exactly as published
CTCF_COVERAGES = [0, 5]
SIM_SEED = 20261103             # seed that chose the 80 simulated CTCF sites
BOOT_SEED = 20261127
N_BOOT = 5000
LOST_CHR9 = ("chr9", 20_750_000, 26_590_000)   # Zhou et al. 2019, hg19 (identical to within 1 bp here)
CDKN2A_FLANK_CALLS = [21_981_103, 22_007_156]
CTCF_EXPERIMENTS = {"K562": "ENCSR000DWE", "GM12878": "ENCSR000DZN"}
PANEL_CSV = "genomewide_full_panel_results.csv"
MEANFIELD_CSV = "meanfield_exact.csv"
SCAN_CSV = "ctcf_anchored_scan.csv"
SIM_CSV = "ctcf_anchored_sim.csv"
Z80 = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def need(path):
    if not os.path.exists(path):
        sys.exit("Missing {} -- run this script from the meth-data folder.".format(path))
    return path


def load_inputs():
    panel = pd.read_csv(need(PANEL_CSV))
    panel["is_gene"] = (panel["tier"] == "gene").astype(int)
    scan = pd.read_csv(need(SCAN_CSV))
    covered = scan.motif_meth_K562.notna() & scan.motif_meth_GM12878.notna()
    mc = scan[scan.motif_has_cpg.astype(bool) & covered].copy()     # the 2,093 sites, scan order kept
    mc["motif_start"] = mc["motif_start"].astype(int)
    mc["motif_center"] = mc["motif_center"].astype(int)
    mc["site"] = mc.chrom + ":" + mc.motif_center.astype(str)
    return panel, scan, mc


def simulated_selection(mc):
    """Rebuild the 80 simulated sites exactly as ctcf_anchored_panel.py chose them."""
    parts = []
    for cls, n in [("K562_up", 30), ("GM12878_up", 30), ("shared", 20)]:
        pool = mc[mc.cls == cls]
        parts.append(pool.sample(n=min(n, len(pool)), random_state=SIM_SEED))
    return pd.concat(parts)


# ---------------------------------------------------------------------------
# Step 1: one streaming pass per bed file
# ---------------------------------------------------------------------------
def build_intervals(panel, mc):
    raw = {}
    for r in panel.itertuples():
        raw.setdefault(r.chrom, []).append((int(r.start), int(r.end)))
    for r in mc.itertuples():
        raw.setdefault(r.chrom, []).append((r.motif_center - HALF_WIN, r.motif_center + HALF_WIN))
    raw.setdefault(LOST_CHR9[0], []).append((LOST_CHR9[1] - 50_000, LOST_CHR9[2] + 50_000))
    merged = {}
    for chrom, iv in raw.items():
        iv.sort()
        out = [list(iv[0])]
        for s, e in iv[1:]:
            if s <= out[-1][1] + 1:
                out[-1][1] = max(out[-1][1], e)
            else:
                out.append([s, e])
        arr = np.array(out, dtype=np.int64)
        merged[chrom] = (arr[:, 0], arr[:, 1])
    return merged


def extract(bed_path, intervals, out_path):
    if os.path.exists(out_path):
        print("  {} exists -- reusing it (delete it to re-extract)".format(out_path))
        return pd.read_csv(out_path)
    need(bed_path)
    print("  streaming {} (one pass; this is the slow part)".format(bed_path))
    keep, rows, t0 = [], 0, time.time()
    reader = pd.read_csv(bed_path, sep="\t", header=None, usecols=[0, 1, 9, 10],
                         chunksize=4_000_000, low_memory=False)
    for chunk in reader:
        chunk.columns = ["chrom", "pos", "cov", "pct"]
        rows += len(chunk)
        for chrom, sub in chunk.groupby("chrom", sort=False):
            if chrom not in intervals:
                continue
            st, en = intervals[chrom]
            p = pd.to_numeric(sub["pos"], errors="coerce").to_numpy()
            i = np.searchsorted(st, p, side="right") - 1
            ok = (i >= 0) & (p <= en[np.clip(i, 0, None)])
            if ok.any():
                keep.append(sub[ok])
        print("    {:,} rows read, {:.0f} s".format(rows, time.time() - t0))
    df = pd.concat(keep)
    for c in ["pos", "cov", "pct"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna().astype({"pos": np.int64, "cov": np.int64})
    df = df.drop_duplicates(["chrom", "pos"]).sort_values(["chrom", "pos"])
    tmp = out_path + ".part"
    df.to_csv(tmp, index=False, compression="gzip")
    os.replace(tmp, out_path)                       # only a complete file ever gets the final name
    print("  kept {:,} CpG records -> {}".format(len(df), out_path))
    return df


def index_extract(df):
    idx = {}
    for chrom, sub in df.groupby("chrom"):
        idx[chrom] = (sub["pos"].to_numpy(np.int64), sub["cov"].to_numpy(np.int64),
                      sub["pct"].to_numpy(float) / 100.0)
    return idx


def raw_window(idx, chrom, start, end, min_cov):
    if chrom not in idx:
        return None
    pos, cov, frac = idx[chrom]
    i0, i1 = np.searchsorted(pos, start), np.searchsorted(pos, end, side="right")
    p, c, f = pos[i0:i1], cov[i0:i1], frac[i0:i1]
    if min_cov > 0:
        ok = c >= min_cov
        p, f = p[ok], f[ok]
    if len(p) == 0:
        return None
    return pd.DataFrame({"chrom": chrom, "pos": p, "meth_fraction": f})


# ---------------------------------------------------------------------------
# Closed forms (Supplementary Section S1.5)
# ---------------------------------------------------------------------------
def exact_readouts(land, centre=None):
    U = land["U_x"].to_numpy()
    w = np.exp(-U)
    tau_eq = w.mean() / K_OFF0
    out = {"mean_f": float(land["smooth_meth"].mean()), "tau_eq": float(tau_eq),
           "p_bound": float(tau_eq / (tau_eq + 1.0 / K_ON))}
    if centre is not None:
        local = w[np.abs(land["pos"].to_numpy() - centre) <= OCC_FLANK].sum()
        out["local_occ"] = float((K_ON / K_OFF0) * (local / len(w)) / (1.0 + K_ON * tau_eq))
    return out


def build(kind, raw, start, end):
    if kind == "interp":
        return m.build_dense_landscape(raw, start, end)
    return msp.sparse_landscape(raw, start, end)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def pearson_ci(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    r, p = stats.pearsonr(x, y)
    se = 1.0 / np.sqrt(len(x) - 3)
    z = np.arctanh(np.clip(r, -0.999999, 0.999999))
    return {"r": float(r), "ci": [float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))],
            "p": float(p), "n": int(len(x))}


def ancova(df):
    f1 = smf.ols("y ~ x * G", df).fit()
    f0 = smf.ols("y ~ x + G", df).fit()
    return {"slope_diff": float(f1.params["x:G"]), "slope_ci": [float(v) for v in f1.conf_int().loc["x:G"]],
            "slope_p": float(f1.pvalues["x:G"]), "offset_s": float(f0.params["G"]),
            "offset_ci": [float(v) for v in f0.conf_int().loc["G"]], "offset_p": float(f0.pvalues["G"])}


def outlier_test(df):
    c = df[df.G == 0]
    n = len(c)
    b, a = np.polyfit(c.x, c.y, 1)
    s = np.sqrt(np.sum((c.y - (a + b * c.x)) ** 2) / (n - 2))
    xm, sxx = c.x.mean(), np.sum((c.x - c.x.mean()) ** 2)
    res = {}
    for r in df[df.G == 1].itertuples():
        se = s * np.sqrt(1 + 1 / n + (r.x - xm) ** 2 / sxx)
        t = (r.y - (a + b * r.x)) / se
        res[r.locus] = float(2 * stats.t.sf(abs(t), n - 2))
    return res


def spearman(x, y):
    r, p = stats.spearmanr(x, y)
    return float(r), float(p)


def _resid(y, zs):
    A = np.column_stack([np.ones(len(y))] + zs)
    return y - A @ np.linalg.lstsq(A, y, rcond=None)[0]


def partial_spearman(x, y, zs):
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    rz = [stats.rankdata(z) for z in zs]
    ex, ey = _resid(rx, rz), _resid(ry, rz)
    r = float(np.corrcoef(ex, ey)[0, 1])
    dof = len(x) - 2 - len(zs)
    t = r * np.sqrt(dof / max(1e-12, 1 - r * r))
    return r, float(2 * stats.t.sf(abs(t), dof))


def boot_ci(fn, arrays, seed=BOOT_SEED, n_boot=N_BOOT):
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    vals = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        vals[b] = fn(*[a[i] for a in arrays])
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return [float(lo), float(hi)]


def detectable_rho(n, k):
    """Smallest |partial rho| detectable with 80% power, two-sided alpha 0.05."""
    return float(np.tanh(Z80 / np.sqrt(n - 3 - k)))


# ---------------------------------------------------------------------------
# Step 2: read-depth robustness at the 184 loci
# ---------------------------------------------------------------------------
def locus_robustness(panel, idx):
    rows = []
    for r in panel.itertuples():
        rec = {"locus": r.locus, "chrom": r.chrom, "start": r.start, "end": r.end,
               "tier": r.tier, "G": r.is_gene}
        for mc_ in LOCUS_COVERAGES:
            for cell in ["K562", "GM12878"]:
                raw = raw_window(idx[cell], r.chrom, int(r.start), int(r.end), mc_)
                key = "{}_c{}".format(cell, mc_)
                if raw is None or len(raw) < 2:
                    rec["tau_eq_" + key] = rec["mean_f_" + key] = np.nan
                    rec["ncpg_" + key] = 0 if raw is None else len(raw)
                    continue
                ex = exact_readouts(build("interp", raw, int(r.start), int(r.end)))
                rec["tau_eq_" + key], rec["mean_f_" + key], rec["ncpg_" + key] = ex["tau_eq"], ex["mean_f"], len(raw)
            rec["dtau_c{}".format(mc_)] = rec["tau_eq_K562_c{}".format(mc_)] - rec["tau_eq_GM12878_c{}".format(mc_)]
            rec["dm_c{}".format(mc_)] = rec["mean_f_K562_c{}".format(mc_)] - rec["mean_f_GM12878_c{}".format(mc_)]
        rows.append(rec)
    df = pd.DataFrame(rows)

    summ = {}
    if os.path.exists(MEANFIELD_CSV):           # c0 must reproduce the published closed form exactly
        mf = pd.read_csv(MEANFIELD_CSV).set_index("locus")
        d = df.set_index("locus")
        dev = max(float(np.nanmax(np.abs(d["tau_eq_K562_c0"] - mf.loc[d.index, "interp_tau_eq_K562"]))),
                  float(np.nanmax(np.abs(d["tau_eq_GM12878_c0"] - mf.loc[d.index, "interp_tau_eq_GM12878"]))))
        summ["max_abs_dev_c0_vs_published_tau_eq_s"] = dev
        print("  check: every-CpG tau_eq vs meanfield_exact.csv, max |difference| = {:.2e} s".format(dev))
    for mc_ in LOCUS_COVERAGES:
        sub = df[["locus", "G", "dtau_c{}".format(mc_), "dm_c{}".format(mc_)]].dropna()
        sub.columns = ["locus", "G", "y", "x"]
        lo_cpg = int(((df["ncpg_K562_c{}".format(mc_)] < 10) | (df["ncpg_GM12878_c{}".format(mc_)] < 10)).sum())
        res = {"n_loci": int(len(sub)), "n_windows_under_10_cpg": lo_cpg,
               "median_cpg_per_window": float(np.median(np.r_[df["ncpg_K562_c{}".format(mc_)],
                                                              df["ncpg_GM12878_c{}".format(mc_)]])),
               "controls": pearson_ci(sub[sub.G == 0].x, sub[sub.G == 0].y),
               "genes": pearson_ci(sub[sub.G == 1].x, sub[sub.G == 1].y),
               "ancova": ancova(sub), "outlier_p": outlier_test(sub),
               "median_abs_dtau_s": float(sub.y.abs().median())}
        if mc_ > 0:
            both = df[["dtau_c0", "dtau_c{}".format(mc_)]].dropna()
            res["r_with_published"] = float(np.corrcoef(both.iloc[:, 0], both.iloc[:, 1])[0, 1])
            res["median_abs_change_s"] = float(np.median(np.abs(both.iloc[:, 0] - both.iloc[:, 1])))
            res["sign_agreement"] = float(np.mean(np.sign(both.iloc[:, 0]) == np.sign(both.iloc[:, 1])))
        summ["c{}".format(mc_)] = res
        a = res["ancova"]
        print("  reads >= {:>2}: n={} controls r={:.3f} genes r={:.3f} slope p={:.2f} offset={:+.4f} s (p={:.2f})".format(
            mc_, res["n_loci"], res["controls"]["r"], res["genes"]["r"], a["slope_p"], a["offset_s"], a["offset_p"]))
    df.to_csv("coverage_robustness_loci.csv", index=False)
    return df, summ


# ---------------------------------------------------------------------------
# Step 3: CTCF exact local occupancy at every site
# ---------------------------------------------------------------------------
def motif_meth(idx, chrom, motif_start, min_cov):
    raw = raw_window(idx, chrom, motif_start - MOTIF_PAD, motif_start + MOTIF_LEN + MOTIF_PAD, min_cov)
    return np.nan if raw is None else float(raw["meth_fraction"].mean())


def ctcf_sites(mc, idx):
    rows, t0 = [], time.time()
    for k, r in enumerate(mc.itertuples()):
        s, e = r.motif_center - HALF_WIN, r.motif_center + HALF_WIN
        rec = {"site": r.site, "chrom": r.chrom, "summit": r.summit, "cls": r.cls,
               "log2_ratio": r.log2_ratio, "motif_start": r.motif_start, "motif_center": r.motif_center}
        for mc_ in CTCF_COVERAGES:
            for cell in ["K562", "GM12878"]:
                rec["motif_meth_{}_c{}".format(cell, mc_)] = motif_meth(idx[cell], r.chrom, r.motif_start, mc_)
                raw = raw_window(idx[cell], r.chrom, s, e, mc_)
                for kind in ["interp", "sparse"]:
                    key = "{}_{}_c{}".format(kind, cell, mc_)
                    if raw is None or len(raw) < 2:
                        rec["local_occ_" + key] = rec["tau_eq_" + key] = rec["mean_f_" + key] = np.nan
                        continue
                    ex = exact_readouts(build(kind, raw, s, e), centre=r.motif_center)
                    rec["local_occ_" + key], rec["tau_eq_" + key], rec["mean_f_" + key] = \
                        ex["local_occ"], ex["tau_eq"], ex["mean_f"]
        rows.append(rec)
        if (k + 1) % 250 == 0:
            print("    {}/{} sites ({:.0f} s)".format(k + 1, len(mc), time.time() - t0))
    df = pd.DataFrame(rows)
    for mc_ in CTCF_COVERAGES:
        df["dmm_c{}".format(mc_)] = df["motif_meth_K562_c{}".format(mc_)] - df["motif_meth_GM12878_c{}".format(mc_)]
        for kind in ["interp", "sparse"]:
            t = "{}_c{}".format(kind, mc_)
            df["dlo_" + t] = df["local_occ_{}_K562_c{}".format(kind, mc_)] - df["local_occ_{}_GM12878_c{}".format(kind, mc_)]
            df["dwin_" + t] = df["mean_f_{}_K562_c{}".format(kind, mc_)] - df["mean_f_{}_GM12878_c{}".format(kind, mc_)]
    df.to_csv("ctcf_closed_form_sites.csv", index=False)
    return df


def ctcf_stats(df, occ_col="log2_ratio", label="peak"):
    out = {}
    for mc_ in CTCF_COVERAGES:
        for kind in ["interp", "sparse"]:
            t = "{}_c{}".format(kind, mc_)
            sub = df[["dlo_" + t, "dmm_c{}".format(mc_), "dwin_" + t, occ_col]].dropna()
            lo, mm, win, occ = (sub.iloc[:, i].to_numpy() for i in range(4))
            r_lo, p_lo = spearman(lo, occ)
            r_mm, p_mm = spearman(mm, occ)
            pr, pp = partial_spearman(lo, occ, [mm])
            pr2, pp2 = partial_spearman(lo, occ, [mm, win])
            res = {"n": int(len(sub)), "occupancy": label,
                   "rho_lo_occ": r_lo, "p_lo_occ": p_lo,
                   "rho_lo_occ_ci": boot_ci(lambda a, b: stats.spearmanr(a, b)[0], [lo, occ]),
                   "rho_mm_occ": r_mm, "p_mm_occ": p_mm,
                   "rho_lo_mm": spearman(lo, mm)[0],
                   "partial_rho": pr, "partial_p": pp,
                   "partial_ci": boot_ci(lambda a, b, c: partial_spearman(a, b, [c])[0], [lo, occ, mm]),
                   "partial_rho_mm_win": pr2, "partial_p_mm_win": pp2,
                   "detectable_partial_rho_80pct": detectable_rho(len(sub), 1)}
            out[t] = res
            print("  {:<6} {:<6} reads>={:<2} n={:>4}  rho(LO,occ)={:+.3f} [{:+.2f},{:+.2f}]  rho(MM,occ)={:+.3f}  "
                  "partial={:+.3f} [{:+.2f},{:+.2f}] p={:.3g}".format(
                      label, kind, mc_, res["n"], r_lo, *res["rho_lo_occ_ci"], r_mm, pr, *res["partial_ci"], pp))
    return out


def sim_check(df, mc):
    """Closed form vs the 80 simulated sites (every CpG, interpolated landscape)."""
    if not os.path.exists(SIM_CSV):
        return {}
    keys = set(simulated_selection(mc)["site"])
    sim = pd.read_csv(SIM_CSV)
    sim = sim[sim.site.isin(keys)].merge(df, on="site", suffixes=("_sim", ""))
    res = {"n": int(len(sim))}
    for cell in ["K562", "GM12878"]:
        a, b = sim["local_occ_" + cell].to_numpy(), sim["local_occ_interp_{}_c0".format(cell)].to_numpy()
        f = np.isfinite(a) & np.isfinite(b)
        res[cell] = {"r": float(np.corrcoef(a[f], b[f])[0, 1]), "median_sim_over_exact": float(np.median(a[f] / b[f]))}
    f = sim[["local_occ_diff", "dlo_interp_c0"]].notna().all(axis=1)
    res["r_diff"] = float(np.corrcoef(sim.loc[f, "local_occ_diff"], sim.loc[f, "dlo_interp_c0"])[0, 1])
    ok = sim[["dlo_interp_c0", "log2_ratio", "dmm_c0"]].notna().all(axis=1)
    lo, occ, mm = (sim.loc[ok, c].to_numpy() for c in ["dlo_interp_c0", "log2_ratio", "dmm_c0"])
    res["exact_rho_lo_occ_80"] = spearman(lo, occ)
    res["exact_partial_80"] = partial_spearman(lo, occ, [mm])
    print("  80 simulated sites: r(simulated, exact) = {:.3f} (K562), {:.3f} (GM12878); "
          "simulated/exact median {:.3f}, {:.3f}".format(res["K562"]["r"], res["GM12878"]["r"],
                                                        res["K562"]["median_sim_over_exact"],
                                                        res["GM12878"]["median_sim_over_exact"]))
    return res


# ---------------------------------------------------------------------------
# Step 4: chr9 region lost in K562 (CDKN2A)
# ---------------------------------------------------------------------------
def chr9_check(ext):
    chrom, s, e = LOST_CHR9
    res = {}
    for cell, df in ext.items():
        sub = df[(df.chrom == chrom) & (df.pos >= s) & (df.pos <= e)]
        calls = df[(df.chrom == chrom) & (df.pos.between(CDKN2A_FLANK_CALLS[0] - 5, CDKN2A_FLANK_CALLS[0] + 5) |
                                          df.pos.between(CDKN2A_FLANK_CALLS[1] - 5, CDKN2A_FLANK_CALLS[1] + 5))]
        res[cell] = {"cpg_in_lost_region": int(len(sub)),
                     "cpg_with_5plus_reads": int((sub["cov"] >= 5).sum()),
                     "median_reads": float(sub["cov"].median()) if len(sub) else 0.0,
                     "flank_calls": calls[["pos", "cov", "pct"]].to_dict("records")}
        print("  {}: {:,} CpG records in {}:{:,}-{:,} ({:,} with >=5 reads; median depth {})".format(
            cell, len(sub), chrom, s, e, res[cell]["cpg_with_5plus_reads"], res[cell]["median_reads"]))
    return res


# ---------------------------------------------------------------------------
# Step 5 (optional): CTCF occupancy from fold-change signal
# ---------------------------------------------------------------------------
def signal_occupancy(df):
    try:
        import pyBigWig
    except ImportError:
        print("  pyBigWig missing: python3 -m pip install --user pyBigWig   (skipping --signal)")
        return None
    bws = {}
    for cell, exp in CTCF_EXPERIMENTS.items():
        files = rc.experiment_files(exp)
        cands = [f for f in files if f.get("file_format") == "bigWig"
                 and f.get("output_type") == "fold change over control"
                 and f.get("assembly") == "GRCh38" and f.get("status") == "released"]
        if not cands:
            print("  no fold-change bigWig for {} ({}); skipping --signal".format(cell, exp))
            return None
        pref = [f for f in cands if f.get("preferred_default")]
        best = pref[0] if pref else max(cands, key=lambda f: len(f.get("biological_replicates") or []))
        print("  {}: {} -> {}".format(cell, exp, best["accession"]))
        path = "{}_CTCF_foldchange.bigWig".format(cell)
        rc.download_encode_file(best, path)
        bws[cell] = (pyBigWig.open(path), best["accession"])

    def mean_fc(bw, chrom, s):
        try:
            v = bw.stats(chrom, max(0, int(s) - 100), int(s) + 100, type="mean", exact=True)[0]
        except RuntimeError:
            return np.nan
        return 0.0 if v is None else float(v)

    for cell, (bw, _) in bws.items():
        df["fc_" + cell] = [mean_fc(bw, c, s) for c, s in zip(df.chrom, df.summit)]
    df["log2_ratio_signal"] = np.log2(df.fc_K562 + 1) - np.log2(df.fc_GM12878 + 1)
    return {c: acc for c, (_, acc) in bws.items()}


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------
def f3(v):
    return "{:+.3f}".format(v).replace("+", "$+$").replace("-", "$-$") if np.isfinite(v) else "--"


def ci2(ci):
    return "[{:+.2f}, {:+.2f}]".format(*ci).replace("+", "$+$").replace("-", "$-$")


def pfmt(p):
    if p < 1e-3:
        mant, ex = "{:.1e}".format(p).split("e")
        return "${}\\times10^{{{}}}$".format(mant, int(ex))
    return "{:.2f}".format(p) if p >= 0.01 else "{:.3f}".format(p)


def exact80_row(sim):
    """Table S16 footnote row: the exact closed form at the 80 simulated sites (added 30 Nov 2026)."""
    return (r"\multicolumn{7}{l}{" + "Exact closed form at the same 80 sites: $\\rho$(local occupancy, ChIP) $={:+.3f}$; "
            "partial $\\rho={:+.3f}$ ($p={:.3f}$).".format(sim["exact_rho_lo_occ_80"][0], sim["exact_partial_80"][0],
                                                         sim["exact_partial_80"][1]) + r"} \\")


def write_tables(loc, ct, sim, sig):
    L = []
    L.append(r"\begin{table*}[!t]")
    L.append(r"\caption{\textbf{Robustness to WGBS read depth (exact closed form, all 184 loci).} Dwell-time differences "
             r"$\Delta\tau_{\mathrm{eq}}$ recomputed from every reported CpG (as in the main analysis) or only from CpGs "
             r"covered by at least 5 or 10 reads in that cell line. $r$: Pearson correlation of $\Delta\tau_{\mathrm{eq}}$ "
             r"with the window-mean methylation difference. Slope and offset: gene-versus-control analysis of covariance. "
             r"Outlier: smallest residual $p$ among the six genes against the control fit (Bonferroni $\alpha=0.0083$). "
             r"Last column: correlation with the every-CpG values.}")
    L.append(r"\label{tab:s15}")
    L.append(r"\centering\small")
    L.append(r"\begin{tabular}{lrrrrrrr}")
    L.append(r"\toprule")
    L.append(r"CpGs used & loci & controls $r$ & genes $r$ & slope $p$ & offset, s ($p$) & smallest outlier $p$ & $r$ with all CpGs \\")
    L.append(r"\midrule")
    for mc_ in LOCUS_COVERAGES:
        s = loc["c{}".format(mc_)]
        lab = "all (published)" if mc_ == 0 else r"$\geq${} reads".format(mc_)
        a = s["ancova"]
        rw = "1" if mc_ == 0 else "{:.3f}".format(s["r_with_published"])
        L.append(r"{} & {} & {} & {} & {} & {} ({}) & {} & {} \\".format(
            lab, s["n_loci"], f3(s["controls"]["r"]), f3(s["genes"]["r"]), pfmt(a["slope_p"]),
            "{:+.4f}".format(a["offset_s"]).replace("+", "$+$").replace("-", "$-$"), pfmt(a["offset_p"]),
            pfmt(min(s["outlier_p"].values())), rw))
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"\end{table*}")
    L.append("")
    L.append(r"\begin{table*}[!t]")
    L.append(r"\caption{\textbf{Exact local occupancy at all CTCF sites with a measured motif CpG.} Local occupancy: "
             r"fraction of time bound within 50~bp of the motif centre, from the closed form (Section~S1.5) on a 10-kb "
             r"window centred on the motif; $\Delta$: K562 minus GM12878. Occupancy: $\log_2$[(K562+1)/(GM12878+1)] ChIP-seq "
             r"signal. Partial $\rho$: local occupancy versus occupancy with motif methylation held fixed. 95\% CIs from "
             r"5,000 bootstrap resamples. Detectable: smallest partial $\rho$ detectable with 80\% power.}")
    L.append(r"\label{tab:s16}")
    L.append(r"\centering\small")
    L.append(r"\begin{tabular}{llrrrrr}")
    L.append(r"\toprule")
    L.append(r"Landscape & CpGs used & $n$ & $\rho$(local occupancy, ChIP) & $\rho$(motif methylation, ChIP) & partial $\rho$ & detectable \\")
    L.append(r"\midrule")
    for occ_label, block in [("peak", ct)] + ([("signal", sig)] if sig else []):
        for mc_ in CTCF_COVERAGES:
            for kind in ["interp", "sparse"]:
                s = block["{}_c{}".format(kind, mc_)]
                lab = ("Interpolated" if kind == "interp" else "Sparse") + ("" if occ_label == "peak" else " (signal track)")
                L.append(r"{} & {} & {:,} & {} {} & {} & {} {} & {:.2f} \\".format(
                    lab, "all" if mc_ == 0 else r"$\geq${} reads".format(mc_), s["n"], f3(s["rho_lo_occ"]),
                    ci2(s["rho_lo_occ_ci"]), f3(s["rho_mm_occ"]), f3(s["partial_rho"]), ci2(s["partial_ci"]),
                    s["detectable_partial_rho_80pct"]))
    L.append(r"\midrule")
    if sim:
        L.append(r"\multicolumn{7}{l}{" + "Check at the 80 simulated sites: $r$(simulated, exact) = "
                 "{:.3f} (K562), {:.3f} (GM12878); simulated/exact median {:.3f}, {:.3f}.".format(
                     sim["K562"]["r"], sim["GM12878"]["r"], sim["K562"]["median_sim_over_exact"],
                     sim["GM12878"]["median_sim_over_exact"]) + r"} \\")
        if sim.get("exact_rho_lo_occ_80") and sim.get("exact_partial_80"):
            L.append(exact80_row(sim))
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"\end{table*}")
    with open("supp_tables_v3.tex", "w") as f:
        f.write("\n".join(L) + "\n")
    print("Wrote supp_tables_v3.tex (Tables S15-S16)")


def write_text(loc, ct, sim, chr9):
    c5, c10 = loc["c5"], loc["c10"]
    i0 = ct["interp_c0"]
    ci_excl = i0["partial_ci"][0] > 0 or i0["partial_ci"][1] < 0
    lines = []
    lines.append("=== Methods 2.1 (after the file accessions) ===")
    lines.append("The main analysis uses every reported CpG; requiring at least 5 or 10 reads per CpG is tested in "
                 "Supplementary Table~S15.")
    lines.append("")
    lines.append("=== Results 3.1, end of paragraph 3 (replicates) ===")
    null = min(c5["ancova"]["slope_p"], c5["ancova"]["offset_p"], c10["ancova"]["slope_p"], c10["ancova"]["offset_p"]) > 0.05
    lead = ("Requiring at least 5 or 10 reads per CpG changed little" if min(c5["r_with_published"], c10["r_with_published"]) >= 0.95
            else "Requiring at least 5 or 10 reads per CpG changed individual values but not the conclusions")
    if null:
        lines.append(lead + ": the exact dwell-time differences correlated with the every-CpG values at $r={:.3f}$ and ${:.3f}$, "
                     "and the analysis of covariance stayed null (slope $p={:.2f}$ and ${:.2f}$; offset $p={:.2f}$ and ${:.2f}$; "
                     "Supplementary Table~S15).".format(
                         c5["r_with_published"], c10["r_with_published"], c5["ancova"]["slope_p"], c10["ancova"]["slope_p"],
                         c5["ancova"]["offset_p"], c10["ancova"]["offset_p"]))
    else:
        lines.append("DO NOT PASTE -- an analysis-of-covariance p fell below 0.05 with a read-depth filter; send the console output.")
    lines.append("")
    lines.append("=== Results 3.5 (CTCF), after the partial-correlation sentence ===")
    if not ci_excl:
        lines.append("The same held at all {:,} sites with the exact closed form, which needs no simulation and has no "
                     "start-position bias: local occupancy matched the sign of the occupancy difference ($\\rho={:+.2f}$, "
                     "95\\% CI ${:+.2f}$ to ${:+.2f}$) but carried no detectable information beyond motif methylation "
                     "(partial $\\rho={:+.2f}$, ${:+.2f}$ to ${:+.2f}$), with 80\\% power to detect a partial $\\rho$ of "
                     "{:.2f} (Supplementary Table~S16).".format(i0["n"], i0["rho_lo_occ"], *i0["rho_lo_occ_ci"],
                                                                i0["partial_rho"], *i0["partial_ci"],
                                                                i0["detectable_partial_rho_80pct"]))
    else:
        lines.append("At all {:,} sites the exact closed form, which needs no simulation and has no start-position bias, "
                     "matched the sign of the occupancy difference ($\\rho={:+.2f}$, 95\\% CI ${:+.2f}$ to ${:+.2f}$) and "
                     "carried a small amount of information beyond the motif CpGs (partial $\\rho={:+.2f}$, ${:+.2f}$ to "
                     "${:+.2f}$; Supplementary Table~S16). In this model that information can only come from methylation "
                     "within 50~bp of the motif and across the window, not from search kinetics.".format(
                         i0["n"], i0["rho_lo_occ"], *i0["rho_lo_occ_ci"], i0["partial_rho"], *i0["partial_ci"]))
    lines.append("")
    lines.append("=== Results 3.6 (CDKN2A), optional extra sentence ===")
    k, g = chr9["K562"], chr9["GM12878"]
    lines.append("Across chr9:20.75--26.59~Mb the K562 track holds {:,} CpG records ({:,} with at least 5 reads), against "
                 "{:,} in GM12878.".format(k["cpg_in_lost_region"], k["cpg_with_5plus_reads"], g["cpg_in_lost_region"]))
    lines.append("   K562 flank calls: {}".format(k["flank_calls"]))
    lines.append("")
    lines.append("=== Verdicts ===")
    lines.append("Read depth changes conclusions? {}".format(
        "NO -- ANCOVA null and correlations unchanged" if min(c5["ancova"]["slope_p"], c5["ancova"]["offset_p"],
                                                               c10["ancova"]["slope_p"], c10["ancova"]["offset_p"]) > 0.05
        else "CHECK -- an ANCOVA p fell below 0.05; send the output before editing the text"))
    lines.append("CTCF partial CI excludes zero at n={}? {}".format(i0["n"], "YES (use the second sentence)" if ci_excl
                                                                     else "NO (use the first sentence)"))
    with open("text_numbers.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote text_numbers.txt")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--signal", action="store_true", help="also use ENCODE CTCF fold-change bigWigs")
    a = ap.parse_args()
    t0 = time.time()
    panel, scan, mc = load_inputs()
    print("Panel: {} loci; CTCF sites with a measured motif CpG: {}".format(len(panel), len(mc)))

    print("\n[1] Extracting CpG records with read depth")
    iv = build_intervals(panel, mc)
    ext = {cell: extract(fp, iv, "wgbs_extract_{}.csv.gz".format(cell)) for cell, fp in rc.CELL_FILES.items()}
    for cell, df in ext.items():
        print("  {}: {:,} records, {:,} with zero reads".format(cell, len(df), int((df["cov"] == 0).sum())))
    idx = {cell: index_extract(df) for cell, df in ext.items()}

    print("\n[2] Read-depth robustness at the 184 loci (exact tau_eq)")
    _, loc = locus_robustness(panel, idx)

    print("\n[3] CTCF: exact local occupancy at all sites")
    for cell in ["K562", "GM12878"]:      # every-CpG motif methylation must equal the published scan
        recomputed = np.array([motif_meth(idx[cell], r.chrom, r.motif_start, 0) for r in mc.itertuples()])
        dev = np.nanmax(np.abs(recomputed - mc["motif_meth_" + cell].to_numpy()))
        print("  check: motif methylation {} vs ctcf_anchored_scan.csv, max |difference| = {:.2e}".format(cell, dev))
    sites = ctcf_sites(mc, idx)
    ct = ctcf_stats(sites)
    sim = sim_check(sites, mc)

    print("\n[4] chr9 region reported lost in K562")
    chr9 = chr9_check(ext)

    sig, sig_acc = None, None
    if a.signal:
        print("\n[5] CTCF occupancy from fold-change signal")
        sig_acc = signal_occupancy(sites)
        if sig_acc:
            r_ps = spearman(sites.log2_ratio, sites.log2_ratio_signal)[0]
            print("  rho(peak-based, signal-based occupancy ratio) = {:.3f}".format(r_ps))
            sig = ctcf_stats(sites, occ_col="log2_ratio_signal", label="signal")
            sig["rho_peak_vs_signal"] = r_ps
            sites.to_csv("ctcf_closed_form_sites.csv", index=False)

    summary = {"loci": loc, "ctcf": ct, "ctcf_sim_check": sim, "chr9": chr9,
               "ctcf_signal": sig, "ctcf_signal_bigwigs": sig_acc,
               "constants": {"U_max": U_MAX, "k_off0": K_OFF0, "k_on": K_ON, "half_window": HALF_WIN,
                             "occ_flank": OCC_FLANK, "boot_seed": BOOT_SEED, "n_boot": N_BOOT}}
    with open("closed_form_checks_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)
    write_tables(loc, ct, sim, sig)
    write_text(loc, ct, sim, chr9)
    print("\nDone in {:.0f} s. Send me the console output and text_numbers.txt.".format(time.time() - t0))


if __name__ == "__main__":
    main()
