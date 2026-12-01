#!/usr/bin/env python3
"""
12_followups.py -- follow-up checks on the first kit run, needed before the
results can be written into the paper. Reads only files the kit already wrote;
no new downloads except the PMD annotation (section F).

  A  Gate 04: are all published extract records missing from the kit extract
     inside the chr9 CDKN2A window that closed_form_checks.py also extracted?
  B  Motif position: does methylation at MA0139.1 position 5 (core position 2,
     methylation-sensitive in vitro) add information beyond the +/-100-bp
     average, and position 15 (core position 12, tolerated in vitro) not?
     Same sites head to head, and read depth of each position.
  C  Strand: is the motif-strand advantage real or a read-depth difference?
     Bootstrap CI of the difference, depth of each strand, and the comparison
     repeated after down-sampling the deeper strand to the shallower one.
  D  CpG-free motifs: is the weaker association there a precision effect?
     Comparison matched on the number of CpG records within +/-100 bp, and the
     flank-only average (motif +/-2 bp removed) at motif-CpG sites.
  E  Kinetic readout: bootstrap CI for how well the search time agrees with
     ChIP-seq compared with local occupancy.
  G  Panel loci vs their surrounding domain with the locus window excluded
     (step 09 used the 100-kb bin that contains the locus).
  F  PMD annotation: download from the working URL so that 09 can be re-run.

Run from meth-data after the main kit:  python3 strengthening_kit/12_followups.py
Writes sk_out/12_followups.json and sk_out/reports/12_followups.txt.
"""
import gzip
import os

import numpy as np
import pandas as pd
from scipy import stats

import sk_common as C
import sk_wgbs as W

CELLS = ["K562", "GM12878"]
L = 19
CHR9 = ("chr9", 20_700_000, 26_640_000)        # LOST_CHR9 +/- 50 kb in closed_form_checks.py
PMD_URL = "https://zhouserver.research.chop.edu/GenomeAnnotation/hg38/PMD_coordinates_hg38.bed.gz"
N_BOOT = 1000
RNG_SEED = C.SEED_BOOT


def agree(x, y):
    """Agreement with occupancy: minus Spearman rho (methylation measures)."""
    return -stats.spearmanr(x, y)[0]


def boot_ci(fn, n, n_boot=N_BOOT, seed=RNG_SEED):
    rng = np.random.default_rng(seed)
    vals = np.array([fn(rng.integers(0, n, n)) for _ in range(n_boot)], float)
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def rho_ci(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 30:
        return {"rho": None, "ci": [None, None], "n": int(len(x))}
    r = stats.spearmanr(x, y)[0]
    lo, hi = boot_ci(lambda i: stats.spearmanr(x[i], y[i])[0], len(x))
    return {"rho": float(r), "ci": [lo, hi], "n": int(len(x))}


def partial_ci(x, y, z):
    x, y, z = (np.asarray(v, float) for v in (x, y, z))
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    x, y, z = x[ok], y[ok], z[ok]
    if len(x) < 30:
        return {"partial": None, "ci": [None, None], "p": None, "n": int(len(x))}
    r, p = C.partial_spearman(x, y, [z])
    lo, hi = boot_ci(lambda i: C.partial_spearman(x[i], y[i], [z[i]])[0], len(x))
    return {"partial": float(r), "ci": [lo, hi], "p": float(p), "n": int(len(x))}


def fr(d, key="rho"):
    return C.fmt_r(d.get(key), d.get("ci")) if d.get(key) is not None else "   n/a"


# ---------------------------------------------------------------------------
def section_a(res):
    C.banner("A. Gate 04: where are the published extract records the kit did not extract?")
    out = {}
    for cell in CELLS:
        pub_p, new_p = "wgbs_extract_{}.csv.gz".format(cell), C.out("wgbs", "{}_rep1.csv.gz".format(cell))
        if not (os.path.exists(pub_p) and os.path.exists(new_p)):
            print("  {}: extract files missing -- skipped".format(cell))
            continue
        pub = pd.read_csv(pub_p, usecols=["chrom", "pos"])
        new = pd.read_csv(new_p, usecols=["chrom", "pos"])
        new["hit"] = True
        m = pub.merge(new, on=["chrom", "pos"], how="left")
        miss = m[m.hit.isna()]
        in9 = (miss.chrom == CHR9[0]) & (miss.pos >= CHR9[1]) & (miss.pos <= CHR9[2])
        out[cell] = {"published_records": int(len(pub)), "missing": int(len(miss)),
                     "missing_in_chr9_window": int(in9.sum()), "missing_elsewhere": int((~in9).sum())}
        print("  {}: {:,} of {:,} published records not in the kit extract; {:,} inside {}:{:,}-{:,}, "
              "{:,} elsewhere".format(cell, len(miss), len(pub), int(in9.sum()), *CHR9, int((~in9).sum())))
        if (~in9).sum():
            print("    first records elsewhere:\n{}".format(miss[~in9].head(5).to_string(index=False)))
    ok = all(v["missing_elsewhere"] == 0 for v in out.values()) and len(out) == 2
    none = ok and all(v["missing"] == 0 for v in out.values())
    verdict = ("PASS: no published record is missing" if none else
               "PASS: every missing record lies in the chr9 CDKN2A window used only for the deletion check" if ok else
               "CHECK: some missing records lie outside the chr9 window -- send this output")
    print("  verdict: {}".format(verdict))
    out["verdict"] = verdict
    res["A_gate04"] = out


# ---------------------------------------------------------------------------
def load_cpgs():
    p = C.out("05", "motif_cpgs_by_strand.csv")
    s = C.out("05", "sites_published.csv")
    scan = C.out("scans", "ctcf_orig.csv")
    if not all(os.path.exists(x) for x in (p, s, scan)):
        return None, None
    cg = pd.read_csv(p)
    sites = pd.read_csv(s)
    sc = pd.read_csv(scan)
    sc = sc[sc.has_motif.astype(bool)].copy()
    sc["site"] = sc.chrom + ":" + sc.motif_center.astype("Int64").astype(str)
    cg = cg.merge(sc[["site", "motif_strand"]].drop_duplicates("site"), on="site", how="left")
    for c in CELLS:
        cg["cov_" + c] = cg["cov_plus_" + c] + cg["cov_minus_" + c]
        plus_is_motif = cg.motif_strand == "+"
        cg["cov_motif_" + c] = np.where(plus_is_motif, cg["cov_plus_" + c], cg["cov_minus_" + c])
        cg["cov_opp_" + c] = np.where(plus_is_motif, cg["cov_minus_" + c], cg["cov_plus_" + c])
    cg["cov_min"] = cg[["cov_K562", "cov_GM12878"]].min(axis=1)
    return cg, sites


def section_b(res, cg, sites):
    C.banner("B. Motif position: core position 2 (MA0139.1 k = 5) vs core position 12 (k = 15)")
    out = {}
    base = sites[["site", "log2_ratio", "d_raw50", "d_raw100", "d_motif"]]
    med_all = float(cg.cov_min.median())
    print("  median read depth (both strands, lower of the two lines) over all motif CpGs: {:.0f}".format(med_all))
    print("  {:>3} {:>5} {:>6} {:>9}  {:>26} {:>26} {:>34}".format(
        "k", "core", "n", "depth", "rho CpG_k", "rho +/-100 (same sites)", "partial CpG_k | +/-100 (p)"))
    rows = []
    for k, g in cg.groupby("k1"):
        g = g.drop_duplicates("site").drop(columns=["log2_ratio"]).merge(base, on="site", how="inner")
        if len(g) < 50:
            continue
        a = rho_ci(g.d_mean, g.log2_ratio)
        b = rho_ci(g.d_raw100, g.log2_ratio)
        pc = partial_ci(g.d_mean, g.log2_ratio, g.d_raw100)
        row = {"k": int(k), "core_position": int(k) - 3, "n": int(len(g)), "median_depth": float(g.cov_min.median()),
               "rho_cpg": a, "rho_raw100_same_sites": b, "partial_cpg_given_raw100": pc,
               "partial_raw100_given_cpg": partial_ci(g.d_raw100, g.log2_ratio, g.d_mean)}
        rows.append(row)
        print("  {:>3} {:>5} {:>6} {:>9.0f}  {:>26} {:>26} {:>26} ({})".format(
            int(k), int(k) - 3, len(g), row["median_depth"], fr(a), fr(b), fr(pc, "partial"), C.fmt_p(pc["p"])))
    out["by_position"] = rows

    # head to head on sites that carry both CpGs
    w = {}
    for k in (5, 15):
        g = cg[cg.k1 == k].drop_duplicates("site")[["site", "d_mean", "cov_min"]]
        w[k] = g.rename(columns={"d_mean": "d{}".format(k), "cov_min": "cov{}".format(k)})
    both = w[5].merge(w[15], on="site").merge(base, on="site")
    out["n_sites_with_both"] = int(len(both))
    print("\n  sites with a CpG at both k = 5 and k = 15: {}".format(len(both)))
    if len(both) >= 30:
        x5, x15, o = both.d5.to_numpy(), both.d15.to_numpy(), both.log2_ratio.to_numpy()
        diff = agree(x5, o) - agree(x15, o)
        lo, hi = boot_ci(lambda i: agree(x5[i], o[i]) - agree(x15[i], o[i]), len(both))
        p5, p15 = partial_ci(x5, o, x15), partial_ci(x15, o, x5)
        out["head_to_head"] = {"rho_k5": rho_ci(x5, o), "rho_k15": rho_ci(x15, o),
                               "agreement_k5_minus_k15": {"diff": float(diff), "ci": [lo, hi]},
                               "partial_k5_given_k15": p5, "partial_k15_given_k5": p15,
                               "median_depth_k5": float(both.cov5.median()), "median_depth_k15": float(both.cov15.median())}
        print("  same sites: rho k5 {}; rho k15 {}".format(fr(out["head_to_head"]["rho_k5"]),
                                                        fr(out["head_to_head"]["rho_k15"])))
        print("  agreement(k5) - agreement(k15) = {:+.3f} [{:+.3f}, {:+.3f}]".format(diff, lo, hi))
        print("  partial k5 | k15 {} (p = {}); partial k15 | k5 {} (p = {})".format(
            fr(p5, "partial"), C.fmt_p(p5["p"]), fr(p15, "partial"), C.fmt_p(p15["p"])))
        print("  median depth: k5 {:.0f}, k15 {:.0f}".format(both.cov5.median(), both.cov15.median()))
    # depth-matched: CpGs with at least the overall median depth in both lines
    dm = {}
    for k in (5, 15):
        g = cg[(cg.k1 == k) & (cg.cov_min >= med_all)].drop_duplicates("site").drop(columns=["log2_ratio"]).merge(
            base, on="site")
        dm[k] = {"rho_cpg": rho_ci(g.d_mean, g.log2_ratio),
                 "partial_cpg_given_raw100": partial_ci(g.d_mean, g.log2_ratio, g.d_raw100)}
        print("  depth >= {:.0f} reads: k = {:>2}: n = {}, rho {}, partial | +/-100 {}".format(
            med_all, k, dm[k]["rho_cpg"]["n"], fr(dm[k]["rho_cpg"]), fr(dm[k]["partial_cpg_given_raw100"], "partial")))
    out["depth_matched"] = {"threshold": med_all, **{str(k): v for k, v in dm.items()}}
    print("\n  Reading: if the k = 5 CpG adds to the +/-100-bp average (partial below zero, CI excluding 0) while the "
          "k = 15 CpG does not, at similar depth, the in vivo data reproduce the position effect of Hashimoto et al. 2017.")
    res["B_position"] = out


# ---------------------------------------------------------------------------
def hypergeom_down(meth_frac, cov_from, cov_to, rng):
    """Down-sample a measured CpG from cov_from reads to cov_to reads (without replacement)."""
    m = np.rint(meth_frac * cov_from).astype(int)
    out = np.empty(len(m))
    for i in range(len(m)):
        n_from, n_to = int(cov_from[i]), int(cov_to[i])
        if n_to >= n_from or n_from <= 0:
            out[i] = meth_frac[i]
        else:
            out[i] = rng.hypergeometric(m[i], n_from - m[i], n_to) / n_to if n_to > 0 else np.nan
    return out


def per_site_strand(cg, ms_col="motif_strand_{}", op_col="opposite_{}"):
    g = cg.copy()
    for c in CELLS:
        g["dm_" + c] = g[ms_col.format(c)]
        g["do_" + c] = g[op_col.format(c)]
    agg = g.groupby("site").agg(log2_ratio=("log2_ratio", "first"),
                                mK=("dm_K562", "mean"), mG=("dm_GM12878", "mean"),
                                oK=("do_K562", "mean"), oG=("do_GM12878", "mean"))
    return agg.mK - agg.mG, agg.oK - agg.oG, agg.log2_ratio


def section_c(res, cg):
    C.banner("C. DNA strand: motif-strand vs opposite-strand methylation")
    out = {}
    g = cg.dropna(subset=["motif_strand"]).copy()
    a, b, o = (v.to_numpy() for v in per_site_strand(g))
    n = len(o)
    d0 = agree(a, o) - agree(b, o)
    lo, hi = boot_ci(lambda i: agree(a[i], o[i]) - agree(b[i], o[i]), n)
    pa, pb = C.partial_spearman(a, o, [b])[0], C.partial_spearman(b, o, [a])[0]
    plo, phi = boot_ci(lambda i: C.partial_spearman(b[i], o[i], [a[i]])[0] - C.partial_spearman(a[i], o[i], [b[i]])[0], n)
    out["observed"] = {"n_sites": n, "agreement_motif_minus_opposite": {"diff": float(d0), "ci": [lo, hi]},
                       "partial_motif_given_opp": float(pa), "partial_opp_given_motif": float(pb),
                       "partial_difference_ci": [plo, phi]}
    print("  {} sites: agreement(motif strand) - agreement(opposite) = {:+.3f} [{:+.3f}, {:+.3f}]".format(n, d0, lo, hi))
    print("  partial motif | opposite {:+.3f}; opposite | motif {:+.3f}; difference (opp - motif) CI [{:+.3f}, {:+.3f}]".format(
        pa, pb, plo, phi))
    dep = {c: {"median_motif_strand": float(g["cov_motif_" + c].median()),
               "median_opposite": float(g["cov_opp_" + c].median()),
               "mean_log2_motif_over_opposite": float(np.mean(np.log2((g["cov_motif_" + c] + 1) / (g["cov_opp_" + c] + 1))))}
           for c in CELLS}
    out["depth"] = dep
    for c in CELLS:
        print("  {} read depth per CpG: motif strand median {:.0f}, opposite median {:.0f}; mean log2 ratio {:+.3f}".format(
            c, dep[c]["median_motif_strand"], dep[c]["median_opposite"], dep[c]["mean_log2_motif_over_opposite"]))
    # equalise depth: down-sample the deeper strand of each CpG in each line to the shallower one
    rng = np.random.default_rng(RNG_SEED)
    diffs = []
    for rep in range(50):
        h = g.copy()
        for c in CELLS:
            cm, co = h["cov_motif_" + c].to_numpy(), h["cov_opp_" + c].to_numpy()
            low = np.minimum(cm, co)
            h["eq_m_" + c] = hypergeom_down(h["motif_strand_" + c].to_numpy(), cm, low, rng)
            h["eq_o_" + c] = hypergeom_down(h["opposite_" + c].to_numpy(), co, low, rng)
        ea, eb, eo = (v.to_numpy() for v in per_site_strand(h, "eq_m_{}", "eq_o_{}"))
        ok = np.isfinite(ea) & np.isfinite(eb)
        diffs.append(agree(ea[ok], eo[ok]) - agree(eb[ok], eo[ok]))
    out["depth_equalised"] = {"mean_diff": float(np.mean(diffs)), "range": [float(np.min(diffs)), float(np.max(diffs))],
                              "repetitions": 50}
    print("  after equalising read depth between strands (50 repetitions): agreement difference {:+.3f} "
          "(range {:+.3f} to {:+.3f})".format(np.mean(diffs), np.min(diffs), np.max(diffs)))
    print("\n  Reading: a motif-strand advantage that disappears after equalising depth is a precision effect; one that "
          "survives (and whose CI excludes 0) would be strand-specific information.")
    res["C_strand"] = out


# ---------------------------------------------------------------------------
def count_and_flank(sites, idx):
    n100, fK, fG = [], [], []
    for r in sites.itertuples():
        c, ms = int(r.motif_center), int(r.motif_start)
        vals, ns = {}, []
        for cell in CELLS:
            w = W.window(idx[cell], r.chrom, c - 100, c + 100)
            if w is None:
                ns.append(0)
                vals[cell] = np.nan
                continue
            ns.append(len(w["pos"]))
            keep = (w["pos"] < ms - C.MOTIF_PAD) | (w["pos"] > ms + L + C.MOTIF_PAD)
            vals[cell] = float(w["frac"][keep].mean()) if keep.any() else np.nan
        n100.append(min(ns))
        fK.append(vals["K562"])
        fG.append(vals["GM12878"])
    out = sites.copy()
    out["n100"] = n100
    out["d_flank100"] = np.array(fK) - np.array(fG)
    return out


def section_d(res):
    C.banner("D. CpG-free motifs: matched on the number of CpG records within +/-100 bp")
    out = {}
    pf, pc = C.out("05", "sites_ctcf_orig_cpg_free.csv"), C.out("05", "sites_published.csv")
    if not (os.path.exists(pf) and os.path.exists(pc)):
        print("  05 site files missing -- skipped")
        return
    idx = {c: W.load_extract(C.out("wgbs", "{}_rep1.csv.gz".format(c))) for c in CELLS}
    free = count_and_flank(pd.read_csv(pf), idx).dropna(subset=["d_raw100", "log2_ratio"])
    cpg = count_and_flank(pd.read_csv(pc), idx).dropna(subset=["d_raw100", "log2_ratio"])
    out["median_n100"] = {"cpg_free": float(free.n100.median()), "motif_cpg": float(cpg.n100.median())}
    print("  CpG records within +/-100 bp (lower of the two lines), median: CpG-free {:.0f}, motif-CpG {:.0f}".format(
        free.n100.median(), cpg.n100.median()))
    rf, rc = rho_ci(free.d_raw100, free.log2_ratio), rho_ci(cpg.d_raw100, cpg.log2_ratio)
    rfl = rho_ci(cpg.d_flank100, cpg.log2_ratio)
    print("  unmatched: CpG-free {}; motif-CpG {}; motif-CpG flank only (motif +/-2 bp removed) {}".format(
        fr(rf), fr(rc), fr(rfl)))
    out["unmatched"] = {"cpg_free": rf, "motif_cpg": rc, "motif_cpg_flank_only": rfl}
    rng = np.random.default_rng(RNG_SEED)
    by_n = {k: v.index.to_numpy() for k, v in free.groupby("n100")}
    vals, used = [], 0
    for rep in range(200):
        pick = []
        for nn, cnt in cpg.n100.value_counts().items():
            pool = by_n.get(nn)
            if pool is None or len(pool) == 0:
                continue
            pick.append(rng.choice(pool, cnt, replace=True))
        if not pick:
            break
        sel = free.loc[np.concatenate(pick)]
        used = len(sel)
        vals.append(stats.spearmanr(sel.d_raw100, sel.log2_ratio)[0])
    if vals:
        out["cpg_free_matched_to_motif_cpg"] = {"rho_mean": float(np.mean(vals)),
                                                "range95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
                                                "n_per_draw": int(used)}
        print("  CpG-free sites resampled to the motif-CpG distribution of record counts (200 draws, n = {}): "
              "rho {:+.3f} [{:+.3f}, {:+.3f}]".format(used, np.mean(vals), *np.percentile(vals, [2.5, 97.5])))
    for lo_n in (10, 20):
        a = rho_ci(free[free.n100 >= lo_n].d_raw100, free[free.n100 >= lo_n].log2_ratio)
        b = rho_ci(cpg[cpg.n100 >= lo_n].d_raw100, cpg[cpg.n100 >= lo_n].log2_ratio)
        out["at_least_{}_records".format(lo_n)] = {"cpg_free": a, "motif_cpg": b}
        print("  sites with >= {} records: CpG-free {} (n = {}); motif-CpG {} (n = {})".format(
            lo_n, fr(a), a["n"], fr(b), b["n"]))
    print("\n  Reading: if matching on record count closes most of the gap, the weaker association at CpG-free motifs is "
          "precision; if the flank-only average at motif-CpG sites still beats the CpG-free sites, the motif region adds.")
    res["D_cpg_free_matched"] = out
    free.to_csv(C.out("12", "cpg_free_sites_with_counts.csv"), index=False, float_format="%.6g")
    cpg.to_csv(C.out("12", "motif_cpg_sites_with_counts.csv"), index=False, float_format="%.6g")


# ---------------------------------------------------------------------------
def section_e(res):
    C.banner("E. Kinetic readout vs ChIP-seq: search time compared with local occupancy")
    p = C.out("06", "kinetic_sites.csv")
    if not os.path.exists(p):
        print("  sk_out/06/kinetic_sites.csv missing -- skipped")
        return
    d = pd.read_csv(p)
    d["d_lo"] = d.local_occ_K562 - d.local_occ_GM12878
    out = {}
    for tag in ("100000", "1e+06", "1e+07"):
        col = "dlog_search_" + tag
        if col not in d:
            continue
        dd = d.dropna(subset=[col, "d_lo", "log2_ratio"])
        s, lo_, o = -dd[col].to_numpy(), dd.d_lo.to_numpy(), dd.log2_ratio.to_numpy()
        r_s, r_l = stats.spearmanr(s, o)[0], stats.spearmanr(lo_, o)[0]
        lo, hi = boot_ci(lambda i: stats.spearmanr(s[i], o[i])[0] - stats.spearmanr(lo_[i], o[i])[0], len(dd))
        ps = partial_ci(s, o, lo_)
        out[tag] = {"rho_search": float(r_s), "rho_local_occ": float(r_l), "diff": float(r_s - r_l), "ci": [lo, hi],
                    "partial_search_given_local_occ": ps}
        print("  D0 = {:>7}: rho(faster search, ChIP) {:+.3f}; rho(local occupancy, ChIP) {:+.3f}; difference {:+.3f} "
              "[{:+.3f}, {:+.3f}]; partial search | local occupancy {}".format(
                  tag, r_s, r_l, r_s - r_l, lo, hi, fr(ps, "partial")))
    res["E_kinetic_ci"] = out


# ---------------------------------------------------------------------------
def section_f(res):
    C.banner("F. PMD/HMD annotation (Zhou et al. 2018) for step 09")
    dst = C.data("annot", "PMD_coordinates_hg38.bed.gz")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        C.download(PMD_URL, dst, label="PMD_coordinates_hg38.bed.gz", timeout=120)
    except Exception as e:
        print("  download failed ({}); get it by hand from {} into {}".format(e, PMD_URL, dst))
        res["F_pmd"] = {"ok": False}
        return
    C.update_manifest("annot", "pmd", dst)
    with gzip.open(dst, "rt") as f:
        head = [next(f, "").rstrip("\n") for _ in range(5)]
    print("  first lines:\n    " + "\n    ".join(head))
    print("  now re-run: python3 strengthening_kit/09_genome_wide_offset.py   (run_followups.sh does this)")
    res["F_pmd"] = {"ok": True, "path": dst, "head": head}


def section_g(res):
    C.banner("G. Panel loci vs the surrounding domain, with the locus window itself excluded")
    bp = {c: C.out("wgbs", "bins_{}_rep1.csv.gz".format(c)) for c in CELLS}
    if not (os.path.exists("genomewide_full_panel_results.csv") and all(os.path.exists(v) for v in bp.values())):
        print("  panel file or bins missing -- skipped")
        return
    size = W.BIN_SIZE
    bins = {c: pd.read_csv(bp[c]).set_index(["chrom", "bin"]) for c in CELLS}
    idx = {c: W.load_extract(C.out("wgbs", "{}_rep1.csv.gz".format(c))) for c in CELLS}
    panel = pd.read_csv("genomewide_full_panel_results.csv")
    rows = []
    for r in panel.itertuples():
        s0, e0 = int(r.start), int(r.end)
        b0 = ((s0 + e0) // 2) // size
        rec = {"locus": r.locus, "tier": r.tier}
        for c in CELLS:
            w = W.window(idx[c], r.chrom, s0, e0)
            if w is None:
                rec = None
                break
            ok5 = w["cov"] >= 5
            rec["m_" + c] = float(w["frac"].mean())
            for name, span in (("bin", 0), ("pm500kb", 5)):
                n_tot = s_tot = 0.0
                for bi in range(b0 - span, b0 + span + 1):
                    if (r.chrom, bi) not in bins[c].index:
                        continue
                    row = bins[c].loc[(r.chrom, bi)]
                    inb = ok5 & (w["pos"] // size == bi)
                    n_tot += row.n_c5 - inb.sum()
                    s_tot += row.sum_c5 - w["frac"][inb].sum()
                rec["{}_{}".format(name, c)] = s_tot / n_tot if n_tot >= 50 else np.nan
        if rec is None:
            continue
        rec["dm"] = rec["m_K562"] - rec["m_GM12878"]
        for name in ("bin", "pm500kb"):
            rec["dom_" + name] = rec["{}_K562".format(name)] - rec["{}_GM12878".format(name)]
        rows.append(rec)
    p = pd.DataFrame(rows)
    ctrl, gene = p[p.tier != "gene"], p[p.tier == "gene"]
    out = {}
    for name, lab in (("bin", "own 100-kb bin, locus excluded"), ("pm500kb", "+/-500 kb, locus excluded")):
        cc = ctrl.dropna(subset=["dm", "dom_" + name])
        if len(cc) < 10:
            continue
        r_c = stats.spearmanr(cc.dm, cc["dom_" + name])[0]
        slope, inter = np.polyfit(cc["dom_" + name], cc.dm, 1)
        sd = float(np.std(cc.dm - (inter + slope * cc["dom_" + name]), ddof=2))
        gg = gene.dropna(subset=["dm", "dom_" + name])
        z = dict(zip(gg.locus, ((gg.dm - (inter + slope * gg["dom_" + name])) / sd).round(2)))
        out[name] = {"rho_controls": float(r_c), "n_controls": int(len(cc)), "gene_residual_z": z}
        print("  {:<32} controls rho = {:+.3f} (n = {}); genes, residual in control SDs: {}".format(lab, r_c, len(cc), z))
    p.to_csv(C.out("12", "panel_domains_locus_excluded.csv"), index=False, float_format="%.6g")
    res["G_panel_domains"] = out


def main():
    C.start_report("12_followups")
    os.makedirs(C.out("12"), exist_ok=True)
    res = {}
    section_a(res)
    cg, sites = load_cpgs()
    if cg is None:
        print("\n  sk_out/05 files missing -- run 05 first; sections B and C skipped")
    else:
        section_b(res, cg, sites)
        section_c(res, cg)
    section_d(res)
    section_e(res)
    section_g(res)
    section_f(res)
    C.save_json(res, C.out("12_followups.json"))
    print("\nSaved sk_out/12_followups.json")


if __name__ == "__main__":
    main()
