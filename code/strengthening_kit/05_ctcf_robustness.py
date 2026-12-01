#!/usr/bin/env python3
"""
05_ctcf_robustness.py -- the before-submission checks on the CTCF result
("methylation within ~100 bp of the motif predicts occupancy better than the
motif CpGs").

  A  Reproduction gate: the published 2,093 sites through the new extraction
     must give back Table S17 (ctcf_scale_summary.json) exactly.
  B  Same-lab ChIP-seq pairs (UW, Broad, UTA) next to the published mixed pair;
     fold-change bigWig occupancy for the published and UW pairs.
  C  Read depth: every CpG (published), >=1, >=5, >=10, >=20 reads.
  D  SNPs: drop CpGs that overlap known variants (GIAB NA12878, dbSNP common),
     or drop whole sites with a variant in the motif.
  E  Precision: replicate reliability of each measure, correlations corrected
     for attenuation, replicate-averaged measures, high-coverage subsets,
     and the whole profile on WGBS replicate 2.
  F  CpG-free motifs: does nearby methylation track occupancy where the motif
     itself cannot be methylated?
  G  Half-width chosen on odd chromosomes, tested on even (and the reverse).
  H  K562 copy number (WGBS read-depth ratio) as a covariate.
  I  Motif position and DNA strand of each motif CpG; hemimethylation index.

Writes sk_out/05_ctcf_robustness.json, sk_out/05/*.csv and the report.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

import sk_common as C
import sk_wgbs as W

CELLS = ["K562", "GM12878"]
L = 19


def load_idx(cell, rep):
    p = C.out("wgbs", "{}_{}.csv.gz".format(cell, rep))
    return W.load_extract(p) if os.path.exists(p) else None


def published_sites():
    pub = pd.read_csv("ctcf_anchored_scan.csv")
    mc = pub[pub.motif_has_cpg.astype(bool) & pub.motif_meth_K562.notna() & pub.motif_meth_GM12878.notna()].copy()
    mc["motif_start"] = mc.motif_start.astype(int)
    mc["motif_center"] = mc.motif_center.astype(int)
    return mc


def motif_cpg_sites(scan, idx):
    s = scan[scan.has_motif.astype(bool) & scan.motif_has_cpg.astype(bool)].copy()
    s["motif_start"] = s.motif_start.astype(int)
    s["motif_center"] = s.motif_center.astype(int)
    keep = [all(W.window(idx[c], r.chrom, r.motif_start - C.MOTIF_PAD, r.motif_start + L + C.MOTIF_PAD) is not None
                for c in CELLS) for r in s.itertuples()]
    return s[np.array(keep, bool)]


def rho_ci(x, y, n_boot=1000, seed=C.SEED_BOOT):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 30:
        return {"rho": None, "ci": [None, None], "n": int(len(x))}
    r = stats.spearmanr(x, y)[0]
    lo, hi, _ = C.rank_ci(x, y, C.boot_indices(len(x), n_boot, seed))
    return {"rho": float(r), "ci": [lo, hi], "n": int(len(x))}


# ---------------------------------------------------------------------------
def section_a(cf, idx1, res):
    C.banner("A. Reproduction gate: published 2,093 sites, every CpG")
    mc = published_sites()
    d = W.site_measures(mc, idx1, CELLS, L, cf=cf, label="published sites")
    dev = {c: float(np.nanmax(np.abs(d["motif_" + c].to_numpy() - mc["motif_meth_" + c].to_numpy()))) for c in CELLS}
    print("  motif methylation vs ctcf_anchored_scan.csv, max |difference|: {}".format(dev))
    prof = W.profile(d, label="A. published sites (new extraction)")
    rep = {"motif_meth_max_abs_dev": dev}
    pub = C.load_json("ctcf_scale_summary.json")
    if pub:
        mine = {r["column"]: r for r in prof["rows"]}
        drho, dci = 0.0, 0.0
        for r in pub.get("profile", []):
            m = mine.get(r["column"])
            if m is None:
                continue
            drho = max(drho, abs(m["rho"] - r["rho"]))
            dci = max(dci, abs(m["ci"][0] - r["ci_lo"]), abs(m["ci"][1] - r["ci_hi"]))
        pm = {p["label"]: p for p in prof["partials"]}
        dpart = max([abs(pm[p["label"]]["rho"] - p["rho"]) for p in pub.get("partials", []) if p["label"] in pm] or [0])
        rep.update({"published_n": pub.get("n_sites"), "new_n": prof["n"], "max_abs_rho_diff": drho,
                    "max_abs_ci_diff": dci, "max_abs_partial_diff": dpart})
        rep["identical"] = bool(pub.get("n_sites") == prof["n"] and drho < 1e-9 and dci < 1e-9 and dpart < 1e-9)
        print("  vs ctcf_scale_summary.json: n {} vs {}; max |rho diff| {:.1e}; max |CI diff| {:.1e}; "
              "max |partial diff| {:.1e}  ->  {}".format(pub.get("n_sites"), prof["n"], drho, dci, dpart,
                                                         "IDENTICAL" if rep["identical"] else "DIFFERS"))
    else:
        print("  ctcf_scale_summary.json not found: nothing to compare against")
    res["A_reproduction"] = {"check": rep, "profile": prof, "headline": W.headline(prof)}
    d.to_csv(C.out("05", "sites_published.csv"), index=False, float_format="%.6g")
    return mc, d


def bigwig_ratio(sites, paths):
    try:
        import pyBigWig
    except ImportError:
        print("  pyBigWig not installed (python3 -m pip install --user pyBigWig) -- bigWig occupancy skipped")
        return None
    vals = {}
    for cell, path in paths.items():
        bw = pyBigWig.open(path)
        chroms = bw.chroms()
        v = []
        for c, s in zip(sites.chrom, sites.summit):
            if c not in chroms:
                v.append(np.nan)
                continue
            try:
                x = bw.stats(c, max(0, int(s) - 100), min(int(s) + 100, chroms[c]), type="mean", exact=True)[0]
            except RuntimeError:
                x = np.nan
            v.append(0.0 if x is None else float(x))
        vals[cell] = np.array(v)
        bw.close()
    return np.log2(vals["K562"] + 1) - np.log2(vals["GM12878"] + 1)


def section_b(cf, idx1, res, d_pub):
    C.banner("B. Same-lab ChIP-seq pairs")
    man = C.load_json(C.out("scans", "manifest.json"), {}) or {}
    bw_man = C.manifest().get("bigwig", {})
    out_b, rows, cache = {}, [], {}
    for pair in C.CTCF_PAIRS:
        name = "ctcf_" + pair
        p = C.out("scans", name + ".csv")
        if not os.path.exists(p):
            print("  {}: no scan (run 02 --only ctcf, then 03) -- skipped".format(name))
            continue
        scan = pd.read_csv(p)
        comp = man.get(name, {})
        labs = [pk.get("lab", "?") for pk in comp.get("peaks", [{}, {}])]
        uc = comp.get("union_classes", {})
        print("\n  -- {} (K562: {}; GM12878: {})".format(name, *labs))
        if uc:
            print("     union classes: {}; GM12878-higher / K562-higher = {:.2f}".format(
                uc, uc.get("GM12878_up", 0) / max(1, uc.get("K562_up", 0))))
        sites = motif_cpg_sites(scan, idx1)
        d = W.site_measures(sites, idx1, CELLS, L, cf=cf, label=name)
        d = d.merge(sites[["chrom", "motif_center", "summit"]], on=["chrom", "motif_center"], how="left")
        prof = W.profile(d, n_boot=1000, label="B. {} peak signalValue".format(name), verbose=False)
        W.print_profile(prof, short=True)
        entry = {"labs": labs, "union_classes": uc, "n_sites": int(len(d)), "profile": prof,
                 "headline": W.headline(prof)}
        rows.append((name + " (peaks)", entry["headline"]))
        cache[name] = d
        exps = [C.CTCF_PAIRS[pair][c] for c in CELLS]
        if all(e in bw_man and os.path.exists(bw_man[e]["path"]) for e in exps):
            sig = bigwig_ratio(d, {c: bw_man[e]["path"] for c, e in zip(CELLS, exps)})
            if sig is not None:
                d["log2_ratio_signal"] = sig
                r_ps = C.spearman(d.log2_ratio, d.log2_ratio_signal)[0]
                print("     rho(peak-based, bigWig-based occupancy ratio) = {:+.3f}".format(r_ps))
                prof_s = W.profile(d, occ_col="log2_ratio_signal", n_boot=1000,
                                   label="B. {} fold-change bigWig".format(name), verbose=False)
                W.print_profile(prof_s, short=True)
                entry.update({"profile_bigwig": prof_s, "headline_bigwig": W.headline(prof_s),
                              "rho_peak_vs_bigwig": r_ps})
                rows.append((name + " (bigWig)", entry["headline_bigwig"]))
        d.to_csv(C.out("05", "sites_{}.csv".format(name)), index=False, float_format="%.6g")
        out_b[name] = entry
    if "ctcf_orig" in cache:
        a = set(zip(d_pub.chrom, d_pub.motif_center))
        b = set(zip(cache["ctcf_orig"].chrom, cache["ctcf_orig"].motif_center))
        print("\n  re-scanned published pair vs published sites: {} of {} identical sites".format(len(a & b), len(a)))
    for name in ("ctcf_UW", "ctcf_Broad", "ctcf_UTA"):
        if name in cache:
            a = set(zip(d_pub.chrom, d_pub.motif_center))
            b = set(zip(cache[name].chrom, cache[name].motif_center))
            out_b[name]["overlap_with_published_sites"] = len(a & b)
    C.banner("B. Summary")
    W.print_headline_table(rows)
    res["B_same_lab_pairs"] = out_b
    return cache


def section_c(cf, idx1, res, mc):
    C.banner("C. Read depth (published sites)")
    rows, out_c = [], {}
    zero = {c: 0 for c in CELLS}
    for r in mc.itertuples():
        for c in CELLS:
            w = W.window(idx1[c], r.chrom, r.motif_start - C.MOTIF_PAD, r.motif_start + L + C.MOTIF_PAD)
            if w is not None:
                zero[c] += int((w["cov"] == 0).sum())
    print("  zero-read records inside motif windows: {}".format(zero))
    out_c["zero_read_motif_records"] = zero
    dcov = None
    for mcov in [0, 1, 5, 10, 20]:
        d = W.site_measures(mc, idx1, CELLS, L, min_cov=mcov, model=False, cov_stats=(mcov == 0),
                            label="reads>={}".format(mcov))
        if mcov == 0:
            dcov = d
        prof = W.profile(d, model=False, n_boot=1000, label="C. reads >= {}".format(mcov), verbose=False)
        out_c["reads_ge_{}".format(mcov)] = {"profile": prof, "headline": W.headline(prof)}
        rows.append(("reads >= {}".format(mcov), W.headline(prof)))
    W.print_headline_table(rows)
    res["C_read_depth"] = out_c
    return dcov


def section_d(idx1, res, mc, d_pub):
    C.banner("D. SNP filters (published sites)")
    files = sorted(glob.glob(C.out("snps", "*_bases.csv.gz")))
    if not files:
        print("  no variant files (02_fetch_data.py --only snp,dbsnp, then 04) -- skipped")
        return
    sources = {os.path.basename(f).replace("_bases.csv.gz", ""): W.load_snp_bases(f) for f in files}
    if len(sources) > 1:
        allb = {}
        for b in sources.values():
            for c, arr in b.items():
                allb.setdefault(c, []).append(arr)
        sources["all_sources"] = {c: np.unique(np.concatenate(v)) for c, v in allb.items()}
    rows, out_d = [], {}
    base = W.headline(W.profile(d_pub, model=False, n_boot=1000, label="no filter", verbose=False))
    rows.append(("no SNP filter", base))
    for src, bases in sources.items():
        masks = {c: W.snp_entry_mask(idx1[c], bases) for c in CELLS}
        n_drop = {c: int(sum(m.sum() for m in masks[c].values())) for c in CELLS}
        d = W.site_measures(mc, idx1, CELLS, L, drops=masks, model=False, label=src)
        prof = W.profile(d, model=False, n_boot=1000, label="D. {}: variant CpGs removed".format(src), verbose=False)
        flag = np.array([W.site_has_variant(bases, r.chrom, r.motif_start - C.MOTIF_PAD,
                                            r.motif_start + L + C.MOTIF_PAD) for r in mc.itertuples()])
        ds = d_pub[~flag]
        prof_s = W.profile(ds, model=False, n_boot=1000, label="D. {}: sites with a motif variant removed".format(src),
                           verbose=False)
        out_d[src] = {"records_removed": n_drop, "sites_with_motif_variant": int(flag.sum()),
                      "cpg_level": W.headline(prof), "site_level": W.headline(prof_s)}
        print("  {}: {} records removed in the windows; {} of {} sites have a variant in the motif +/- 2 bp".format(
            src, n_drop, int(flag.sum()), len(mc)))
        rows.append(("{}: CpGs removed".format(src), out_d[src]["cpg_level"]))
        rows.append(("{}: sites removed".format(src), out_d[src]["site_level"]))
    W.print_headline_table(rows)
    res["D_snps"] = out_d


def section_e(cf, idx1, res, mc, d_pub, dcov):
    C.banner("E. Measurement precision")
    out_e = {}
    idx2 = {c: load_idx(c, "rep2") for c in CELLS}
    occ_all = d_pub.log2_ratio.to_numpy()
    measures = ["d_motif", "d_raw50", "d_raw100", "d_raw250"]
    if all(v is not None for v in idx2.values()):
        d2 = W.site_measures(mc, idx2, CELLS, L, model=False, label="replicate 2")
        m = d_pub[["site", "log2_ratio"] + measures].merge(d2[["site"] + measures], on="site", suffixes=("", "_r2"))
        m = m.dropna()
        occ = m.log2_ratio.to_numpy()
        n = len(m)
        bidx = C.boot_indices(n, 1000)
        tab = {}
        print("  {} sites with every measure in both replicate pairings".format(n))
        print("  {:<10} {:>12} {:>12} {:>14} {:>14} {:>16}".format("measure", "reliability", "rho rep1", "rho rep2",
                                                                    "rho rep-mean", "rho disattenuated"))
        for c in measures:
            x1, x2 = m[c].to_numpy(), m[c + "_r2"].to_numpy()
            rel = stats.spearmanr(x1, x2)[0]
            r1, r2 = stats.spearmanr(x1, occ)[0], stats.spearmanr(x2, occ)[0]
            ravg = stats.spearmanr((x1 + x2) / 2, occ)[0]
            dis = r1 / np.sqrt(rel) if rel > 0 else np.nan
            tab[c] = {"reliability": float(rel), "rho_rep1": float(r1), "rho_rep2": float(r2),
                      "rho_rep_mean": float(ravg), "rho_disattenuated": float(dis),
                      "reliability_pearson": float(np.corrcoef(x1, x2)[0, 1])}
            print("  {:<10} {:>12.3f} {:>+12.3f} {:>+14.3f} {:>+14.3f} {:>+16.3f}".format(c, rel, r1, r2, ravg, dis))
        diffs = []
        for i in bidx:
            v = {}
            for c in ("d_motif", "d_raw100"):
                x1, x2, o = m[c].to_numpy()[i], m[c + "_r2"].to_numpy()[i], occ[i]
                rel = stats.spearmanr(x1, x2)[0]
                v[c] = stats.spearmanr(x1, o)[0] / np.sqrt(rel) if rel > 0 else np.nan
            diffs.append((-v["d_raw100"]) - (-v["d_motif"]))
        lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
        out_e["replicates"] = {"n": n, "table": tab,
                               "disattenuated_agreement_raw100_minus_motif": {"median": float(np.nanmedian(diffs)),
                                                                              "ci": [float(lo), float(hi)]}}
        print("  agreement(+/-100 bp) - agreement(motif), both corrected for attenuation: {:+.3f} [{:+.3f}, {:+.3f}]".format(
            np.nanmedian(diffs), lo, hi))
        if lo > 0:
            verdict = "the +/-100-bp advantage survives correction for measurement noise"
        elif hi < 0:
            verdict = "after correction the motif CpGs predict better than the +/-100-bp average"
        else:
            verdict = "after correction the two predict equally well (difference not resolved)"
        print("  verdict: {}".format(verdict))
        out_e["replicates"]["verdict"] = verdict
        prof2 = W.profile(d2, model=False, n_boot=1000, label="E. whole profile on WGBS replicate 2", verbose=False)
        out_e["replicate2_profile"] = {"profile": prof2, "headline": W.headline(prof2)}
        W.print_headline_table([("replicate 1 (published)", W.headline(W.profile(d_pub, model=False, n_boot=1000,
                                                                                  verbose=False))),
                                ("replicate 2", out_e["replicate2_profile"]["headline"])])
    else:
        print("  replicate-2 extracts missing (02 --only rep2, then 04) -- replicate analysis skipped")
    if dcov is not None:
        rows = []
        for thr in (10, 20):
            ok = (dcov["motif_mincov_K562"] >= thr) & (dcov["motif_mincov_GM12878"] >= thr)
            prof = W.profile(dcov[ok.to_numpy()], model=False, n_boot=1000,
                             label="E. every motif CpG record >= {} reads in both lines".format(thr), verbose=False)
            out_e["motif_cov_ge_{}".format(thr)] = {"n": int(ok.sum()), "headline": W.headline(prof)}
            rows.append(("motif CpGs >= {} reads".format(thr), W.headline(prof)))
        W.print_headline_table(rows)
    res["E_precision"] = out_e


def group_rhos(d, cols, n_boot=1000):
    occ = d.log2_ratio.to_numpy()
    return {c: rho_ci(d[c].to_numpy(), occ, n_boot) for c in cols if c in d}


def section_f(cf, idx1, res, d_pub, cache):
    C.banner("F. CpG-free motifs: nearby methylation where the motif cannot be methylated")
    cols = ["d_raw25", "d_raw50", "d_raw100", "d_raw250", "d_raw1000", "d_occ50", "d_occ100"]
    out_f = {}
    for name in ("ctcf_orig", "ctcf_UW"):
        p = C.out("scans", name + ".csv")
        if not os.path.exists(p):
            continue
        scan = pd.read_csv(p)
        free = scan[scan.has_motif.astype(bool) & ~scan.motif_has_cpg.astype(bool)].copy()
        free["motif_start"] = free.motif_start.astype(int)
        free["motif_center"] = free.motif_center.astype(int)
        dfree = W.site_measures(free, idx1, CELLS, L, cf=cf, label=name + " CpG-free")
        dcpg = d_pub if name == "ctcf_orig" else cache.get(name)
        if dcpg is None:
            continue
        g_free, g_cpg = group_rhos(dfree, cols), group_rhos(dcpg, cols)
        print("\n  -- {}: {} CpG-free motif sites, {} motif-CpG sites".format(name, len(dfree), len(dcpg)))
        print("  {:<10} {:>28} {:>28} {:>26}".format("measure", "CpG-free motifs", "motifs with a CpG", "difference"))
        diffs = {}
        rng = np.random.default_rng(C.SEED_BOOT)
        for c in cols:
            a, b = g_free.get(c), g_cpg.get(c)
            if not a or not b or a["rho"] is None or b["rho"] is None:
                continue
            xa = dfree[[c, "log2_ratio"]].dropna().to_numpy()
            xb = dcpg[[c, "log2_ratio"]].dropna().to_numpy()
            bs = []
            for _ in range(1000):
                ia, ib = rng.integers(0, len(xa), len(xa)), rng.integers(0, len(xb), len(xb))
                bs.append(stats.spearmanr(xa[ia, 0], xa[ia, 1])[0] - stats.spearmanr(xb[ib, 0], xb[ib, 1])[0])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            diffs[c] = {"diff": a["rho"] - b["rho"], "ci": [float(lo), float(hi)]}
            print("  {:<10} {:>28} {:>28} {:>26}".format(c, C.fmt_r(a["rho"], a["ci"]), C.fmt_r(b["rho"], b["ci"]),
                                                          C.fmt_r(a["rho"] - b["rho"], [lo, hi])))
        spread = {g: float(np.nanmedian(np.abs(dd["d_raw100"]))) for g, dd in (("free", dfree), ("cpg", dcpg))}
        print("  median |delta methylation +/-100 bp|: CpG-free {:.3f}, motif-CpG {:.3f}".format(spread["free"], spread["cpg"]))
        out_f[name] = {"n_free": int(len(dfree)), "n_cpg": int(len(dcpg)), "cpg_free": g_free, "with_cpg": g_cpg,
                       "difference_free_minus_cpg": diffs, "median_abs_delta_raw100": spread}
        dfree.to_csv(C.out("05", "sites_{}_cpg_free.csv".format(name)), index=False, float_format="%.6g")
    print("\n  Reading: similar rho in both groups -> the regional signal does not need a methylatable motif "
          "(reverse causality or regional chromatin); much weaker in CpG-free motifs -> the motif CpG matters.")
    res["F_cpg_free_motifs"] = out_f


def chrom_num(c):
    c = c.replace("chr", "")
    return 23 if c == "X" else int(c) if c.isdigit() else 0


def section_g(res, d_pub):
    C.banner("G. Half-width chosen on one half of the chromosomes, tested on the other")
    d = d_pub.copy()
    d["half"] = np.where(d.chrom.map(chrom_num) % 2 == 1, "odd", "even")
    out_g = {}
    for train, test in (("odd", "even"), ("even", "odd")):
        tr, te = d[d.half == train], d[d.half == test]
        agree = {w: -C.spearman(tr["d_raw{}".format(w)], tr.log2_ratio)[0] for w in C.WIDTHS}
        best = max(agree, key=lambda w: agree[w])
        rt_best = C.spearman(te["d_raw{}".format(best)], te.log2_ratio)[0]
        rt_motif = C.spearman(te.d_motif, te.log2_ratio)[0]
        rt_100 = C.spearman(te.d_raw100, te.log2_ratio)[0]
        out_g["train_{}".format(train)] = {"best_half_width": best, "train_agreement": agree[best],
                                           "test_rho_best": rt_best, "test_rho_motif": rt_motif,
                                           "test_rho_raw100": rt_100, "n_train": len(tr), "n_test": len(te)}
        print("  chosen on {} chromosomes: +/-{} bp; on {} chromosomes rho = {:+.3f} (motif CpGs {:+.3f}; "
              "+/-100 bp {:+.3f}; n = {})".format(train, best, test, rt_best, rt_motif, rt_100, len(te)))
    res["G_split_half"] = out_g


def section_h(res, d_pub, dcov):
    C.banner("H. K562 copy number (WGBS read-depth ratio within the 10-kb window)")
    if dcov is None or "medcov_K562" not in dcov:
        print("  coverage statistics unavailable -- skipped")
        return
    m = d_pub.merge(dcov[["site", "medcov_K562", "medcov_GM12878"]], on="site")
    cn = np.log2((m.medcov_K562 + 0.5) / (m.medcov_GM12878 + 0.5))
    m["cn"] = cn - np.nanmedian(cn)
    out_h = {"rho_cn_occupancy": C.spearman(m.cn, m.log2_ratio)[0],
             "rho_cn_motif": C.spearman(m.cn, m.d_motif)[0], "rho_cn_raw100": C.spearman(m.cn, m.d_raw100)[0]}
    print("  rho(copy-number proxy, occupancy ratio) = {:+.3f}; with delta motif {:+.3f}; with delta +/-100 bp {:+.3f}".format(
        out_h["rho_cn_occupancy"], out_h["rho_cn_motif"], out_h["rho_cn_raw100"]))
    mm = m.dropna(subset=["cn", "d_motif", "d_raw100", "log2_ratio"])
    for c in ("d_motif", "d_raw50", "d_raw100", "d_occ50"):
        if c not in mm:
            continue
        r0 = C.spearman(mm[c], mm.log2_ratio)[0]
        r1, p1 = C.partial_spearman(mm[c].to_numpy(), mm.log2_ratio.to_numpy(), [mm.cn.to_numpy()])
        out_h[c] = {"rho": r0, "partial_given_cn": r1, "p": p1}
        print("  {:<9} rho {:+.3f} -> partial given copy number {:+.3f} (p = {})".format(c, r0, r1, C.fmt_p(p1)))
    res["H_copy_number"] = out_h


def section_i(res, mc, idx1):
    C.banner("I. Motif position and DNA strand of each motif CpG")
    st = {c: W.strand_structure(idx1[c]) for c in CELLS}
    if not all(s["per_strand_records"] for s in st.values()):
        print("  the CpG files do not list the two strands separately ({}) -- strand analysis skipped".format(st))
        res["I_strand_position"] = {"skipped": True, "strand_structure": st}
        return
    scan = pd.read_csv(C.out("scans", "ctcf_orig.csv")) if os.path.exists(C.out("scans", "ctcf_orig.csv")) else None
    if scan is None or "motif_strand" not in scan:
        print("  needs sk_out/scans/ctcf_orig.csv (motif orientation) -- run 03 first")
        return
    m = mc.merge(scan[["chrom", "summit", "motif_strand"]], on=["chrom", "summit"], how="left")
    recs, persite = [], []
    for r in m.itertuples():
        if not isinstance(r.motif_strand, str):
            continue
        cg = {}
        for c in CELLS:
            w = W.window(idx1[c], r.chrom, r.motif_start - C.MOTIF_PAD, r.motif_start + L + C.MOTIF_PAD)
            if w is None:
                continue
            for p, s, f, cv in zip(w["pos"], w["strand"], w["frac"], w["cov"]):
                start = p if s == 1 else p - 1
                cg.setdefault(start, {}).setdefault(c, {})["plus" if s == 1 else "minus"] = (f, cv)
        ms_vals, op_vals = {c: [] for c in CELLS}, {c: [] for c in CELLS}
        for p, byc in cg.items():
            k1 = p - r.motif_start + 1 if r.motif_strand == "+" else L - (p + 1 - r.motif_start)
            row = {"site": "{}:{}".format(r.chrom, r.motif_center), "cpg": p, "k1": k1, "log2_ratio": r.log2_ratio}
            okall = True
            for c in CELLS:
                v = byc.get(c, {})
                if "plus" not in v or "minus" not in v:
                    okall = False
                    continue
                motif_side, opp_side = ("plus", "minus") if r.motif_strand == "+" else ("minus", "plus")
                row["mean_" + c] = (v["plus"][0] + v["minus"][0]) / 2
                row["motif_strand_" + c], row["opposite_" + c] = v[motif_side][0], v[opp_side][0]
                row["cov_plus_" + c], row["cov_minus_" + c] = v["plus"][1], v["minus"][1]
                row["plus_" + c], row["minus_" + c] = v["plus"][0], v["minus"][0]
            if okall:
                recs.append(row)
                for c in CELLS:
                    ms_vals[c].append(row["motif_strand_" + c])
                    op_vals[c].append(row["opposite_" + c])
        if all(ms_vals[c] for c in CELLS):
            persite.append({"site": "{}:{}".format(r.chrom, r.motif_center), "log2_ratio": r.log2_ratio,
                            "d_motif_strand": np.mean(ms_vals["K562"]) - np.mean(ms_vals["GM12878"]),
                            "d_opposite": np.mean(op_vals["K562"]) - np.mean(op_vals["GM12878"])})
    cg = pd.DataFrame(recs)
    ps = pd.DataFrame(persite)
    out_i = {"strand_structure": st, "n_cpg": int(len(cg)), "n_sites": int(len(ps))}
    if len(cg) == 0:
        print("  no motif CpG with both strands measured in both lines")
        res["I_strand_position"] = out_i
        return
    cg["d_mean"] = cg.mean_K562 - cg.mean_GM12878
    print("  per motif position (JASPAR MA0139.1 orientation; Hashimoto 2017 core position = k - 3, inferred "
          "from the consensus alignment):")
    print("  {:>4} {:>9} {:>6} {:>30}".format("k", "Hashimoto", "n", "rho(delta CpG meth, occupancy)"))
    pos_rows = []
    for k, g in cg.groupby("k1"):
        if len(g) < 50:
            continue
        rc = rho_ci(g.d_mean, g.log2_ratio)
        pos_rows.append({"k": int(k), "hashimoto_position": int(k) - 3, **rc})
        print("  {:>4} {:>9} {:>6} {:>30}".format(int(k), int(k) - 3, rc["n"], C.fmt_r(rc["rho"], rc["ci"])))
    out_i["positions"] = pos_rows
    if len(ps) >= 30:
        o = ps.log2_ratio.to_numpy()
        a, b = ps.d_motif_strand.to_numpy(), ps.d_opposite.to_numpy()
        out_i["motif_strand"] = rho_ci(a, o)
        out_i["opposite_strand"] = rho_ci(b, o)
        out_i["partial_motif_given_opposite"] = C.partial_spearman(a, o, [b])
        out_i["partial_opposite_given_motif"] = C.partial_spearman(b, o, [a])
        out_i["rho_between_strands"] = C.spearman(a, b)[0]
        print("\n  per site ({} sites): delta motif-strand C {}; delta opposite-strand C {}".format(
            len(ps), C.fmt_r(out_i["motif_strand"]["rho"], out_i["motif_strand"]["ci"]),
            C.fmt_r(out_i["opposite_strand"]["rho"], out_i["opposite_strand"]["ci"])))
        print("  partial: motif strand | opposite {:+.3f} (p = {}); opposite | motif strand {:+.3f} (p = {}); "
              "rho between the two strands {:+.3f}".format(out_i["partial_motif_given_opposite"][0],
                                                          C.fmt_p(out_i["partial_motif_given_opposite"][1]),
                                                          out_i["partial_opposite_given_motif"][0],
                                                          C.fmt_p(out_i["partial_opposite_given_motif"][1]),
                                                          out_i["rho_between_strands"]))
    hemi = {}
    for c in CELLS:
        g = cg[(cg["cov_plus_" + c] >= 10) & (cg["cov_minus_" + c] >= 10)]
        if len(g) == 0:
            continue
        obs = np.abs(g["plus_" + c] - g["minus_" + c])
        pbar = (g["plus_" + c] + g["minus_" + c]) / 2
        exp = np.sqrt(pbar * (1 - pbar) * (1 / g["cov_plus_" + c] + 1 / g["cov_minus_" + c])) * np.sqrt(2 / np.pi)
        hemi[c] = {"n_cpg": int(len(g)), "median_abs_strand_diff": float(obs.median()),
                   "mean_abs_strand_diff": float(obs.mean()), "mean_expected_from_sampling": float(exp.mean()),
                   "fraction_diff_gt_0.3": float((obs > 0.3).mean())}
        print("  {}: |plus - minus| over {} motif CpGs with >=10 reads per strand: mean {:.3f} (sampling noise "
              "alone {:.3f}); {:.1%} differ by > 0.3".format(c, len(g), obs.mean(), exp.mean(), (obs > 0.3).mean()))
    out_i["hemimethylation"] = hemi
    cg.to_csv(C.out("05", "motif_cpgs_by_strand.csv"), index=False, float_format="%.6g")
    res["I_strand_position"] = out_i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="ABCDEFGHI", help="sections to run, e.g. ABE")
    a = ap.parse_args()
    C.start_report("05_ctcf_robustness")
    cf = C.require_pipeline()
    idx1 = {c: load_idx(c, "rep1") for c in CELLS}
    if any(v is None for v in idx1.values()):
        raise SystemExit("Missing sk_out/wgbs/*_rep1.csv.gz -- run 04_extract_wgbs_and_snps.py first.")
    res = {}
    mc, d_pub = section_a(cf, idx1, res)
    cache = section_b(cf, idx1, res, d_pub) if "B" in a.only else {}
    dcov = section_c(cf, idx1, res, mc) if ("C" in a.only or "E" in a.only or "H" in a.only) else None
    if "D" in a.only:
        section_d(idx1, res, mc, d_pub)
    if "E" in a.only:
        section_e(cf, idx1, res, mc, d_pub, dcov)
    if "F" in a.only:
        section_f(cf, idx1, res, d_pub, cache)
    if "G" in a.only:
        section_g(res, d_pub)
    if "H" in a.only:
        section_h(res, d_pub, dcov)
    if "I" in a.only:
        section_i(res, mc, idx1)
    C.save_json(res, C.out("05_ctcf_robustness.json"))
    print("\nSaved sk_out/05_ctcf_robustness.json")


if __name__ == "__main__":
    main()
