#!/usr/bin/env python3
"""
09_genome_wide_offset.py -- what is the "genome-wide offset" between K562 and
GM12878, and do the panel loci simply follow it?

From the 100-kb bins written by 04 (every CpG record of each WGBS file):
  * K562-minus-GM12878 methylation per bin (every record, and >= 5 reads);
  * against GC content and CpG density (from hg38.2bit), RefSeq TSS density
    (revision_tss_all_chroms.json, if present) and the common PMD/HMD
    annotation of Zhou et al. 2018 (if downloaded);
  * the 184 panel loci: does each locus's methylation difference follow the
    difference of the 100-kb domain around it, genes and controls alike?
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

import sk_common as C
import sk_genome as G
import sk_wgbs as W


def load_bins(cell):
    p = C.out("wgbs", "bins_{}_rep1.csv.gz".format(cell))
    if not os.path.exists(p):
        return None
    b = pd.read_csv(p)
    b["m_all"] = b.sum_all / b.n_all
    b["m_c5"] = np.where(b.n_c5 > 0, b.sum_c5 / b.n_c5.where(b.n_c5 > 0, 1), np.nan)
    b["depth"] = b.sum_cov / b.n_all
    return b


def gc_per_bin(tb, bins):
    out = []
    for chrom, sub in bins.groupby("chrom"):
        try:
            n = tb.length(chrom)
        except KeyError:
            continue
        for bi in sub["bin"].to_numpy():
            s, e = int(bi) * W.BIN_SIZE, min(n, (int(bi) + 1) * W.BIN_SIZE)
            seq = tb.fetch(chrom, s, e)
            acgt = sum(seq.count(x) for x in "ACGT")
            gc = (seq.count("G") + seq.count("C")) / acgt if acgt > 1000 else np.nan
            cpg = seq.count("CG") / acgt * 100 if acgt > 1000 else np.nan
            out.append((chrom, int(bi), gc, cpg))
    return pd.DataFrame(out, columns=["chrom", "bin", "gc", "cpg_per_100bp"])


def pmd_per_bin(path, bins):
    raw = pd.read_csv(path, sep="\t", header=None, comment="#")
    lab_col = next((c for c in raw.columns[3:] if raw[c].astype(str).isin(["PMD", "HMD"]).mean() > 0.5), None)
    com_col = next((c for c in raw.columns[3:] if c != lab_col and raw[c].astype(str).str.contains("common", case=False).mean() > 0.2), None)
    print("  PMD file columns: label column {}, common column {}; label counts {}".format(
        lab_col, com_col, raw[lab_col].value_counts().to_dict() if lab_col is not None else "?"))
    if com_col is not None:
        print("  commonness values: {}".format(raw[com_col].astype(str).value_counts().head(6).to_dict()))
    lab = raw[lab_col].astype(str) if lab_col is not None else pd.Series("", index=raw.index)
    com = raw[com_col].astype(str) if com_col is not None else pd.Series("", index=raw.index)
    common_pmd = com.str.contains("commonPMD", case=False) | ((lab == "PMD") & com.str.lower().isin(["true", "1", "yes", "common"]))
    common_hmd = com.str.contains("commonHMD", case=False) | ((lab == "HMD") & com.str.lower().isin(["true", "1", "yes", "common"]))
    res = []
    for kind, sel in (("pmd", common_pmd), ("hmd", common_hmd)):
        iv = raw[sel]
        cov = {}
        for r in iv.itertuples(index=False):
            chrom, s, e = r[0], int(r[1]), int(r[2])
            for bi in range(s // W.BIN_SIZE, (e - 1) // W.BIN_SIZE + 1):
                lo, hi = max(s, bi * W.BIN_SIZE), min(e, (bi + 1) * W.BIN_SIZE)
                cov[(chrom, bi)] = cov.get((chrom, bi), 0) + max(0, hi - lo)
        res.append(pd.DataFrame([(c, b, v / W.BIN_SIZE) for (c, b), v in cov.items()],
                                columns=["chrom", "bin", "frac_common_" + kind]))
    out = bins[["chrom", "bin"]].copy()
    for df in res:
        out = out.merge(df, on=["chrom", "bin"], how="left")
    return out.fillna(0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.parse_args()
    C.start_report("09_genome_wide_offset")
    k, g = load_bins("K562"), load_bins("GM12878")
    if k is None or g is None:
        raise SystemExit("Missing bins -- run 04_extract_wgbs_and_snps.py first.")
    b = k.merge(g, on=["chrom", "bin"], suffixes=("_K562", "_GM12878"))
    b = b[(b.n_c5_K562 >= 50) & (b.n_c5_GM12878 >= 50)].copy()
    b["dm_all"] = b.m_all_K562 - b.m_all_GM12878
    b["dm_c5"] = b.m_c5_K562 - b.m_c5_GM12878
    b["depth_ratio"] = np.log2(b.depth_K562 / b.depth_GM12878)
    res = {"n_bins": int(len(b))}
    C.banner("Genome-wide K562 - GM12878 methylation ({} bins of 100 kb with >= 50 well-covered CpG records)".format(len(b)))
    for col in ("dm_all", "dm_c5"):
        q = b[col].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).to_dict()
        res[col] = {"mean": float(b[col].mean()), "quantiles": {str(kk): float(v) for kk, v in q.items()},
                    "fraction_negative": float((b[col] < 0).mean())}
        print("  {}: mean {:+.3f}; median {:+.3f}; 10-90% [{:+.3f}, {:+.3f}]; {:.0%} of bins lower in K562".format(
            col, b[col].mean(), q[0.5], q[0.1], q[0.9], (b[col] < 0).mean()))
    res["mean_m_c5"] = {"K562": float(b.m_c5_K562.mean()), "GM12878": float(b.m_c5_GM12878.mean())}

    tbp = G.find_twobit()
    if tbp:
        print("  computing GC and CpG density per bin from {} ...".format(tbp))
        gc = gc_per_bin(G.TwoBit(tbp), b)
        b = b.merge(gc, on=["chrom", "bin"], how="left")
    tss_p = "revision_tss_all_chroms.json"
    if os.path.exists(tss_p):
        tss = C.load_json(tss_p)
        cnt = {}
        for chrom, lst in tss.items():
            for t in lst:
                key = (chrom, int(t) // W.BIN_SIZE)
                cnt[key] = cnt.get(key, 0) + 1
        b["tss"] = [cnt.get((c, int(bi)), 0) for c, bi in zip(b.chrom, b.bin)]
    pmd_p = C.manifest().get("annot", {}).get("pmd") or C.data("annot", "PMD_coordinates_hg38.bed.gz")
    if os.path.exists(pmd_p):
        b = b.merge(pmd_per_bin(pmd_p, b), on=["chrom", "bin"], how="left")

    C.banner("What tracks the bin-level difference (Spearman, dm with >= 5 reads)")
    cov = {}
    for col, lab in (("gc", "GC fraction"), ("cpg_per_100bp", "CpG density"), ("tss", "RefSeq TSS count"),
                     ("frac_common_pmd", "fraction common PMD"), ("frac_common_hmd", "fraction common HMD"),
                     ("depth_ratio", "read-depth ratio (copy number)")):
        if col in b:
            r, p = C.spearman(b[col], b.dm_c5)
            cov[col] = {"rho": r, "p": p}
            print("  {:<32} rho = {:+.3f}  (p = {})".format(lab, r, C.fmt_p(p)))
    res["covariates"] = cov
    if "frac_common_pmd" in b:
        pm = b[b.frac_common_pmd >= 0.8]
        hm = b[b.frac_common_hmd >= 0.8]
        res["by_domain"] = {"common_PMD": {"n": int(len(pm)), "mean_dm": float(pm.dm_c5.mean())},
                            "common_HMD": {"n": int(len(hm)), "mean_dm": float(hm.dm_c5.mean())}}
        print("  bins >= 80% common PMD: n = {}, mean dm = {:+.3f};  >= 80% common HMD: n = {}, mean dm = {:+.3f}".format(
            len(pm), pm.dm_c5.mean(), len(hm), hm.dm_c5.mean()))
    xs = [c for c in ("gc", "cpg_per_100bp", "tss", "frac_common_pmd") if c in b]
    if xs:
        bb = b.dropna(subset=xs + ["dm_c5"])
        X = np.column_stack([np.ones(len(bb))] + [stats.rankdata(bb[c]) for c in xs])
        y = stats.rankdata(bb.dm_c5)
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        r2 = 1 - np.sum((y - X @ beta) ** 2) / np.sum((y - y.mean()) ** 2)
        res["rank_regression_r2"] = {"covariates": xs, "r2": float(r2)}
        print("  rank regression of dm on {}: R^2 = {:.2f}".format(", ".join(xs), r2))

    if os.path.exists("genomewide_full_panel_results.csv"):
        C.banner("Panel loci vs the 100-kb domain around them")
        cf = C.require_pipeline()
        panel = pd.read_csv("genomewide_full_panel_results.csv")
        idx = {c: W.load_extract(C.out("wgbs", "{}_rep1.csv.gz".format(c))) for c in ("K562", "GM12878")}
        rows = []
        bb = b.set_index(["chrom", "bin"])
        for r in panel.itertuples():
            rec = {"locus": r.locus, "tier": r.tier, "chrom": r.chrom}
            ok = True
            for cell in ("K562", "GM12878"):
                w = W.window(idx[cell], r.chrom, int(r.start), int(r.end))
                if w is None or len(w["pos"]) < 2:
                    ok = False
                    break
                rec["m_" + cell] = float(cf.build("interp", W.as_raw_df(r.chrom, w), int(r.start), int(r.end))["smooth_meth"].mean())
            if not ok:
                continue
            key = (r.chrom, ((int(r.start) + int(r.end)) // 2) // W.BIN_SIZE)
            if key in bb.index:
                row = bb.loc[key]
                rec["domain_dm"] = float(row.dm_c5)
                for c in ("gc", "frac_common_pmd", "tss"):
                    if c in bb.columns:
                        rec[c] = float(row[c])
            rec["dm"] = rec["m_K562"] - rec["m_GM12878"]
            rows.append(rec)
        p = pd.DataFrame(rows)
        p.to_csv(C.out("09", "panel_loci_domains.csv"), index=False, float_format="%.6g")
        ctrl, gene = p[p.tier != "gene"], p[p.tier == "gene"]
        r_c = C.spearman(ctrl.dm, ctrl.domain_dm)[0] if "domain_dm" in p else np.nan
        print("  controls: rho(locus dm, surrounding 100-kb dm) = {:+.3f} (n = {})".format(r_c, len(ctrl)))
        if "domain_dm" in p and len(ctrl) > 10:
            cc = ctrl.dropna(subset=["dm", "domain_dm"])
            slope, inter = np.polyfit(cc.domain_dm, cc.dm, 1)
            resid_sd = float(np.std(cc.dm - (inter + slope * cc.domain_dm), ddof=2))
            gg = gene.dropna(subset=["dm", "domain_dm"])
            print("  genes, residual from the control fit (in control SDs): {}".format(
                dict(zip(gg.locus, ((gg.dm - (inter + slope * gg.domain_dm)) / resid_sd).round(2)))))
            res["panel"] = {"rho_controls_locus_vs_domain": r_c, "n_controls": int(len(ctrl)), "fit_slope": float(slope),
                            "gene_residual_z": dict(zip(gg.locus, ((gg.dm - (inter + slope * gg.domain_dm)) / resid_sd).astype(float)))}
        if "frac_common_pmd" in p:
            inpmd = ctrl[ctrl.frac_common_pmd >= 0.5]
            outp = ctrl[ctrl.frac_common_pmd < 0.5]
            print("  control loci in common PMDs: n = {}, mean dm {:+.3f}; outside: n = {}, mean dm {:+.3f}".format(
                len(inpmd), inpmd.dm.mean(), len(outp), outp.dm.mean()))
            res.setdefault("panel", {})["controls_in_pmd"] = {"n": int(len(inpmd)), "mean_dm": float(inpmd.dm.mean()),
                                                              "n_out": int(len(outp)), "mean_dm_out": float(outp.dm.mean())}
    b.to_csv(C.out("09", "bins_k562_gm12878.csv.gz"), index=False, float_format="%.6g", compression="gzip")
    C.save_json(res, C.out("09_genome_wide_offset.json"))
    print("\nSaved sk_out/09_genome_wide_offset.json")


if __name__ == "__main__":
    main()
