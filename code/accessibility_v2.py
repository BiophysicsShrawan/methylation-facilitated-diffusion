#!/usr/bin/env python3
"""
accessibility_v2.py -- item 2 of the pre-submission assessment:
"repair Test 1 before interpreting Test 2".

Why: Test 1 (real methylation vs real accessibility) uses no simulation, and
its expected sign (more promoter methylation -> less accessibility) is one of
the most robust facts in epigenomics. In the manuscript it came out POSITIVE
after rank-normalisation. Before reading Test 2 as evidence against the
model, the accessibility measure itself has to pass this positive control.

What it does
  1. Finds the ENCODE ATAC-seq experiments behind the peak files already
     used (K562 ENCFF738NOA, GM12878 ENCFF917REN) and downloads each one's
     'fold change over control' bigWig (MACS2 fold-enrichment, already
     depth-normalised against its own control -- no rank step needed).
     md5-checked. ~1-3 GB each.
  2. GENOME-WIDE POSITIVE CONTROL (all RefSeq-curated TSSs, chr1-22, X):
     mean CpG methylation and mean ATAC fold change in TSS +/- 1 kb, both
     cell lines. Reports, for all promoters and for CpG-island promoters:
       within-cell-line  Spearman(meth, log2 FE)            expect < 0
       between-lines     Spearman(delta meth, delta log2 FE) expect < 0
     If these are not clearly negative, the accessibility pipeline is the
     problem and Test 1/Test 2 on the panel should not be interpreted.
  3. PANEL RE-TEST (all 184 loci, and the original 53):
     accessibility as mean log2(FE+1) in three windows --
       W10k  : the full 10-kb simulation window (as in the paper)
       C1k   : +/- 1 kb around the window centre (simulation start point)
       TSS1k : +/- 1 kb around the window's nearest RefSeq TSS (loci with a
               TSS inside the window only)
     methylation measured in the SAME window (raw CpG mean) and also the
     published 10-kb dense mean. Test 1 = r(delta meth, delta access),
     Test 2 = r(delta access, simulated dwell diff). Pearson and Spearman,
     BH across the whole new family.

Usage
  pip install pyBigWig --break-system-packages
  python3 accessibility_v2.py                # downloads if needed, runs all
  python3 accessibility_v2.py --no-download  # use bigWigs already present

Needs network: www.encodeproject.org, api.genome.ucsc.edu
Outputs: accessibility_v2_tss_genomewide.csv, accessibility_v2_panel.csv,
         accessibility_v2_summary.json, console report (paste back)
"""
import os
import sys
import json
import argparse

import numpy as np
import pandas as pd
from scipy import stats

import revision_common as rc

PEAK_ACCESSIONS = {"K562": "ENCFF738NOA", "GM12878": "ENCFF917REN"}
BW_PATHS = {"K562": "K562_ATAC_foldchange.bigWig", "GM12878": "GM12878_ATAC_foldchange.bigWig"}
FLANK = 1000
MIN_CPG = 5


def pick_bigwig(cell):
    exp = rc.experiment_of_file(PEAK_ACCESSIONS[cell])
    files = rc.experiment_files(exp)
    cands = [f for f in files
             if f.get("file_format") == "bigWig"
             and f.get("output_type") == "fold change over control"
             and f.get("assembly") == "GRCh38" and f.get("status") == "released"]
    print("{}: experiment {} -> {} candidate fold-change bigWig(s)".format(cell, exp, len(cands)))
    for f in cands:
        print("   {} reps={} preferred_default={} {:.2f} GB".format(
            f["accession"], f.get("biological_replicates"), f.get("preferred_default"),
            (f.get("file_size") or 0) / 1e9))
    if not cands:
        raise SystemExit("No fold-change bigWig found for {} ({}); check the experiment page.".format(cell, exp))
    pref = [f for f in cands if f.get("preferred_default")]
    best = pref[0] if pref else max(cands, key=lambda f: len(f.get("biological_replicates") or []))
    print("   -> using {}".format(best["accession"]))
    return exp, best


def bw_mean(bw, chrom, start, end):
    try:
        v = bw.stats(chrom, max(0, int(start)), int(end), type="mean", exact=True)[0]
    except RuntimeError:
        return np.nan
    return 0.0 if v is None else float(v)


def raw_meth_mean(fpath, chrom, s, e):
    pos, meth = rc.cpg_in_window(fpath, chrom, s, e)
    return (float(meth.mean()) if len(meth) >= MIN_CPG else np.nan), int(len(meth))


def spearman(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 10:
        return np.nan, np.nan, int(ok.sum())
    r, p = stats.spearmanr(x[ok], y[ok])
    return float(r), float(p), int(ok.sum())


def genomewide_control(bws, tss, cgi):
    rows = []
    for chrom in rc.MAIN_CHROMS:
        if rc.find_cache(rc.K562_FILE, chrom) is None or rc.find_cache(rc.GM12878_FILE, chrom) is None:
            print("  (skip {}: no WGBS cache)".format(chrom))
            continue
        pts = np.asarray(tss.get(chrom, []), dtype=np.int64)
        if len(pts) == 0:
            continue
        is_cgi = rc.in_intervals(pts, cgi.get(chrom, []))
        for t, c in zip(pts, is_cgi):
            s, e = t - FLANK, t + FLANK
            mk, nk = raw_meth_mean(rc.K562_FILE, chrom, s, e)
            mg, ng = raw_meth_mean(rc.GM12878_FILE, chrom, s, e)
            rows.append({"chrom": chrom, "tss": int(t), "cgi": bool(c), "n_cpg": min(nk, ng),
                         "meth_K562": mk, "meth_GM12878": mg,
                         "fe_K562": bw_mean(bws["K562"], chrom, s, e),
                         "fe_GM12878": bw_mean(bws["GM12878"], chrom, s, e)})
        print("  {}: {} TSSs".format(chrom, len(pts)))
        rc._CPG_MEMO.clear()          # keep memory flat across chromosomes
    d = pd.DataFrame(rows)
    for c in ["K562", "GM12878"]:
        d["lfe_" + c] = np.log2(d["fe_" + c] + 1.0)
    d["d_meth"] = d.meth_K562 - d.meth_GM12878
    d["d_lfe"] = d.lfe_K562 - d.lfe_GM12878
    d.to_csv("accessibility_v2_tss_genomewide.csv", index=False)

    out = {}
    for lab, sub in [("all_promoters", d), ("CGI_promoters", d[d.cgi]),
                     ("nonCGI_promoters", d[~d.cgi])]:
        res = {"n": int(len(sub))}
        for c in ["K562", "GM12878"]:
            res["within_" + c] = spearman(sub["meth_" + c].to_numpy(), sub["lfe_" + c].to_numpy())
        res["between_delta"] = spearman(sub.d_meth.to_numpy(), sub.d_lfe.to_numpy())
        big = sub[np.abs(sub.d_meth) >= 0.2]
        res["between_delta_absdmeth_ge_0.2"] = spearman(big.d_meth.to_numpy(), big.d_lfe.to_numpy())
        out[lab] = res
    return out


def panel_retest(bws, tss):
    panel = rc.load_panel()
    rows = []
    for _, r in panel.iterrows():
        chrom, s, e = r.chrom, int(r.start), int(r.end)
        c = (s + e) // 2
        t_all = np.asarray(tss.get(chrom, []), dtype=np.int64)
        t_in = t_all[(t_all >= s) & (t_all <= e)]
        t_near = int(t_in[np.argmin(np.abs(t_in - c))]) if len(t_in) else None
        rec = {"locus": r.locus, "tier": r.tier, "chromosome_scope": r.chromosome_scope,
               "meth_diff_dense10k": r.meth_diff_k562_minus_gm,
               "sim_dwell_diff": r.dwell_diff_k562_minus_gm, "tss_in_window": t_near}
        windows = {"W10k": (s, e), "C1k": (c - FLANK, c + FLANK)}
        if t_near is not None:
            windows["TSS1k"] = (t_near - FLANK, t_near + FLANK)
        for w, (a, b) in windows.items():
            for cell in ["K562", "GM12878"]:
                rec["lfe_{}_{}".format(w, cell)] = np.log2(bw_mean(bws[cell], chrom, a, b) + 1.0)
                rec["meth_{}_{}".format(w, cell)] = raw_meth_mean(rc.CELL_FILES[cell], chrom, a, b)[0]
            rec["d_lfe_" + w] = rec["lfe_{}_K562".format(w)] - rec["lfe_{}_GM12878".format(w)]
            rec["d_meth_" + w] = rec["meth_{}_K562".format(w)] - rec["meth_{}_GM12878".format(w)]
        rows.append(rec)
    d = pd.DataFrame(rows)
    d.to_csv("accessibility_v2_panel.csv", index=False)

    tests = []
    subsets = {"all184": d, "original53": d[d.chromosome_scope == "original_6chr"],
               "promoter+gene": d[d.tier.isin(["gene", "promoter_anchored"])]}
    for sname, sub in subsets.items():
        for w in ["W10k", "C1k", "TSS1k"]:
            col = "d_lfe_" + w
            if col not in sub:
                continue
            for mcol in ["d_meth_" + w, "meth_diff_dense10k"]:
                ok = sub[[col, mcol]].dropna()
                if len(ok) < 8 or ok[col].nunique() < 3:
                    continue
                for meth in ["pearson", "spearman"]:
                    f = stats.pearsonr if meth == "pearson" else stats.spearmanr
                    r1, p1 = f(ok[mcol], ok[col])
                    tests.append({"subset": sname, "window": w, "meth_measure": mcol,
                                  "test": "T1 meth vs access", "method": meth,
                                  "n": int(len(ok)), "r": float(r1), "p": float(p1),
                                  "expected_sign": "negative"})
            ok = sub[[col, "sim_dwell_diff"]].dropna()
            if len(ok) < 8 or ok[col].nunique() < 3:
                continue
            for meth in ["pearson", "spearman"]:
                f = stats.pearsonr if meth == "pearson" else stats.spearmanr
                r2, p2 = f(ok[col], ok.sim_dwell_diff)
                tests.append({"subset": sname, "window": w, "meth_measure": "-",
                              "test": "T2 access vs sim dwell", "method": meth,
                              "n": int(len(ok)), "r": float(r2), "p": float(p2),
                              "expected_sign": "positive (model: less methylation -> longer dwell; "
                                               "biology: less methylation -> more access)"})
    t = pd.DataFrame(tests)
    if t.empty:
        print("  no panel test had >= 8 informative loci")
        return pd.DataFrame(columns=["subset", "window", "meth_measure", "test", "method",
                                     "n", "r", "p", "expected_sign", "bh_q"])
    t["bh_q"] = rc.bh(np.nan_to_num(t.p.values, nan=1.0))
    t.to_csv("accessibility_v2_tests.csv", index=False)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-download", action="store_true")
    a = ap.parse_args()
    try:
        import pyBigWig
    except ImportError:
        sys.exit("pip install pyBigWig --break-system-packages   (then re-run)")

    chosen = {}
    for cell in ["K562", "GM12878"]:
        if a.no_download and os.path.exists(BW_PATHS[cell]):
            continue
        exp, f = pick_bigwig(cell)
        chosen[cell] = {"experiment": exp, "file": f["accession"], "md5": f.get("md5sum")}
        rc.download_encode_file(f, BW_PATHS[cell])
    bws = {c: pyBigWig.open(p) for c, p in BW_PATHS.items()}

    print("\nFetching RefSeq TSSs and CpG islands from UCSC (cached after first run)...")
    tss = rc.all_tss()
    cgi = rc.cpg_islands()

    print("\n[1] Genome-wide promoter positive control (TSS +/- 1 kb)")
    gw = genomewide_control(bws, tss, cgi)
    for lab, res in gw.items():
        print("  {:17s} n={:6d}  within K562 rho={:+.3f}  within GM12878 rho={:+.3f}  "
              "between-lines rho={:+.3f} (|dmeth|>=0.2: {:+.3f}, n={})".format(
                  lab, res["n"], res["within_K562"][0], res["within_GM12878"][0],
                  res["between_delta"][0], res["between_delta_absdmeth_ge_0.2"][0],
                  res["between_delta_absdmeth_ge_0.2"][2]))

    print("\n[2] Panel re-test with fold-change accessibility")
    t = panel_retest(bws, tss)
    show = t[t.method == "spearman"]
    for _, row in show.iterrows():
        print("  {:13s} {:5s} {:22s} {:24s} n={:3d} rho={:+.3f} p={:.3g} q={:.3g}".format(
            row.subset, row.window, row.test, row.meth_measure, row.n, row.r, row.p, row.bh_q))

    with open("accessibility_v2_summary.json", "w") as f:
        json.dump({"bigwigs": chosen, "genomewide_positive_control": gw,
                   "panel_tests": t.to_dict(orient="records")}, f, indent=2, default=str)
    print("\nSaved accessibility_v2_tss_genomewide.csv, accessibility_v2_panel.csv, "
          "accessibility_v2_tests.csv, accessibility_v2_summary.json")
    print("READ THIS FIRST: if the genome-wide 'between-lines' rho for CGI promoters is not "
          "clearly negative, stop -- the accessibility measure, not the model, is the issue.")


if __name__ == "__main__":
    main()
