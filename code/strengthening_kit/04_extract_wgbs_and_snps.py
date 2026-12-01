#!/usr/bin/env python3
"""
04_extract_wgbs_and_snps.py -- one streaming pass per WGBS file.

Keeps chrom, position, strand, read count and percent methylation for every
CpG record inside the windows the analyses need (10 kb around every scanned
motif, plus the 184 panel loci), and sums every record into 100-kb bins for
the genome-wide offset analysis. Then pulls, from each variant file, the
variant bases that fall inside the K562/GM12878 windows.

Outputs (sk_out/wgbs/, sk_out/snps/) are reused on re-runs; delete them to
force a fresh pass. The slow part is reading the bed files (~5-10 min each).
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

import sk_common as C
import sk_wgbs as W


def needed_windows():
    man = C.load_json(C.out("scans", "manifest.json"), {}) or {}
    win = {}
    for name, comp in man.items():
        p = C.out("scans", name + ".csv")
        if not os.path.exists(p):
            continue
        s = pd.read_csv(p)
        s = s[s.has_motif.astype(bool)]
        w = [(r.chrom, int(r.motif_center) - C.HALF_WIN, int(r.motif_center) + C.HALF_WIN) for r in s.itertuples()]
        for cell in comp["cells"]:
            win.setdefault(cell, []).extend(w)
    if os.path.exists("genomewide_full_panel_results.csv"):
        panel = pd.read_csv("genomewide_full_panel_results.csv")
        pw = [(r.chrom, int(r.start), int(r.end)) for r in panel.itertuples()]
        for cell in set(win) | {"K562", "GM12878"}:
            win.setdefault(cell, []).extend(pw)
    return win


def extract_variants(vcf, intervals, out_path, label):
    if os.path.exists(out_path):
        print("  {} exists -- reusing".format(out_path))
        return
    print("  reading {} ({:.2f} GB)".format(vcf, os.path.getsize(vcf) / 1e9), flush=True)
    keep, rows, t0 = [], 0, time.time()
    reader = pd.read_csv(vcf, sep="\t", comment="#", header=None, usecols=[0, 1, 3, 4],
                         dtype={0: str, 3: str, 4: str}, chunksize=1_000_000, low_memory=False)
    for ch in reader:
        ch.columns = ["chrom", "pos", "ref", "alt"]
        rows += len(ch)
        ch["pos"] = pd.to_numeric(ch["pos"], errors="coerce")
        ch = ch.dropna(subset=["pos"])
        c = ch["chrom"].astype(str)
        c = c.where(c.str.startswith("chr"), "chr" + c)
        ch["chrom"] = c.replace({"chrMT": "chrM"})
        lens = ch["ref"].astype(str).str.len().clip(lower=1).to_numpy()
        pos0 = ch["pos"].to_numpy(np.int64) - 1
        chrom = ch["chrom"].to_numpy()
        rep = np.repeat(np.arange(len(ch)), lens)
        off = np.arange(len(rep)) - np.repeat(np.cumsum(lens) - lens, lens)
        b_chrom, b_pos = chrom[rep], pos0[rep] + off
        for cc in np.unique(b_chrom):
            if cc not in intervals:
                continue
            sel = b_chrom == cc
            p = b_pos[sel]
            st, en = intervals[cc]
            i = np.searchsorted(st, p, side="right") - 1
            ok = (i >= 0) & (p <= en[np.clip(i, 0, None)])
            if ok.any():
                keep.append(pd.DataFrame({"chrom": cc, "pos0": p[ok]}))
        print("    {:,} variant records, {:.0f} s".format(rows, time.time() - t0), flush=True)
    df = pd.concat(keep).drop_duplicates() if keep else pd.DataFrame(columns=["chrom", "pos0"])
    df.sort_values(["chrom", "pos0"]).to_csv(out_path + ".part", index=False, compression="gzip")
    os.replace(out_path + ".part", out_path)
    print("  {}: {:,} variant bases inside the analysis windows -> {}".format(label, len(df), out_path))


def check_against_published(cell):
    """Records must equal closed_form_checks.py's wgbs_extract_<cell>.csv.gz where both exist."""
    pub_p, new_p = "wgbs_extract_{}.csv.gz".format(cell), C.out("wgbs", "{}_rep1.csv.gz".format(cell))
    if not (os.path.exists(pub_p) and os.path.exists(new_p)):
        return None
    pub = pd.read_csv(pub_p)
    new = pd.read_csv(new_p)
    m = pub.merge(new, on=["chrom", "pos"], how="left", suffixes=("_pub", "_new"))
    missing = int(m.pct_new.isna().sum())
    d = m.dropna(subset=["pct_new"])
    return {"published_records": int(len(pub)), "missing_in_new": missing,
            "max_abs_pct_diff": float((d.pct_pub - d.pct_new).abs().max()) if len(d) else None,
            "max_abs_cov_diff": float((d.cov_pub - d.cov_new).abs().max()) if len(d) else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k562-vcf", default=None, help="optional K562 variant calls (VCF), e.g. from Zhou et al. 2019")
    ap.add_argument("--skip-snps", action="store_true")
    a = ap.parse_args()
    C.start_report("04_extract_wgbs_and_snps")
    win = needed_windows()
    if not win:
        raise SystemExit("No scans found -- run 03_scan_sites.py first.")
    files = W.wgbs_files()
    intervals = {cell: W.merge_intervals(w) for cell, w in win.items()}
    res = {"cells": {}}
    for cell in sorted(intervals, key=lambda c: (c not in ("K562", "GM12878"), c)):
        reps = files.get(cell, {})
        if "rep1" not in reps:
            print("  {}: no WGBS file -- skipped".format(cell))
            continue
        C.banner("{}: {:,} windows ({} merged intervals)".format(cell, len(win[cell]),
                                                                 sum(len(s) for s, _ in intervals[cell].values())))
        for rep in ("rep1", "rep2"):
            if rep not in reps or (rep == "rep2" and cell not in ("K562", "GM12878")):
                continue
            outp = C.out("wgbs", "{}_{}.csv.gz".format(cell, rep))
            bins = C.out("wgbs", "bins_{}_{}.csv.gz".format(cell, rep)) if rep == "rep1" else None
            W.stream_extract(reps[rep], intervals[cell], outp, bins)
            res["cells"].setdefault(cell, {})[rep] = {"source": reps[rep], "extract": outp}
        idx = W.load_extract(C.out("wgbs", "{}_rep1.csv.gz".format(cell)))
        st = W.strand_structure(idx)
        res["cells"][cell]["strand_structure"] = st
        print("  strand structure: {}".format(st))
        if cell in ("K562", "GM12878"):
            chk = check_against_published(cell)
            if chk:
                res["cells"][cell]["check_vs_published_extract"] = chk
                print("  check vs wgbs_extract_{}.csv.gz: {}".format(cell, chk))
            n0 = sum(int((d["cov"] == 0).sum()) for d in idx.values())
            tot = sum(len(d["cov"]) for d in idx.values())
            res["cells"][cell]["zero_coverage_records"] = [n0, tot]
            print("  records with zero reads inside the windows: {:,} of {:,} ({:.2%})".format(n0, tot, n0 / max(1, tot)))

    if not a.skip_snps:
        C.banner("Variant bases inside the K562/GM12878 windows")
        snp_iv = W.merge_intervals(win.get("K562", []) + win.get("GM12878", []))
        srcs = dict(C.manifest().get("snp", {}))
        if a.k562_vcf:
            srcs["k562"] = a.k562_vcf
        for src, path in srcs.items():
            if path and os.path.exists(path):
                extract_variants(path, snp_iv, C.out("snps", "{}_bases.csv.gz".format(src)), src)
                res.setdefault("snps", {})[src] = C.out("snps", "{}_bases.csv.gz".format(src))
            else:
                print("  {}: file not found ({}) -- run 02_fetch_data.py --only snp,dbsnp".format(src, path))
    C.save_json(res, C.out("04_extract.json"))
    print("\nSaved sk_out/04_extract.json")


if __name__ == "__main__":
    main()
