#!/usr/bin/env python3
"""
08_nrf1.py -- a second methylation-sensitive factor, NRF1 (Domcke et al. 2015).

Same scan, measures and profile as the CTCF analysis, for NRF1 ChIP-seq in
K562 vs GM12878 (JASPAR MA0506.1). NRF1 reads its CpG-rich motif directly,
so if the regional average beats the motif CpGs for NRF1 too, the CTCF result
is a general property of in vivo data; if the motif CpGs win for NRF1, the
regional signal is specific to CTCF.
"""
import argparse
import os

import numpy as np
import pandas as pd

import sk_common as C
import sk_wgbs as W

CELLS = ["K562", "GM12878"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    C.start_report("08_nrf1")
    cf = C.require_pipeline()
    man = C.load_json(C.out("scans", "manifest.json"), {}) or {}
    if "nrf1" not in man or not os.path.exists(C.out("scans", "nrf1.csv")):
        raise SystemExit("No NRF1 scan -- run 02 --only nrf1, then 03 and 04.")
    pfm = C.load_json(C.data("jaspar_{}.json".format(C.NRF1["motif"])))
    L = len(pfm["pfm"]["A"])
    comp = man["nrf1"]
    labs = [p.get("lab", "?") for p in comp["peaks"]]
    C.banner("NRF1 K562 vs GM12878 (peaks: {} / {}; motif {} length {})".format(labs[0], labs[1], C.NRF1["motif"], L))
    idxs = {c: W.load_extract(C.out("wgbs", "{}_rep1.csv.gz".format(c))) for c in CELLS}
    scan = pd.read_csv(C.out("scans", "nrf1.csv"))
    s = scan[scan.has_motif.astype(bool)].copy()
    s["motif_start"] = s.motif_start.astype(int)
    s["motif_center"] = s.motif_center.astype(int)
    cpg = s[s.motif_has_cpg.astype(bool)]
    keep = [all(W.window(idxs[c], r.chrom, r.motif_start - 2, r.motif_start + L + 2) is not None for c in CELLS)
            for r in cpg.itertuples()]
    cpg = cpg[np.array(keep, bool)]
    print("  motif sites: {}; with a measured motif CpG in both lines: {}; CpG-free motifs: {}".format(
        len(s), len(cpg), int((~s.motif_has_cpg.astype(bool)).sum())))
    d = W.site_measures(cpg, idxs, CELLS, L, cf=cf, label="NRF1")
    prof = W.profile(d, n_boot=a.n_boot, label="NRF1 motif-CpG sites")
    res = {"labs": labs, "motif_length": L, "n_sites": int(len(d)), "profile": prof, "headline": W.headline(prof)}
    free = s[~s.motif_has_cpg.astype(bool)]
    if len(free) >= 30:
        df = W.site_measures(free, idxs, CELLS, L, cf=cf, label="NRF1 CpG-free")
        res["cpg_free"] = {c: dict(zip(("rho", "p"), C.spearman(df[c], df.log2_ratio)))
                           for c in ("d_raw50", "d_raw100", "d_occ50") if c in df}
        print("  CpG-free NRF1 motifs (n = {}): {}".format(len(df), res["cpg_free"]))
    ct = C.load_json(C.out("05_ctcf_robustness.json"), {}) or {}
    hc = (ct.get("A_reproduction") or {}).get("headline")
    if hc:
        C.banner("CTCF vs NRF1")
        W.print_headline_table([("CTCF (published sites)", hc), ("NRF1", res["headline"])])
    d.to_csv(C.out("08", "sites_nrf1.csv"), index=False, float_format="%.6g")
    C.save_json(res, C.out("08_nrf1.json"))
    print("Saved sk_out/08_nrf1.json")


if __name__ == "__main__":
    main()
