#!/usr/bin/env python3
"""
03_scan_sites.py -- union of ChIP-seq peaks and motif scan for every comparison:

  ctcf_orig, ctcf_UW, ctcf_Broad, ctcf_UTA   K562 vs GM12878, four CTCF ChIP-seq pairs
  lines_<A>_vs_<B>                           CTCF, every pair of cell lines with WGBS + peaks
  nrf1                                       NRF1, K562 vs GM12878

Same union, site ordering (seed 20261103, 2,000 sites per class), window and
motif threshold as ctcf_anchored_panel.py. ctcf_orig re-scans the published
peak files and must give back the published 5,721-site scan; that is checked
here. Writes sk_out/scans/<name>.csv and sk_out/scans/manifest.json.
"""
import argparse
import os

import numpy as np
import pandas as pd

import sk_common as C
import sk_genome as G
import sk_wgbs as W


def comparisons():
    man = C.manifest().get("peaks", {})
    comps = []
    for pair in C.CTCF_PAIRS:
        recs = [man.get("{}:{}".format(pair, c)) for c in ("K562", "GM12878")]
        if pair == "orig":
            recs = [r or {"path": C.PUBLISHED_PEAK_FILES[c], "experiment": C.CTCF_PAIRS["orig"][c],
                          "accession": C.PUBLISHED_PEAK_ACCESSIONS[c], "lab": "?"} for r, c in zip(recs, ("K562", "GM12878"))]
        if all(r and os.path.exists(r["path"]) for r in recs):
            comps.append({"name": "ctcf_" + pair, "tf": "CTCF", "motif": C.CTCF_MOTIF, "cells": ["K562", "GM12878"],
                          "peaks": recs, "group": "ctcf_pairs"})
        else:
            print("  ctcf_{}: peak files not downloaded yet (02_fetch_data.py --only ctcf)".format(pair))
    wg = W.wgbs_files()
    line_peaks = {"K562": man.get("UW:K562"), "GM12878": man.get("UW:GM12878")}
    for cell in C.OTHER_LINES:
        line_peaks[cell] = man.get("lines:" + cell)
    cells = [c for c in ["K562", "GM12878"] + C.OTHER_LINES
             if line_peaks.get(c) and os.path.exists(line_peaks[c]["path"]) and "rep1" in wg.get(c, {})]
    for i, a in enumerate(cells):
        for b in cells[i + 1:]:
            if (a, b) == ("K562", "GM12878"):
                continue                    # identical to ctcf_UW
            comps.append({"name": "lines_{}_vs_{}".format(a, b), "tf": "CTCF", "motif": C.CTCF_MOTIF,
                          "cells": [a, b], "peaks": [line_peaks[a], line_peaks[b]], "group": "lines"})
    recs = [man.get("NRF1:" + c) for c in C.NRF1["cells"]]
    if all(r and os.path.exists(r["path"]) for r in recs):
        comps.append({"name": "nrf1", "tf": "NRF1", "motif": C.NRF1["motif"], "cells": list(C.NRF1["cells"]),
                      "peaks": recs, "group": "nrf1"})
    return comps


def reproduce_published(scan):
    if not os.path.exists("ctcf_anchored_scan.csv"):
        return {"available": False}
    pub = pd.read_csv("ctcf_anchored_scan.csv")
    m = pub.merge(scan, on=["chrom", "summit"], how="outer", indicator=True, suffixes=("_pub", "_new"))
    both = m[m._merge == "both"]
    hm = both.has_motif_pub.astype(bool) & both.has_motif_new.astype(bool)
    res = {"available": True, "published_sites": int(len(pub)), "new_sites": int(len(scan)),
           "in_both": int(len(both)), "only_published": int((m._merge == "left_only").sum()),
           "only_new": int((m._merge == "right_only").sum()),
           "class_disagree": int((both.cls_pub != both.cls_new).sum()),
           "motif_call_disagree": int((both.has_motif_pub.astype(bool) != both.has_motif_new.astype(bool)).sum()),
           "motif_start_disagree": int((both.motif_start_pub[hm].astype(int) != both.motif_start_new[hm].astype(int)).sum()),
           "cpg_call_disagree": int((both.motif_has_cpg_pub.astype(bool) != both.motif_has_cpg_new.astype(bool)).sum())}
    res["identical"] = (res["only_published"] == 0 and res["only_new"] == 0 and res["class_disagree"] == 0
                        and res["motif_call_disagree"] == 0 and res["motif_start_disagree"] == 0
                        and res["cpg_call_disagree"] == 0)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma list of comparison names")
    ap.add_argument("--force", action="store_true", help="re-scan even if the output exists")
    a = ap.parse_args()
    C.start_report("03_scan_sites")
    comps = comparisons()
    if a.only:
        keep = {s.strip() for s in a.only.split(",")}
        comps = [c for c in comps if c["name"] in keep]
    seqp = G.SeqProvider()
    chk = seqp.check_against_published_cache()
    if chk:
        print("  check: 2bit vs the published scan's UCSC sequences: {checked} compared, {mismatched} differ".format(**chk))
    pssms = {}
    man_out = C.load_json(C.out("scans", "manifest.json"), {}) or {}
    for comp in comps:
        name, (A, B) = comp["name"], comp["cells"]
        path = C.out("scans", name + ".csv")
        C.banner("{}: {} vs {} ({}; peaks: {} / {})".format(name, A, B, comp["tf"], comp["peaks"][0].get("lab", "?"),
                                                            comp["peaks"][1].get("lab", "?")))
        if os.path.exists(path) and not a.force:
            scan = pd.read_csv(path)
            print("  existing scan reused ({} sites; --force to redo)".format(len(scan)))
        else:
            if comp["motif"] not in pssms:
                pssms[comp["motif"]] = G.load_pssm(comp["motif"])
            pssm, mname, pfm = pssms[comp["motif"]]
            print("  motif {} {} (length {}, consensus {})".format(comp["motif"], mname, pssm.length, G.consensus(pfm)))
            u = G.union_peaks(comp["peaks"][0]["path"], comp["peaks"][1]["path"], A, B)
            print("  {:,} union sites; classes {}".format(len(u), u.cls.value_counts().to_dict()))
            comp["union_classes"] = {k: int(v) for k, v in u.cls.value_counts().items()}
            scan = G.scan_sites(u, pssm, seqp, A, B, label=name)
            scan.to_csv(path, index=False)
        diag = G.scan_diagnostics(scan)
        print("  scanned {scanned}, motif {motif}, motif with CpG {motif_with_cpg}, CpG-free motif {cpg_free_motif}".format(**diag))
        print("  by class: {}".format(diag["by_class"]))
        comp["diagnostics"] = diag
        if name == "ctcf_orig":
            rep = reproduce_published(scan)
            comp["reproduction"] = rep
            if rep.get("available"):
                print("  REPRODUCTION vs ctcf_anchored_scan.csv: {}".format("IDENTICAL" if rep["identical"] else "DIFFERS"))
                print("    {}".format({k: v for k, v in rep.items() if k not in ("available", "identical")}))
        man_out[name] = comp
        C.save_json(man_out, C.out("scans", "manifest.json"))
    print("\nSaved sk_out/scans/*.csv and manifest.json")


if __name__ == "__main__":
    main()
