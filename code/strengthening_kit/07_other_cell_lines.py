#!/usr/bin/env python3
"""
07_other_cell_lines.py -- does the result generalise beyond K562 vs GM12878?

For every pair among K562, GM12878, HepG2, A549 and H1 that has WGBS and CTCF
ChIP-seq (one lab where ENCODE allows; the lab is reported), using the closed
forms only (no simulation):
  * CTCF: motif CpGs vs CpG averages vs the model's local occupancy
    (the Table S17 profile, data-only partial correlations included);
  * the 184-locus panel: closed-form dwell-time difference against the window
    methylation difference, controls vs the six named genes (ANCOVA), i.e.
    whether "genes behave like blind controls" holds in every pair.
"""
import argparse
import os

import numpy as np
import pandas as pd

import sk_common as C
import sk_wgbs as W

L = 19


def panel_test(cf, panel, idxs, A, B):
    rows = []
    for r in panel.itertuples():
        rec = {"locus": r.locus, "G": int(r.tier == "gene")}
        ok = True
        for cell in (A, B):
            w = W.window(idxs[cell], r.chrom, int(r.start), int(r.end))
            if w is None or len(w["pos"]) < 2:
                ok = False
                break
            ex = cf.exact_readouts(cf.build("interp", W.as_raw_df(r.chrom, w), int(r.start), int(r.end)))
            rec["tau_" + cell], rec["m_" + cell] = ex["tau_eq"], ex["mean_f"]
        if ok:
            rec["y"], rec["x"] = rec["tau_" + A] - rec["tau_" + B], rec["m_" + A] - rec["m_" + B]
            rows.append(rec)
    d = pd.DataFrame(rows)
    if len(d) < 20 or d.G.sum() < 3:
        return None
    out = {"n_loci": int(len(d)), "n_genes": int(d.G.sum()),
           "controls": cf.pearson_ci(d[d.G == 0].x, d[d.G == 0].y),
           "genes": cf.pearson_ci(d[d.G == 1].x, d[d.G == 1].y) if d.G.sum() >= 4 else None,
           "ancova": cf.ancova(d[["y", "x", "G"]]),
           "median_abs_dm_controls": float(d[d.G == 0].x.abs().median()),
           "mean_dm_controls": float(d[d.G == 0].x.mean())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    C.start_report("07_other_cell_lines")
    cf = C.require_pipeline()
    man = C.load_json(C.out("scans", "manifest.json"), {}) or {}
    comps = [(n, c) for n, c in man.items() if c.get("group") == "lines" or n == "ctcf_UW"]
    if not comps:
        raise SystemExit("No cell-line scans -- run 02 --only lines, then 03 and 04.")
    panel = pd.read_csv("genomewide_full_panel_results.csv")
    idx_cache = {}

    def idx(cell):
        if cell not in idx_cache:
            p = C.out("wgbs", "{}_rep1.csv.gz".format(cell))
            idx_cache[cell] = W.load_extract(p) if os.path.exists(p) else None
        return idx_cache[cell]

    res, table = {}, []
    for name, comp in comps:
        A, B = comp["cells"]
        if idx(A) is None or idx(B) is None:
            print("  {}: missing WGBS extract -- skipped".format(name))
            continue
        labs = [p.get("lab", "?") for p in comp["peaks"]]
        C.banner("{}: {} vs {}  (CTCF peaks: {} / {}{})".format(name, A, B, labs[0], labs[1],
                                                               "" if labs[0] == labs[1] else "  -- DIFFERENT LABS"))
        scan = pd.read_csv(C.out("scans", name + ".csv"))
        s = scan[scan.has_motif.astype(bool) & scan.motif_has_cpg.astype(bool)].copy()
        s["motif_start"] = s.motif_start.astype(int)
        s["motif_center"] = s.motif_center.astype(int)
        idxs = {A: idx(A), B: idx(B)}
        keep = [all(W.window(idxs[c], r.chrom, r.motif_start - 2, r.motif_start + L + 2) is not None for c in (A, B))
                for r in s.itertuples()]
        s = s[np.array(keep, bool)]
        d = W.site_measures(s, idxs, [A, B], L, cf=cf, label=name)
        prof = W.profile(d, n_boot=a.n_boot, label="CTCF {} vs {}".format(A, B), verbose=False)
        W.print_profile(prof, short=True)
        pt = panel_test(cf, panel, idxs, A, B)
        if pt:
            an = pt["ancova"]
            print("  panel: {} loci; controls r = {:+.3f}; genes r = {}; ANCOVA slope p = {:.2f}, offset p = {:.2f}; "
                  "mean control methylation difference {:+.3f}".format(
                      pt["n_loci"], pt["controls"]["r"], "{:+.3f}".format(pt["genes"]["r"]) if pt["genes"] else "n/a",
                      an["slope_p"], an["offset_p"], pt["mean_dm_controls"]))
        res[name] = {"cells": [A, B], "labs": labs, "same_lab": labs[0] == labs[1], "n_sites": int(len(d)),
                     "profile": prof, "headline": W.headline(prof), "panel": pt}
        table.append((name, A, B, labs[0] == labs[1], W.headline(prof), pt))
        d.to_csv(C.out("07", "sites_{}.csv".format(name)), index=False, float_format="%.6g")

    C.banner("Summary across cell-line pairs")
    print("  {:<28} {:>5} {:>6} {:>9} {:>9} {:>9} {:>14} {:>9} | {:>9} {:>8} {:>8}".format(
        "pair", "lab", "n", "motif", "+/-50", "+/-100", "motif|+/-50", "model100", "panel r", "slope p", "offset p"))
    for name, A, B, same, h, pt in table:
        def g(k):
            v = h.get(k)
            return "{:+.3f}".format(v["rho"]) if v and v.get("rho") is not None else "n/a"
        pm = h.get("motif_given_raw50")
        print("  {:<28} {:>5} {:>6} {:>9} {:>9} {:>9} {:>14} {:>9} | {:>9} {:>8} {:>8}".format(
            "{} vs {}".format(A, B), "same" if same else "mixed", h.get("n") or 0, g("motif"), g("raw50"), g("raw100"),
            "{:+.3f}".format(pm["rho"]) if pm else "n/a", g("occ100"),
            "{:+.3f}".format(pt["controls"]["r"]) if pt else "n/a",
            "{:.2f}".format(pt["ancova"]["slope_p"]) if pt else "n/a",
            "{:.2f}".format(pt["ancova"]["offset_p"]) if pt else "n/a"))
    wins = [n for n, *_r, h, pt in table if h.get("raw100") and h.get("motif") and
            abs(h["raw100"]["rho"]) > abs(h["motif"]["rho"])]
    print("\n  +/-100-bp average beats the motif CpGs in {} of {} pairs".format(len(wins), len(table)))
    res["_summary"] = {"pairs": len(table), "raw100_beats_motif": len(wins)}
    C.save_json(res, C.out("07_other_cell_lines.json"))
    print("Saved sk_out/07_other_cell_lines.json")


if __name__ == "__main__":
    main()
