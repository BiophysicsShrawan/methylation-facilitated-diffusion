#!/usr/bin/env python3
"""
wgbs_replicates.py -- item 5 (second half): is the per-locus methylation
difference reproducible between ENCODE biological replicates?

The manuscript uses one CpG file per cell line (K562 ENCFF660IHA,
GM12878 ENCFF570TIL). Its p-values reflect only simulation noise
(14 trajectories). This script brings in the biological measurement noise:

  1. Lists every released GRCh38 'methylation state at CpG' bed file in the
     two WGBS experiments (K562 ENCSR765JPC, GM12878 ENCSR890UQO) with its
     biological replicate number(s).
  2. Downloads one single-replicate file per replicate (md5-checked; each is
     ~1-3 GB, so it asks before downloading unless you pass --yes).
  3. Builds per-chromosome caches for them in replicate_cache/ (your
     original caches are not touched), using the pipeline's own
     build_chromosome_caches().
  4. For all 184 loci computes the dense-landscape window mean exactly as the
     simulation does, per replicate, and reports:
       - replicate-vs-replicate r of window methylation (each cell line)
       - replicate-vs-file-used r (sanity check)
       - for the K562-minus-GM12878 difference, every replicate pairing:
         per-locus SD across pairings, sign agreement, and the implied
         uncertainty in dwell-time difference (via the published linear
         slope dwell ~ meth).

Usage
  python3 wgbs_replicates.py --list          # just show what exists
  python3 wgbs_replicates.py --yes           # download + run
Outputs: wgbs_replicates_locus.csv, wgbs_replicates_summary.json
"""
import os
import json
import argparse
import itertools

import numpy as np
import pandas as pd
from scipy import stats

import myc_facilitated_diffusion as m
import multi_locus_methylation_kinetics as mlk
import revision_common as rc

EXPERIMENTS = {"K562": "ENCSR765JPC", "GM12878": "ENCSR890UQO"}
USED = {"K562": "ENCFF660IHA", "GM12878": "ENCFF570TIL"}
REP_CACHE = "replicate_cache"


def list_rep_files(cell):
    files = rc.experiment_files(EXPERIMENTS[cell])
    c = [f for f in files if f.get("file_format") == "bed"
         and f.get("output_type") == "methylation state at CpG"
         and f.get("assembly") == "GRCh38" and f.get("status") == "released"]
    print("{} ({}): {} released CpG bed file(s)".format(cell, EXPERIMENTS[cell], len(c)))
    for f in c:
        print("   {}  bio_reps={}  preferred_default={}  {:.2f} GB{}".format(
            f["accession"], f.get("biological_replicates"), f.get("preferred_default"),
            (f.get("file_size") or 0) / 1e9, "   <- used in manuscript" if f["accession"] == USED[cell] else ""))
    by_rep = {}
    for f in c:
        reps = f.get("biological_replicates") or []
        if len(reps) == 1:
            by_rep.setdefault(reps[0], []).append(f)
    chosen = {}
    for rep, fl in sorted(by_rep.items()):
        fl.sort(key=lambda f: f.get("date_created", ""), reverse=True)        # newest first
        fl.sort(key=lambda f: not f.get("preferred_default", False))          # then ENCODE default first
        chosen[rep] = fl[0]
    return c, chosen


def window_mean(fpath, chrom, s, e, extra_dirs):
    raw = rc.raw_df(fpath, chrom, s, e, extra_dirs=extra_dirs)
    return float(m.build_dense_landscape(raw, s, e)["smooth_meth"].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--yes", action="store_true")
    a = ap.parse_args()

    chosen = {}
    for cell in EXPERIMENTS:
        _, ch = list_rep_files(cell)
        chosen[cell] = ch
        print("   single-replicate files chosen: {}".format(
            {rep: f["accession"] for rep, f in ch.items()} or "NONE"))
    if a.list:
        return
    total_gb = sum((f.get("file_size") or 0) for ch in chosen.values() for f in ch.values()) / 1e9
    if not a.yes:
        ans = input("Download/verify {:.1f} GB of replicate files? [y/N] ".format(total_gb))
        if ans.strip().lower() != "y":
            return

    panel = rc.load_panel()
    chroms = sorted(set(panel.chrom), key=mlk.chrom_rank)
    rep_paths = {}
    for cell, ch in chosen.items():
        rep_paths[cell] = {}
        for rep, f in ch.items():
            path = "{}_rep{}_{}.bed.gz".format(cell, rep, f["accession"])
            rc.download_encode_file(f, path)
            rep_paths[cell][rep] = path
            old = mlk.CACHE_DIR
            mlk.CACHE_DIR = REP_CACHE
            try:
                mlk.build_chromosome_caches(path, chroms)
            finally:
                mlk.CACHE_DIR = old

    rows = []
    for _, r in panel.iterrows():
        rec = {"locus": r.locus, "tier": r.tier, "chromosome_scope": r.chromosome_scope,
               "meth_K562_used": r.mean_meth_k562, "meth_GM12878_used": r.mean_meth_gm12878,
               "meth_diff_used": r.meth_diff_k562_minus_gm}
        for cell, reps in rep_paths.items():
            for rep, path in reps.items():
                try:
                    rec["meth_{}_rep{}".format(cell, rep)] = window_mean(
                        path, r.chrom, int(r.start), int(r.end), extra_dirs=(REP_CACHE,))
                except ValueError:
                    rec["meth_{}_rep{}".format(cell, rep)] = np.nan
        rows.append(rec)
    d = pd.DataFrame(rows)

    kcols = [c for c in d if c.startswith("meth_K562_rep")]
    gcols = [c for c in d if c.startswith("meth_GM12878_rep")]
    pairs = list(itertools.product(kcols, gcols))
    for kc, gc in pairs:
        d["diff_{}__{}".format(kc[5:], gc[5:])] = d[kc] - d[gc]
    dcols = [c for c in d if c.startswith("diff_")]
    d["diff_sd_across_pairings"] = d[dcols].std(axis=1, ddof=1) if len(dcols) > 1 else np.nan
    d["diff_sign_consistent"] = (np.sign(d[dcols]).nunique(axis=1) == 1) if dcols else np.nan
    slope = np.polyfit(panel.meth_diff_k562_minus_gm, panel.dwell_diff_k562_minus_gm, 1)[0]
    d["implied_dwell_diff_sd_s"] = np.abs(slope) * d["diff_sd_across_pairings"]
    d.to_csv("wgbs_replicates_locus.csv", index=False)

    out = {"files": {c: {rep: f["accession"] for rep, f in ch.items()} for c, ch in chosen.items()},
           "dwell_per_meth_slope_s": float(slope)}
    print("\nREPLICATE CONCORDANCE (window methylation, {} loci)".format(len(d)))
    for cell, cols in [("K562", kcols), ("GM12878", gcols)]:
        for c1, c2 in itertools.combinations(cols, 2):
            ok = d[[c1, c2]].dropna()
            r = stats.pearsonr(ok[c1], ok[c2])[0]
            mad = float(np.median(np.abs(ok[c1] - ok[c2])))
            out["{}__{}".format(c1, c2)] = {"r": float(r), "median_abs_dev": mad}
            print("  {} vs {}: r={:.4f}, median |dev|={:.4f}".format(c1, c2, r, mad))
        for c1 in cols:
            used = "meth_{}_used".format(cell)
            ok = d[[c1, used]].dropna()
            r = stats.pearsonr(ok[c1], ok[used])[0]
            print("  {} vs file used: r={:.4f}".format(c1, r))
    if dcols:
        out["median_abs_meth_diff_used"] = float(d.meth_diff_used.abs().median())
        out["median_sd_meth_diff_across_pairings"] = float(d.diff_sd_across_pairings.median())
        out["fraction_loci_sign_consistent"] = float(d.diff_sign_consistent.mean())
        out["median_implied_dwell_diff_sd_s"] = float(d.implied_dwell_diff_sd_s.median())
        rs = [stats.pearsonr(d[c].fillna(d[c].mean()), panel.dwell_diff_k562_minus_gm)[0] for c in dcols]
        out["r_dwell_vs_meth_diff_per_pairing"] = [float(x) for x in rs]
        print("\nMETHYLATION DIFFERENCE ACROSS {} REPLICATE PAIRINGS".format(len(dcols)))
        print("  median |meth diff| (file used) {:.4f}; median SD across pairings {:.4f}".format(
            out["median_abs_meth_diff_used"], out["median_sd_meth_diff_across_pairings"]))
        print("  sign consistent across all pairings: {:.1%} of loci".format(
            out["fraction_loci_sign_consistent"]))
        print("  implied SD of dwell diff from WGBS replicate noise: median {:.4f} s".format(
            out["median_implied_dwell_diff_sd_s"]))
        print("  r(published dwell diff, meth diff) per pairing: {}".format(
            ", ".join("{:+.3f}".format(x) for x in rs)))
    else:
        print("\nOnly one single-replicate file in at least one cell line -- "
              "replicate difference analysis not possible; report that in Methods.")
    with open("wgbs_replicates_summary.json", "w") as f:
        json.dump(out, f, indent=2)
    print("Saved wgbs_replicates_locus.csv, wgbs_replicates_summary.json")


if __name__ == "__main__":
    main()
