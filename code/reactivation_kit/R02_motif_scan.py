#!/usr/bin/env python3
"""
R02_motif_scan.py -- every MA0139.1 hit in hg38 (chr1-22, X) with relative
score >= 0.80 (published threshold), overlapping hits reduced to the best one,
>= 5 kb from a chromosome end. Cell-type independent; run once.

Run from meth-data:  python3 reactivation_kit/R02_motif_scan.py
Output: rk_out/motifs/MA0139.1_hits.pkl (+ .csv.gz)
"""
import argparse
import os

import numpy as np
import pandas as pd

import rk_common as R
import rk_genome as RG


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    R.start_report("R02_motif_scan")
    out = R.out("motifs", "{}_hits.pkl".format(R.MOTIF_ID))
    sig = {"motif": R.MOTIF_ID, "thr": R.MOTIF_THR, "half_win": R.HALF_WIN,
           "matrix": np.round(RG.pssm_matrix()[0], 6).tolist()}
    sig_path = out + ".json"
    if os.path.exists(out) and not a.force and R.load_json(sig_path) == sig:
        d = R.load_pkl(out)
        print("  {} up to date ({:,} hits) -- reusing (--force to redo)".format(out, len(d)))
        return
    tb = RG.open_twobit()
    chroms = RG.chrom_list(tb)
    R.banner("Scanning {} chromosomes with {} processes".format(len(chroms), R.max_procs()))
    t = R.timer()
    order = sorted(chroms, key=lambda c: -tb.length(c))          # big chromosomes first
    with R.pool() as P:
        parts = P.map(RG.scan_chrom, [(c, R.MOTIF_THR, R.HALF_WIN) for c in order], chunksize=1)
    d = pd.concat(parts, ignore_index=True)
    d["_o"] = d.chrom.map(R.chrom_key)
    d = d.sort_values(["_o", "motif_start"]).drop(columns="_o").reset_index(drop=True)
    print("  {:,} hits in {}".format(len(d), t()))
    has = d.n_cpg_motif_seq > 0
    print("  with a CpG in the motif +/- 2 bp: {:,} ({:.1%}); core position 2 (k5): {:,}; core position 12 (k15): {:,}"
          .format(int(has.sum()), has.mean(), int(d.motif_cpg_k.str.contains(r"(?:^|;)5(?:;|$)").sum()),
                  int(d.motif_cpg_k.str.contains(r"(?:^|;)15(?:;|$)").sum())))
    per = d.groupby("chrom").size()
    print("  per chromosome: " + ", ".join("{} {:,}".format(c, int(per[c])) for c in sorted(per.index, key=R.chrom_key)))
    R.save_pkl(d, out)
    R.write_table(d, out.replace(".pkl", ".csv.gz"), float_format="%.5g")
    R.save_json(sig, sig_path)
    print("Saved {}".format(out))


if __name__ == "__main__":
    main()
