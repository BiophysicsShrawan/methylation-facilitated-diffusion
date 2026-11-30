#!/usr/bin/env python3
"""
ctcf_anchored_panel.py -- weakness 9 of the pre-submission assessment.

The manuscript's CTCF test reused a panel not designed for CTCF: only 5 of 53
loci carry a motif. This script samples real CTCF sites directly.

  1. Union of ENCODE CTCF IDR peaks (the two files already used:
     K562_CTCF_chip_peaks.bed.gz, GM12878_CTCF_chip_peaks.bed.gz).
     Occupancy per line = max signalValue of that line's peaks overlapping
     summit +/- 100 bp (0 if none). Classes by log2((K+1)/(G+1)):
       K562-up >= 1, GM12878-up <= -1, shared |x| < 0.3 with both > 0.
  2. Motif: JASPAR MA0139.1 scanned in summit +/- 50 bp (reference sequence
     from the UCSC REST API, cached), best hit >= 0.80 x max score, and the
     hit must contain a CpG. Methylation at the motif = mean of measured
     CpGs inside the hit +/- 2 bp, each cell line.
  3. DATA-ONLY POSITIVE CONTROL (no model): Spearman(delta motif methylation,
     delta log2 occupancy) across all scanned motif-CpG peaks. Literature
     (Wang et al. 2012 Genome Res) predicts NEGATIVE. If this fails, the
     CTCF data handling is suspect, as with accessibility.
  4. MODEL TEST: N peaks per class (default 30/30/20) with a motif CpG,
     10-kb windows centred on the motif, simulated in both lines with the
     published landscape and parameters. Two readouts per trajectory:
       window dwell (as in the paper) and LOCAL OCCUPANCY = fraction of all
       simulated time spent bound within +/- 50 bp of the motif centre --
       the quantity a ChIP signal is closest to.
     Test: Spearman(delta local occupancy, delta log2 ChIP) -- the model
     predicts POSITIVE (methylated motif -> repelled -> less occupancy, and
     CTCF loses occupancy at methylated sites).

Usage
  pip install biopython --break-system-packages
  python3 ctcf_anchored_panel.py                   # scan + positive control + simulate
  python3 ctcf_anchored_panel.py --no-simulate     # scan + positive control only (~20 min)
  python3 ctcf_anchored_panel.py --n-up 30 --n-shared 20 --max-scan 6000
Motif call: best hit's min-max relative score (score-min)/(max-min) >= 0.80,
the usual definition (an earlier version used score/max, which is far stricter).
Needs network: api.genome.ucsc.edu, jaspar.elixir.no
Outputs: ctcf_anchored_scan.csv, ctcf_anchored_sim.csv, ctcf_anchored_summary.json
Resumable: scan results and simulated loci are cached on disk.
"""
import os
import json
import time
import argparse

import numpy as np
import pandas as pd
from scipy import stats

import myc_facilitated_diffusion as m
import multi_locus_methylation_kinetics as mlk
import validate_ctcf_chip as vcc
import revision_common as rc

SEED = 20261103
HALF_WIN = 5000
SCAN_FLANK = 50
OCC_FLANK = 50
MOTIF_THR = 0.80
SEQ_CACHE = "ctcf_seq_cache.json"


def union_peaks():
    k = vcc.load_narrowpeak(vcc.K562_PEAKS_FILE)
    g = vcc.load_narrowpeak(vcc.GM12878_PEAKS_FILE)
    k = k[k.chrom.isin(rc.MAIN_CHROMS)].copy()
    g = g[g.chrom.isin(rc.MAIN_CHROMS)].copy()
    for df in (k, g):
        df["summit"] = df.start + df.peak.clip(lower=0)
    allp = pd.concat([k[["chrom", "summit"]], g[["chrom", "summit"]]]).sort_values(["chrom", "summit"])
    # merge summits within 100 bp
    merged = []
    for chrom, sub in allp.groupby("chrom"):
        last = -10 ** 9
        for s in sub.summit.to_numpy():
            if s - last > 100:
                merged.append((chrom, int(s)))
                last = s
    u = pd.DataFrame(merged, columns=["chrom", "summit"])

    def occ(peaks, chrom, s):
        sub = peaks[(peaks.chrom == chrom) & (peaks.end > s - 100) & (peaks.start < s + 100)]
        return float(sub.signalValue.max()) if len(sub) else 0.0

    idx_k = {c: grp for c, grp in k.groupby("chrom")}
    idx_g = {c: grp for c, grp in g.groupby("chrom")}
    u["occ_K562"] = [occ(idx_k.get(c, k.iloc[:0]), c, s) for c, s in zip(u.chrom, u.summit)]
    u["occ_GM12878"] = [occ(idx_g.get(c, g.iloc[:0]), c, s) for c, s in zip(u.chrom, u.summit)]
    u["log2_ratio"] = np.log2((u.occ_K562 + 1) / (u.occ_GM12878 + 1))
    u["cls"] = np.where(u.log2_ratio >= 1, "K562_up",
                np.where(u.log2_ratio <= -1, "GM12878_up",
                np.where((u.log2_ratio.abs() < 0.3) & (u.occ_K562 > 0) & (u.occ_GM12878 > 0),
                         "shared", "other")))
    return u


def load_seq_cache():
    if os.path.exists(SEQ_CACHE):
        with open(SEQ_CACHE) as f:
            return json.load(f)
    return {}


def best_hit(pssm, seq):
    from Bio.Seq import Seq
    s = Seq(seq.replace("N", "A"))
    L = pssm.length
    best = (-1e9, None, None)
    for strand, sseq in (("+", s), ("-", s.reverse_complement())):
        sc = np.atleast_1d(pssm.calculate(sseq))
        j = int(np.nanargmax(sc))
        if sc[j] > best[0]:
            start_fwd = j if strand == "+" else len(seq) - L - j
            best = (float(sc[j]), strand, start_fwd)
    return best


def scan(u, pssm, max_scan, rng):
    cache = load_seq_cache()
    cand = u[u.cls != "other"].sample(frac=1.0, random_state=SEED)
    # stratify: interleave classes so a capped scan still covers all three
    order = pd.concat([grp.head(max_scan // 3) for _, grp in cand.groupby("cls")]).sample(
        frac=1.0, random_state=SEED)
    rows = []
    L = pssm.length
    t0 = time.time()
    for i, r in enumerate(order.itertuples()):
        a, b = r.summit - SCAN_FLANK, r.summit + SCAN_FLANK + 1
        key = "{}:{}-{}".format(r.chrom, a, b)
        if key not in cache:
            try:
                cache[key] = vcc.fetch_locus_sequence(r.chrom, a, b)
            except Exception as e:
                print("  seq fetch failed {}: {}".format(key, e))
                continue
            if i % 50 == 0:
                with open(SEQ_CACHE, "w") as f:
                    json.dump(cache, f)
        seq = cache[key]
        score, strand, off = best_hit(pssm, seq)
        rel = (score - pssm.min) / (pssm.max - pssm.min)   # standard min-max relative score
        has = rel >= MOTIF_THR
        mseq = seq[off:off + L] if has else ""
        rec = {"chrom": r.chrom, "summit": r.summit, "cls": r.cls, "occ_K562": r.occ_K562,
               "occ_GM12878": r.occ_GM12878, "log2_ratio": r.log2_ratio,
               "motif_score_rel": rel, "has_motif": bool(has),
               "motif_has_cpg": bool(has and "CG" in mseq)}
        if has:
            ms, me = a + off - 2, a + off + L + 2
            rec["motif_start"], rec["motif_center"] = a + off, a + off + L // 2
            for cell, fp in rc.CELL_FILES.items():
                pos, meth = rc.cpg_in_window(fp, r.chrom, ms, me)
                rec["motif_meth_" + cell] = float(meth.mean()) if len(meth) else np.nan
                rec["motif_ncpg_" + cell] = int(len(meth))
        rows.append(rec)
        if (i + 1) % 200 == 0:
            print("  scanned {}/{} ({:.0f}s)".format(i + 1, len(order), time.time() - t0))
    with open(SEQ_CACHE, "w") as f:
        json.dump(cache, f)
    d = pd.DataFrame(rows)
    d.to_csv("ctcf_anchored_scan.csv", index=False)
    return d


def simulate(sel):
    out_csv = "ctcf_anchored_sim.csv"
    done = set(pd.read_csv(out_csv)["site"]) if os.path.exists(out_csv) else set()
    for k, r in enumerate(sel.itertuples()):
        site = "{}:{}".format(r.chrom, int(r.motif_center))
        if site in done:
            continue
        s, e = int(r.motif_center) - HALF_WIN, int(r.motif_center) + HALF_WIN
        rec = {"site": site, "cls": r.cls, "log2_ratio": r.log2_ratio,
               "motif_meth_diff": r.motif_meth_K562 - r.motif_meth_GM12878}
        try:
            for cell, fp in rc.CELL_FILES.items():
                raw = rc.raw_df(fp, r.chrom, s, e)
                land = m.build_dense_landscape(raw, s, e)
                rec["win_meth_" + cell] = float(land.smooth_meth.mean())
                res = rc.run_ensemble(land, base_seed=mlk.stable_seed(site, cell))
                fb, dw = m.per_worker_stats(res, m.DT_S)
                loc = [float(np.mean((rr["state"] == 1.0) &
                                     (np.abs(rr["x"] - r.motif_center) <= OCC_FLANK))) for rr in res]
                rec["dwell_" + cell] = float(dw.mean())
                rec["local_occ_" + cell] = float(np.mean(loc))
                rec["local_occ_sem_" + cell] = float(np.std(loc, ddof=1) / np.sqrt(len(loc)))
                del res
        except ValueError as ex:
            print("  skip {}: {}".format(site, ex))
            continue
        rec["dwell_diff"] = rec["dwell_K562"] - rec["dwell_GM12878"]
        rec["local_occ_diff"] = rec["local_occ_K562"] - rec["local_occ_GM12878"]
        pd.DataFrame([rec]).to_csv(out_csv, mode="a", header=not os.path.exists(out_csv), index=False)
        print("  [{}/{}] {} {} done".format(k + 1, len(sel), site, r.cls))
    allsim = pd.read_csv(out_csv)
    wanted = {"{}:{}".format(r.chrom, int(r.motif_center)) for r in sel.itertuples()}
    return allsim[allsim.site.isin(wanted)]          # only this run's selection


def sp(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 8:
        return {"n": int(ok.sum()), "rho": None, "p": None}
    r, p = stats.spearmanr(x[ok], y[ok])
    return {"n": int(ok.sum()), "rho": float(r), "p": float(p)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-simulate", action="store_true")
    ap.add_argument("--n-up", type=int, default=30)
    ap.add_argument("--n-shared", type=int, default=20)
    ap.add_argument("--max-scan", type=int, default=6000)
    a = ap.parse_args()
    rng = np.random.default_rng(SEED)

    if os.path.exists("ctcf_anchored_scan.csv"):
        d = pd.read_csv("ctcf_anchored_scan.csv")
        print("Loaded existing scan ({} sites). Delete ctcf_anchored_scan.csv to rescan.".format(len(d)))
    else:
        print("Building union CTCF peak set...")
        u = union_peaks()
        print("  {} union sites; classes: {}".format(len(u), u.cls.value_counts().to_dict()))
        pssm = vcc.fetch_ctcf_pwm()
        d = scan(u, pssm, a.max_scan, rng)

    for col in ["motif_meth_K562", "motif_meth_GM12878"]:
        if col not in d:
            d[col] = np.nan
    cov = d.motif_meth_K562.notna() & d.motif_meth_GM12878.notna()
    diag = pd.DataFrame({"scanned": d.groupby("cls").size(),
                         "motif": d[d.has_motif].groupby("cls").size(),
                         "motif_with_CpG": d[d.motif_has_cpg].groupby("cls").size(),
                         "CpG_covered_both": d[d.motif_has_cpg & cov].groupby("cls").size()}).fillna(0).astype(int)
    print("\nSCAN DIAGNOSTICS by class\n" + diag.to_string())
    mc = d[d.motif_has_cpg & cov].copy()
    mc["d_meth"] = mc.motif_meth_K562 - mc.motif_meth_GM12878
    summary = {"n_scanned": int(len(d)), "n_motif": int(d.has_motif.sum()),
               "n_motif_cpg_covered": int(len(mc)),
               "class_counts_motif_cpg": mc.cls.value_counts().to_dict(),
               "scan_diagnostics": diag.to_dict()}
    summary["positive_control_all"] = sp(mc.d_meth.to_numpy(), mc.log2_ratio.to_numpy())
    big = mc[mc.d_meth.abs() >= 0.2]
    summary["positive_control_absdmeth_ge_0.2"] = sp(big.d_meth.to_numpy(), big.log2_ratio.to_numpy())
    print("\nDATA-ONLY POSITIVE CONTROL (expect negative): rho={} (n={}); |dmeth|>=0.2: rho={} (n={})".format(
        summary["positive_control_all"]["rho"], summary["positive_control_all"]["n"],
        summary["positive_control_absdmeth_ge_0.2"]["rho"], summary["positive_control_absdmeth_ge_0.2"]["n"]))

    if not a.no_simulate:
        parts = []
        for cls, n in [("K562_up", a.n_up), ("GM12878_up", a.n_up), ("shared", a.n_shared)]:
            pool = mc[mc.cls == cls]
            parts.append(pool.sample(n=min(n, len(pool)), random_state=SEED))
        sel = pd.concat(parts)
        print("\nSimulating {} CTCF-anchored windows ({}).".format(len(sel), sel.cls.value_counts().to_dict()))
        s = simulate(sel)
        summary["model_local_occ_vs_chip (expect +)"] = sp(s.local_occ_diff.to_numpy(), s.log2_ratio.to_numpy())
        summary["model_window_dwell_vs_chip"] = sp(s.dwell_diff.to_numpy(), s.log2_ratio.to_numpy())
        summary["motif_meth_vs_chip_on_simulated_set (expect -)"] = sp(s.motif_meth_diff.to_numpy(),
                                                                         s.log2_ratio.to_numpy())
        summary["model_local_occ_vs_motif_meth (expect -)"] = sp(s.local_occ_diff.to_numpy(),
                                                                   s.motif_meth_diff.to_numpy())
        for k, v in summary.items():
            if k.startswith("model") or k.startswith("motif_meth"):
                print("  {:48s} rho={} p={} n={}".format(k, v["rho"], v["p"], v["n"]))
    with open("ctcf_anchored_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print("Saved ctcf_anchored_scan.csv, ctcf_anchored_sim.csv, ctcf_anchored_summary.json")


if __name__ == "__main__":
    main()
