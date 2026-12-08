#!/usr/bin/env python3
"""
rk_cohort.py -- the "difficult test set" and its pre-treatment features.

Cohort (every rule uses untreated data only):
  1. every MA0139.1 hit (relative score >= 0.80) on chr1-22, X, >= 5 kb from a chromosome end;
  2. not within 200 bp of an ENCODE blacklist region;
  3. unbound: no untreated CTCF peak within 200 bp of the motif centre, in any untreated replicate of the
     experiment or in any other untreated peak set of the same cell type (ENCODE);
  4. mappable (proxy): some untreated ChIP background within +/- 500 bp;
  5. not a sub-threshold binder: untreated ChIP signal (+/- 100 bp) below the 99th percentile of the motifs
     left after 1-4;
  6. adequate methylation: >= 5 measured CpGs (>= 3 reads) within +/- 1 kb, and the motif CpG measured if the
     motif has one.
Outcome (treated replicates): gained = treated peak within 200 bp in >= 1 replicate, pooled
log2[(treated + 0.1)/(untreated + 0.1)] >= 1 and per-replicate log2 >= 0.58 in every treated replicate;
silent = no treated peak and pooled log2 < 0.58; everything else ambiguous (left out of the binary analyses,
kept in the continuous ones). Uncertainty: replicate variance on the log scale, moderated towards the
variance of sites with similar signal (4 prior degrees of freedom) -> SE and z of the gain.
"""
import warnings

import numpy as np
import pandas as pd

import rk_common as R
import rk_genome as RG
import rk_meth as RM
import rk_signal as RS
import rk_solver as RV

NB = len(R.BANDS)
EDGES = np.array([b[0] for b in R.BANDS] + [R.BANDS[-1][1]])


# ---------------------------------------------------------------------------
# Pass 1: peaks and signals for every motif hit
# ---------------------------------------------------------------------------
def pass1_chrom(args):
    chrom, hits, ctx = args
    out = hits[["chrom", "motif_start", "motif_center", "motif_strand", "rel", "n_cpg_motif_seq",
                "motif_cpg_k"]].copy().reset_index(drop=True)
    c = out.motif_center.to_numpy(np.int64)
    bl = ctx.get("blacklist")
    if bl:
        out["blacklist"] = RS.PeakSet([bl]).overlaps(chrom, c - R.SILENT_DIST, c + R.SILENT_DIST + 1)
    else:
        out["blacklist"] = False
    out["d_ctrl_peak"] = RS.PeakSet([r["bed"] for r in ctx["ctrl"]]).dist(chrom, c)
    out["d_ref_peak"] = RS.PeakSet(ctx.get("ref_peaks", [])).dist(chrom, c) if ctx.get("ref_peaks") else 10 ** 9
    for j, r in enumerate(ctx["trt"]):
        out["trt_peak_r{}".format(j + 1)] = RS.PeakSet([r["bed"]]).dist(chrom, c) <= R.SILENT_DIST
    keep = ~out.blacklist.to_numpy()
    idx = np.flatnonzero(keep)
    cc = c[idx]
    for name, recs in (("ctrl", ctx["ctrl"]), ("trt", ctx["trt"])):
        for j, r in enumerate(recs):
            v = np.full(len(out), np.nan)
            v[idx] = RS.bw_window_means(r["bw"], chrom, cc, R.OCC_HALF)
            out["{}_rpm_r{}".format(name, j + 1)] = v
            if name == "ctrl":
                v5 = np.full(len(out), np.nan)
                v5[idx] = RS.bw_window_means(r["bw"], chrom, cc, R.MAP_HALF)
                out["ctrl_rpm500_r{}".format(j + 1)] = v5
    for w, col in ((R.OCC_HALF, "access"), (R.MAP_HALF, "access500")):
        acc = []
        for p in ctx.get("access", []):
            v = np.full(len(out), np.nan)
            v[idx] = RS.bw_window_means(p, chrom, cc, w)
            acc.append(v)
        if acc:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)     # all-NaN rows (blacklisted sites)
                out[col] = np.nanmean(np.vstack(acc), axis=0)
        else:
            out[col] = np.nan
    return out


# ---------------------------------------------------------------------------
# Pass 2: methylation and sequence features for the candidates
# ---------------------------------------------------------------------------
def site_meth_features(store_pos, store_m, store_cov, has_cov, cpg, chrom_seq_fetch, row, L):
    c, ms, st = int(row["motif_center"]), int(row["motif_start"]), row["motif_strand"]
    a, b = c - R.HALF_WIN, c + R.HALF_WIN
    i0, i1 = np.searchsorted(store_pos, a), np.searchsorted(store_pos, b, side="right")
    p, mm, cv = store_pos[i0:i1], store_m[i0:i1].astype(float), store_cov[i0:i1].astype(float)
    if has_cov:
        ok = cv >= R.MIN_COV
        p, mm, cv = p[ok], mm[ok], cv[ok]
    rec = {}
    side, bi = RV.band_index(p, ms, st, L)
    mot = side == -1
    rec["n_motif_meas"] = int(mot.sum())
    rec["motif_meth_mean"] = float(mm[mot].mean()) if mot.any() else np.nan
    rec["motif_meth_max"] = float(mm[mot].max()) if mot.any() else np.nan
    rec["cov_motif"] = float(cv[mot].mean()) if (mot.any() and has_cov) else np.nan
    k = np.where(st == "+", p - ms + 1, L - (p + 1 - ms))
    for kk in (5, 15):
        sel = mot & (k == kk)
        rec["k{}".format(kk)] = float(mm[sel].mean()) if sel.any() else np.nan
    flank = (side >= 0) & (bi >= 0)
    code = side[flank] * NB + bi[flank]
    sums = np.bincount(code, weights=mm[flank], minlength=2 * NB)
    cnts = np.bincount(code, minlength=2 * NB)
    # sequence CpGs in the same bands
    j0, j1 = np.searchsorted(cpg, a), np.searchsorted(cpg, b, side="right")
    q = cpg[j0:j1]
    sq, bq = RV.band_index(q, ms, st, L)
    fq = (sq >= 0) & (bq >= 0)
    cq = np.bincount(sq[fq] * NB + bq[fq], minlength=2 * NB)
    for si, s in enumerate(R.SIDES):
        for bj, (lo, hi) in enumerate(R.BANDS):
            t = si * NB + bj
            nm = R.band_name(s, lo, hi)
            rec["meth_" + nm] = float(sums[t] / cnts[t]) if cnts[t] else np.nan
            rec["nseq_" + nm] = int(cq[t])
            rec["fmeas_" + nm] = float(cnts[t] / cq[t]) if cq[t] else np.nan
    d = np.abs(p - c)
    for w, nm in ((100, "100"), (1000, "1kb")):
        sel = d <= w
        rec["avg_meth_" + nm] = float(mm[sel].mean()) if sel.any() else np.nan
    sel = d <= 1000
    rec["n_meas_1kb"] = int(sel.sum())
    rec["cov_1kb"] = float(np.median(cv[sel])) if (sel.any() and has_cov) else np.nan
    dq = np.abs(q - c)
    for w in (100, 500, 1000):
        rec["cpg_{}".format(w)] = int(np.sum(dq <= w))
    rec["n_seq_1kb"] = rec["cpg_1000"]
    rec["frac_meas_1kb"] = rec["n_meas_1kb"] / rec["cpg_1000"] if rec["cpg_1000"] else np.nan
    s = chrom_seq_fetch(c - 500, c + 501)
    arr = np.frombuffer(s.encode("ascii"), np.uint8)
    gc = (arr == ord("G")) | (arr == ord("C"))
    nn = arr != ord("N")
    mid = slice(400, 601)
    rec["gc_100"] = float(gc[mid].sum() / max(1, nn[mid].sum()))
    rec["gc_500"] = float(gc.sum() / max(1, nn.sum()))
    return rec


def pass2_chrom(args):
    chrom, sites, store_dir = args
    store = RM.UnitStore(store_dir)
    tb = RG.open_twobit()
    cpg = RG.cpg_positions(tb, chrom)
    pos, m, cov = store.get(chrom)
    L = RG.pssm_matrix()[0].shape[0]
    fetch = lambda a, b: tb.fetch(chrom, a, b)  # noqa: E731
    rows = [site_meth_features(pos, m, cov, store.has_cov, cpg, fetch, r, L) for r in sites.to_dict("records")]
    f = pd.DataFrame(rows, index=sites.index)
    return pd.concat([sites, f], axis=1)


# ---------------------------------------------------------------------------
# Outcomes
# ---------------------------------------------------------------------------
def label_outcomes(df, n_ctrl, n_trt):
    pc = R.PC_RPM
    C_ = df[["ctrl_rpm_r{}".format(j + 1) for j in range(n_ctrl)]].to_numpy(float)
    T_ = df[["trt_rpm_r{}".format(j + 1) for j in range(n_trt)]].to_numpy(float)
    df["ctrl_rpm"] = C_.mean(axis=1)
    df["trt_rpm"] = T_.mean(axis=1)
    df["gain"] = np.log2((df.trt_rpm + pc) / (df.ctrl_rpm + pc))
    rep = np.log2((T_ + pc) / (df.ctrl_rpm.to_numpy()[:, None] + pc))
    for j in range(n_trt):
        df["gain_r{}".format(j + 1)] = rep[:, j]
    df["gain_rep_min"] = rep.min(axis=1)
    lc, lt = np.log2(C_ + pc), np.log2(T_ + pc)
    ss = (np.var(lc, axis=1, ddof=1) * (n_ctrl - 1) if n_ctrl > 1 else 0) + \
         (np.var(lt, axis=1, ddof=1) * (n_trt - 1) if n_trt > 1 else 0)
    dof = max(0, n_ctrl - 1) + max(0, n_trt - 1)
    A = 0.5 * (lc.mean(axis=1) + lt.mean(axis=1))
    pooled = ss / dof if dof > 0 else np.full(len(df), np.nan)
    if dof > 0 and np.isfinite(pooled).sum() > 100:
        bins = np.unique(np.nanpercentile(A, np.linspace(0, 100, 21)))
        bix = np.clip(np.searchsorted(bins, A, side="right") - 1, 0, len(bins) - 2)
        prior = np.array([np.nanmedian(pooled[bix == b]) if np.any(bix == b) else np.nanmedian(pooled)
                          for b in range(len(bins) - 1)])
        s0 = prior[bix]
        d0 = 4.0
        s2 = (d0 * s0 + dof * pooled) / (d0 + dof)
    else:
        s2 = np.full(len(df), np.nan)
    se = np.sqrt(s2 * (1.0 / n_ctrl + 1.0 / n_trt))
    df["gain_logmean"] = lt.mean(axis=1) - lc.mean(axis=1)
    df["gain_se"] = se
    df["gain_z"] = df.gain_logmean / se
    pk = df[["trt_peak_r{}".format(j + 1) for j in range(n_trt)]].to_numpy(bool)
    df["trt_peak_n"] = pk.sum(axis=1)
    gained = (df.trt_peak_n >= 1) & (df.gain >= R.GAIN_LOG2) & (df.gain_rep_min >= R.GAIN_REP_LOG2)
    silent = (df.trt_peak_n == 0) & (df.gain < R.GAIN_REP_LOG2)
    df["label"] = np.where(gained, "gained", np.where(silent, "silent", "ambiguous"))
    df["y"] = np.where(gained, 1.0, np.where(silent, 0.0, np.nan))
    # sensitivity labels
    strict = (df.trt_peak_n == n_trt) & (df.gain >= R.GAIN_LOG2)
    df["y_strict"] = np.where(strict, 1.0, np.where(silent, 0.0, np.nan))
    lenient = (df.trt_peak_n >= 1) & (df.gain >= R.GAIN_REP_LOG2)
    df["y_lenient"] = np.where(lenient, 1.0, np.where(silent, 0.0, np.nan))
    df["y_z2"] = np.where((df.gain_z >= 2) & (df.gain >= R.GAIN_LOG2), 1.0,
                          np.where(silent, 0.0, np.nan))
    return df


def build(ctx, hits, procs=None, log=print):
    """Returns (cohort DataFrame, attrition dict)."""
    chroms = [c for c in sorted(hits.chrom.unique(), key=R.chrom_key)]
    n_ctrl, n_trt = len(ctx["ctrl"]), len(ctx["trt"])
    t = R.timer()
    with R.pool(procs) as P:
        parts = P.map(pass1_chrom, [(c, hits[hits.chrom == c], ctx) for c in chroms], chunksize=1)
    d = pd.concat(parts, ignore_index=True)
    log("  pass 1 (peaks, ChIP and accessibility signal) for {:,} motifs: {}".format(len(d), t()))
    att = {"motif hits (rel >= {:.2f}, >= 5 kb from chromosome ends)".format(R.MOTIF_THR): int(len(d))}
    m = ~d.blacklist.to_numpy(bool)
    att["outside blacklist (+/- 200 bp)"] = int(m.sum())
    m &= d.d_ctrl_peak.to_numpy() > R.SILENT_DIST
    att["no untreated peak of this experiment within 200 bp"] = int(m.sum())
    m &= np.asarray(d.d_ref_peak) > R.SILENT_DIST
    att["no other untreated peak set within 200 bp"] = int(m.sum())
    c5 = d[["ctrl_rpm500_r{}".format(j + 1) for j in range(n_ctrl)]].to_numpy(float).sum(axis=1)
    m &= c5 > 0
    att["mappable (untreated ChIP background within +/- 500 bp)"] = int(m.sum())
    cr = d[["ctrl_rpm_r{}".format(j + 1) for j in range(n_ctrl)]].to_numpy(float).mean(axis=1)
    thr = float(np.nanquantile(cr[m], R.CTRL_SIGNAL_Q)) if m.any() else np.inf
    m &= cr <= thr
    att["untreated signal <= {:.0f}th percentile ({:.3f} RPM)".format(100 * R.CTRL_SIGNAL_Q, thr)] = int(m.sum())
    cand = d[m].copy()
    t = R.timer()
    with R.pool(procs) as P:
        parts = P.map(pass2_chrom, [(c, cand[cand.chrom == c], ctx["meth"]) for c in chroms
                                    if (cand.chrom == c).any()], chunksize=1)
    cand = pd.concat(parts)
    log("  pass 2 (methylation and sequence features) for {:,} candidates: {}".format(len(cand), t()))
    ok = cand.n_meas_1kb >= R.MIN_MEAS_1KB
    ok &= ~((cand.n_cpg_motif_seq > 0) & (cand.n_motif_meas == 0))
    att["methylation adequate (>= {} CpGs within 1 kb; motif CpG measured)".format(R.MIN_MEAS_1KB)] = int(ok.sum())
    coh = cand[ok].copy().reset_index(drop=True)
    coh["ctrl_rpm500"] = coh[["ctrl_rpm500_r{}".format(j + 1) for j in range(n_ctrl)]].mean(axis=1)
    coh = label_outcomes(coh, n_ctrl, n_trt)
    for col, src in (("ctrl_rpm_pct", "ctrl_rpm"), ("ctrl_rpm500_pct", "ctrl_rpm500"), ("access_pct", "access"),
                     ("access500_pct", "access500"), ("cov_motif_pct", "cov_motif"), ("cov_1kb_pct", "cov_1kb")):
        coh[col] = R.pct_rank(coh[src])
    coh["key"] = coh.chrom + ":" + coh.motif_center.astype(str)
    coh["motif_rel"] = coh["rel"]
    coh["high_motif_meth"] = coh.motif_meth_mean >= R.HIGH_MOTIF_METH
    att["_ctrl_signal_threshold_rpm"] = thr
    return coh, att


def outcome_table(coh):
    rows = []
    for lab, sub in (("all", coh), ("motif with CpG", coh[coh.n_cpg_motif_seq > 0]),
                     ("CpG-free motif", coh[coh.n_cpg_motif_seq == 0]),
                     ("highly methylated motif (>= {:.1f})".format(R.HIGH_MOTIF_METH), coh[coh.high_motif_meth])):
        vc = sub.label.value_counts()
        g, s, a = int(vc.get("gained", 0)), int(vc.get("silent", 0)), int(vc.get("ambiguous", 0))
        rows.append({"set": lab, "sites": len(sub), "gained": g, "silent": s, "ambiguous": a,
                     "prevalence": g / max(1, g + s), "strict gained": int((sub.y_strict == 1).sum()),
                     "lenient gained": int((sub.y_lenient == 1).sum()), "z>=2 gained": int((sub.y_z2 == 1).sum())})
    return pd.DataFrame(rows)
