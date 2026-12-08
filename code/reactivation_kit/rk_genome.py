#!/usr/bin/env python3
"""
rk_genome.py -- hg38 sequence access (2bit, in chunks), CpG positions and a
genome-wide numpy scan with the published MA0139.1 matrix.

The PSSM is built exactly as sk_genome.load_pssm (JASPAR counts, pseudocount
0.8 per base, log2 against 0.25) and the relative score is (score - min) /
(max - min), as Biopython's pssm.min / pssm.max; R00 checks that the scan
returns the same best hit as the published best_hit() on test sequences.
"""
import numpy as np
import pandas as pd

import rk_common as R
import sk_common as C
import sk_genome as G

LUT = np.full(256, 4, np.uint8)
for _i, _b in enumerate(b"ACGT"):
    LUT[_b] = _i
    LUT[ord(chr(_b).lower())] = _i
COMP = np.array([3, 2, 1, 0, 4], np.uint8)          # A<->T, C<->G, N->N


def open_twobit():
    p = G.find_twobit()
    if p is None:
        raise SystemExit("hg38.2bit not found (sk_data/hg38.2bit). Run R01_fetch_k562.py, or "
                         "strengthening_kit/02_fetch_data.py --only genome.")
    return G.TwoBit(p)


def codes(tb, chrom, a, b):
    s = tb.fetch(chrom, a, b)
    return LUT[np.frombuffer(s.encode("ascii"), np.uint8)]


def iter_chunks(tb, chrom, size=8_000_000, overlap=0):
    n = tb.length(chrom)
    a = 0
    while a < n:
        b = min(n, a + size + overlap)
        yield a, codes(tb, chrom, a, b)
        if b >= n:
            break
        a += size


def cpg_positions(tb, chrom):
    """0-based positions of the C of every CpG on the + strand."""
    out = []
    for a, c in iter_chunks(tb, chrom, overlap=1):
        hit = np.flatnonzero((c[:-1] == 1) & (c[1:] == 2))
        out.append(hit + a)
    if not out:
        return np.zeros(0, np.int64)
    p = np.unique(np.concatenate(out).astype(np.int64))
    return p


# ---------------------------------------------------------------------------
# PSSM
# ---------------------------------------------------------------------------
def pssm_matrix(matrix_id=R.MOTIF_ID):
    d = G.load_pfm(matrix_id)
    pfm = d["pfm"]
    L = len(pfm["A"])
    M = np.zeros((L, 4))
    for j in range(L):
        tot = sum(pfm[b][j] for b in "ACGT")
        for k, b in enumerate("ACGT"):
            M[j, k] = np.log2(((pfm[b][j] + 0.8) / (tot + 3.2)) / 0.25)
    smin, smax = float(M.min(axis=1).sum()), float(M.max(axis=1).sum())
    return M, smin, smax


def score_codes(c, M):
    """Forward-strand log-odds at every start position (windows with N -> -inf)."""
    L = M.shape[0]
    n = len(c) - L + 1
    if n <= 0:
        return np.zeros(0)
    M5 = np.vstack([M.T, np.full((1, L), -1e9)])        # row 4 = N
    s = np.zeros(n)
    for j in range(L):
        s += M5[c[j:j + n], j]
    return s


def rc_matrix(M):
    return M[::-1, ::-1]                                 # reverse positions, complement bases (ACGT -> TGCA)


def best_hit_np(seq, M, smin, smax):
    """Same rule as sk_genome.best_hit (N read as A) on one sequence: (score, strand, start_fwd, rel)."""
    c = LUT[np.frombuffer(seq.encode("ascii"), np.uint8)]
    c = np.where(c == 4, 0, c).astype(np.uint8)
    f = score_codes(c, M)
    r = score_codes(c, rc_matrix(M))
    L = M.shape[0]
    jf, jr = int(np.argmax(f)), int(np.argmax(r[::-1]))
    # Biopython scans the reverse complement left to right: its index j maps to start len - L - j
    best = (f[jf], "+", jf)
    rr = r[::-1]
    if rr[jr] > best[0]:
        best = (rr[jr], "-", len(seq) - L - jr)
    return float(best[0]), best[1], int(best[2]), float((best[0] - smin) / (smax - smin))


def _nms(d, L):
    """Greedy non-maximum suppression: of hits whose 19-bp windows overlap, keep the best (clusters solved locally)."""
    d = d.sort_values("motif_start").reset_index(drop=True)
    s = d.motif_start.to_numpy()
    sc = d.score.to_numpy()
    keep = np.ones(len(d), bool)
    if len(d) < 2:
        return d
    brk = np.flatnonzero(np.diff(s) >= L) + 1
    for a, b in zip(np.r_[0, brk], np.r_[brk, len(d)]):
        if b - a < 2:
            continue
        idx = np.arange(a, b)[np.argsort(-sc[a:b], kind="mergesort")]
        taken = []
        for i in idx:
            if any(abs(s[i] - t) < L for t in taken):
                keep[i] = False
            else:
                taken.append(s[i])
    return d[keep].reset_index(drop=True)


def motif_cpgs(tb, chrom, ms, strand, L):
    """CpG units (C position, + strand) with a cytosine in the motif +/- 2 bp, i.e. p in [ms-3, ms+L+2],
    and the 1-based motif position k of those whose C lies inside the motif (motif orientation)."""
    s = tb.fetch(chrom, ms - 3, ms + L + 4)
    ks, n = [], 0
    for q in range(len(s) - 1):
        if s[q] == "C" and s[q + 1] == "G":
            p = ms - 3 + q
            n += 1
            k1 = p - ms + 1 if strand == "+" else L - (p + 1 - ms)
            if 1 <= k1 <= L:
                ks.append(k1)
    return n, ks


def scan_chrom(args):
    """All hits with relative score >= thr on one chromosome, overlapping hits suppressed (best kept)."""
    chrom, thr, half = args
    tb = open_twobit()
    M, smin, smax = pssm_matrix()
    Mr = rc_matrix(M)
    L = M.shape[0]
    cut = smin + thr * (smax - smin)
    n = tb.length(chrom)
    rows = []
    for a, c in iter_chunks(tb, chrom, size=4_000_000, overlap=L - 1):
        f = score_codes(c, M)
        r = score_codes(c, Mr)
        best = np.maximum(f, r)
        idx = np.flatnonzero(best >= cut)
        for i in idx:
            rows.append((a + int(i), "+" if f[i] >= r[i] else "-", float(best[i])))
    cols = ["chrom", "motif_start", "motif_strand", "score", "rel", "motif_center", "motif_seq", "motif_cpg_k",
            "n_cpg_motif_seq"]
    if not rows:
        return pd.DataFrame(columns=cols)
    d = pd.DataFrame(rows, columns=["motif_start", "motif_strand", "score"]).drop_duplicates("motif_start")
    d = _nms(d, L)
    d.insert(0, "chrom", chrom)
    d["rel"] = (d.score - smin) / (smax - smin)
    d["motif_center"] = d.motif_start + L // 2
    d = d[(d.motif_center - half - 10 >= 0) & (d.motif_center + half + 10 < n)].reset_index(drop=True)
    seqs, kpos, ncg = [], [], []
    for ms, st in zip(d.motif_start.to_numpy(), d.motif_strand.to_numpy()):
        ms = int(ms)
        seqs.append(tb.fetch(chrom, ms, ms + L))
        nn, ks = motif_cpgs(tb, chrom, ms, st, L)
        ncg.append(nn)
        kpos.append(";".join(str(k) for k in ks))
    d["motif_seq"] = seqs
    d["motif_cpg_k"] = kpos
    d["n_cpg_motif_seq"] = ncg
    return d[cols]


def chrom_list(tb):
    return [c for c in C.MAIN_CHROMS if c in tb.index]
