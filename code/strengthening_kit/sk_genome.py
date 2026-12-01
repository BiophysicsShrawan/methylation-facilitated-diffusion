#!/usr/bin/env python3
"""
sk_genome.py -- reference sequence (2bit reader), JASPAR motifs, ChIP-seq
peak union and the motif scan, all written to reproduce
ctcf_anchored_panel.py exactly when given the published inputs.
"""
import json
import os
import struct
import time

import numpy as np
import pandas as pd

import sk_common as C


# ---------------------------------------------------------------------------
# 2bit reader (UCSC .2bit format; pure Python + numpy, no extra package)
# ---------------------------------------------------------------------------
class TwoBit:
    _LUT = np.frombuffer(b"TCAG", dtype=np.uint8)

    def __init__(self, path):
        self.path = path
        self.f = open(path, "rb")
        head = self.f.read(16)
        sig = struct.unpack("<I", head[:4])[0]
        if sig == 0x1A412743:
            self.e = "<"
        elif sig == 0x4327411A:
            self.e = ">"
        else:
            raise ValueError("{} is not a 2bit file".format(path))
        _, version, count, _ = struct.unpack(self.e + "IIII", head)
        off_fmt, off_len = (self.e + "Q", 8) if version == 1 else (self.e + "I", 4)
        self.index = {}
        for _ in range(count):
            n = self.f.read(1)[0]
            name = self.f.read(n).decode("ascii")
            off = struct.unpack(off_fmt, self.f.read(off_len))[0]
            self.index[name] = off
        self._rec = {}

    def _record(self, name):
        if name in self._rec:
            return self._rec[name]
        if name not in self.index:
            raise KeyError("{} not in {}".format(name, self.path))
        f, e = self.f, self.e
        f.seek(self.index[name])
        size, nblk = struct.unpack(e + "II", f.read(8))
        nst = np.frombuffer(f.read(4 * nblk), dtype=e + "u4").astype(np.int64)
        nsz = np.frombuffer(f.read(4 * nblk), dtype=e + "u4").astype(np.int64)
        mblk = struct.unpack(e + "I", f.read(4))[0]
        f.seek(8 * mblk + 4, 1)                 # mask starts + sizes, reserved word
        rec = {"size": int(size), "nst": nst, "nen": nst + nsz, "dna": f.tell()}
        self._rec[name] = rec
        return rec

    def length(self, name):
        return self._record(name)["size"]

    def fetch(self, name, start, end):
        """Upper-case sequence of [start, end), 0-based half-open (UCSC convention)."""
        rec = self._record(name)
        start, end = max(0, int(start)), min(int(end), rec["size"])
        if end <= start:
            return ""
        b0, b1 = start // 4, (end + 3) // 4
        self.f.seek(rec["dna"] + b0)
        raw = np.frombuffer(self.f.read(b1 - b0), dtype=np.uint8)
        codes = np.empty((len(raw), 4), dtype=np.uint8)
        codes[:, 0] = raw >> 6
        codes[:, 1] = (raw >> 4) & 3
        codes[:, 2] = (raw >> 2) & 3
        codes[:, 3] = raw & 3
        seq = self._LUT[codes.ravel()][start - 4 * b0:end - 4 * b0].copy()
        nst, nen = rec["nst"], rec["nen"]
        if len(nst):
            i0 = max(0, np.searchsorted(nen, start, side="right"))
            for k in range(i0, len(nst)):
                if nst[k] >= end:
                    break
                a, b = max(nst[k], start), min(nen[k], end)
                if b > a:
                    seq[a - start:b - start] = ord("N")
        return seq.tobytes().decode("ascii")


def find_twobit():
    for p in [C.data("hg38.2bit"), "hg38.2bit"]:
        if os.path.exists(p):
            return p
    return None


class SeqProvider:
    """hg38 sequence: local 2bit if present, else the published scan's UCSC
    cache, else the UCSC REST API (slow, cached)."""

    def __init__(self, allow_ucsc=True, quiet=False):
        p = find_twobit()
        self.tb = TwoBit(p) if p else None
        self.pub_cache = C.load_json("ctcf_seq_cache.json", {}) or {}
        self.ucsc_cache_path = C.data("seq_cache_ucsc.json")
        self.ucsc_cache = C.load_json(self.ucsc_cache_path, {}) or {}
        self.allow_ucsc = allow_ucsc
        self.n_ucsc = 0
        if not quiet:
            print("  sequence source: {}".format("2bit ({})".format(p) if p else
                                                 "UCSC REST API (slow; run 02_fetch_data.py --only genome for hg38.2bit)"))

    def get(self, chrom, a, b):
        if self.tb is not None:
            return self.tb.fetch(chrom, a, b)
        key = "{}:{}-{}".format(chrom, a, b)
        if key in self.pub_cache:
            return self.pub_cache[key]
        if key in self.ucsc_cache:
            return self.ucsc_cache[key]
        if not self.allow_ucsc:
            raise RuntimeError("no hg38.2bit and UCSC disabled")
        url = "https://api.genome.ucsc.edu/getData/sequence?genome=hg38;chrom={};start={};end={}".format(chrom, a, b)
        seq = C.get_json(url, timeout=30)["dna"].upper()
        self.ucsc_cache[key] = seq
        self.n_ucsc += 1
        if self.n_ucsc % 50 == 0:
            self.flush()
        time.sleep(0.25)
        return seq

    def flush(self):
        if self.n_ucsc:
            C.save_json(self.ucsc_cache, self.ucsc_cache_path)

    def check_against_published_cache(self, n_max=2000):
        """2bit must return exactly what the published scan fetched from UCSC."""
        if self.tb is None or not self.pub_cache:
            return None
        keys = list(self.pub_cache.keys())[:n_max]
        bad = 0
        for k in keys:
            chrom, rng = k.split(":")
            a, b = (int(v) for v in rng.split("-"))
            if self.tb.fetch(chrom, a, b) != self.pub_cache[k].upper():
                bad += 1
        return {"checked": len(keys), "mismatched": bad}


# ---------------------------------------------------------------------------
# JASPAR PSSM (same construction as validate_ctcf_chip.fetch_ctcf_pwm)
# ---------------------------------------------------------------------------
def load_pfm(matrix_id):
    cache = C.data("jaspar_{}.json".format(matrix_id))
    if os.path.exists(cache):
        return C.load_json(cache)
    last = None
    for tmpl in C.JASPAR_URLS:
        try:
            d = C.get_json(tmpl.format(matrix_id), timeout=30)
            C.save_json(d, cache)
            return d
        except Exception as e:  # try the next mirror
            last = e
    raise RuntimeError("could not fetch JASPAR {} ({})".format(matrix_id, last))


def load_pssm(matrix_id):
    from Bio.motifs.matrix import PositionSpecificScoringMatrix
    d = load_pfm(matrix_id)
    pfm = d["pfm"]
    length = len(pfm["A"])
    pseudocount = 0.8
    total = [sum(pfm[b][i] for b in "ACGT") for i in range(length)]
    vals = {b: [] for b in "ACGT"}
    for i in range(length):
        col = total[i] + 4 * pseudocount
        for b in "ACGT":
            vals[b].append(np.log2(((pfm[b][i] + pseudocount) / col) / 0.25))
    pssm = PositionSpecificScoringMatrix("ACGT", vals)
    return pssm, d.get("name", matrix_id), pfm


def consensus(pfm):
    return "".join(max("ACGT", key=lambda b: pfm[b][i]) for i in range(len(pfm["A"])))


def best_hit(pssm, seq):
    """Verbatim from ctcf_anchored_panel.py."""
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


# ---------------------------------------------------------------------------
# Peaks
# ---------------------------------------------------------------------------
NARROWPEAK_COLS = ["chrom", "start", "end", "name", "score", "strand", "signalValue", "pValue", "qValue", "peak"]


def load_narrowpeak(path):
    """Verbatim from validate_ctcf_chip.load_narrowpeak."""
    df = pd.read_csv(path, sep="\t", header=None, compression="infer")
    df = df.iloc[:, :10]
    df.columns = NARROWPEAK_COLS
    df["signalValue"] = pd.to_numeric(df["signalValue"], errors="coerce")
    df = df.dropna(subset=["signalValue"])
    return df.sort_values(["chrom", "start"]).reset_index(drop=True)


def union_peaks(path_a, path_b, cell_a, cell_b):
    """Generalisation of ctcf_anchored_panel.union_peaks (identical logic)."""
    k = load_narrowpeak(path_a)
    g = load_narrowpeak(path_b)
    k = k[k.chrom.isin(C.MAIN_CHROMS)].copy()
    g = g[g.chrom.isin(C.MAIN_CHROMS)].copy()
    for df in (k, g):
        df["summit"] = df.start + df.peak.clip(lower=0)
    allp = pd.concat([k[["chrom", "summit"]], g[["chrom", "summit"]]]).sort_values(["chrom", "summit"])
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
    ca, cb = "occ_" + cell_a, "occ_" + cell_b
    u[ca] = [occ(idx_k.get(c, k.iloc[:0]), c, s) for c, s in zip(u.chrom, u.summit)]
    u[cb] = [occ(idx_g.get(c, g.iloc[:0]), c, s) for c, s in zip(u.chrom, u.summit)]
    u["log2_ratio"] = np.log2((u[ca] + 1) / (u[cb] + 1))
    u["cls"] = np.where(u.log2_ratio >= 1, cell_a + "_up",
                np.where(u.log2_ratio <= -1, cell_b + "_up",
                np.where((u.log2_ratio.abs() < 0.3) & (u[ca] > 0) & (u[cb] > 0), "shared", "other")))
    return u


def scan_sites(u, pssm, seqprov, cell_a, cell_b, max_scan=C.MAX_SCAN, seed=C.SEED_SCAN, label=""):
    """Same site ordering, window and motif call as ctcf_anchored_panel.scan();
    methylation is attached later from the WGBS extracts."""
    cand = u[u.cls != "other"].sample(frac=1.0, random_state=seed)
    order = pd.concat([grp.head(max_scan // 3) for _, grp in cand.groupby("cls")]).sample(
        frac=1.0, random_state=seed)
    L = pssm.length
    rows, t0 = [], time.time()
    ca, cb = "occ_" + cell_a, "occ_" + cell_b
    for i, r in enumerate(order.itertuples()):
        a, b = r.summit - C.SCAN_FLANK, r.summit + C.SCAN_FLANK + 1
        try:
            seq = seqprov.get(r.chrom, a, b)
        except Exception as e:
            print("  seq fetch failed {}:{}-{}: {}".format(r.chrom, a, b, e))
            continue
        score, strand, off = best_hit(pssm, seq)
        rel = (score - pssm.min) / (pssm.max - pssm.min)
        has = rel >= C.MOTIF_THR
        mseq = seq[off:off + L] if has else ""
        rec = {"chrom": r.chrom, "summit": int(r.summit), "cls": r.cls, ca: getattr(r, ca),
               cb: getattr(r, cb), "log2_ratio": r.log2_ratio, "motif_score_rel": rel,
               "has_motif": bool(has), "motif_has_cpg": bool(has and "CG" in mseq)}
        if has:
            rec.update({"motif_start": a + off, "motif_center": a + off + L // 2,
                        "motif_strand": strand, "motif_seq": mseq})
        rows.append(rec)
        if (i + 1) % 1000 == 0:
            print("    {} scanned {}/{} ({:.0f} s)".format(label, i + 1, len(order), time.time() - t0), flush=True)
    seqprov.flush()
    d = pd.DataFrame(rows)
    for c in ["motif_start", "motif_center"]:
        if c in d:
            d[c] = d[c].astype("Int64")
    return d


def scan_diagnostics(d):
    cov_ok = d["has_motif"].astype(bool)
    return {"scanned": int(len(d)), "motif": int(cov_ok.sum()),
            "motif_with_cpg": int(d["motif_has_cpg"].astype(bool).sum()),
            "cpg_free_motif": int((cov_ok & ~d["motif_has_cpg"].astype(bool)).sum()),
            "by_class": d.groupby("cls").size().to_dict()}
