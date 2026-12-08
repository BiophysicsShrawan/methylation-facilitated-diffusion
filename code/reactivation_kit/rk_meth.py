#!/usr/bin/env python3
"""
rk_meth.py -- CpG methylation as one record per reference CpG ("CpG unit",
position = the C on the + strand, 0-based), pooled over strands and over
replicates by read counts:  m = sum(methylated reads) / sum(reads).

Sources:
  encode_bed   ENCODE WGBS bed9+ / bedMethyl (cols: chrom start end name score strand ... coverage percent)
  bismark_cov  Bismark .cov(.gz) (chrom start1 end pct n_meth n_unmeth)
  chipatlas    ChIP-Atlas Bisulfite-seq tracks: <SRX>.methyl.bw (0-1) + <SRX>.cover.bw (reads)
  bigwig       a methylation bigWig only (coverage unknown)
The coordinate convention of every file is checked against hg38 (the share of
records that fall on a reference CpG for shifts -1/0/+1 per strand); the best
shift is applied and reported. Only units at reference CpGs are kept.

A store is a folder with one compressed .npz per chromosome (pos, m, cov) and
meta.json.
"""
import glob
import gzip
import os
import time

import numpy as np
import pandas as pd

import rk_common as R
import rk_genome as RG
import sk_common as C


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------
class UnitStore:
    def __init__(self, d):
        self.d = d
        self.meta = R.load_json(os.path.join(d, "meta.json"), None)
        if self.meta is None or not self.meta.get("complete"):
            raise SystemExit("Methylation store {} is missing or incomplete -- run R03_meth_extract.py".format(d))
        self.has_cov = bool(self.meta.get("has_cov", True))
        self._c, self._v = None, None

    def chroms(self):
        return [os.path.basename(p)[:-4] for p in sorted(glob.glob(os.path.join(self.d, "*.npz")))]

    def get(self, chrom):
        if self._c != chrom:
            p = os.path.join(self.d, chrom + ".npz")
            if not os.path.exists(p):
                self._v = (np.zeros(0, np.int64), np.zeros(0, np.float32), np.zeros(0, np.float32))
            else:
                z = np.load(p)
                self._v = (z["pos"].astype(np.int64), z["m"].astype(np.float32), z["cov"].astype(np.float32))
            self._c = chrom
        return self._v


def store_ok(d):
    m = R.load_json(os.path.join(d, "meta.json"), None)
    return bool(m and m.get("complete"))


def _aggregate(unit, mc, cov):
    if len(unit) == 0:
        return unit.astype(np.int64), mc.astype(np.float64), cov.astype(np.float64)
    u, inv = np.unique(unit, return_inverse=True)
    return u.astype(np.int64), np.bincount(inv, weights=mc), np.bincount(inv, weights=cov)


class _Acc:
    """Per-chromosome accumulator of (unit, methylated reads, reads)."""

    def __init__(self):
        self.parts = {}
        self.agg = {}

    def add(self, chrom, unit, mc, cov):
        self.parts.setdefault(chrom, []).append((unit.astype(np.int64), mc.astype(np.float32), cov.astype(np.float32)))
        if sum(len(p[0]) for p in self.parts[chrom]) > 8_000_000:
            self.compact(chrom)

    def compact(self, chrom):
        parts = self.parts.pop(chrom, [])
        if chrom in self.agg:
            parts.append(self.agg.pop(chrom))
        if not parts:
            return
        u = np.concatenate([p[0] for p in parts])
        a = np.concatenate([np.asarray(p[1], np.float64) for p in parts])
        b = np.concatenate([np.asarray(p[2], np.float64) for p in parts])
        self.agg[chrom] = _aggregate(u, a, b)

    def finish(self):
        for chrom in list(self.parts):
            self.compact(chrom)
        return self.agg


def write_store(outdir, agg, meta, tb):
    """agg: {chrom: (unit, mc, cov)}; keeps reference CpGs only; writes npz + meta."""
    os.makedirs(outdir, exist_ok=True)
    for p in glob.glob(os.path.join(outdir, "*.npz")):
        os.remove(p)
    n_in = n_keep = 0
    covsum = 0.0
    for chrom in sorted(agg, key=C.chrom_key):
        if chrom not in C.MAIN_CHROMS or chrom not in tb.index:
            continue
        u, mc, cov = agg[chrom]
        n_in += len(u)
        cpg = RG.cpg_positions(tb, chrom)
        ok = np.isin(u, cpg) & (cov > 0)
        u, mc, cov = u[ok], mc[ok], cov[ok]
        n_keep += len(u)
        covsum += float(cov.sum())
        m = np.clip(mc / cov, 0, 1)
        np.savez_compressed(os.path.join(outdir, chrom + ".npz"), pos=u.astype(np.int32),
                            m=m.astype(np.float32), cov=cov.astype(np.float32))
    meta = dict(meta)
    meta.update({"units_in": int(n_in), "units_kept_reference_cpg": int(n_keep),
                 "share_off_reference": float(1 - n_keep / max(1, n_in)),
                 "mean_cov": float(covsum / max(1, n_keep)), "complete": True,
                 "written": time.strftime("%Y-%m-%d %H:%M:%S")})
    R.save_json(meta, os.path.join(outdir, "meta.json"))
    print("  store {}: {:,} CpG units at reference CpGs ({:.1%} of records off-reference dropped), "
          "mean reads {:.1f}".format(outdir, n_keep, meta["share_off_reference"], meta["mean_cov"]), flush=True)
    return meta


# ---------------------------------------------------------------------------
# Coordinate convention check
# ---------------------------------------------------------------------------
def _cg_share(tb, chrom, units):
    if len(units) == 0:
        return 0.0
    a, b = int(units.min()) - 2, int(units.max()) + 3
    a = max(0, a)
    c = RG.codes(tb, chrom, a, b)
    i = units - a
    ok = (i >= 0) & (i + 1 < len(c))
    i = i[ok]
    return float(np.mean((c[i] == 1) & (c[i + 1] == 2))) if len(i) else 0.0


def detect_shift(tb, chrom, pos, strand):
    """Best unit = pos + shift for '+' and unit = pos - 1 + shift for '-' (shift in -1, 0, +1)."""
    res = {}
    for st, base in (("+", 0), ("-", -1)):
        sel = pos[strand == st][:20000]
        if len(sel) < 50:
            res[st] = (0, None)
            continue
        shares = {s: _cg_share(tb, chrom, sel + base + s) for s in (-1, 0, 1)}
        best = max(shares, key=shares.get)
        res[st] = (best, shares)
    return res


def _map_to_units(q, cpg):
    """Positions of a cytosine (either strand) -> CpG unit (C on +), or -1 if not at a reference CpG."""
    i = np.searchsorted(cpg, q)
    i1 = np.clip(i, 0, len(cpg) - 1)
    at_c = (i < len(cpg)) & (cpg[i1] == q)
    i0 = np.clip(i - 1, 0, len(cpg) - 1)
    at_g = (i > 0) & (cpg[i0] == q - 1)
    return np.where(at_c, q, np.where(at_g, q - 1, -1))


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------
def _header_rows(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        first = f.readline().split("\t")
    return 1 if (len(first) < 3 or not first[1].strip().isdigit()) else 0


def read_encode_bed(path, acc, tb, chunksize=4_000_000):
    skip = _header_rows(path)
    print("  reading {} ({:.2f} GB) as ENCODE bed9+".format(path, os.path.getsize(path) / 1e9), flush=True)
    reader = pd.read_csv(path, sep="\t", header=None, usecols=[0, 1, 5, 9, 10], skiprows=skip, chunksize=chunksize,
                         dtype={0: str, 5: str}, low_memory=False)
    shift, rows, t0 = None, 0, time.time()
    for chunk in reader:
        chunk.columns = ["chrom", "pos", "strand", "cov", "pct"]
        for c in ("pos", "cov", "pct"):
            chunk[c] = pd.to_numeric(chunk[c], errors="coerce")
        chunk = chunk.dropna(subset=["pos", "cov", "pct"])
        chunk = chunk[chunk.chrom.isin(C.MAIN_CHROMS)]
        rows += len(chunk)
        for chrom, sub in chunk.groupby("chrom", sort=False):
            if chrom not in tb.index:
                continue
            p = sub["pos"].to_numpy(np.int64)
            st = sub["strand"].to_numpy().astype(str)
            if shift is None:
                shift = detect_shift(tb, chrom, p, st)
                print("  coordinate check on {}: '+' shift {} (CpG share {}), '-' shift {} (CpG share {})".format(
                    chrom, shift["+"][0], _fmt_sh(shift["+"][1]), shift["-"][0], _fmt_sh(shift["-"][1])), flush=True)
            unit = np.where(st == "-", p - 1 + shift["-"][0], p + shift["+"][0])
            cov = sub["cov"].to_numpy(float)
            mc = cov * sub["pct"].to_numpy(float) / 100.0
            acc.add(chrom, unit, mc, cov)
        print("    {:,} records, {:.0f} s".format(rows, time.time() - t0), flush=True)
    return {"shift": {k: v[0] for k, v in (shift or {}).items()}}


def _fmt_sh(sh):
    if not sh:
        return "n/a"
    return "/".join("{:.2f}".format(sh[s]) for s in (-1, 0, 1))


def read_bismark_cov(path, acc, tb, chunksize=4_000_000):
    skip = _header_rows(path)
    print("  reading {} as Bismark coverage".format(path), flush=True)
    reader = pd.read_csv(path, sep="\t", header=None, usecols=[0, 1, 4, 5], skiprows=skip, chunksize=chunksize,
                         dtype={0: str}, low_memory=False)
    cpgs, shift_info = {}, None
    for chunk in reader:
        chunk.columns = ["chrom", "start1", "nm", "nu"]
        chunk = chunk[chunk.chrom.isin(C.MAIN_CHROMS)]
        for chrom, sub in chunk.groupby("chrom", sort=False):
            if chrom not in tb.index:
                continue
            if chrom not in cpgs:
                cpgs = {chrom: RG.cpg_positions(tb, chrom)}
            q = sub["start1"].to_numpy(np.int64) - 1
            if shift_info is None:
                shares = {s: float(np.mean(_map_to_units(q[:20000] + s, cpgs[chrom]) >= 0)) for s in (-1, 0, 1)}
                shift_info = max(shares, key=shares.get)
                print("  coordinate check on {}: shift {} (share at a CpG {})".format(chrom, shift_info,
                                                                                    _fmt_sh(shares)))
            u = _map_to_units(q + shift_info, cpgs[chrom])
            ok = u >= 0
            nm, nu = sub["nm"].to_numpy(float)[ok], sub["nu"].to_numpy(float)[ok]
            acc.add(chrom, u[ok], nm, nm + nu)
    return {"shift": shift_info}


def _intervals(bw, chrom, a, b):
    try:
        iv = bw.intervals(chrom, a, b)
    except RuntimeError:
        iv = None
    if not iv:
        return np.zeros(0, np.int64), np.zeros(0)
    arr = np.array(iv, dtype=float)
    s, e, v = arr[:, 0].astype(np.int64), arr[:, 1].astype(np.int64), arr[:, 2]
    span = e - s
    if np.any(span > 1):
        rep = np.repeat(np.arange(len(s)), span)
        off = np.arange(len(rep)) - np.repeat(np.cumsum(span) - span, span)
        return s[rep] + off, v[rep]
    return s, v


def read_bigwig_pair(methyl_bw, cover_bw, acc, tb, step=5_000_000):
    import pyBigWig
    mb = pyBigWig.open(methyl_bw)
    cb = pyBigWig.open(cover_bw) if cover_bw and os.path.exists(cover_bw) else None
    lens = mb.chroms()
    scale, shift, n_pos, n_unit = None, None, 0, 0
    print("  reading {}{}".format(methyl_bw, " + " + cover_bw if cb else " (no coverage track)"), flush=True)
    for chrom in C.MAIN_CHROMS:
        if chrom not in lens or chrom not in tb.index:
            continue
        cpg = RG.cpg_positions(tb, chrom)
        for a in range(0, lens[chrom], step):
            b = min(lens[chrom], a + step)
            q, v = _intervals(mb, chrom, a, b)
            if len(q) == 0:
                continue
            if scale is None:
                scale = 100.0 if np.nanmax(v) > 1.5 else 1.0
                shares = {s: float(np.mean(_map_to_units(q[:20000] + s, cpg) >= 0)) for s in (-1, 0, 1)}
                shift = max(shares, key=shares.get)
                print("  values in 0-{}; coordinate check on {}: shift {} (share at a CpG {})".format(
                    int(scale) if scale > 1 else 1, chrom, shift, _fmt_sh(shares)), flush=True)
            v = v / scale
            if cb is not None:
                qc, vc = _intervals(cb, chrom, a, b)
                j = np.searchsorted(qc, q)
                j1 = np.clip(j, 0, max(0, len(qc) - 1))
                hit = (j < len(qc)) & (qc[j1] == q) if len(qc) else np.zeros(len(q), bool)
                cov = np.where(hit, vc[j1] if len(qc) else 0.0, 0.0)
            else:
                cov = np.ones(len(q))
            u = _map_to_units(q + shift, cpg)
            ok = (u >= 0) & np.isfinite(v) & (cov > 0)
            n_pos += len(q)
            n_unit += int(ok.sum())
            acc.add(chrom, u[ok], v[ok] * cov[ok], cov[ok])
    mb.close()
    if cb is not None:
        cb.close()
    return {"shift": shift, "scale": scale, "positions": n_pos, "at_cpg": n_unit, "has_cov": cb is not None}


def build_store(sources, outdir, label=""):
    """sources: list of dicts {kind, path[, cover]} -> one pooled store."""
    tb = RG.open_twobit()
    acc = _Acc()
    info = []
    has_cov = True
    for s in sources:
        k = s["kind"]
        if k == "encode_bed":
            r = read_encode_bed(s["path"], acc, tb)
        elif k == "bismark_cov":
            r = read_bismark_cov(s["path"], acc, tb)
        elif k in ("chipatlas", "bigwig"):
            r = read_bigwig_pair(s["path"], s.get("cover") if k == "chipatlas" else None, acc, tb)
            has_cov = has_cov and r.get("has_cov", False)
        else:
            raise SystemExit("unknown methylation source kind {}".format(k))
        info.append(dict(s, **r))
    agg = acc.finish()
    return write_store(outdir, agg, {"label": label, "sources": info, "has_cov": has_cov}, tb)


def window(store, chrom, a, b, min_cov=R.MIN_COV):
    """Measured CpG units with a <= pos <= b."""
    pos, m, cov = store.get(chrom)
    i0, i1 = np.searchsorted(pos, a), np.searchsorted(pos, b, side="right")
    p, mm, cv = pos[i0:i1], m[i0:i1], cov[i0:i1]
    if store.has_cov and min_cov > 0:
        ok = cv >= min_cov
        p, mm, cv = p[ok], mm[ok], cv[ok]
    return p, mm, cv


def pool_stores(dirs, outdir, label=""):
    """Merge finished stores by read counts (no re-reading of the source files)."""
    stores = [UnitStore(d) for d in dirs]
    has_cov = all(s.has_cov for s in stores)
    os.makedirs(outdir, exist_ok=True)
    chroms = sorted(set(c for s in stores for c in s.chroms()), key=C.chrom_key)
    n = 0
    covsum = 0.0
    for chrom in chroms:
        us, mcs, cvs = [], [], []
        for s in stores:
            p, m, cv = s.get(chrom)
            w = cv if s.has_cov else np.ones(len(cv), np.float32)
            us.append(p)
            mcs.append(m.astype(np.float64) * w)
            cvs.append(w.astype(np.float64))
        u, mc, cv = _aggregate(np.concatenate(us), np.concatenate(mcs), np.concatenate(cvs))
        n += len(u)
        covsum += float(cv.sum())
        np.savez_compressed(os.path.join(outdir, chrom + ".npz"), pos=u.astype(np.int32),
                            m=np.clip(mc / np.maximum(cv, 1e-12), 0, 1).astype(np.float32), cov=cv.astype(np.float32))
    meta = {"label": label, "pooled_from": dirs, "has_cov": has_cov, "units_kept_reference_cpg": n,
            "mean_cov": covsum / max(1, n), "complete": True, "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    R.save_json(meta, os.path.join(outdir, "meta.json"))
    print("  pooled store {}: {:,} CpG units, mean reads {:.1f}".format(outdir, n, meta["mean_cov"]))
    return meta


def replicate_agreement(d1, d2, min_cov=5, chroms=("chr1", "chr2")):
    from scipy import stats
    s1, s2 = UnitStore(d1), UnitStore(d2)
    out = {}
    for c in chroms:
        p1, m1, c1 = s1.get(c)
        p2, m2, c2 = s2.get(c)
        common, i1, i2 = np.intersect1d(p1, p2, return_indices=True)
        ok = (c1[i1] >= min_cov) & (c2[i2] >= min_cov)
        if ok.sum() > 100:
            out[c] = {"n": int(ok.sum()), "spearman": float(stats.spearmanr(m1[i1][ok], m2[i2][ok])[0]),
                      "mean_abs_diff": float(np.mean(np.abs(m1[i1][ok] - m2[i2][ok])))}
    return out
