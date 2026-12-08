#!/usr/bin/env python3
"""
rk_signal.py -- peak sets (distance of a position to the nearest peak) and
bigWig window means (gaps count as zero, as in step 13's occupancy).
"""
import gzip
import os

import numpy as np

import sk_common as C


class PeakSet:
    """Union of BED/narrowPeak intervals (first three columns), merged per chromosome."""

    def __init__(self, paths, label=""):
        self.label = label
        self.paths = [p for p in paths if p]
        raw = {}
        n = 0
        for p in self.paths:
            op = gzip.open if p.endswith(".gz") else open
            with op(p, "rt") as f:
                for line in f:
                    if not line.strip() or line.startswith(("track", "browser", "#")):
                        continue
                    a = line.split("\t")
                    if len(a) < 3 or a[0] not in C.CHROM_ORDER:
                        continue
                    try:
                        s, e = int(a[1]), int(a[2])
                    except ValueError:
                        continue
                    raw.setdefault(a[0], []).append((s, e))
                    n += 1
        self.n_raw = n
        self.iv = {}
        for chrom, lst in raw.items():
            arr = np.array(sorted(lst), dtype=np.int64)
            st, en = [arr[0, 0]], [arr[0, 1]]
            for s, e in arr[1:]:
                if s <= en[-1]:
                    en[-1] = max(en[-1], e)
                else:
                    st.append(s)
                    en.append(e)
            self.iv[chrom] = (np.array(st), np.array(en))

    def dist(self, chrom, pos):
        """Distance (bp) from each position to the nearest interval; 0 inside; 1e9 if none on the chromosome."""
        pos = np.asarray(pos, np.int64)
        if chrom not in self.iv:
            return np.full(len(pos), 10 ** 9, np.int64)
        st, en = self.iv[chrom]
        i = np.searchsorted(st, pos, side="right") - 1          # last interval starting at or before pos
        d = np.full(len(pos), 10 ** 9, np.int64)
        ok = i >= 0
        inside = ok & (pos < en[np.clip(i, 0, None)])
        d[inside] = 0
        left = ok & ~inside
        d[left] = pos[left] - (en[i[left]] - 1)
        j = i + 1
        okr = j < len(st)
        dr = np.full(len(pos), 10 ** 9, np.int64)
        dr[okr] = st[j[okr]] - pos[okr]
        return np.minimum(d, dr)

    def overlaps(self, chrom, a, b):
        """True where [a, b) overlaps any interval."""
        a, b = np.asarray(a, np.int64), np.asarray(b, np.int64)
        if chrom not in self.iv:
            return np.zeros(len(a), bool)
        st, en = self.iv[chrom]
        i = np.searchsorted(st, b, side="left") - 1             # last interval starting before b
        ok = i >= 0
        out = np.zeros(len(a), bool)
        out[ok] = en[i[ok]] > a[ok]
        return out


def bw_window_means(path, chrom, centres, half):
    """Mean signal over [c - half, c + half] per centre, gaps = 0 (mean over covered bases x covered fraction)."""
    import pyBigWig
    bw = pyBigWig.open(path)
    lens = bw.chroms()
    out = np.zeros(len(centres))
    if chrom not in lens:
        bw.close()
        return np.full(len(centres), np.nan)
    L = lens[chrom]
    for k, c in enumerate(np.asarray(centres, np.int64)):
        a, b = max(0, int(c) - half), min(L, int(c) + half + 1)
        if b <= a:
            out[k] = np.nan
            continue
        try:
            mu = bw.stats(chrom, a, b, type="mean", exact=True)[0]
            cv = bw.stats(chrom, a, b, type="coverage", exact=True)[0]
        except RuntimeError:
            mu, cv = None, None
        out[k] = 0.0 if (mu is None or cv is None) else float(mu) * float(cv)
    bw.close()
    return out


def bw_chroms(path):
    import pyBigWig
    bw = pyBigWig.open(path)
    c = bw.chroms()
    bw.close()
    return c


def exists_all(paths):
    return all(p and os.path.exists(p) for p in paths)
