#!/usr/bin/env python3
"""
sk_wgbs.py -- WGBS extraction (with read depth and strand), SNP masks, the
per-site measures of ctcf_scale_followup.py and its correlation profile.
With every CpG kept and no SNP mask, the measures are identical to the
published ones (05_ctcf_robustness.py checks this before anything else).
"""
import gzip
import os
import time

import numpy as np
import pandas as pd
from scipy import stats

import sk_common as C

BIN_SIZE = 100_000
STRAND_CODE = {"+": 1, "-": -1}


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------
def wgbs_files():
    """{cell: {rep: path}} for every WGBS file available locally."""
    files = {}
    for cell, info in C.PUBLISHED_WGBS.items():
        for rep in ("rep1", "rep2"):
            p = C.find_first(info[rep][1])
            if p:
                files.setdefault(cell, {})[rep] = p
    man = C.manifest().get("wgbs", {})
    for cell, recs in man.items():
        for rep, rec in recs.items():
            if os.path.exists(rec.get("path", "")):
                files.setdefault(cell, {}).setdefault(rep, rec["path"])
    return files


# ---------------------------------------------------------------------------
# Intervals and streaming extraction
# ---------------------------------------------------------------------------
def merge_intervals(windows):
    """windows: iterable of (chrom, start, end) -> {chrom: (starts, ends)} merged, inclusive."""
    raw = {}
    for chrom, s, e in windows:
        raw.setdefault(chrom, []).append((int(s), int(e)))
    merged = {}
    for chrom, iv in raw.items():
        iv.sort()
        outl = [list(iv[0])]
        for s, e in iv[1:]:
            if s <= outl[-1][1] + 1:
                outl[-1][1] = max(outl[-1][1], e)
            else:
                outl.append([s, e])
        arr = np.array(outl, dtype=np.int64)
        merged[chrom] = (arr[:, 0], arr[:, 1])
    return merged


def interval_signature(intervals):
    tot = sum(int((e - s + 1).sum()) for s, e in intervals.values())
    n = sum(len(s) for s, _ in intervals.values())
    return "{}:{}".format(n, tot)


def _header_rows(path):
    with gzip.open(path, "rt") as f:
        first = f.readline().split("\t")
    return 1 if (len(first) < 11 or not first[1].strip().isdigit()) else 0


def stream_extract(bed_path, intervals, out_path, bins_path=None, chunksize=4_000_000):
    """One pass over a WGBS bed9+ file: keep chrom, pos, strand, read count and
    percent for every record inside `intervals`; optionally aggregate every
    record into 100-kb bins (for the genome-wide offset analysis)."""
    sig = interval_signature(intervals)
    sig_path = out_path + ".sig"
    if (os.path.exists(out_path) and os.path.exists(sig_path) and open(sig_path).read().strip() == sig
            and (bins_path is None or os.path.exists(bins_path))):
        print("  {} up to date -- reusing".format(out_path))
        return
    skip = _header_rows(bed_path)
    print("  streaming {} ({:.2f} GB){}".format(bed_path, os.path.getsize(bed_path) / 1e9,
                                               " -- skipping 1 header line" if skip else ""), flush=True)
    keep, t0, rows = {}, time.time(), 0
    acc = {}
    reader = pd.read_csv(bed_path, sep="\t", header=None, usecols=[0, 1, 5, 9, 10], skiprows=skip,
                         chunksize=chunksize, dtype={0: str, 5: str}, low_memory=False)
    for chunk in reader:
        chunk.columns = ["chrom", "pos", "strand", "cov", "pct"]
        rows += len(chunk)
        for c in ["pos", "cov", "pct"]:
            chunk[c] = pd.to_numeric(chunk[c], errors="coerce")
        chunk = chunk.dropna(subset=["pos", "cov", "pct"])
        for chrom, sub in chunk.groupby("chrom", sort=False):
            if chrom not in C.CHROM_ORDER:
                continue
            p = sub["pos"].to_numpy(np.int64)
            if bins_path is not None:
                b = p // BIN_SIZE
                frac = sub["pct"].to_numpy(float) / 100.0
                cov = sub["cov"].to_numpy(float)
                c5 = cov >= 5
                nb = int(b.max()) + 1
                a = acc.setdefault(chrom, np.zeros((5, nb)))
                if a.shape[1] < nb:
                    a = np.pad(a, ((0, 0), (0, nb - a.shape[1])))
                    acc[chrom] = a
                a[0] += np.bincount(b, minlength=a.shape[1])[:a.shape[1]]
                a[1] += np.bincount(b, weights=frac, minlength=a.shape[1])[:a.shape[1]]
                a[2] += np.bincount(b[c5], minlength=a.shape[1])[:a.shape[1]]
                a[3] += np.bincount(b[c5], weights=frac[c5], minlength=a.shape[1])[:a.shape[1]]
                a[4] += np.bincount(b, weights=cov, minlength=a.shape[1])[:a.shape[1]]
            if chrom in intervals:
                st, en = intervals[chrom]
                i = np.searchsorted(st, p, side="right") - 1
                ok = (i >= 0) & (p <= en[np.clip(i, 0, None)])
                if ok.any():
                    strand = sub["strand"].to_numpy()[ok]
                    code = np.zeros(int(ok.sum()), np.int8)
                    code[strand == "+"] = 1
                    code[strand == "-"] = -1
                    keep.setdefault(chrom, []).append((p[ok], code, sub["cov"].to_numpy(np.int64)[ok],
                                                       sub["pct"].to_numpy(float)[ok]))
        print("    {:,} rows, {:.0f} s".format(rows, time.time() - t0), flush=True)
    parts, n_kept = [], 0
    sym = np.array([".", "+", "-"])          # code 0, 1, -1 -> index 0, 1, 2 via code % 3
    for chrom in sorted(keep, key=C.chrom_key):
        p = np.concatenate([t[0] for t in keep[chrom]])
        sc = np.concatenate([t[1] for t in keep[chrom]])
        cv = np.concatenate([t[2] for t in keep[chrom]])
        pc = np.concatenate([t[3] for t in keep[chrom]])
        up, first = np.unique(p, return_index=True)          # = drop_duplicates(keep="first") + sort
        parts.append(pd.DataFrame({"chrom": chrom, "pos": up, "strand": sym[sc[first] % 3],
                                   "cov": cv[first], "pct": pc[first]}))
        n_kept += len(up)
        del keep[chrom][:]
    df = pd.concat(parts) if parts else pd.DataFrame(columns=["chrom", "pos", "strand", "cov", "pct"])
    df = df.sort_values(["chrom", "pos"])
    tmp = out_path + ".part"
    df.to_csv(tmp, index=False, compression="gzip")
    os.replace(tmp, out_path)
    with open(sig_path, "w") as f:
        f.write(sig)
    print("  kept {:,} records -> {}".format(n_kept, out_path), flush=True)
    if bins_path is not None:
        parts = []
        for chrom, a in acc.items():
            nb = a.shape[1]
            parts.append(pd.DataFrame({"chrom": chrom, "bin": np.arange(nb), "n_all": a[0], "sum_all": a[1],
                                       "n_c5": a[2], "sum_c5": a[3], "sum_cov": a[4]}))
        bins = pd.concat(parts)
        bins = bins[bins.n_all > 0]
        bins.to_csv(bins_path + ".part", index=False, compression="gzip")
        os.replace(bins_path + ".part", bins_path)
        print("  genome-wide 100-kb bins -> {}".format(bins_path))


def load_extract(path):
    df = pd.read_csv(path, dtype={"chrom": str, "strand": str})
    idx = {}
    for chrom, sub in df.groupby("chrom"):
        st = sub["strand"].map(STRAND_CODE).fillna(0).to_numpy(np.int8)
        idx[chrom] = {"pos": sub["pos"].to_numpy(np.int64), "strand": st,
                      "cov": sub["cov"].to_numpy(np.int64), "frac": sub["pct"].to_numpy(float) / 100.0}
    return idx


def strand_structure(idx, n_max=200_000):
    """Are the two cytosines of a CpG separate records ('+' at p, '-' at p+1)?"""
    plus = minus = paired = other = 0
    for chrom, d in idx.items():
        p, s = d["pos"][:n_max], d["strand"][:n_max]
        plus += int((s == 1).sum())
        minus += int((s == -1).sum())
        other += int((s == 0).sum())
        pp = set(p[s == -1].tolist())
        paired += int(sum(1 for x in p[s == 1] if (x + 1) in pp))
    return {"plus": plus, "minus": minus, "other": other, "plus_with_minus_at_next_base": paired,
            "per_strand_records": bool(plus and minus and paired > 0.5 * min(plus, minus))}


# ---------------------------------------------------------------------------
# Windows
# ---------------------------------------------------------------------------
def window(idx, chrom, start, end, min_cov=0, drop=None):
    """Records with start <= pos <= end (as closed_form_checks.raw_window)."""
    d = idx.get(chrom)
    if d is None:
        return None
    i0, i1 = np.searchsorted(d["pos"], start), np.searchsorted(d["pos"], end, side="right")
    sel = np.arange(i0, i1)
    if min_cov > 0:
        sel = sel[d["cov"][sel] >= min_cov]
    if drop is not None and chrom in drop:
        sel = sel[~drop[chrom][sel]]
    if len(sel) == 0:
        return None
    return {"pos": d["pos"][sel], "frac": d["frac"][sel], "cov": d["cov"][sel], "strand": d["strand"][sel]}


def as_raw_df(chrom, w):
    return pd.DataFrame({"chrom": chrom, "pos": w["pos"], "meth_fraction": w["frac"]})


# ---------------------------------------------------------------------------
# SNP masks
# ---------------------------------------------------------------------------
def load_snp_bases(path):
    df = pd.read_csv(path, dtype={"chrom": str})
    return {c: np.unique(s["pos0"].to_numpy(np.int64)) for c, s in df.groupby("chrom")}


def snp_entry_mask(idx, bases):
    """True for records whose CpG overlaps a variant base ('+' at p covers p,p+1;
    '-' at p covers p-1,p; unknown strand covers p-1..p+1)."""
    mask = {}
    for chrom, d in idx.items():
        b = bases.get(chrom)
        if b is None or len(b) == 0:
            mask[chrom] = np.zeros(len(d["pos"]), bool)
            continue
        p, s = d["pos"], d["strand"]
        hit = np.isin(p, b)
        hit |= (s >= 0) & np.isin(p + 1, b)
        hit |= (s <= 0) & np.isin(p - 1, b)
        mask[chrom] = hit
    return mask


def site_has_variant(bases, chrom, start, end):
    b = bases.get(chrom)
    if b is None:
        return False
    i = np.searchsorted(b, start)
    return bool(i < len(b) and b[i] <= end)


# ---------------------------------------------------------------------------
# Per-site measures (ctcf_scale_followup.site_measures, generalised)
# ---------------------------------------------------------------------------
def site_measures(sites, idxs, cells, motif_len, cf=None, widths=C.WIDTHS, min_cov=0, drops=None,
                  model=True, sparse=False, cov_stats=False, label=""):
    """sites: DataFrame with chrom, motif_start, motif_center, log2_ratio, cls.
    idxs: {cell: extract index}. Returns one row per site with the published
    columns (motif_<cell>, raw<w>_<cell>, land<w>_<cell>, occ<w>_<cell>,
    tau_<cell>) and the K562-minus-GM12878 style differences d_* (first cell
    minus second cell)."""
    drops = drops or {}
    rows, t0 = [], time.time()
    A, B = cells
    for k, r in enumerate(sites.itertuples()):
        c = int(r.motif_center)
        ms = int(r.motif_start)
        s, e = c - C.HALF_WIN, c + C.HALF_WIN
        rec = {"site": "{}:{}".format(r.chrom, c), "chrom": r.chrom, "cls": r.cls, "log2_ratio": r.log2_ratio,
               "motif_start": ms, "motif_center": c}
        for cell in cells:
            idx, drop = idxs[cell], drops.get(cell)
            mw = window(idx, r.chrom, ms - C.MOTIF_PAD, ms + motif_len + C.MOTIF_PAD, min_cov, drop)
            rec["motif_" + cell] = float(mw["frac"].mean()) if mw is not None else np.nan
            rec["motif_n_" + cell] = 0 if mw is None else int(len(mw["frac"]))
            if cov_stats:
                rec["motif_mincov_" + cell] = np.nan if mw is None else int(mw["cov"].min())
            w = window(idx, r.chrom, s, e, min_cov, drop)
            if w is None or len(w["pos"]) < 2:
                continue
            rp, rm = w["pos"], w["frac"]
            for wd in widths:
                sel = np.abs(rp - c) <= wd
                rec["raw{}_{}".format(wd, cell)] = float(rm[sel].mean()) if sel.any() else np.nan
            if cov_stats:
                rec["medcov_" + cell] = float(np.median(w["cov"]))
            if model:
                land = cf.build("sparse" if sparse else "interp", as_raw_df(r.chrom, w), s, e)
                pos = land["pos"].to_numpy()
                f = land["smooth_meth"].to_numpy()
                w8 = np.exp(-land["U_x"].to_numpy())
                tau = w8.mean() / cf.K_OFF0
                norm = (cf.K_ON / cf.K_OFF0) / len(w8) / (1.0 + cf.K_ON * tau)
                rec["tau_" + cell] = tau
                for wd in widths:
                    sel = np.abs(pos - c) <= wd
                    rec["occ{}_{}".format(wd, cell)] = float(w8[sel].sum() * norm)
                    rec["land{}_{}".format(wd, cell)] = float(f[sel].mean())
        rows.append(rec)
        if (k + 1) % 1000 == 0:
            print("    {} {}/{} sites ({:.0f} s)".format(label, k + 1, len(sites), time.time() - t0), flush=True)
    d = pd.DataFrame(rows)
    d["d_motif"] = d.get("motif_" + A, np.nan) - d.get("motif_" + B, np.nan)
    kinds = ["raw"] + (["occ", "land"] if model else [])
    for wd in widths:
        for kind in kinds:
            ca, cb = "{}{}_{}".format(kind, wd, A), "{}{}_{}".format(kind, wd, B)
            d["d_{}{}".format(kind, wd)] = (d[ca] - d[cb]) if (ca in d and cb in d) else np.nan
    if model:
        d["d_tau"] = d.get("tau_" + A, np.nan) - d.get("tau_" + B, np.nan)
    return d


# ---------------------------------------------------------------------------
# Correlation profile (Table S17 layout)
# ---------------------------------------------------------------------------
def profile(d, occ_col="log2_ratio", widths=C.WIDTHS, model=True, n_boot=C.N_BOOT, seed=C.SEED_BOOT,
            partials=True, label="", verbose=True):
    cols = ["d_motif"] + ["d_raw{}".format(w) for w in widths]
    if model:
        cols += ["d_land{}".format(w) for w in widths] + ["d_occ{}".format(w) for w in widths] + ["d_tau"]
    dd = d.dropna(subset=[c for c in cols if c in d] + [occ_col]).reset_index(drop=True)
    n = len(dd)
    res = {"label": label, "n": n, "occupancy": occ_col, "rows": [], "partials": []}
    if n < 30:
        if verbose:
            print("  {}: only {} complete sites -- skipped".format(label, n))
        return res
    occ = dd[occ_col].to_numpy()
    bidx = C.boot_indices(n, n_boot, seed)
    spec = ([("d_motif", "motif CpGs", 2)] + [("d_raw{}".format(w), "CpG average", w) for w in widths])
    if model:
        spec += ([("d_land{}".format(w), "landscape average", w) for w in widths] +
                 [("d_occ{}".format(w), "model occupancy", w) for w in widths] +
                 [("d_tau", "model dwell time (10 kb)", 5000)])
    boots = {}
    for col, measure, w in spec:
        x = dd[col].to_numpy()
        r, p = stats.spearmanr(x, occ)
        lo, hi, bs = C.rank_ci(x, occ, bidx)
        boots[col] = bs
        res["rows"].append({"column": col, "measure": measure, "half_width_bp": w, "rho": float(r), "p": float(p),
                            "ci": [lo, hi]})
    if partials:
        plist = [("CpG average +/-50 bp | motif CpGs", "d_raw50", ["d_motif"]),
                 ("motif CpGs | CpG average +/-50 bp", "d_motif", ["d_raw50"]),
                 ("CpG average +/-100 bp | motif CpGs", "d_raw100", ["d_motif"]),
                 ("motif CpGs | CpG average +/-100 bp", "d_motif", ["d_raw100"])]
        if model:
            plist += [("model occupancy | motif CpGs", "d_occ50", ["d_motif"]),
                      ("model occupancy | CpG average +/-50 bp", "d_occ50", ["d_raw50"]),
                      ("model occupancy | landscape average +/-50 bp", "d_occ50", ["d_land50"]),
                      ("model occupancy | motif CpGs, 10-kb mean", "d_occ50", ["d_motif", "d_land5000"])]
        for lab, x, z in plist:
            if x not in dd or any(c not in dd for c in z):
                continue
            xv, zv = dd[x].to_numpy(), [dd[c].to_numpy() for c in z]
            r, p = C.partial_spearman(xv, occ, zv)
            lo, hi, _ = C.partial_ci(xv, occ, zv, bidx)
            res["partials"].append({"label": lab, "rho": r, "p": p, "ci": [lo, hi]})
    # agreement difference: |CpG avg +/-100| minus |motif| (both expected negative)
    if "d_raw100" in boots and "d_motif" in boots:
        diff = (-boots["d_raw100"]) - (-boots["d_motif"])
        res["raw100_minus_motif_agreement"] = {"median": float(np.median(diff)),
                                               "ci": [float(v) for v in np.percentile(diff, [2.5, 97.5])]}
    if verbose:
        print_profile(res)
    return res


def get_row(res, measure, w=None):
    for r in res.get("rows", []):
        if r["measure"] == measure and (w is None or r["half_width_bp"] == w):
            return r
    return None


def get_partial(res, label):
    for p in res.get("partials", []):
        if p["label"] == label:
            return p
    return None


def print_profile(res, short=False):
    print("  {}  (n = {:,}; occupancy = {})".format(res["label"], res["n"], res["occupancy"]))
    if not res.get("rows"):
        return
    keep_w = {50, 100, 250, 1000, 5000} if short else None
    for r in res["rows"]:
        if short and r["measure"] not in ("motif CpGs", "CpG average", "model occupancy", "model dwell time (10 kb)"):
            continue
        if keep_w and r["measure"] != "motif CpGs" and r["half_width_bp"] not in keep_w:
            continue
        print("    {:<26} +/-{:>5} bp  rho = {}".format(r["measure"], r["half_width_bp"], C.fmt_r(r["rho"], r["ci"])))
    for p in res.get("partials", []):
        print("    partial {:<46} {}  p = {}".format(p["label"], C.fmt_r(p["rho"], p["ci"]), C.fmt_p(p["p"])))
    if "raw100_minus_motif_agreement" in res:
        a = res["raw100_minus_motif_agreement"]
        print("    agreement(+/-100 bp) - agreement(motif CpGs) = {:+.3f} [{:+.3f}, {:+.3f}]".format(
            a["median"], *a["ci"]))


def headline(res):
    """Compact numbers for the summary: motif, +/-50, +/-100, partials, model."""
    h = {"n": res.get("n")}
    for key, (m, w) in {"motif": ("motif CpGs", None), "raw50": ("CpG average", 50), "raw100": ("CpG average", 100),
                        "raw1000": ("CpG average", 1000), "raw5000": ("CpG average", 5000),
                        "occ50": ("model occupancy", 50), "occ100": ("model occupancy", 100),
                        "tau": ("model dwell time (10 kb)", None)}.items():
        r = get_row(res, m, w)
        h[key] = None if r is None else {"rho": r["rho"], "ci": r["ci"]}
    for key, lab in {"motif_given_raw50": "motif CpGs | CpG average +/-50 bp",
                     "raw50_given_motif": "CpG average +/-50 bp | motif CpGs",
                     "motif_given_raw100": "motif CpGs | CpG average +/-100 bp",
                     "occ50_given_raw50": "model occupancy | CpG average +/-50 bp"}.items():
        p = get_partial(res, lab)
        h[key] = None if p is None else {"rho": p["rho"], "ci": p["ci"], "p": p["p"]}
    h["raw100_minus_motif_agreement"] = res.get("raw100_minus_motif_agreement")
    return h


def print_headline_table(rows):
    """rows: list of (label, headline dict)."""
    print("  {:<34} {:>6}  {:>16} {:>16} {:>16} {:>22}".format(
        "analysis", "n", "rho motif CpGs", "rho +/-50 bp", "rho +/-100 bp", "partial motif|+/-50"))
    for lab, h in rows:
        def g(k):
            v = h.get(k)
            return "{:+.3f}".format(v["rho"]) if v and v.get("rho") is not None and np.isfinite(v["rho"]) else "n/a"
        pm = h.get("motif_given_raw50")
        ptxt = "n/a" if not pm else "{:+.3f} (p={})".format(pm["rho"], C.fmt_p(pm["p"]))
        print("  {:<34} {:>6}  {:>16} {:>16} {:>16} {:>22}".format(lab, h.get("n") or 0, g("motif"), g("raw50"),
                                                                    g("raw100"), ptxt))
