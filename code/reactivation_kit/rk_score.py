#!/usr/bin/env python3
"""
rk_score.py -- solver scores for many sites in parallel (full (f, D0) grid, or
one variant on within-band shuffled methylation for the shuffle test).
"""
import numpy as np
import pandas as pd

import rk_common as R
import rk_meth as RM
import rk_solver as RV

L_MOTIF = 19


def chunks(df, size=1500):
    out = []
    for chrom in sorted(df.chrom.unique(), key=R.chrom_key):
        sub = df[df.chrom == chrom]
        for a in range(0, len(sub), size):
            out.append((chrom, sub.iloc[a:a + size]))
    out.sort(key=lambda t: -len(t[1]))
    return out


def _site_units(pos, m, cov, has_cov, c, half):
    i0, i1 = np.searchsorted(pos, c - half), np.searchsorted(pos, c + half, side="right")
    p, mm, cv = pos[i0:i1], m[i0:i1].astype(float), cov[i0:i1]
    if has_cov:
        ok = cv >= R.MIN_COV
        p, mm = p[ok], mm[ok]
    return p, mm


def score_chunk(args):
    """args: (chrom, sites, store_dir, half, mode, specs).
    mode 'grid': the (f, D0) variants in specs (all if None) + occupancy;
    mode 'shuffle': specs = (variant, [(name, bands, seed), ...])."""
    chrom, sites, store_dir, half, mode, specs = args
    k = R.consts()
    sc = RV.Scorer(k, half=half)
    store = RM.UnitStore(store_dir)
    pos, m, cov = store.get(chrom)
    ci = R.chrom_key(chrom)
    rows = []
    for r in sites[["key", "motif_center", "motif_start", "motif_strand"]].itertuples(index=False):
        c = int(r.motif_center)
        p, mm = _site_units(pos, m, cov, store.has_cov, c, half)
        rec = {"key": r.key, "n_units_window": len(p)}
        if mode == "grid":                                     # specs: list of (f, D0), or None for the full grid
            rec.update(sc.score(sc.U(p, mm, c), variants=specs))
        else:
            (f, d0), lst = specs
            col = R.solver_col(f, d0)
            side, bi = RV.band_index(p, int(r.motif_start), r.motif_strand, L_MOTIF)
            rec["real"] = sc.score(sc.U(p, mm, c), variants=[(f, d0)])[col]
            for name, bands, seed in lst:
                rng = np.random.default_rng([int(seed), ci, c])
                m2 = RV.shuffle_within(mm, side, bi, rng, bands)
                rec[name] = sc.score(sc.U(p, m2, c), variants=[(f, d0)])[col]
        rows.append(rec)
    return pd.DataFrame(rows)


def run(sites, store_dir, half=R.HALF_WIN, mode="grid", specs=None, procs=None, log=print, label=""):
    tasks = [(c, s, store_dir, half, mode, specs) for c, s in chunks(sites)]
    t = R.timer()
    parts = []
    with R.pool(procs) as P:
        for i, d in enumerate(P.imap_unordered(score_chunk, tasks, chunksize=1)):
            parts.append(d)
            if (i + 1) % max(1, len(tasks) // 10) == 0:
                log("    {} {}/{} chunks ({})".format(label, i + 1, len(tasks), t()))
    out = pd.concat(parts, ignore_index=True)
    return sites[["key"]].merge(out, on="key", how="left")
