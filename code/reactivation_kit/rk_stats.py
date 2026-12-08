#!/usr/bin/env python3
"""
rk_stats.py -- ranking metrics with weights (so that a block bootstrap is a
re-weighting), 10-Mb block bootstrap, chromosome jackknife, metrics within
matched strata, and the matched "predicted strong vs weak" comparison.

Average precision follows sklearn's definition (sum over thresholds of
recall increment x precision; tied scores form one threshold); ROC-AUC counts
ties as one half.
"""
import numpy as np

import rk_common as R


class RankCache:
    def __init__(self, s):
        s = np.asarray(s, float)
        s = np.where(np.isfinite(s), s, -np.inf)
        self.order = np.argsort(-s, kind="mergesort")
        sd = s[self.order]
        self.ends = np.r_[np.flatnonzero(np.diff(sd) != 0), len(sd) - 1] if len(sd) else np.zeros(0, int)
        self.n = len(s)


def ap_w(y, w, rc):
    if rc.n == 0:
        return np.nan
    yo = (y * w)[rc.order]
    wo = w[rc.order]
    ctp = np.cumsum(yo)[rc.ends]
    cw = np.cumsum(wo)[rc.ends]
    tot = ctp[-1]
    if tot <= 0:
        return np.nan
    tp_g = np.diff(np.r_[0.0, ctp])
    prec = ctp / np.maximum(cw, 1e-300)
    return float(np.sum(tp_g * prec) / tot)


def auc_w(y, w, rc):
    if rc.n == 0:
        return np.nan
    yo = y[rc.order]
    wo = w[rc.order]
    cp = np.cumsum(yo * wo)[rc.ends]
    cn = np.cumsum((1 - yo) * wo)[rc.ends]
    P, Nn = cp[-1], cn[-1]
    if P <= 0 or Nn <= 0:
        return np.nan
    Pg = np.diff(np.r_[0.0, cp])
    Ng = np.diff(np.r_[0.0, cn])
    return float(np.sum(Pg * (Nn - cn + 0.5 * Ng)) / (P * Nn))


def prec_top_w(y, w, rc, frac=None, k=None):
    """Precision among the top-scored sites holding `frac` of the total weight (or k sites' worth)."""
    if rc.n == 0:
        return np.nan
    wo = w[rc.order]
    cw = np.cumsum(wo)
    W = cw[-1]
    target = frac * W if frac is not None else k * W / rc.n
    j = int(np.searchsorted(cw, target))
    j = min(j, rc.n - 1)
    tp = np.cumsum((y * w)[rc.order])[j]
    return float(tp / max(cw[j], 1e-300))


METRICS = {"AP": ap_w, "AUC": auc_w}


def metrics_point(y, s, n_pos=None):
    y = np.asarray(y, float)
    w = np.ones(len(y))
    rc = RankCache(s)
    k = int(y.sum()) if n_pos is None else n_pos
    return {"AP": ap_w(y, w, rc), "AUC": auc_w(y, w, rc), "P@top1%": prec_top_w(y, w, rc, frac=0.01),
            "P@k": prec_top_w(y, w, rc, k=max(1, k)), "prevalence": float(y.mean()), "n": int(len(y)),
            "n_pos": int(y.sum())}


def block_bootstrap(y, scores, blocks, pairs=(), n_boot=R.N_BOOT, seed=R.SEED, metrics=("AP", "AUC", "P@k")):
    """scores: {name: array}. Returns point estimates, percentile CIs and paired differences (with one-sided
    bootstrap p for 'first > second')."""
    y = np.asarray(y, float)
    names = list(scores)
    rcs = {k: RankCache(scores[k]) for k in names}
    k_pos = max(1, int(y.sum()))
    nb = int(np.max(blocks)) + 1 if len(blocks) else 0

    def calc(w):
        out = {}
        for k in names:
            rc = rcs[k]
            d = {}
            if "AP" in metrics:
                d["AP"] = ap_w(y, w, rc)
            if "AUC" in metrics:
                d["AUC"] = auc_w(y, w, rc)
            if "P@k" in metrics:
                d["P@k"] = prec_top_w(y, w, rc, k=k_pos)
            if "P@top1%" in metrics:
                d["P@top1%"] = prec_top_w(y, w, rc, frac=0.01)
            out[k] = d
        return out

    point = calc(np.ones(len(y)))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        cnt = np.bincount(rng.integers(0, nb, nb), minlength=nb).astype(float)
        boots.append(calc(cnt[blocks]))
    res = {"n": int(len(y)), "n_pos": int(y.sum()), "prevalence": float(y.mean()), "n_blocks": nb,
           "n_boot": n_boot, "models": {}, "diffs": {}}
    for k in names:
        res["models"][k] = {}
        for mname in point[k]:
            v = np.array([b[k][mname] for b in boots], float)
            res["models"][k][mname] = {"est": point[k][mname], "ci": _ci(v)}
    for a, b in pairs:
        if a not in point or b not in point:
            continue
        key = "{}-{}".format(a, b)
        res["diffs"][key] = {}
        for mname in point[a]:
            v = np.array([bb[a][mname] - bb[b][mname] for bb in boots], float)
            v = v[np.isfinite(v)]
            res["diffs"][key][mname] = {"est": point[a][mname] - point[b][mname], "ci": _ci(v),
                                        "p_one_sided": float((1 + np.sum(v <= 0)) / (1 + len(v))) if len(v) else None}
    return res


def _ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 10:
        return [None, None]
    return [float(x) for x in np.percentile(v, [2.5, 97.5])]


def jackknife(y, scores, chroms, pairs=(), metric="AP"):
    y = np.asarray(y, float)
    chroms = np.asarray(chroms)
    uc = sorted(set(chroms.tolist()), key=R.chrom_key)
    out = {"chroms": uc, "models": {}, "diffs": {}}
    vals = {k: [] for k in scores}
    for c in uc:
        keep = chroms != c
        for k, s in scores.items():
            vals[k].append(metrics_point(y[keep], np.asarray(s)[keep])[metric])
    n = len(uc)
    for k, v in vals.items():
        v = np.array(v, float)
        out["models"][k] = {"leave_one_out": v.tolist(), "se": float(np.sqrt((n - 1) / n * np.nansum((v - np.nanmean(v)) ** 2)))}
    for a, b in pairs:
        if a in vals and b in vals:
            d = np.array(vals[a], float) - np.array(vals[b], float)
            out["diffs"]["{}-{}".format(a, b)] = {"leave_one_out": d.tolist(), "min": float(np.nanmin(d)),
                                                  "n_positive": int(np.sum(d > 0)), "n": n,
                                                  "se": float(np.sqrt((n - 1) / n * np.nansum((d - np.nanmean(d)) ** 2)))}
    return out


# ---------------------------------------------------------------------------
# Matched strata
# ---------------------------------------------------------------------------
def make_strata(df, n_q=3):
    """Strata = motif score tertile x accessibility tertile x average methylation (+/-1 kb) tertile x motif
    methylation class (no motif CpG / <0.5 / 0.5-0.8 / >=0.8). Cut points from the cohort itself."""
    def q(x):
        x = np.asarray(x, float)
        ok = np.isfinite(x)
        cuts = np.nanpercentile(x[ok], np.linspace(0, 100, n_q + 1)[1:-1]) if ok.any() else []
        b = np.searchsorted(cuts, x, side="right")
        b[~ok] = n_q
        return b
    mm = np.asarray(df["motif_meth_mean"], float)
    mcls = np.where(~np.isfinite(mm), 0, np.where(mm < 0.5, 1, np.where(mm < 0.8, 2, 3)))
    s = (q(df["motif_rel"]) * 1000 + q(df["access_pct"]) * 100 + q(df["avg_meth_1kb"]) * 10 + mcls)
    _, ids = np.unique(s, return_inverse=True)
    return ids


def strat_metrics(y, scores, strata, blocks=None, pairs=(), n_boot=R.N_BOOT, seed=R.SEED):
    """Within-stratum AUC (pairs only within strata) and positive-weighted mean of within-stratum AP."""
    y = np.asarray(y, float)
    strata = np.asarray(strata)
    groups = [np.flatnonzero(strata == g) for g in np.unique(strata)]
    groups = [g for g in groups if 0 < y[g].sum() < len(g)]
    names = list(scores)
    caches = {k: [RankCache(np.asarray(scores[k])[g]) for g in groups] for k in names}

    def calc(w):
        out = {}
        for k in names:
            num = den = apn = apd = 0.0
            for g, rc in zip(groups, caches[k]):
                yg, wg = y[g], w[g]
                P = float(np.sum(yg * wg))
                Nn = float(np.sum((1 - yg) * wg))
                if P <= 0 or Nn <= 0:
                    continue
                a = auc_w(yg, wg, rc)
                num += a * P * Nn
                den += P * Nn
                apn += ap_w(yg, wg, rc) * P
                apd += P
            out[k] = {"AUC_within": num / den if den else np.nan, "AP_within": apn / apd if apd else np.nan}
        return out

    point = calc(np.ones(len(y)))
    res = {"n_strata_informative": len(groups), "n_sites_informative": int(sum(len(g) for g in groups)),
           "n_pos_informative": int(sum(y[g].sum() for g in groups)), "models": {}, "diffs": {}}
    boots = []
    if blocks is not None and n_boot:
        nb = int(np.max(blocks)) + 1
        rng = np.random.default_rng(seed)
        for _ in range(n_boot):
            cnt = np.bincount(rng.integers(0, nb, nb), minlength=nb).astype(float)
            boots.append(calc(cnt[blocks]))
    for k in names:
        res["models"][k] = {m: {"est": point[k][m], "ci": _ci([b[k][m] for b in boots]) if boots else [None, None]}
                            for m in point[k]}
    for a, b in pairs:
        key = "{}-{}".format(a, b)
        res["diffs"][key] = {}
        for m in point[a]:
            v = np.array([bb[a][m] - bb[b][m] for bb in boots], float) if boots else np.zeros(0)
            v = v[np.isfinite(v)]
            res["diffs"][key][m] = {"est": point[a][m] - point[b][m], "ci": _ci(v) if len(v) else [None, None],
                                    "p_one_sided": float((1 + np.sum(v <= 0)) / (1 + len(v))) if len(v) else None}
    return res


def matched_strong_weak(y, score, strata, blocks, n_boot=R.N_BOOT, seed=R.SEED, frac=1 / 3):
    """Within every stratum, the top and bottom thirds by `score`; pooled fraction gained in each (the two groups
    have the same stratum composition by construction), with block-bootstrap CIs."""
    y = np.asarray(y, float)
    score = np.asarray(score, float)
    strata = np.asarray(strata)
    lab = np.zeros(len(y), int)                     # 1 strong, -1 weak, 0 middle / unusable
    for g in np.unique(strata):
        idx = np.flatnonzero(strata == g)
        ok = idx[np.isfinite(score[idx])]
        if len(ok) < 6:
            continue
        r = np.argsort(np.argsort(score[ok], kind="mergesort"), kind="mergesort") / (len(ok) - 1)
        lab[ok[r >= 1 - frac]] = 1
        lab[ok[r <= frac]] = -1

    def calc(w):
        s, wk = lab == 1, lab == -1
        fs = np.sum(y[s] * w[s]) / max(np.sum(w[s]), 1e-300)
        fw = np.sum(y[wk] * w[wk]) / max(np.sum(w[wk]), 1e-300)
        return fs, fw

    fs, fw = calc(np.ones(len(y)))
    nb = int(np.max(blocks)) + 1
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        cnt = np.bincount(rng.integers(0, nb, nb), minlength=nb).astype(float)
        bs.append(calc(cnt[blocks]))
    bs = np.array(bs)
    ratio = bs[:, 0] / np.maximum(bs[:, 1], 1e-300)
    return {"strong": {"frac": float(fs), "ci": _ci(bs[:, 0]), "n": int(np.sum(lab == 1)),
                       "n_gained": int(y[lab == 1].sum())},
            "weak": {"frac": float(fw), "ci": _ci(bs[:, 1]), "n": int(np.sum(lab == -1)),
                     "n_gained": int(y[lab == -1].sum())},
            "difference": {"est": float(fs - fw), "ci": _ci(bs[:, 0] - bs[:, 1]),
                           "p_one_sided": float((1 + np.sum(bs[:, 0] - bs[:, 1] <= 0)) / (1 + len(bs)))},
            "ratio": {"est": float(fs / fw) if fw > 0 else None, "ci": _ci(ratio[np.isfinite(ratio)])},
            "labels": lab}


def spearman(x, y):
    from scipy import stats
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 20:
        return {"rho": None, "n": int(ok.sum())}
    r, p = stats.spearmanr(x[ok], y[ok])
    return {"rho": float(r), "p": float(p), "n": int(ok.sum())}
