#!/usr/bin/env python3
"""
rk_models.py -- the three nested models, chromosome-grouped folds, nested
selection of the demethylation scenario, and fitting helpers.

A  motif strength, untreated CTCF signal, accessibility, motif methylation
   (mean, max, core positions 2 and 12 = k5 and k15), CpG counts (+/-100, 500,
   1000 bp and in every flank band), GC, read depth.  Signals and depth are
   percentile ranks within the cohort, so that a frozen model transfers to
   another lab's data.
B  A + methylation in each flank band on each side (motif +/- 2 bp excluded) and
   the measured fraction of CpGs in each band.  Gradient boosting can learn any
   nonlinear distance dependence from these.
C  B + the solver's predicted change in search time under the demethylation
   scenario (f, D0) chosen inside the training chromosomes.
C_occ  B + the closed-form local-occupancy change (expected to add nothing:
   occupancy is a weighted average of exp(-U), which B already describes).

Primary learner: histogram gradient boosting (handles missing values).
Secondary: spline-logistic regression (median imputation + missing indicators,
quantile transform, cubic B-splines with 3 knots, L2 logistic; negatives subsampled to
80,000 with weights).
Selection of (f, D0): within the training chromosomes, inner chromosome folds;
B's inner out-of-fold prediction is combined with each solver variant in a
logistic model [logit B, s, s^2]; the variant with the highest inner
out-of-fold average precision is used.
"""
import warnings

import numpy as np

import rk_common as R
import rk_stats as RS

warnings.filterwarnings("ignore", category=UserWarning)


def feature_sets(cols):
    band_seq = R.band_cols("nseq")
    band_meth = R.band_cols("meth")
    band_fm = R.band_cols("fmeas")
    A = ["motif_rel", "ctrl_rpm_pct", "ctrl_rpm500_pct", "access_pct", "access500_pct", "motif_meth_mean",
         "motif_meth_max", "k5", "k15", "n_cpg_motif_seq", "cpg_100", "cpg_500", "cpg_1000", "gc_100", "gc_500",
         "cov_motif_pct", "cov_1kb_pct"] + band_seq
    B = A + band_meth + band_fm
    A = [c for c in A if c in cols]
    B = [c for c in B if c in cols]
    return {"A": A, "B": B}


def gbm(seed=R.SEED):
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
    except ImportError:                                   # scikit-learn < 1.0
        from sklearn.experimental import enable_hist_gradient_boosting  # noqa: F401
        from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=31, min_samples_leaf=50,
                                          l2_regularization=1.0, early_stopping=False, random_state=seed)


def spline_logistic(seed=R.SEED):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import QuantileTransformer, SplineTransformer
    return Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                     ("q", QuantileTransformer(n_quantiles=200, output_distribution="uniform", subsample=200000,
                                               random_state=seed)),
                     ("spl", SplineTransformer(n_knots=3, degree=3, knots="uniform", extrapolation="constant")),
                     ("lr", LogisticRegression(C=0.5, max_iter=3000))])


def make(kind, seed=R.SEED):
    return gbm(seed) if kind == "gbm" else spline_logistic(seed)


def fit(kind, X, y, seed=R.SEED, neg_frac=None, w=None):
    """Fit; for the spline model the negatives are subsampled (weights restore the balance) to bound memory."""
    m = make(kind, seed)
    if w is not None and kind == "gbm":
        m.fit(X, y, sample_weight=w)
    elif kind == "spline":
        frac = neg_frac if neg_frac is not None else min(1.0, 80_000 / max(1, int((y == 0).sum())))
        rng = np.random.default_rng(seed)
        keep = (y == 1) | (rng.random(len(y)) < frac)
        w = np.where(y[keep] == 1, 1.0, 1.0 / frac)
        m.fit(X[keep], y[keep], lr__sample_weight=w)
    else:
        m.fit(X, y)
    return m


def predict(m, X, chunk=50_000):
    out = np.empty(len(X))
    for a in range(0, len(X), chunk):
        out[a:a + chunk] = m.predict_proba(X[a:a + chunk])[:, 1]
    return out


def assign_folds(chrom, y, k=R.N_FOLDS):
    """Greedy balance of chromosomes over k folds by number of sites (ties by positives)."""
    chrom = np.asarray(chrom)
    y = np.asarray(y, float)
    stats = []
    for c in sorted(set(chrom.tolist()), key=R.chrom_key):
        sel = chrom == c
        stats.append((c, int(sel.sum()), float(np.nansum(y[sel]))))
    stats.sort(key=lambda t: (-t[1], -t[2]))
    load = [[0, 0.0] for _ in range(k)]
    cmap = {}
    for c, n, p in stats:
        j = min(range(k), key=lambda i: (load[i][0], load[i][1]))
        cmap[c] = j
        load[j][0] += n
        load[j][1] += p
    folds = np.array([cmap[c] for c in chrom])
    return folds, cmap


def logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


def _std(s, ref):
    s = np.asarray(s, float)
    mu, sd = np.nanmean(ref), np.nanstd(ref)
    z = (s - mu) / (sd if sd > 0 else 1.0)
    return np.where(np.isfinite(z), z, 0.0)


def stack_oof(y, lb, s, groups, w=None):
    """Cross-fitted logistic [logit B, s, s^2] (s standardised on the training part); returns decision values."""
    from sklearn.linear_model import LogisticRegression
    pred = np.zeros(len(y))
    for g in np.unique(groups):
        tr, te = groups != g, groups == g
        z_tr, z_te = _std(s[tr], s[tr]), _std(s[te], s[tr])
        Xtr = np.column_stack([lb[tr], z_tr, z_tr ** 2])
        Xte = np.column_stack([lb[te], z_te, z_te ** 2])
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(Xtr, y[tr], sample_weight=None if w is None else w[tr])
        pred[te] = lr.decision_function(Xte)
    return pred


def stack_oof_base(y, lb, groups, w=None):
    from sklearn.linear_model import LogisticRegression
    pred = np.zeros(len(y))
    for g in np.unique(groups):
        tr, te = groups != g, groups == g
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(lb[tr, None], y[tr],
                                                          sample_weight=None if w is None else w[tr])
        pred[te] = lr.decision_function(lb[te, None])
    return pred


def select_variant(y, b_oof, S, cols, groups, default=None):
    """Pick the column of S (dict name -> array) with the best cross-fitted AP when stacked on logit(B)."""
    lb = logit(b_oof)
    base = RS.metrics_point(y, stack_oof_base(y, lb, groups))["AP"]
    res = {}
    for c in cols:
        res[c] = RS.metrics_point(y, stack_oof(y, lb, np.asarray(S[c], float), groups))["AP"]
    best = max(res, key=lambda c: (round(res[c], 6), c == default))
    return best, {"ap_by_variant": res, "ap_B_only": base}
