#!/usr/bin/env python3
"""
R08_spacing.py -- simple spacing rules (the NAR alternative if B ~ C):

  1. distance profile: for each flank band, A + that band's methylation (both sides) vs A, in the same
     chromosome folds; the AP gain says how much each distance adds on its own;
  2. orientation: A + all 5' bands vs A + all 3' bands;
  3. sparse rule: L1-logistic on A + band methylation (penalty chosen inside each training set);
  4. readable rule: a depth-3 decision tree on A + band methylation.
Rules 3 and 4 are frozen (rk_out/frozen/spacing_rules.joblib) for the external test.

Run from meth-data:  python3 reactivation_kit/R08_spacing.py [--context K562_5aza]
"""
import argparse
import time

import numpy as np
import pandas as pd

import rk_common as R
import rk_models as RMd
import rk_stats as RS

_G = {}


def _cv_task(t):
    cols, k = t
    X = _G["df"][cols].to_numpy(float)
    y, folds = _G["y"], _G["folds"]
    tr, te = folds != k, folds == k
    m = RMd.fit("gbm", X[tr], y[tr])
    return t[1], cols, np.flatnonzero(te), RMd.predict(m, X[te])


def l1_pipeline(C_):
    import sklearn
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    v = tuple(int(x) for x in sklearn.__version__.split(".")[:2])
    l1 = {"l1_ratio": 1.0} if v >= (1, 8) else {"penalty": "l1"}     # 'penalty' is deprecated from 1.8
    return Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler()),
                     ("lr", LogisticRegression(C=C_, solver="liblinear", max_iter=2000, **l1))])


def tree_model():
    from sklearn.tree import DecisionTreeClassifier
    return DecisionTreeClassifier(max_depth=3, min_samples_leaf=200, random_state=R.SEED)


def subsample(y, max_neg, seed):
    rng = np.random.default_rng(seed)
    neg = np.flatnonzero(y == 0)
    keep = np.flatnonzero(y == 1)
    frac = 1.0
    if len(neg) > max_neg:
        frac = max_neg / len(neg)
        neg = np.sort(rng.choice(neg, max_neg, replace=False))
    idx = np.sort(np.r_[keep, neg])
    w = np.where(y[idx] == 1, 1.0, 1.0 / frac)
    return idx, w


def fit_l1(X, y, folds_inner, grid, max_neg):
    idx, w = subsample(y, max_neg, R.SEED)
    best, scores = None, {}
    for C_ in grid:
        pred = np.zeros(len(idx))
        for g in np.unique(folds_inner[idx]):
            tr, te = folds_inner[idx] != g, folds_inner[idx] == g
            m = l1_pipeline(C_).fit(X[idx][tr], y[idx][tr], lr__sample_weight=w[tr])
            pred[te] = m.decision_function(X[idx][te])
        scores[C_] = RS.ap_w(y[idx], w, RS.RankCache(pred))
    best = max(scores, key=scores.get)
    m = l1_pipeline(best).fit(X[idx], y[idx], lr__sample_weight=w)
    return m, best, scores


def fit_tree(X, y, max_neg):
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    idx, w = subsample(y, max_neg, R.SEED + 1)
    m = Pipeline([("imp", SimpleImputer(strategy="median")), ("tree", tree_model())])
    m.fit(X[idx], y[idx], tree__sample_weight=w)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--context", default="K562_5aza")
    ap.add_argument("--max-neg", type=int, default=100000)
    ap.add_argument("--n-boot", type=int, default=R.N_BOOT)
    ap.add_argument("--procs", type=int, default=None)
    a = ap.parse_args()
    R.start_report("R08_spacing_" + a.context)
    res6 = R.load_json(R.need(R.out(a.context, "R06_models.json"), "run R06_models.py"))
    pred = pd.read_csv(R.out(a.context, "predictions.csv.gz"), dtype={"chrom": str})
    coh = R.load_pkl(R.out(a.context, "cohort.pkl"))
    A = res6["features"]["A"]
    meth = R.band_cols("meth")
    fm = R.band_cols("fmeas")
    base = ["key", "y", "fold", "pred_A", "pred_B", "pred_C", "chrom", "motif_center"]
    need = [c for c in dict.fromkeys(A + meth + fm) if c in coh.columns and c not in base]
    d = pred[pred.y.notna()][base].merge(coh[["key"] + need], on="key", how="left").reset_index(drop=True)
    y = d.y.to_numpy(float)
    folds = d.fold.to_numpy()
    _G.update({"df": d, "y": y, "folds": folds})
    blocks = R.block_ids(d.chrom, d.motif_center)
    K = int(folds.max()) + 1

    R.banner("1-2. Distance profile and orientation (A + one band vs A; gradient boosting, same folds)")
    specs = {}
    for lo, hi in R.BANDS:
        nm = "{}-{} bp".format(lo, hi if hi < 5001 else 5000)
        specs[nm] = A + ["meth_" + R.band_name(s, lo, hi) for s in R.SIDES] + \
            ["fmeas_" + R.band_name(s, lo, hi) for s in R.SIDES]
    specs["all 5' bands"] = A + [c for c in meth + fm if "_up_" in c]
    specs["all 3' bands"] = A + [c for c in meth + fm if "_dn_" in c]
    tasks = [(cols, k) for cols in specs.values() for k in range(K)]
    t0 = time.time()
    P = {nm: np.full(len(d), np.nan) for nm in specs}
    inv = {tuple(v): k for k, v in specs.items()}
    with R.pool(a.procs) as pool:
        for i, (k, cols, idx, pr) in enumerate(pool.imap_unordered(_cv_task, tasks, chunksize=1)):
            P[inv[tuple(cols)]][idx] = pr
            if (i + 1) % K == 0:
                print("    {}/{} fits ({:.0f} s)".format(i + 1, len(tasks), time.time() - t0), flush=True)
    scores = {"A": d.pred_A.to_numpy(float), "B": d.pred_B.to_numpy(float)}
    scores.update(P)
    boot = RS.block_bootstrap(y, scores, blocks, pairs=[(nm, "A") for nm in specs] + [("B", "A")],
                              n_boot=a.n_boot, metrics=("AP", "AUC"))
    prof = {}
    print("  {:<16} {:>26} {:>10}".format("added to A", "dAP vs A [95% CI]", "p"))
    for nm in list(specs) + ["B"]:
        dd = boot["diffs"]["{}-A".format(nm)]["AP"]
        prof[nm] = dd
        print("  {:<16} {:>26} {:>10.3g}".format(nm if nm != "B" else "all bands (B)", R.fmt_ci(dd["est"], dd["ci"], 4),
                                               dd["p_one_sided"]))

    R.banner("3. Sparse rule: L1-logistic on A + band methylation (penalty chosen inside each training set)")
    cols = A + meth
    X = d[cols].to_numpy(float)
    grid = [0.001, 0.003, 0.01, 0.03, 0.1]
    pl1 = np.zeros(len(d))
    for k in range(K):
        tr, te = folds != k, folds == k
        m, best, _ = fit_l1(X[tr], y[tr], folds[tr], grid, a.max_neg)
        pl1[te] = m.decision_function(X[te])
    l1_final, l1_C, l1_scores = fit_l1(X, y, folds, grid, a.max_neg)
    coef = l1_final.named_steps["lr"].coef_[0]
    names = cols + ["missing_" + c for c in np.array(cols)[l1_final.named_steps["imp"].indicator_.features_]] \
        if l1_final.named_steps["imp"].indicator_ is not None else cols
    nz = [(n_, float(c)) for n_, c in zip(names, coef) if abs(c) > 1e-6]
    nz.sort(key=lambda t: -abs(t[1]))
    print("  penalty C = {}; {} of {} terms kept; strongest band terms:".format(l1_C, len(nz), len(names)))
    for n_, c in [t for t in nz if t[0].startswith(("meth_", "missing_meth_"))][:12]:
        print("    {:<34} {:+.3f}".format(n_, c))

    R.banner("4. Readable rule: depth-3 tree on A + band methylation")
    ptree = np.zeros(len(d))
    for k in range(K):
        tr, te = folds != k, folds == k
        ptree[te] = fit_tree(X[tr], y[tr], a.max_neg).predict_proba(X[te])[:, 1]
    tree_final = fit_tree(X, y, a.max_neg)
    from sklearn.tree import export_text
    txt = export_text(tree_final.named_steps["tree"], feature_names=cols, decimals=3, show_weights=True)
    print(txt)
    rb = RS.block_bootstrap(y, {"A": scores["A"], "B": scores["B"], "C": d.pred_C.to_numpy(float),
                                "L1 rule": pl1, "tree rule": ptree}, blocks,
                            pairs=[("L1 rule", "A"), ("tree rule", "A"), ("B", "L1 rule"), ("C", "L1 rule")],
                            n_boot=a.n_boot, metrics=("AP", "AUC"))
    for k, v in rb["models"].items():
        print("  {:<10} AP {:>24}  AUC {:>24}".format(k, R.fmt_ci(v["AP"]["est"], v["AP"]["ci"]),
                                                     R.fmt_ci(v["AUC"]["est"], v["AUC"]["ci"])))
    for k, v in rb["diffs"].items():
        print("  {:<16} dAP {:>24} (p = {:.3g})".format(k, R.fmt_ci(v["AP"]["est"], v["AP"]["ci"], 4),
                                                       v["AP"]["p_one_sided"]))
    import joblib
    joblib.dump({"l1": l1_final, "tree": tree_final, "cols": cols, "l1_C": l1_C, "trained_on": a.context},
                R.out("frozen", "spacing_rules.joblib"))
    R.save_json({"profile": prof, "profile_bootstrap": boot, "l1": {"C": l1_C, "inner_ap": l1_scores, "terms": nz},
                 "tree": txt, "rules_bootstrap": rb}, R.out(a.context, "R08_spacing.json"))
    pd.DataFrame({"key": d.key, "pred_L1": pl1, "pred_tree": ptree, **{"pred_A+" + k: v for k, v in P.items()}}).pipe(
        lambda x: R.write_table(x, R.out(a.context, "spacing_predictions.csv.gz"), float_format="%.6g"))
    print("Saved {} and rk_out/frozen/spacing_rules.joblib".format(R.out(a.context, "R08_spacing.json")))


if __name__ == "__main__":
    main()
