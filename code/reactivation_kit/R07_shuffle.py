#!/usr/bin/env python3
"""
R07_shuffle.py -- does the solver's added value come from the ARRANGEMENT of
methylation within distance bands?

For every site the methylation values are permuted among the CpGs of the same
band and side; CpG positions, the motif CpGs and every band mean stay fixed, so
models A and B see identical data. The solver score is recomputed with the
frozen scenario and the prediction is repeated:
  stacked  cross-fitted logistic [logit B (out-of-fold), s, s^2] in the same chromosome folds (every permutation);
  refit    gradient-boosted C refitted in the same chromosome folds (first --refit-perms permutations).
Joint shuffles (all bands at once) give the null distribution of C's performance;
shuffling one band group at a time (near 3-100, mid 100-400, far 400-1000, outer 1-5 kb)
locates the distances whose arrangement matters.
Sites: every gained site + up to --max-neg silent sites (weights restore the prevalence).

Run from meth-data:  python3 reactivation_kit/R07_shuffle.py [--context K562_5aza]
"""
import argparse
import time

import numpy as np
import pandas as pd

import rk_common as R
import rk_models as RMd
import rk_score as RK
import rk_stats as RS


def ap_w(y, w, s):
    return RS.ap_w(y, w, RS.RankCache(s))


def pred_p(real, null):
    """Is the real value outside the predictive distribution of the shuffled ones? One-sided t with n-1 df."""
    from scipy import stats
    null = np.asarray(null, float)
    n = len(null)
    if n < 3 or np.std(null, ddof=1) == 0:
        return None
    t = (real - null.mean()) / (np.std(null, ddof=1) * np.sqrt(1 + 1.0 / n))
    return float(stats.t.sf(t, n - 1))


def refit_ap(XB, s, y, w, folds):
    X = np.column_stack([XB, s])
    pred = np.zeros(len(y))
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        m = RMd.fit("gbm", X[tr], y[tr], w=w[tr])
        pred[te] = RMd.predict(m, X[te])
    return ap_w(y, w, pred)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--context", default="K562_5aza")
    ap.add_argument("--perms", type=int, default=20, help="joint shuffles")
    ap.add_argument("--group-perms", type=int, default=10, help="shuffles per band group")
    ap.add_argument("--refit-perms", type=int, default=5, help="joint shuffles also evaluated by refitting C")
    ap.add_argument("--max-neg", type=int, default=100000)
    ap.add_argument("--procs", type=int, default=None)
    a = ap.parse_args()
    R.start_report("R07_shuffle_" + a.context)
    ctx = R.load_context(a.context)
    res6 = R.load_json(R.need(R.out(a.context, "R06_models.json"), "run R06_models.py"))
    vs = res6["selection"]["final"]["solver"]
    f, d0 = next((f, d0) for f, d0 in R.variants() if R.solver_col(f, d0) == vs)
    half = R.load_json(R.out(a.context, "R05_solver.json"), {}).get("half_window", R.HALF_WIN)
    pred = pd.read_csv(R.out(a.context, "predictions.csv.gz"), dtype={"chrom": str})
    coh = R.load_pkl(R.out(a.context, "cohort.pkl"))
    extra = [c for c in res6["features"]["B"] if c not in pred.columns]
    d = pred[pred.y.notna()].merge(coh[["key"] + extra], on="key", how="left")
    rng = np.random.default_rng(R.SEED)
    pos, neg = d[d.y == 1], d[d.y == 0]
    if len(neg) > a.max_neg:
        neg = neg.iloc[np.sort(rng.choice(len(neg), a.max_neg, replace=False))]
    w_neg = (d.y == 0).sum() / max(1, len(neg))
    sub = pd.concat([pos, neg]).reset_index(drop=True)
    y = sub.y.to_numpy(float)
    w = np.where(y == 1, 1.0, w_neg)
    folds = sub.fold.to_numpy()
    R.banner("Shuffle test on {:,} sites ({:,} gained; silent weighted x{:.2f}); scenario {}".format(
        len(sub), int(y.sum()), w_neg, vs))
    groups = list(R.BAND_GROUPS.items())
    specs = [("joint_{}".format(i), None, 1000 + i) for i in range(a.perms)]
    for gi, (gname, (lo, hi)) in enumerate(groups):
        idx = [j for j, (blo, bhi) in enumerate(R.BANDS) if blo >= lo and bhi <= hi]
        specs += [("g{}_{}".format(gi, i), idx, 5000 + 100 * gi + i) for i in range(a.group_perms)]
    t = R.timer()
    sh = RK.run(sub, ctx["meth"], half=half, mode="shuffle", specs=((f, d0), specs), procs=a.procs, label="shuffles")
    print("  {} shuffles x {:,} sites in {}".format(len(specs), len(sub), t()))
    chk = np.nanmax(np.abs(sh["real"].to_numpy() - sub[vs].to_numpy()))
    print("  check: unshuffled score reproduces R05 (max |difference| {:.1e})".format(chk))
    lb = RMd.logit(sub.pred_B.to_numpy(float))
    base = ap_w(y, w, RMd.stack_oof_base(y, lb, folds, w))
    real = ap_w(y, w, RMd.stack_oof(y, lb, sh["real"].to_numpy(float), folds, w))
    print("  stacked AP: B alone {:.4f}; B + real solver score {:.4f} (gain {:+.4f})".format(base, real, real - base))
    out = {"scenario": vs, "n": int(len(sub)), "n_gained": int(y.sum()), "neg_weight": float(w_neg),
           "stacked": {"B_only": base, "real": real}, "groups": {}, "check_max_abs_diff": float(chk)}
    joint = np.array([ap_w(y, w, RMd.stack_oof(y, lb, sh[n_].to_numpy(float), folds, w))
                      for n_, _, _ in specs if n_.startswith("joint_")])
    p = (1 + np.sum(joint >= real)) / (1 + len(joint))
    out["stacked"]["joint_null"] = joint.tolist()
    out["stacked"]["p_joint"] = float(p)
    out["stacked"]["p_joint_gauss"] = pred_p(real, joint)
    out["stacked"]["share_of_gain_from_arrangement"] = float((real - joint.mean()) / (real - base)) \
        if real > base else None
    print("  joint shuffles: AP {:.4f} +/- {:.4f} (n {}); real {:.4f}; permutation p = {:.3g} (smallest possible {:.3g}); "
          "predictive t p = {}".format(joint.mean(), joint.std(), len(joint), real, p, 1 / (1 + len(joint)),
                                       "{:.2g}".format(out["stacked"]["p_joint_gauss"])
                                       if out["stacked"]["p_joint_gauss"] is not None else "n/a"))
    if real > base:
        print("  share of C's gain over B that depends on within-band arrangement: {:.0%}".format(
            out["stacked"]["share_of_gain_from_arrangement"]))
    R.banner("One band group shuffled at a time")
    for gi, (gname, _) in enumerate(groups):
        v = np.array([ap_w(y, w, RMd.stack_oof(y, lb, sh[n_].to_numpy(float), folds, w))
                      for n_, _, _ in specs if n_.startswith("g{}_".format(gi))])
        if len(v) == 0:
            continue
        drop = real - v
        pg = pred_p(real, v)
        out["groups"][gname] = {"ap": v.tolist(), "mean_drop": float(drop.mean()), "sd_drop": float(drop.std()),
                                "p": float((1 + np.sum(v >= real)) / (1 + len(v))), "p_gauss": pg}
        print("  {:<20} AP {:.4f} (drop {:+.4f} +/- {:.4f}; permutation p = {:.3g}; predictive t p = {})".format(
            gname, v.mean(), drop.mean(), drop.std(), out["groups"][gname]["p"],
            "{:.2g}".format(pg) if pg is not None else "n/a"))
    if a.refit_perms:
        R.banner("Refitted C (gradient boosting, same folds) on real vs jointly shuffled scores")
        XB = sub[res6["features"]["B"]].to_numpy(float)
        t0 = time.time()
        b_ref = refit_ap(XB, np.zeros(len(sub)), y, w, folds)
        r_ref = refit_ap(XB, sh["real"].to_numpy(float), y, w, folds)
        nul = [refit_ap(XB, sh["joint_{}".format(i)].to_numpy(float), y, w, folds)
               for i in range(min(a.refit_perms, a.perms))]
        out["refit"] = {"B_like": b_ref, "real": r_ref, "joint_null": nul,
                        "p_joint": float((1 + np.sum(np.array(nul) >= r_ref)) / (1 + len(nul)))}
        print("  B (constant extra column) {:.4f}; C real {:.4f}; C shuffled {:.4f} +/- {:.4f}; p = {:.3g} ({:.0f} s)".format(
            b_ref, r_ref, np.mean(nul), np.std(nul), out["refit"]["p_joint"], time.time() - t0))
    R.save_json(out, R.out(a.context, "R07_shuffle.json"))
    R.write_table(pd.concat([sub[["key", "y"]], sh.drop(columns=["key"])], axis=1),
                  R.out(a.context, "shuffle_scores.csv.gz"), float_format="%.5g")
    print("Saved {}".format(R.out(a.context, "R07_shuffle.json")))


if __name__ == "__main__":
    main()
