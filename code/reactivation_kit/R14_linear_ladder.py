#!/usr/bin/env python3
"""
R14_linear_ladder.py -- the A / B / C ladder refitted with one well-regularised learner.

Why this step exists (added after the first full run). In R08 the L1 spacing rule
(A + band methylation, L1-logistic) beat gradient-boosted A, B and C, both in K562
(AP 0.079 vs 0.046) and in frozen HCT116 DKO (0.153 vs 0.091). With ~300 gained sites
among 1.5 million, boosting may not use the band features at all. So the rule's lead
could come from the flank bands, or only from the learner. This step asks the
decisive question again with the SAME linear learner on every rung:
  A_lin   = A
  B_lin   = A + band methylation + measured fraction            (same columns as B)
  C_lin   = B + the solver score of each fold's chosen scenario  (same columns as C)
  AS_lin  = A + the solver score, without bands
Penalty chosen inside each training set by inner chromosome folds; negatives
subsampled to --max-neg with weights that restore the prevalence. The same
chromosome folds and scenarios as R06. The final models are frozen and applied to
every external contrast: all sites, coordinates never in K562 training, and
chromosome-held-out fold models.

Run from meth-data:  python3 reactivation_kit/R14_linear_ladder.py
"""
import argparse
import glob
import os
import time

import numpy as np
import pandas as pd

import R08_spacing as R08
import rk_common as R
import rk_stats as RS

GRID = [0.001, 0.003, 0.01, 0.03, 0.1]
LIN = ["A_lin", "B_lin", "C_lin", "AS_lin"]
PAIRS = [("B_lin", "A_lin"), ("C_lin", "B_lin"), ("C_lin", "A_lin"), ("AS_lin", "A_lin"), ("A_lin", "A"),
         ("B_lin", "B")]
_G = {}


def cols_for(name, F, sv):
    return {"A_lin": F["A"], "B_lin": F["B"], "C_lin": F["B"] + [sv], "AS_lin": F["A"] + [sv]}[name]


def rows(df, idx, cols):
    return df.iloc[idx, [df.columns.get_loc(c) for c in cols]].to_numpy(float)


def fit_l1_sub(Xs, ys, ws, gs):
    scores = {}
    for C_ in GRID:
        pred = np.zeros(len(ys))
        for g in np.unique(gs):
            tr, te = gs != g, gs == g
            m = R08.l1_pipeline(C_).fit(Xs[tr], ys[tr], lr__sample_weight=ws[tr])
            pred[te] = m.decision_function(Xs[te])
        scores[C_] = RS.ap_w(ys, ws, RS.RankCache(pred))
    best = max(scores, key=scores.get)
    return R08.l1_pipeline(best).fit(Xs, ys, lr__sample_weight=ws), best, scores


def task(t):
    name, k = t
    df, y, lab, folds, F, sel = _G["df"], _G["y"], _G["lab"], _G["folds"], _G["F"], _G["sel"]
    sv = sel["final"]["solver"] if k == "all" else sel["per_fold"][str(k)]["solver"]
    cols = cols_for(name, F, sv)
    tr = np.flatnonzero(lab if k == "all" else lab & (folds != k))
    rng = np.random.default_rng(R.SEED + (99 if k == "all" else int(k)))
    pos, neg = tr[y[tr] == 1], tr[y[tr] == 0]
    frac = 1.0
    if len(neg) > _G["max_neg"]:
        frac = _G["max_neg"] / len(neg)
        neg = np.sort(rng.choice(neg, _G["max_neg"], replace=False))
    idx = np.sort(np.r_[pos, neg])
    ws = np.where(y[idx] == 1, 1.0, 1.0 / frac)
    m, C_, sc = fit_l1_sub(rows(df, idx, cols), y[idx], ws, folds[idx])
    if k == "all":
        return t, None, None, m, C_, cols
    te = np.flatnonzero(folds == k)
    return t, te, m.decision_function(rows(df, te, cols)), m, C_, cols


def print_boot(res, title, names):
    print("  {}  (n = {:,}; gained = {:,})".format(title, res["n"], res["n_pos"]))
    for k in names:
        if k in res["models"]:
            v = res["models"][k]
            print("    {:<8} AP {:>24}   AUC {:>24}".format(k, R.fmt_ci(v["AP"]["est"], v["AP"]["ci"]),
                                                        R.fmt_ci(v["AUC"]["est"], v["AUC"]["ci"])))
    for k, v in res["diffs"].items():
        print("    {:<16} dAP {:>26} (p = {:.3g})".format(k, R.fmt_ci(v["AP"]["est"], v["AP"]["ci"], 4),
                                                        v["AP"]["p_one_sided"] if v["AP"]["p_one_sided"] is not None
                                                        else np.nan))


def external(fz_lin, F, n_boot):
    out = {}
    for p in sorted(glob.glob(R.out("external", "*", "R11_external.json"))):
        r = R.load_json(p)
        name = r["contrast"]
        d = os.path.dirname(p)
        if not (os.path.exists(os.path.join(d, "cohort.pkl")) and os.path.exists(os.path.join(d, "predictions.csv.gz"))):
            continue
        coh = R.load_pkl(os.path.join(d, "cohort.pkl"))
        pr = pd.read_csv(os.path.join(d, "predictions.csv.gz"), dtype={"chrom": str})
        keep = [c for c in pr.columns if c.startswith(("dlogT_", "pred_", "heldout_")) or
                c in ("key", "k562_fold", "in_k562_training")]
        df = coh.merge(pr[keep], on="key", how="inner").reset_index(drop=True)
        lab = df.y.notna().to_numpy()
        y = df.y.fillna(0).to_numpy(float)
        P = {}
        for nm in LIN:
            cols = fz_lin["cols"][nm]
            if all(c in df.columns for c in cols):
                P[nm] = fz_lin["final"][nm].decision_function(df[cols].to_numpy(float))
        for g in ("A", "B", "C"):
            if "pred_" + g in df.columns:
                P[g] = df["pred_" + g].to_numpy(float)
        held = {nm: np.full(len(df), np.nan) for nm in LIN}
        fold = df.k562_fold.to_numpy()
        for k, models in fz_lin["folds"].items():
            ix = np.flatnonzero(fold == int(k))
            for nm, m in models.items():
                cols = fz_lin["fold_cols"][k][nm]
                if len(ix) and all(c in df.columns for c in cols):
                    held[nm][ix] = m.decision_function(df.iloc[ix][cols].to_numpy(float))
        R.banner("{} (frozen linear ladder)".format(name))
        res = {"contrast": name, "cell": r["config"]["cell"]}
        yl = y[lab]
        blocks = R.block_ids(df.chrom[lab], df.motif_center[lab])
        if yl.sum() < 10:
            print("  too few gained sites")
            continue
        pairs = [p_ for p_ in PAIRS if p_[0] in P and p_[1] in P]
        if r["config"]["cell"] == "HCT116":
            res["all"] = RS.block_bootstrap(yl, {k: v[lab] for k, v in P.items()}, blocks, pairs=pairs,
                                            n_boot=n_boot, metrics=("AP", "AUC"))
            print_boot(res["all"], "all silent motifs", list(P))
            un = ~df.in_k562_training.to_numpy(bool)[lab]
            if yl[un].sum() >= 10:
                res["unseen_coordinates"] = RS.block_bootstrap(
                    yl[un], {k: v[lab][un] for k, v in P.items()},
                    R.block_ids(df.chrom[lab][un], df.motif_center[lab][un]), pairs=pairs, n_boot=n_boot,
                    metrics=("AP", "AUC"))
                print_boot(res["unseen_coordinates"], "coordinates never in K562 training", list(P))
            strata = RS.make_strata(df[lab])
            res["strata"] = RS.strat_metrics(yl, {k: P[k][lab] for k in LIN if k in P}, strata, blocks,
                                             pairs=[("B_lin", "A_lin"), ("C_lin", "B_lin")], n_boot=n_boot)
            for k, v in res["strata"]["diffs"].items():
                print("    matched strata (all sites) {}: dAUC {} (p = {:.3g})".format(
                    k, R.fmt_ci(v["AUC_within"]["est"], v["AUC_within"]["ci"], 4), v["AUC_within"]["p_one_sided"]))
        hv = {k: v[lab] for k, v in held.items() if np.isfinite(v[lab]).all()}
        if len(hv) >= 2:
            res["chromosome_held_out"] = RS.block_bootstrap(
                yl, hv, blocks, pairs=[p_ for p_ in PAIRS if p_[0] in hv and p_[1] in hv], n_boot=n_boot,
                metrics=("AP", "AUC"))
            print_boot(res["chromosome_held_out"], "chromosome-held-out linear fold models", list(hv))
        R.save_json(res, os.path.join(d, "R14_linear.json"))
        out[name] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--context", default="K562_5aza")
    ap.add_argument("--max-neg", type=int, default=100000)
    ap.add_argument("--n-boot", type=int, default=R.N_BOOT)
    ap.add_argument("--procs", type=int, default=None)
    ap.add_argument("--external-only", action="store_true", help="reuse the frozen linear models, redo the external part")
    a = ap.parse_args()
    R.start_report("R14_linear_ladder")
    res6 = R.load_json(R.need(R.out(a.context, "R06_models.json"), "run R06_models.py"))
    F = res6["features"]
    path = R.out("frozen", "linear_ladder.joblib")
    import joblib
    if not a.external_only:
        coh = R.load_pkl(R.out(a.context, "cohort.pkl"))
        sol = R.load_pkl(R.out(a.context, "solver.pkl"))
        pred = pd.read_csv(R.out(a.context, "predictions.csv.gz"), dtype={"chrom": str})
        df = coh.merge(sol, on="key", how="left").merge(
            pred[["key", "fold", "pred_A", "pred_B", "pred_C"]], on="key", how="left").reset_index(drop=True)
        sp = R.out(a.context, "spacing_predictions.csv.gz")
        if os.path.exists(sp):
            df = df.merge(pd.read_csv(sp)[["key", "pred_L1"]], on="key", how="left")
        lab = df.y.notna().to_numpy()
        y = df.y.fillna(0).to_numpy(float)
        folds = df.fold.to_numpy().astype(int)
        _G.update({"df": df, "y": y, "lab": lab, "folds": folds, "F": F, "sel": res6["selection"],
                   "max_neg": a.max_neg})
        K = int(folds.max()) + 1
        R.banner("Linear ladder on {:,} K562 sites ({:,} gained); same folds and scenarios as R06".format(
            int(lab.sum()), int(y[lab].sum())))
        tasks = [(nm, k) for nm in LIN for k in list(range(K)) + ["all"]]
        t0 = time.time()
        P = {nm: np.full(len(df), np.nan) for nm in LIN}
        final, folds_m, fold_cols, pen = {}, {str(k): {} for k in range(K)}, {str(k): {} for k in range(K)}, {}
        with R.pool(a.procs) as pool:
            for i, (t, te, pr_, m, C_, cols) in enumerate(pool.imap_unordered(task, tasks, chunksize=1)):
                nm, k = t
                pen.setdefault(nm, {})[str(k)] = C_
                if k == "all":
                    final[nm] = m
                    continue
                P[nm][te] = pr_
                folds_m[str(k)][nm] = m
                fold_cols[str(k)][nm] = cols
                print("    {}/{} fits ({:.0f} s)".format(i + 1, len(tasks), time.time() - t0), flush=True)
        print("  penalties chosen (C): " + "; ".join("{} {}".format(nm, sorted(set(v.values()))) for nm, v in pen.items()))
        scores = {nm: P[nm][lab] for nm in LIN}
        for g in ("A", "B", "C"):
            scores[g] = df["pred_" + g].to_numpy(float)[lab]
        if "pred_L1" in df:
            scores["L1 rule"] = df.pred_L1.to_numpy(float)[lab]
        yl = y[lab]
        blocks = R.block_ids(df.chrom[lab], df.motif_center[lab])
        R.banner("K562, held-out chromosomes")
        boot = RS.block_bootstrap(yl, scores, blocks, pairs=[p for p in PAIRS if p[0] in scores and p[1] in scores],
                                  n_boot=a.n_boot, metrics=("AP", "AUC"))
        print_boot(boot, "all silent motifs", list(scores))
        strata = RS.make_strata(df[lab])
        st = RS.strat_metrics(yl, {k: scores[k] for k in LIN}, strata, blocks,
                              pairs=[("B_lin", "A_lin"), ("C_lin", "B_lin"), ("AS_lin", "A_lin")], n_boot=a.n_boot)
        for k, v in st["diffs"].items():
            print("    matched strata {}: dAUC {} (p = {:.3g})".format(
                k, R.fmt_ci(v["AUC_within"]["est"], v["AUC_within"]["ci"], 4), v["AUC_within"]["p_one_sided"]))
        hi = df.high_motif_meth.to_numpy(bool)[lab]
        sub = None
        if yl[hi].sum() >= 10:
            sub = RS.block_bootstrap(yl[hi], {k: scores[k][hi] for k in LIN}, R.block_ids(df.chrom[lab][hi],
                                     df.motif_center[lab][hi]), pairs=PAIRS[:4], n_boot=a.n_boot, metrics=("AP", "AUC"))
            print_boot(sub, "highly methylated motifs (>= {:.1f})".format(R.HIGH_MOTIF_METH), LIN)
        coefs = {}
        for nm in ("B_lin", "C_lin"):
            m = final[nm]
            ind = m.named_steps["imp"].indicator_
            names = list(cols_for(nm, F, res6["selection"]["final"]["solver"]))
            if ind is not None:
                names += ["missing_" + names[j] for j in ind.features_]
            coefs[nm] = sorted([(n_, float(c)) for n_, c in zip(names, m.named_steps["lr"].coef_[0]) if abs(c) > 1e-6],
                               key=lambda t: -abs(t[1]))
        print("  C_lin, strongest terms: " + ", ".join("{} {:+.2f}".format(n_, c) for n_, c in coefs["C_lin"][:12]))
        joblib.dump({"final": final, "folds": folds_m, "fold_cols": fold_cols,
                     "cols": {nm: cols_for(nm, F, res6["selection"]["final"]["solver"]) for nm in LIN},
                     "penalty": pen, "trained_on": a.context}, path)
        R.save_json({"file": path, "sha256": R.file_sha256(path)}, R.out("frozen", "linear_ladder_manifest.json"))
        R.save_json({"bootstrap": boot, "strata": st, "high_motif_meth": sub, "penalty": pen, "coefficients": coefs},
                    R.out(a.context, "R14_linear.json"))
        out = pd.DataFrame({"key": df.key, **{"pred_" + nm: P[nm] for nm in LIN}})
        R.write_table(out, R.out(a.context, "linear_predictions.csv.gz"), float_format="%.6g")
    man = R.load_json(R.need(R.out("frozen", "linear_ladder_manifest.json"), "run R14 without --external-only first"))
    if R.file_sha256(man["file"]) != man["sha256"]:
        raise SystemExit("linear_ladder.joblib changed since it was frozen -- re-run R14")
    ext = external(joblib.load(path), F, a.n_boot)
    print("\nSaved rk_out/{}/R14_linear.json and rk_out/external/<contrast>/R14_linear.json ({} contrasts)".format(
        a.context, len(ext)))


if __name__ == "__main__":
    main()
