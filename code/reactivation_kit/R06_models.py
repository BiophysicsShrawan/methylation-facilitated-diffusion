#!/usr/bin/env python3
"""
R06_models.py -- A vs B vs C on held-out K562 chromosomes (the decisive
comparison is C vs B), then the frozen models for the external test.

  * 5 chromosome-grouped folds (each chromosome predicted by models that never saw it);
  * inside each training set, the demethylation scenario (f, D0) of C is chosen by inner chromosome folds
    (rk_models.select_variant); C_fix uses the pre-specified f = 0.5, D0 = 1e6 without selection;
  * gradient boosting (primary) and spline-logistic (secondary) learners;
  * metrics on pooled out-of-fold predictions: average precision (primary), ROC-AUC, precision at k
    (k = number of gained sites); 10-Mb block bootstrap CIs and paired differences; chromosome jackknife;
    metrics within matched strata (motif score x accessibility x average methylation x motif methylation);
    the pre-defined highly-methylated-motif subgroup; CpG-free motifs; continuous gain (Spearman).
  * frozen: final models fitted on all K562 sites (scenario chosen on all K562), plus the five fold models
    (for the chromosome-held-out external test), saved with their feature lists and a SHA-256 manifest.

Run from meth-data:  python3 reactivation_kit/R06_models.py [--context K562_5aza] [--label y]
"""
import argparse
import os
import time

import numpy as np

import rk_common as R
import rk_models as RMd
import rk_stats as RS

_G = {}
PAIRS = [("B", "A"), ("C", "B"), ("C", "A"), ("Cfix", "B"), ("Cocc", "B"), ("B_spline", "A_spline"),
         ("C_spline", "B_spline")]


def design(spec):
    if spec == "A":
        return _G["XA"]
    if spec == "B":
        return _G["XB"]
    _, col = spec.split(":", 1)
    return np.column_stack([_G["XB"], _G["S"][col]])


def task(t):
    X = design(t["design"])
    y, lab, folds = _G["y"], _G["lab"], _G["folds"]
    k, g = t["k"], t.get("g")
    if k == "all":
        tr, te = lab, None
    elif g is None:
        tr, te = lab & (folds != k), folds == k
    else:
        tr, te = lab & (folds != k) & (folds != g), lab & (folds == g)
    m = RMd.fit(t["kind"], X[tr], y[tr], seed=R.SEED)
    pred = RMd.predict(m, X[te]) if te is not None else None
    return t, (np.flatnonzero(te) if te is not None else None), pred, (m if g is None else None)


def run_tasks(tasks, procs, label):
    t0 = time.time()
    out = []
    with R.pool(procs) as P:
        for i, r in enumerate(P.imap_unordered(task, tasks, chunksize=1)):
            out.append(r)
            print("    {} {}/{} fits ({:.0f} s)".format(label, i + 1, len(tasks), time.time() - t0), flush=True)
    return out


def print_boot(res, title):
    print("  {}  (n = {:,}; gained = {:,}; prevalence {:.3%})".format(title, res["n"], res["n_pos"], res["prevalence"]))
    print("  {:<10} {:>26} {:>26} {:>26}".format("model", "AP [95% CI]", "ROC-AUC [95% CI]", "P@k [95% CI]"))
    for k, v in res["models"].items():
        print("  {:<10} {:>26} {:>26} {:>26}".format(k, R.fmt_ci(v["AP"]["est"], v["AP"]["ci"]),
                                                   R.fmt_ci(v["AUC"]["est"], v["AUC"]["ci"]),
                                                   R.fmt_ci(v["P@k"]["est"], v["P@k"]["ci"])))
    for k, v in res["diffs"].items():
        print("  {:<18} dAP {:>24} (p = {:.3g})   dAUC {:>24}".format(
            k, R.fmt_ci(v["AP"]["est"], v["AP"]["ci"]), v["AP"]["p_one_sided"] or float("nan"),
            R.fmt_ci(v["AUC"]["est"], v["AUC"]["ci"])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--context", default="K562_5aza")
    ap.add_argument("--label", default="y", choices=["y", "y_strict", "y_lenient", "y_z2"])
    ap.add_argument("--n-boot", type=int, default=R.N_BOOT)
    ap.add_argument("--procs", type=int, default=None)
    ap.add_argument("--no-spline", action="store_true")
    a = ap.parse_args()
    tag = "" if a.label == "y" else "_" + a.label
    R.start_report("R06_models_" + a.context + tag)
    coh = R.load_pkl(R.need(R.out(a.context, "cohort.pkl"), "run R04"))
    sol = R.load_pkl(R.need(R.out(a.context, "solver.pkl"), "run R05"))
    df = coh.merge(sol, on="key", how="left").reset_index(drop=True)
    lab = df[a.label].notna().to_numpy()
    y = df[a.label].fillna(0).to_numpy(float)
    F = RMd.feature_sets(df.columns)
    scols = [R.solver_col(f, d0) for f, d0 in R.variants()]
    ocols = [R.occ_col(f) for f in R.F_GRID]
    folds, cmap = RMd.assign_folds(df.chrom.to_numpy(), np.where(lab, y, np.nan))
    _G.update({"XA": df[F["A"]].to_numpy(float), "XB": df[F["B"]].to_numpy(float), "y": y, "lab": lab,
               "folds": folds, "S": {c: df[c].to_numpy(float) for c in scols + ocols}})
    K = R.N_FOLDS
    default_s, default_o = R.solver_col(*R.DEFAULT_VARIANT), R.occ_col(R.DEFAULT_VARIANT[0])
    R.banner("Data: {:,} cohort sites, {:,} with a binary outcome ({:,} gained); {} features in A, {} in B".format(
        len(df), int(lab.sum()), int(y[lab].sum()), len(F["A"]), len(F["B"])))
    for j in range(K):
        sel = folds == j
        print("  fold {}: {} -- {:,} sites, {:,} gained".format(
            j, ",".join(sorted([c for c, v in cmap.items() if v == j], key=R.chrom_key)), int((sel & lab).sum()),
            int(y[sel & lab].sum())))

    R.banner("Stage 1: A and B in every fold; B inside every training set (for the scenario choice)")
    kinds = ["gbm"] + ([] if a.no_spline else ["spline"])
    t1 = []
    for k in range(K):
        for kind in kinds:
            for d in ("A", "B"):
                t1.append({"kind": kind, "design": d, "k": k, "name": d + ("" if kind == "gbm" else "_spline")})
        for g in range(K):
            if g != k:
                t1.append({"kind": "gbm", "design": "B", "k": k, "g": g, "name": "B_inner"})
    res1 = run_tasks(t1, a.procs, "stage 1")
    n = len(df)
    P = {}
    fold_models = {k: {} for k in range(K)}
    inner = {}
    for t, idx, pred, m in res1:
        if t.get("g") is None:
            P.setdefault(t["name"], np.full(n, np.nan))[idx] = pred
            fold_models[t["k"]][t["name"]] = m
        else:
            inner[(t["k"], t["g"])] = (idx, pred)

    R.banner("Stage 2: demethylation scenario chosen inside each training set")
    sel = {}
    for k in range(K):
        tr = np.flatnonzero(lab & (folds != k))
        b_oof = np.full(n, np.nan)
        for g in range(K):
            if g != k:
                idx, pred = inner[(k, g)]
                b_oof[idx] = pred
        vs, info = RMd.select_variant(y[tr], b_oof[tr], {c: _G["S"][c][tr] for c in scols}, scols, folds[tr],
                                      default=default_s)
        vo, info_o = RMd.select_variant(y[tr], b_oof[tr], {c: _G["S"][c][tr] for c in ocols}, ocols, folds[tr],
                                        default=default_o)
        sel[k] = {"solver": vs, "occ": vo, "solver_info": info, "occ_info": info_o}
        print("  fold {}: search-time scenario {} (inner AP {:.4f} vs B alone {:.4f}); occupancy {}".format(
            k, vs, info["ap_by_variant"][vs], info["ap_B_only"], vo))

    R.banner("Stage 3: C, C_fix, C_occ in every fold")
    t3 = []
    for k in range(K):
        t3 += [{"kind": "gbm", "design": "C:" + sel[k]["solver"], "k": k, "name": "C"},
               {"kind": "gbm", "design": "C:" + default_s, "k": k, "name": "Cfix"},
               {"kind": "gbm", "design": "Cocc:" + sel[k]["occ"], "k": k, "name": "Cocc"}]
        if not a.no_spline:
            t3.append({"kind": "spline", "design": "C:" + sel[k]["solver"], "k": k, "name": "C_spline"})
    for t, idx, pred, m in run_tasks(t3, a.procs, "stage 3"):
        P.setdefault(t["name"], np.full(n, np.nan))[idx] = pred
        fold_models[t["k"]][t["name"]] = m

    R.banner("Final models on all K562 sites (frozen)")
    lab_idx = np.flatnonzero(lab)
    vs_all, info_all = RMd.select_variant(y[lab_idx], P["B"][lab_idx], {c: _G["S"][c][lab_idx] for c in scols},
                                          scols, folds[lab_idx], default=default_s)
    vo_all, info_o_all = RMd.select_variant(y[lab_idx], P["B"][lab_idx], {c: _G["S"][c][lab_idx] for c in ocols},
                                            ocols, folds[lab_idx], default=default_o)
    print("  frozen scenario: {} (search time), {} (occupancy)".format(vs_all, vo_all))
    tf = [{"kind": "gbm", "design": "A", "k": "all", "name": "A"},
          {"kind": "gbm", "design": "B", "k": "all", "name": "B"},
          {"kind": "gbm", "design": "C:" + vs_all, "k": "all", "name": "C"},
          {"kind": "gbm", "design": "C:" + default_s, "k": "all", "name": "Cfix"},
          {"kind": "gbm", "design": "Cocc:" + vo_all, "k": "all", "name": "Cocc"}]
    if not a.no_spline:
        tf += [{"kind": "spline", "design": d if d in ("A", "B") else "C:" + vs_all, "k": "all",
                "name": d + "_spline"} for d in ("A", "B", "C")]
    final = {}
    for t, _, _, m in run_tasks(tf, a.procs, "final"):
        final[t["name"]] = m

    R.banner("Out-of-fold performance (each chromosome predicted by models that never saw it)")
    names = [k for k in ["A", "B", "C", "Cfix", "Cocc", "A_spline", "B_spline", "C_spline"] if k in P]
    yl = y[lab]
    blocks = R.block_ids(df.chrom[lab], df.motif_center[lab])
    scores = {k: P[k][lab] for k in names}
    boot = RS.block_bootstrap(yl, scores, blocks, pairs=[p for p in PAIRS if p[0] in P and p[1] in P],
                              n_boot=a.n_boot)
    print_boot(boot, "all silent motifs")
    jk = RS.jackknife(yl, {k: scores[k] for k in ("A", "B", "C")}, df.chrom[lab].to_numpy(),
                      pairs=[("B", "A"), ("C", "B")])
    for k, v in jk["diffs"].items():
        est = boot["diffs"][k]["AP"]["est"]
        print("  chromosome jackknife {}: dAP {:+.4f}, jackknife 95% interval [{:+.4f}, {:+.4f}] ({} chromosomes)".format(
            k, est, est - 1.96 * v["se"], est + 1.96 * v["se"], v["n"]))
    per_fold = {}
    for j in range(K):
        s = folds[lab] == j
        per_fold[j] = {k: RS.metrics_point(yl[s], scores[k][s])["AP"] for k in ("A", "B", "C")}
        print("  fold {} AP: A {:.4f}, B {:.4f}, C {:.4f}".format(j, *[per_fold[j][k] for k in ("A", "B", "C")]))

    R.banner("Matched strata: motif score x accessibility x average methylation x motif methylation")
    strata = RS.make_strata(df[lab])
    st = RS.strat_metrics(yl, {k: scores[k] for k in ("A", "B", "C", "Cocc")}, strata, blocks,
                          pairs=[("B", "A"), ("C", "B"), ("C", "A")], n_boot=a.n_boot)
    print("  {} informative strata, {:,} sites, {:,} gained".format(st["n_strata_informative"],
                                                                   st["n_sites_informative"], st["n_pos_informative"]))
    for k, v in st["models"].items():           # (per-model AP_within CIs are biased in small strata; differences are not)
        print("  {:<6} within-stratum AUC {:>24}   AP {:.3f}".format(k, R.fmt_ci(v["AUC_within"]["est"], v["AUC_within"]["ci"]),
                                                                    v["AP_within"]["est"]))
    for k, v in st["diffs"].items():
        print("  {:<6} dAUC {:>24} (p = {:.3g})   dAP {:>24} (p = {:.3g})".format(
            k, R.fmt_ci(v["AUC_within"]["est"], v["AUC_within"]["ci"]), v["AUC_within"]["p_one_sided"] or np.nan,
            R.fmt_ci(v["AP_within"]["est"], v["AP_within"]["ci"]), v["AP_within"]["p_one_sided"] or np.nan))

    subsets = {}
    for nm, mask in (("highly methylated motif (>= {:.1f})".format(R.HIGH_MOTIF_METH), df.high_motif_meth.to_numpy(bool)),
                     ("CpG-free motif", (df.n_cpg_motif_seq == 0).to_numpy())):
        mk = mask[lab]
        if yl[mk].sum() >= 10 and (1 - yl[mk]).sum() >= 10:
            R.banner("Subgroup: " + nm)
            bsub = RS.block_bootstrap(yl[mk], {k: scores[k][mk] for k in ("A", "B", "C", "Cocc")},
                                      R.block_ids(df.chrom[lab][mk], df.motif_center[lab][mk]),
                                      pairs=[("B", "A"), ("C", "B"), ("C", "A")], n_boot=a.n_boot)
            print_boot(bsub, nm)
            subsets[nm] = bsub

    R.banner("Continuous gain (all cohort sites, ambiguous included)")
    cont = {}
    for k in ("A", "B", "C"):
        cont[k] = {"all": RS.spearman(P[k], df.gain), "binary_set": RS.spearman(P[k][lab], df.gain[lab])}
        print("  {}: Spearman with log2 gain {:+.3f} (all, n = {:,}); {:+.3f} (binary set)".format(
            k, cont[k]["all"]["rho"], cont[k]["all"]["n"], cont[k]["binary_set"]["rho"]))

    R.banner("Matched comparison for the main figure (top vs bottom third within strata)")
    msw = {}
    sv = -df[vs_all].to_numpy(float)[lab]                      # faster predicted arrival = stronger
    for nm, sc in (("C", scores["C"]), ("B", scores["B"]), ("solver", sv)):
        r = RS.matched_strong_weak(yl, sc, strata, blocks, n_boot=a.n_boot)
        labels = r.pop("labels")
        lab_full = np.zeros(n, int)
        lab_full[lab] = labels
        df["strongweak_" + nm] = lab_full
        msw[nm] = r
        print("  by {:<7} predicted strong {:.4f} [{:.4f}, {:.4f}] (n {:,}) vs weak {:.4f} [{:.4f}, {:.4f}] (n {:,}); "
              "difference {:+.4f} (p = {:.3g})".format(nm, r["strong"]["frac"], *r["strong"]["ci"], r["strong"]["n"],
                                                     r["weak"]["frac"], *r["weak"]["ci"], r["weak"]["n"],
                                                     r["difference"]["est"], r["difference"]["p_one_sided"]))

    pred = df[["key", "chrom", "motif_center", "motif_start", "motif_strand", "label", "y", "y_strict", "y_lenient",
               "y_z2", "gain", "gain_z", "gain_se", "motif_rel", "motif_meth_mean", "n_cpg_motif_seq", "access_pct",
               "ctrl_rpm_pct", "avg_meth_100", "avg_meth_1kb", "high_motif_meth", vs_all, default_s] +
              [c for c in df.columns if c.startswith("strongweak_")]].copy()
    pred["fold"] = folds
    for k in names:
        pred["pred_" + k] = P[k]
    R.write_table(pred, R.out(a.context, "predictions{}.csv.gz".format(tag)), float_format="%.6g")
    res = {"context": a.context, "label": a.label, "n_sites": int(len(df)), "n_binary": int(lab.sum()),
           "n_gained": int(yl.sum()), "features": F, "fold_map": cmap,
           "selection": {"per_fold": {str(k): v for k, v in sel.items()},
                         "final": {"solver": vs_all, "occ": vo_all, "solver_info": info_all, "occ_info": info_o_all}},
           "bootstrap": boot, "jackknife": jk, "per_fold_ap": per_fold, "strata": st, "subgroups": subsets,
           "continuous": cont, "matched_strong_weak": msw, "settings": R.settings()}
    R.save_json(res, R.out(a.context, "R06_models{}.json".format(tag)))
    if a.label == "y":
        import joblib
        os.makedirs(R.out("frozen"), exist_ok=True)
        path = R.out("frozen", "frozen_models.joblib")
        solver_meta = R.load_json(R.out(a.context, "R05_solver.json"), {})
        joblib.dump({"final": final, "folds": fold_models, "features": F, "fold_map": cmap,
                     "selection": {"per_fold": {k: {"solver": v["solver"], "occ": v["occ"]} for k, v in sel.items()},
                                   "final": {"solver": vs_all, "occ": vo_all}},
                     "default_solver": default_s, "half_window": solver_meta.get("half_window", R.HALF_WIN),
                     "settings": R.settings(), "consts": R.consts(), "trained_on": a.context,
                     "train_keys": df.key[lab].tolist(), "created": time.strftime("%Y-%m-%d %H:%M:%S")}, path)
        R.save_json({"file": path, "sha256": R.file_sha256(path), "solver_scenario": vs_all,
                     "occupancy_scenario": vo_all, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                     "features": F}, R.out("frozen", "frozen_manifest.json"))
        print("\nFrozen models: {} (SHA-256 in rk_out/frozen/frozen_manifest.json)".format(path))
    print("Saved {}".format(R.out(a.context, "R06_models{}.json".format(tag))))


if __name__ == "__main__":
    main()
