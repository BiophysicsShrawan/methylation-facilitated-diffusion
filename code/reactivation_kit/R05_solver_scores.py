#!/usr/bin/env python3
"""
R05_solver_scores.py -- the solver feature of model C for every cohort site:
pre-treatment search time and its change under each demethylation scenario
(f = 0.25, 0.5, 0.75, 1.0; D0 = 1e5, 1e6, 1e7), plus the closed-form local
occupancy change (expected-null companion). Only pre-treatment methylation is
used.

Run from meth-data:  python3 reactivation_kit/R05_solver_scores.py [--context K562_5aza]
~15 ms per site per process at the 10-kb window (about 10-20 min for 400k sites on 10 processes).
Output: rk_out/<context>/solver.pkl
"""
import argparse

import numpy as np

import rk_common as R
import rk_score as RK


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--context", default="K562_5aza")
    ap.add_argument("--half-window", type=int, default=R.HALF_WIN)
    ap.add_argument("--reliability", type=int, default=3000,
                    help="sites scored from each WGBS replicate separately (0 to skip)")
    a = ap.parse_args()
    R.start_report("R05_solver_scores_" + a.context)
    ctx = R.load_context(a.context)
    coh = R.load_pkl(R.need(R.out(a.context, "cohort.pkl"), "run R04_build_cohort.py"))
    R.banner("Solver scores for {:,} sites ({} processes, window +/- {} bp)".format(len(coh), R.max_procs(),
                                                                                   a.half_window))
    t = R.timer()
    sol = RK.run(coh, ctx["meth"], half=a.half_window, label="sites")
    print("  done in {}".format(t()))
    cols = [R.solver_col(f, d0) for f, d0 in R.variants()]
    print("  median change in log2 search time (f x D0):")
    for f in R.F_GRID:
        print("    f = {:.2f}: ".format(f) + "  ".join("D0 {:.0e}: {:+.3f}".format(d0, np.nanmedian(sol[R.solver_col(f, d0)]))
                                                    for d0 in R.D0_GRID))
    corr = sol[cols].corr(method="spearman")
    print("  Spearman between variants: min {:.3f}".format(np.nanmin(corr.to_numpy())))
    rel = {}
    if a.reliability and len(ctx.get("meth_sources") or []) >= 2:
        R.banner("Replicate reliability of the solver feature ({} random sites)".format(a.reliability))
        sub = coh.sample(n=min(a.reliability, len(coh)), random_state=R.SEED)
        reps = [R.data("meth", s["name"]) for s in ctx["meth_sources"][:2]]
        s1 = RK.run(sub, reps[0], half=a.half_window, label="rep1")
        s2 = RK.run(sub, reps[1], half=a.half_window, label="rep2")
        from scipy import stats
        for c in [R.solver_col(*R.DEFAULT_VARIANT), R.occ_col(R.DEFAULT_VARIANT[0])]:
            x, y = s1[c].to_numpy(float), s2[c].to_numpy(float)
            ok = np.isfinite(x) & np.isfinite(y)
            rel[c] = float(stats.spearmanr(x[ok], y[ok])[0])
            print("  {}: rep1 vs rep2 Spearman {:.3f}".format(c, rel[c]))
    R.save_pkl(sol, R.out(a.context, "solver.pkl"))
    R.save_json({"half_window": a.half_window, "constants": R.consts(), "variants": cols,
                 "reliability_rep1_vs_rep2": rel, "n": int(len(sol))}, R.out(a.context, "R05_solver.json"))
    print("Saved {}".format(R.out(a.context, "solver.pkl")))


if __name__ == "__main__":
    main()
