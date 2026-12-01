#!/usr/bin/env python3
"""
06_kinetic_readouts.py -- the readout the paper says equilibrium data cannot
give: how long the model's protein takes to find each CTCF motif.

For the 2,093 published CTCF sites, in K562 and GM12878, on the published
landscape and parameters (D3D, koff0, kon, U_max = 1.5 kT), at three sliding
diffusivities D0 = 1e5, 1e6 (published), 1e7 bp^2/s:
  * search time: mean first-passage time to the motif (bound within +/- 6 bp),
    from a uniformly random bound start in the 10-kb window (exact linear solve);
  * residence: mean time a protein bound within +/- 50 bp stays there;
  * local occupancy (+/- 50 bp, exact closed form; does not depend on D0).
Then: does the search time depend on D0 (it must; occupancy cannot)? How far
does its K562-GM12878 difference decorrelate from the occupancy difference,
and over what distance does it integrate methylation?

    python3 strengthening_kit/06_kinetic_readouts.py               # self-test + all sites (~5-15 min, <=10 cores)
    python3 strengthening_kit/06_kinetic_readouts.py --selftest    # solver checks only (~1 min)
"""
import argparse
import multiprocessing as mp
import os
import time

import numpy as np
import pandas as pd
from scipy import stats

import sk_common as C
import sk_kinetics as K
import sk_wgbs as W

CELLS = ["K562", "GM12878"]
D0S = [1e5, 1e6, 1e7]
T5, T6, T7 = ("{:g}".format(v) for v in D0S)      # "100000", "1e+06", "1e+07"


def selftest():
    C.banner("Solver self-test (no data needed)")
    got, exp = K.selftest_analytic()
    ok1 = abs(got - exp) / exp < 0.01
    print("  flat landscape, no unbinding: mean first-passage time {:.4f} s vs analytic {:.4f} s -> {}".format(
        got, exp, "PASS" if ok1 else "FAIL"))
    r = K.selftest_simulation()
    z = (r["simulated"] - r["exact"]) / r["sem"]
    ok2 = abs(z) < 3.5
    print("  methylation-like landscape, full model: exact {:.4f} s vs simulation {:.4f} +/- {:.4f} s "
          "({} trajectories; z = {:+.1f}) -> {}".format(r["exact"], r["simulated"], r["sem"], r["n"], z,
                                                         "PASS" if ok2 else "FAIL"))
    return {"analytic": {"solver": got, "expected": exp, "pass": ok1}, "simulation": dict(r, z=z, passed=ok2)}


def _work(task):
    key, cell, U, centre, d0s, consts = task
    U = np.asarray(U, dtype=float)
    out = {"key": key, "cell": cell}
    for d0 in d0s:
        r = K.readouts(U, centre, d0, *consts, target_r=6, res_r=(50,))
        out["search_{:g}".format(d0)] = r["search_uniform"]
        out["search_eq_{:g}".format(d0)] = r["search_equilibrium"]
        out["res50_{:g}".format(d0)] = r["residence_50"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true", help="solver checks only")
    ap.add_argument("--max-sites", type=int, default=0, help="limit sites (testing)")
    a = ap.parse_args()
    C.start_report("06_kinetic_readouts")
    res = {"selftest": selftest()}
    if a.selftest:
        C.save_json(res, C.out("06_kinetic_readouts.json"))
        return
    cf = C.require_pipeline()
    import myc_facilitated_diffusion as m
    consts = (m.D3D_BP2_PER_S, m.K_OFF_0_PER_S, m.K_ON_PER_S)
    print("\n  constants: D3D = {:g} bp^2/s, koff0 = {:g} /s, kon = {:g} /s, U_max = {:g} kT".format(
        consts[0], consts[1], consts[2], m.U_MAX_KT))
    sites_csv = C.out("05", "sites_published.csv")
    pub = pd.read_csv("ctcf_anchored_scan.csv")
    mc = pub[pub.motif_has_cpg.astype(bool) & pub.motif_meth_K562.notna() & pub.motif_meth_GM12878.notna()].copy()
    mc["motif_center"] = mc.motif_center.astype(int)
    if a.max_sites:
        mc = mc.head(a.max_sites)
    idx = {c: W.load_extract(C.out("wgbs", "{}_rep1.csv.gz".format(c))) for c in CELLS}
    C.banner("Building landscapes for {} sites x 2 cell lines".format(len(mc)))
    tasks, local, t0 = [], [], time.time()
    for kind in ("interp", "sparse"):
        for r in mc.itertuples():
            c = int(r.motif_center)
            s, e = c - C.HALF_WIN, c + C.HALF_WIN
            key = "{}:{}".format(r.chrom, c)
            for cell in CELLS:
                w = W.window(idx[cell], r.chrom, s, e)
                if w is None or len(w["pos"]) < 2:
                    continue
                land = cf.build(kind, W.as_raw_df(r.chrom, w), s, e)
                U = land["U_x"].to_numpy()
                centre = c - s
                U32 = U.astype(np.float32)
                if kind == "interp":
                    w8 = np.exp(-U)
                    tau = w8.mean() / cf.K_OFF0
                    lo = (cf.K_ON / cf.K_OFF0) * w8[np.abs(land["pos"].to_numpy() - c) <= C.OCC_FLANK].sum() / len(w8) / (
                        1.0 + cf.K_ON * tau)
                    local.append({"key": key, "cell": cell, "local_occ": lo, "tau_eq": tau})
                    tasks.append((key, cell, U32, centre, D0S, consts))
                else:
                    tasks.append((key + "|sparse", cell, U32, centre, [1e6], consts))
    print("  {} solves queued ({:.0f} s)".format(len(tasks), time.time() - t0))
    C.banner("Solving ({} processes)".format(C.max_procs()))
    t0 = time.time()
    with mp.Pool(C.max_procs()) as pool:
        outl = []
        for i, o in enumerate(pool.imap_unordered(_work, tasks, chunksize=8)):
            outl.append(o)
            if (i + 1) % 1000 == 0:
                print("    {}/{} ({:.0f} s)".format(i + 1, len(tasks), time.time() - t0), flush=True)
    kin = pd.DataFrame(outl)
    loc = pd.DataFrame(local)
    dense = kin[~kin.key.str.endswith("|sparse")].merge(loc, on=["key", "cell"])
    sparse = kin[kin.key.str.endswith("|sparse")].copy()
    sparse["key"] = sparse.key.str.replace("|sparse", "", regex=False)

    def wide(df, cols):
        w = df.pivot(index="key", columns="cell", values=cols)
        w.columns = ["{}_{}".format(a_, b_) for a_, b_ in w.columns]
        return w.reset_index()

    dcols = [c for c in dense.columns if c not in ("key", "cell")]
    D = wide(dense, dcols)
    S = wide(sparse, ["search_" + T6])
    S.columns = ["key"] + ["sparse_" + c for c in S.columns[1:]]
    sites = pd.read_csv(sites_csv) if os.path.exists(sites_csv) else None
    D = D.merge(mc.assign(key=mc.chrom + ":" + mc.motif_center.astype(str))[["key", "log2_ratio", "cls"]], on="key")
    D = D.merge(S, on="key", how="left")
    if sites is not None:
        D = D.merge(sites[["site", "d_motif"] + ["d_raw{}".format(w) for w in C.WIDTHS]].rename(columns={"site": "key"}),
                    on="key", how="left")
    for d0 in D0S:
        t = "{:g}".format(d0)
        D["dlog_search_" + t] = np.log10(D["search_{}_K562".format(t)]) - np.log10(D["search_{}_GM12878".format(t)])
        D["dlog_res50_" + t] = np.log10(D["res50_{}_K562".format(t)]) - np.log10(D["res50_{}_GM12878".format(t)])
    D["dlog_search_sparse"] = np.log10(D["sparse_search_{}_K562".format(T6)]) - np.log10(D["sparse_search_{}_GM12878".format(T6)])
    D["d_local_occ"] = D.local_occ_K562 - D.local_occ_GM12878
    D.to_csv(C.out("06", "kinetic_sites.csv"), index=False, float_format="%.6g")

    C.banner("Results ({} sites)".format(len(D)))
    out = {"n_sites": int(len(D)), "constants": {"D3D": consts[0], "koff0": consts[1], "kon": consts[2],
                                                  "U_max": m.U_MAX_KT, "target_half_width_bp": 6}}
    print("  {:<10} {:>16} {:>16} {:>18} {:>22} {:>20}".format("D0", "median search K562", "median search GM",
                                                               "median |fold diff|", "rho(dlog search, dLO)",
                                                               "rho(dlog search, ChIP)"))
    for d0 in D0S:
        t = "{:g}".format(d0)
        dl = D["dlog_search_" + t]
        fold = float(np.median(10 ** np.abs(dl)))
        r_lo = C.spearman(dl, D.d_local_occ)[0]
        r_ch = C.spearman(dl, D.log2_ratio)[0]
        out["D0_" + t] = {"median_search_K562_s": float(D["search_{}_K562".format(t)].median()),
                          "median_search_GM12878_s": float(D["search_{}_GM12878".format(t)].median()),
                          "median_fold_difference": fold, "rho_with_delta_local_occupancy": r_lo,
                          "rho_with_chip_occupancy": r_ch,
                          "median_residence50_K562_s": float(D["res50_{}_K562".format(t)].median()),
                          "rho_res50_with_delta_local_occupancy": C.spearman(D["dlog_res50_" + t], D.d_local_occ)[0]}
        print("  {:<10} {:>16.3f} {:>16.3f} {:>18.3f} {:>+22.3f} {:>+20.3f}".format(
            t, out["D0_" + t]["median_search_K562_s"], out["D0_" + t]["median_search_GM12878_s"], fold, r_lo, r_ch))
    r_d0 = C.spearman(D["dlog_search_" + T5], D["dlog_search_" + T7])[0]
    ratio = float(D["search_{}_K562".format(T5)].median() / D["search_{}_K562".format(T7)].median())
    out["D0_dependence"] = {"rho_dlog_search_D0_1e5_vs_1e7": r_d0, "median_search_ratio_1e5_over_1e7": ratio}
    print("\n  D0 dependence: median search time changes {:.1f}-fold between D0 = 1e5 and 1e7 bp^2/s; the K562-GM12878 "
          "differences at the two D0 correlate at rho = {:+.3f}. Local occupancy does not change with D0 at all.".format(
              ratio, r_d0))
    if "d_raw100" in D:
        print("\n  Over what distance does each readout integrate methylation? rho with delta CpG average within +/- w:")
        print("  {:>8} {:>22} {:>22} {:>22}".format("w (bp)", "dlog search (D0=1e6)", "dlog search (D0=1e5)",
                                                  "delta local occupancy"))
        kern = []
        for w in C.WIDTHS:
            col = "d_raw{}".format(w)
            row = {"w": w, "search_1e6": C.spearman(D["dlog_search_" + T6], D[col])[0],
                   "search_1e5": C.spearman(D["dlog_search_" + T5], D[col])[0],
                   "local_occ": C.spearman(D.d_local_occ, D[col])[0]}
            kern.append(row)
            print("  {:>8} {:>+22.3f} {:>+22.3f} {:>+22.3f}".format(w, row["search_1e6"], row["search_1e5"], row["local_occ"]))
        out["scale_kernel"] = kern
        for k in ("search_1e6", "local_occ"):
            best = max(kern, key=lambda r: abs(r[k]))
            out["best_scale_" + k] = best["w"]
        print("  strongest at +/-{} bp for the search time and +/-{} bp for local occupancy".format(
            out["best_scale_search_1e6"], out["best_scale_local_occ"]))
    r_sp = C.spearman(D.dlog_search_sparse, D["dlog_search_" + T6])[0]
    out["sparse"] = {"rho_with_interpolated": r_sp,
                     "median_fold_difference": float(np.median(10 ** np.abs(D.dlog_search_sparse.dropna())))}
    print("\n  sparse landscape (methylation only at CpGs), D0 = 1e6: median fold difference {:.3f}; rho with the "
          "interpolated landscape {:+.3f}".format(out["sparse"]["median_fold_difference"], r_sp))
    lo_r2 = out["D0_" + T6]["rho_with_delta_local_occupancy"] ** 2
    print("\n  Reading: a kinetic measurement of site-finding time would carry information beyond occupancy "
          "(about {:.0%} of its rank variance is not shared with the local-occupancy difference at D0 = 1e6), and it "
          "is the only readout here that depends on the sliding diffusivity.".format(1 - lo_r2))
    res["results"] = out
    C.save_json(res, C.out("06_kinetic_readouts.json"))
    print("\nSaved sk_out/06_kinetic_readouts.json and sk_out/06/kinetic_sites.csv")


if __name__ == "__main__":
    main()
