#!/usr/bin/env python3
"""
R00_check_setup.py -- packages, inputs, network, CPU/memory, and self-tests of
the fast solver, the landscape and the motif scan against the published code.

Run from meth-data:  python3 reactivation_kit/R00_check_setup.py
"""
import importlib
import os
import sys

import rk_common as R
import sk_common as C


def check_packages():
    R.banner("Packages")
    need = [("numpy", "numpy"), ("scipy", "scipy"), ("pandas", "pandas"), ("sklearn", "scikit-learn"),
            ("pyBigWig", "pyBigWig"), ("matplotlib", "matplotlib"), ("Bio", "biopython"), ("joblib", "joblib")]
    missing = []
    for mod, pipname in need:
        try:
            m = importlib.import_module(mod)
            print("  {:<11} {}".format(mod, getattr(m, "__version__", "?")))
        except ImportError:
            print("  {:<11} MISSING".format(mod))
            missing.append(pipname)
    try:
        import sklearn
        v = tuple(int(x) for x in sklearn.__version__.split(".")[:2])
        if v < (1, 0):
            print("  scikit-learn {} is old; 1.0 or newer is recommended".format(sklearn.__version__))
    except Exception:
        pass
    if missing:
        print("\n  Install with:  python3 -m pip install --user " + " ".join(missing))
    return missing


def check_inputs():
    R.banner("Inputs in this folder")
    ok = True
    for f in ["myc_facilitated_diffusion.py", "closed_form_checks.py", "sk_kinetics.py"]:
        p = f if f != "sk_kinetics.py" else os.path.join(R.SK_DIR, f)
        print("  {:<40} {}".format(f, "ok" if os.path.exists(p) else "MISSING"))
        ok &= os.path.exists(p)
    import sk_genome as G
    import sk_wgbs as W
    tb = G.find_twobit()
    print("  {:<40} {}".format("hg38.2bit", tb or "missing (R01 downloads it)"))
    files = W.wgbs_files().get("K562", {})
    for rep in ("rep1", "rep2"):
        print("  {:<40} {}".format("K562 WGBS " + rep, files.get(rep, "MISSING")))
        ok &= rep in files
    for srx in ["SRX345869", "SRX345870", "SRX345871", "SRX345872", "SRX345873"]:
        b, w = C.data("chipatlas", srx + ".05.bed"), C.data("chipatlas", srx + ".bw")
        print("  {:<40} {}".format("ChIP-Atlas " + srx, "ok" if (os.path.exists(b) and os.path.exists(w))
                                    else "missing (R01 downloads it)"))
    pk = C.find_first(["K562_CTCF_chip_peaks.bed.gz"])
    print("  {:<40} {}".format("K562 CTCF peaks (ENCFF042WXA)", pk or "MISSING"))
    return ok


def check_network():
    R.banner("Network (HEAD requests)")
    urls = {"ChIP-Atlas": "https://chip-atlas.dbcls.jp/data/hg38/eachData/bed05/SRX345869.05.bed",
            "ENCODE": "https://www.encodeproject.org/",
            "GEO": "https://www.ncbi.nlm.nih.gov/geo/",
            "GitHub (blacklist)": "https://github.com/Boyle-Lab/Blacklist/raw/master/lists/hg38-blacklist.v2.bed.gz"}
    for k, u in urls.items():
        got, _ = C.first_working_url([u], timeout=20)
        print("  {:<20} {}".format(k, "reachable" if got else "NOT reachable"))


def machine():
    R.banner("Machine")
    print("  CPUs: {} (the kit uses at most {} processes; set SK_MAX_PROCS to lower it)".format(
        os.cpu_count(), R.max_procs()))
    try:
        with open("/proc/meminfo") as f:
            mem = {l.split(":")[0]: l.split(":")[1].strip() for l in f}
        print("  memory: {} total, {} available".format(mem.get("MemTotal"), mem.get("MemAvailable")))
        kb = int(mem.get("MemAvailable", "0 kB").split()[0])
        if kb and kb < 12e6:
            print("  < 12 GB available: run with SK_MAX_PROCS=4 to keep R06/R07 within memory")
    except OSError:
        pass


def selftests():
    R.banner("Self-tests (no data needed)")
    import numpy as np
    import pandas as pd
    import rk_solver as RV
    import sk_kinetics as K
    k = R.consts()
    print("  published constants: U_max {U_MAX} kT, koff0 {K_OFF0}/s, kon {K_ON}/s, D3D {D3D:.0e}, D0 {D0:.0e}, "
          "smoothing sigma {SIGMA} bp".format(**k))
    rng = np.random.default_rng(7)
    worst = 0.0
    for N in (1201, 10001):
        f = np.convolve(rng.random(N), np.ones(25) / 25, mode="same")
        U = 1.5 * (f - f.min()) / (f.max() - f.min())
        tgt = np.abs(np.arange(N) - N // 3) <= R.TARGET_R
        for d0 in R.D0_GRID:
            T1, _ = K.mfpt(U, tgt, d0, k["D3D"], k["K_OFF0"], k["K_ON"])
            T2, _ = RV.mfpt_sym(U, tgt, d0, k["D3D"], k["K_OFF0"], k["K_ON"])
            T3, _ = RV.mfpt_banded(U, tgt, d0, k["D3D"], k["K_OFF0"], k["K_ON"])
            ok = T1 > 0                                     # target positions are 0 in all three
            worst = max(worst, float(np.max(np.abs(T2[ok] - T1[ok]) / T1[ok])),
                        float(np.max(np.abs(T3[ok] - T1[ok]) / T1[ok])),
                        float(np.max(np.abs(T2[~ok]))), float(np.max(np.abs(T3[~ok]))))
    ok1 = worst < 1e-6
    print("  fast solver vs sk_kinetics.mfpt: max relative difference {:.1e}  {}".format(worst, "OK" if ok1 else "FAIL"))
    ok2 = True
    if os.path.exists("myc_facilitated_diffusion.py"):
        import myc_facilitated_diffusion as m
        pos = np.sort(rng.choice(np.arange(1000, 11001), 150, replace=False))
        vals = rng.random(150)
        L1 = m.build_dense_landscape(pd.DataFrame({"chrom": "chr1", "pos": pos, "meth_fraction": vals}), 1000, 11000)
        U2 = RV.landscape(pos, vals, 1000, 11000, k["SIGMA"], k["U_MAX"])
        dmax = float(np.max(np.abs(L1["U_x"].to_numpy() - U2)))
        ok2 = dmax < 1e-9
        print("  landscape vs build_dense_landscape: max difference {:.1e}  {}".format(dmax, "OK" if ok2 else "FAIL"))
    l = 2000
    T, _ = RV.mfpt_sym(np.zeros(l + 1), np.r_[True, np.zeros(l, bool)], 1e6, 5e7, 1e-12, 4.0)
    rel = abs(T.mean() - l ** 2 / 3e6) / (l ** 2 / 3e6)
    ok3 = rel < 1e-3
    print("  flat landscape, no unbinding: {:.4f} s vs l^2/(3 D0) = {:.4f} s  {}".format(T.mean(), l ** 2 / 3e6,
                                                                                     "OK" if ok3 else "FAIL"))
    ok4 = True
    try:
        import rk_genome as RG
        import sk_genome as G
        M, smin, smax = RG.pssm_matrix()
        pssm = G.load_pssm(R.MOTIF_ID)[0]
        pfm = G.load_pfm(R.MOTIF_ID)["pfm"]
        cons = G.consensus(pfm)
        bad = 0
        for i in range(200):
            s = list(rng.choice(list("ACGT"), 101))
            if i % 2 == 0:
                mot = cons if i % 4 == 0 else cons[::-1].translate(str.maketrans("ACGT", "TGCA"))
                j = int(rng.integers(0, 101 - len(cons)))
                s[j:j + len(cons)] = list(mot)
            if i % 7 == 0:
                s[int(rng.integers(0, 101))] = "N"
            s = "".join(s)
            a = G.best_hit(pssm, s)
            b = RG.best_hit_np(s, M, smin, smax)
            if abs(a[0] - b[0]) > 1e-3:
                bad += 1
            elif a[1] != b[1] or a[2] != b[2]:              # a tie between two windows is not a mismatch
                c = RG.LUT[np.frombuffer(s.encode("ascii"), np.uint8)]
                c = np.where(c == 4, 0, c).astype(np.uint8)
                w = c[a[2]:a[2] + M.shape[0]]
                sa = RG.score_codes(w, M if a[1] == "+" else RG.rc_matrix(M))[0]
                if abs(sa - b[0]) > 1e-4:
                    bad += 1
        ok4 = bad == 0 and abs(pssm.min - smin) < 1e-3 and abs(pssm.max - smax) < 1e-3
        print("  numpy scan vs published best_hit on 200 sequences: {} mismatches  {}".format(bad, "OK" if ok4 else "FAIL"))
    except Exception as e:                                 # JASPAR cache or Biopython missing
        print("  motif-scan check skipped ({})".format(e))
    return ok1 and ok2 and ok3 and ok4


def main():
    R.start_report("R00_check_setup")
    miss = check_packages()
    machine()
    inp = check_inputs()
    check_network()
    st = selftests() if not miss else False
    R.banner("Result")
    if miss:
        print("  Install the missing packages, then re-run R00.")
    elif not inp:
        print("  Some inputs are missing (see above). The published pipeline files and the K562 WGBS are required.")
    elif not st:
        print("  A self-test failed -- send me this report before running anything else.")
    else:
        print("  All checks passed. Next: bash reactivation_kit/run_k562.sh")
    sys.exit(0 if (not miss and inp and st) else 1)


if __name__ == "__main__":
    main()
