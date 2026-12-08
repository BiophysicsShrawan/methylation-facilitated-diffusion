#!/usr/bin/env python3
"""
rk_common.py -- shared settings and helpers for the reactivation kit.

Question (supervisor, Dec 2026): does the spatial arrangement of DNA
methylation around a silent CTCF motif predict whether the motif gains CTCF
after demethylation, beyond motif strength, accessibility and the methylation
of the motif itself?

Run every script FROM the meth-data folder, e.g.
    python3 reactivation_kit/R02_motif_scan.py
The kit reuses the strengthening kit (strengthening_kit/ next to it): its
download helper, 2bit reader, JASPAR matrix and the published model constants.
Downloads go to sk_data/ (the shared cache), results to rk_out/.
At most 10 processes are used (SK_MAX_PROCS lowers it).
"""
import os
import sys

KIT_DIR = os.path.dirname(os.path.abspath(__file__))
_SK = [os.path.join(os.path.dirname(KIT_DIR), "strengthening_kit"), os.path.join(os.getcwd(), "strengthening_kit")]
SK_DIR = next((p for p in _SK if os.path.isdir(p)), None)
if SK_DIR is None:
    sys.exit("strengthening_kit/ not found next to reactivation_kit/ -- unpack both into your meth-data folder.")
if SK_DIR not in sys.path:
    sys.path.insert(1, SK_DIR)

import sk_common as C          # noqa: E402  (caps BLAS/OpenMP threads before numpy is imported)

import json                    # noqa: E402
import pickle                  # noqa: E402
import time                    # noqa: E402
import warnings                # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*ConvergenceWarning.*")

import numpy as np             # noqa: E402
import pandas as pd            # noqa: E402

OUT_DIR = "rk_out"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Pre-specified settings (fixed before any outcome is looked at)
# ---------------------------------------------------------------------------
MOTIF_ID = C.CTCF_MOTIF          # JASPAR MA0139.1, as published
MOTIF_THR = C.MOTIF_THR          # min-max relative score >= 0.80, as published
HALF_WIN = C.HALF_WIN            # solver window = the published 10-kb landscape (motif centre +/- 5 kb)
SILENT_DIST = 200                # "unbound": no untreated CTCF peak within 200 bp of the motif centre
OCC_HALF = 100                   # ChIP signal = mean RPM within motif centre +/- 100 bp (as step 13)
MAP_HALF = 500                   # mappability proxy: some untreated ChIP background within +/- 500 bp
PC_RPM = 0.1                     # pseudocount (RPM), as step 13
MIN_COV = 3                      # a CpG counts as measured with >= 3 reads (pooled replicates)
MIN_MEAS_1KB = 5                 # >= 5 measured CpGs within +/- 1 kb
CTRL_SIGNAL_Q = 0.99             # drop the top 1% untreated ChIP signal among no-peak motifs (sub-threshold binders)
HIGH_MOTIF_METH = 0.7            # pre-defined subgroup: highly methylated motifs
# Motif window: every CpG with a cytosine within the motif +/- 2 bp (published MOTIF_PAD).
# Flank bands (distance in bp from the motif edge, in motif orientation; 'up' = 5' side):
BANDS = [(3, 25), (25, 50), (50, 100), (100, 200), (200, 400), (400, 700), (700, 1000), (1000, 2000), (2000, 5001)]
SIDES = ("up", "dn")
BAND_GROUPS = {"near (3-100 bp)": (3, 100), "mid (100-400 bp)": (100, 400), "far (400-1000 bp)": (400, 1000),
               "outer (1-5 kb)": (1000, 5001)}
# Demethylation scenario grid: post-treatment methylation = (1 - f) x pre-treatment, at every CpG.
F_GRID = [0.25, 0.5, 0.75, 1.0]
D0_GRID = [1e5, 1e6, 1e7]        # 1e6 = published value
DEFAULT_VARIANT = (0.5, 1e6)
TARGET_R = 6                     # search target = motif centre +/- 6 bp (as 06_kinetic_readouts)
N_FOLDS = 5                      # chromosome-grouped folds
BLOCK_BP = 10_000_000            # 10-Mb genomic blocks for the bootstrap
N_BOOT = 1000
SEED = 20261205

# Outcome definition (from the treated replicates; see rk_cohort.label_outcomes)
GAIN_LOG2 = 1.0                  # pooled log2(treated/untreated) >= 1 ...
GAIN_REP_LOG2 = 0.58             # ... and >= 0.58 in EVERY treated replicate ...
# ... and a treated peak within SILENT_DIST in >= 1 replicate.  Silent: no treated peak and pooled log2 < 0.58.


def out(*parts):
    p = os.path.join(OUT_DIR, *parts)
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    return p


def data(*parts):
    return C.data(*parts)


def banner(t):
    C.banner(t)


def start_report(name):
    path = out("reports", name + ".txt")
    sys.stdout = C.Tee(path)
    print("Report: {}   (started {})".format(path, time.strftime("%Y-%m-%d %H:%M:%S")))
    return path


def save_json(obj, path):
    C.save_json(obj, path)


def load_json(path, default=None):
    return C.load_json(path, default)


def save_pkl(obj, path):
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def load_pkl(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def need(path, hint):
    if not os.path.exists(path):
        sys.exit("Missing {} -- {}".format(path, hint))
    return path


def max_procs():
    return C.max_procs()


def pool(n=None):
    """Process pool (fork where available, so workers share the parent's arrays)."""
    import multiprocessing as mp
    n = n or max_procs()
    try:
        ctx = mp.get_context("fork")
    except ValueError:
        ctx = mp.get_context()
    return ctx.Pool(n)


def variant_name(f, d0):
    return "f{:.2f}_D{:.0e}".format(f, d0).replace("e+0", "e")


def variants():
    return [(f, d0) for f in F_GRID for d0 in D0_GRID]


def solver_col(f, d0):
    return "dlogT_" + variant_name(f, d0)


def occ_col(f):
    return "docc_f{:.2f}".format(f)


def band_name(side, lo, hi):
    return "{}_{}_{}".format(side, lo, hi if hi < 5001 else 5000)


def band_cols(prefix):
    return ["{}_{}".format(prefix, band_name(s, lo, hi)) for s in SIDES for lo, hi in BANDS]


def context_path(name):
    return out("contexts", name + ".json")


def load_context(name):
    p = context_path(name)
    if not os.path.exists(p):
        sys.exit("No context {} ({} missing). Run R01_fetch_k562.py first (or R11 for HCT116).".format(name, p))
    return load_json(p)


def save_context(ctx):
    save_json(ctx, context_path(ctx["name"]))


def pct_rank(x):
    """Percentile rank in (0, 1] within the given array (NaN stays NaN); scale-free, so it transfers across labs."""
    s = pd.Series(np.asarray(x, float))
    return s.rank(pct=True, method="average").to_numpy()


def block_ids(chrom, pos, block=BLOCK_BP):
    chrom = np.asarray(chrom).astype(str)
    b = (np.asarray(pos, np.int64) // block).astype(str)
    lab = np.char.add(np.char.add(chrom, ":"), b)
    _, ids = np.unique(lab, return_inverse=True)
    return ids


def fmt_ci(v, ci, nd=3):
    if v is None or not np.isfinite(v):
        return "n/a"
    s = "{:.{n}f}".format(v, n=nd)
    if ci is not None and ci[0] is not None and np.all(np.isfinite(ci)):
        s += " [{:.{n}f}, {:.{n}f}]".format(ci[0], ci[1], n=nd)
    return s


def chrom_key(c):
    return C.chrom_key(c)


def timer():
    t0 = time.time()
    return lambda: "{:.0f} s".format(time.time() - t0)


def consts():
    """Published model constants, read from the pipeline module itself."""
    if not os.path.exists("myc_facilitated_diffusion.py"):
        sys.exit("Run from your meth-data folder (myc_facilitated_diffusion.py not found here).")
    import myc_facilitated_diffusion as m
    return {"U_MAX": float(m.U_MAX_KT), "K_OFF0": float(m.K_OFF_0_PER_S), "K_ON": float(m.K_ON_PER_S),
            "D3D": float(m.D3D_BP2_PER_S), "D0": float(m.D0_BP2_PER_S), "SIGMA": float(m.FOOTPRINT_BP) / 4.0,
            "OCC_FLANK": int(C.OCC_FLANK)}


def settings():
    """Everything pre-specified, for the reports and the frozen manifest."""
    keys = ["MOTIF_ID", "MOTIF_THR", "HALF_WIN", "SILENT_DIST", "OCC_HALF", "MAP_HALF", "PC_RPM", "MIN_COV",
            "MIN_MEAS_1KB", "CTRL_SIGNAL_Q", "HIGH_MOTIF_METH", "BANDS", "F_GRID", "D0_GRID", "DEFAULT_VARIANT",
            "TARGET_R", "N_FOLDS", "BLOCK_BP", "N_BOOT", "SEED", "GAIN_LOG2", "GAIN_REP_LOG2"]
    g = globals()
    return {k: g[k] for k in keys}


def file_sha256(path, block=1 << 22):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def write_table(df, path, **kw):
    tmp = path + ".part"
    df.to_csv(tmp, index=False, compression="gzip" if path.endswith(".gz") else None, **kw)
    os.replace(tmp, path)


def jdump(obj):
    return json.dumps(obj, default=C._json_default)
