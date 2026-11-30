#!/usr/bin/env python3
"""
Epigenetically-modulated facilitated diffusion at the human MYC promoter
==========================================================================

PROJECT SCOPE (read this first)
--------------------------------
This script implements exactly ONE, tightly-defined biophysical model, matching
the *original* project aim ("Epigenetic Speed Bumps in Rotation-Coupled
Sliding"):

    A generic methylation-sensitive transcription factor searches for a
    target site by alternating 1D sliding along DNA with 3D excursions
    through the nucleoplasm ("facilitated diffusion" / Berg-Winter-von
    Hippel). Real, experimentally measured DNA methylation (ENCODE WGBS,
    single-base resolution) is mapped to a position-dependent energetic
    roughness U(x) and sliding diffusivity D(x). We compare the resulting
    1D/3D search kinetics between K562 (MYC promoter hypermethylated) and
    GM12878 (MYC promoter hypomethylated), with every other kinetic
    parameter held identical, so any difference is attributable to the
    epigenetic landscape alone.

WHAT WAS DELIBERATELY REMOVED FROM THE EARLIER VERSION
--------------------------------------------------------
A prior session extended this into a second, unrelated question -- mapping
methylation to polymer persistence length and computing a graph-spectral
von-Neumann entropy on a Hi-C contact matrix ("VECTOR"). That is a real and
interesting question (3D chromatin folding / phase separation), but it is
NOT this question, and critically it was tested only on a randomly
generated dummy Hi-C matrix, not real chromatin-contact data -- so its
output numbers were not physically meaningful. It has been intentionally
excluded here. See PROJECT_NOTES.md for how to do that properly later with
real Hi-C/.cool data.

WHAT CHANGED VS. THE EARLIER SCRIPT (and why)
------------------------------------------------
1. Physical constants (D0, D3D, U_max, k_off0, k_on) are now literature-
   anchored order-of-magnitude estimates with citations in CONFIG below,
   not arbitrary placeholders picked to make a plot render quickly.
2. The integration timestep DT is now *derived* from D0 and the protein
   footprint (so the walker never skips over a feature narrower than its
   own footprint in one step), instead of being a hand-picked number.
3. Methylation is placed onto a dense, uniformly-spaced 1-bp grid *before*
   Gaussian smoothing. The earlier version smoothed over consecutive
   measured CpGs (array *elements*), which is not the same thing as
   smoothing over base pairs when CpGs are irregularly spaced -- a subtle
   but real bug. Smoothing a physically continuous 1bp grid is the correct
   way to represent a protein footprint of a given physical size.
4. Because the landscape is now a dense, smooth 1bp array, gradients are
   computed with a simple finite difference. No cubic-spline fit to sparse,
   rugged data is needed, so the spline-oscillation / negative-diffusion
   problem from the earlier version cannot occur, and the various
   `max(D, 0.01)` hacks are gone.
5. Random streams for the parallel workers use `numpy.random.SeedSequence`
   spawning (independent, non-overlapping), replacing
   `worker_id + time.time() % 10000`, which could collide across workers
   launched in the same millisecond.
6. Output is no longer just a qualitative trajectory-cloud picture. The
   script also computes, per worker (the correct unit of replication --
   NOT per binding event, which is autocorrelated within a trajectory):
   fraction of time bound and mean 1D dwell time, then reports
   mean +/- SEM across the 14 independent workers for K562 vs GM12878.
7. Canonical E-box motifs (CACGTG, the MYC/MAX binding motif -- itself
   documented in the literature as CpG-methylation sensitive) are located
   from the real hg38 reference sequence (fetched from the UCSC REST API)
   and annotated on the figure, so the analysis is anchored to an actual
   candidate binding site rather than an arbitrary window midpoint.
8. Runs 14 of your 16 cores in parallel (unchanged), optionally JIT-compiled
   with numba if it's installed (10-50x faster; falls back to pure NumPy
   automatically if numba isn't available).

PARAMETER PROVENANCE (see CONFIG section for the numbers themselves)
------------------------------------------------------------------------
- 1D sliding diffusion coefficients for real TFs span roughly 2x10^5 to
  3x10^6 bp^2/s (LacI in vitro, Elf et al. 2007 / Hammar et al.;
  Sox2, Tafvizi et al. 2008, ~2.6x10^6 bp^2/s; Egr-1, ~2.1x10^5 bp^2/s).
  We use a representative order-of-magnitude value and say so explicitly.
- 3D (nucleoplasmic) diffusion coefficients are consistently reported as
  ~2 orders of magnitude larger than 1D sliding coefficients (Kolomeisky &
  co-workers, "macromolecular crowding" review, PMC3902910), and free
  bulk-protein diffusion is typically ~1-10 um^2/s, which converts to
  ~10^7-10^8 bp^2/s using 1 bp = 0.34 nm. Both lines of evidence agree, so
  we use that as a cross-checked estimate rather than a guess.
- The energetic roughness scale for 1D sliding on unmodified DNA has been
  directly measured (umbrella-sampling MD of LacI, Marklund et al. 2013,
  PNAS/PMC3856812): ~1 kT amplitude for the sliding landscape itself,
  ~12 kT for the barrier to full dissociation at a specific site. We do
  NOT have a directly measured "kT per 5-methylcytosine" number for
  sliding specifically (this appears to be a genuine open measurement --
  the earlier session's own suggestion to get it from a PMF/umbrella-
  sampling calculation is the right way to do it properly). We use a
  value of the same order as the background roughness (1.5 kT) as an
  explicit, clearly-flagged estimate, not a literature-derived constant.
- CpG methylation's effect on TF binding is NOT universal: large-scale
  SELEX profiling of 542 human TFs (Yin et al. 2017, Science) found ~23%
  bind more weakly to methylated CpGs (via steric hindrance -- bHLH, bZIP,
  ETS families), ~34% bind more strongly, and ~39% are unaffected. This
  model specifically represents a methylation-*repelled*, steric-hindrance
  archetype -- which is directly relevant here because MYC's own dimeric
  partner MAX is a bHLH-leucine-zipper factor binding the E-box (CACGTG),
  and CpG methylation of E-boxes is documented to reduce MYC:MAX binding.
  This is stated as a modeling choice, not asserted as true of all TFs.

USAGE
-----
    python3 myc_facilitated_diffusion.py

Requires the same two ENCODE files used before, in the working directory:
    ENCFF660IHA.bed.gz   (K562)
    ENCFF910HOG.bed.gz   (GM12878)
"""

import os
import sys
import json
import time
import urllib.request
import multiprocessing as mp

import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import gaussian_filter1d
import matplotlib.pyplot as plt

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False

    def njit(*args, **kwargs):
        """No-op fallback decorator so the code runs (more slowly) without numba."""
        def wrap(func):
            return func
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return wrap


# =====================================================================
# CONFIG -- every constant below is either a real measured genomic
# coordinate, or a literature-anchored / explicitly-flagged estimate.
# See the module docstring above for citations.
# =====================================================================

K562_FILE = "ENCFF660IHA.bed.gz"
GM12878_FILE = "ENCFF910HOG.bed.gz"

TARGET_CHR = "chr8"
START_BP = 127735000
END_BP = 127745000          # 10 kb window covering the MYC P0-P2 promoters, GRCh38
GENOME_BUILD = "hg38"

FOOTPRINT_BP = 12.0          # physical TF footprint (bp); typical order for many TFs
BP_TO_NM = 0.34               # B-form DNA helical rise, for the D3D unit cross-check

# --- 1D sliding diffusivity, D0 ---
# Representative order-of-magnitude value spanning the literature range
# (2e5 - 3e6 bp^2/s across LacI, Sox2, Egr-1; see docstring).
D0_BP2_PER_S = 1.0e6

# --- 3D bulk diffusivity, D3D ---
# ~50x D0, consistent with both the "~2 orders of magnitude" qualitative
# literature statement and a direct unit conversion of typical nucleoplasm
# diffusion (~1-10 um^2/s) into bp^2/s via BP_TO_NM.
D3D_BP2_PER_S = 5.0e7

# --- Energetic roughness from methylation, in units of kT ---
# EXPLICIT ESTIMATE (see docstring) -- not a literature-measured constant.
U_MAX_KT = 1.5

# --- Kinetics ---
K_OFF_0_PER_S = 2.0    # baseline (unmethylated) 1D dissociation rate; ~0.5 s residence
K_ON_PER_S = 4.0        # 3D -> 1D re-association rate; ~0.25 s mean 3D excursion

# --- Numerics: timestep is DERIVED, not hand-picked ---
# Require the RMS diffusive step per timestep to be <= half the protein
# footprint, so the landscape is never skipped over in a single step.
SPATIAL_RESOLUTION_BP = FOOTPRINT_BP / 2.0
DT_S = (SPATIAL_RESOLUTION_BP ** 2) / (2.0 * D0_BP2_PER_S)

TOTAL_SIM_TIME_S = 60.0       # simulated seconds per worker trajectory (tunable)
                                # Bumped from 5.0 -> 60.0: at 5s and k_off0/k_on ~2-4/s,
                                # each worker only sees a handful of 1D<->3D switches,
                                # so per-worker fraction_bound/dwell_time estimates are
                                # noisy. 60s gives ~10x more switching events per worker,
                                # which should tighten the between-worker SEM if the
                                # fraction_bound trend (p=0.16 at 5s) was underpowered
                                # rather than a real null. Wall-clock cost is small once
                                # numba's JIT cache is warm -- this is I/O-bound overall,
                                # not compute-bound (see myc_facilitated_diffusion runs).
STEPS = int(TOTAL_SIM_TIME_S / DT_S)

NUM_WORKERS = 14              # ensemble size = unit of statistical replication


# =====================================================================
# 1. DATA EXTRACTION (real ENCODE WGBS data only -- no synthetic fallback)
# =====================================================================

def extract_encode_landscape(file_path, chrom, start, end, chunksize=100_000):
    """Stream-parse an ENCODE bed9+ WGBS file and return raw (pos, meth_fraction)
    for the target window. Column 0 = chrom, column 1 = start pos,
    column 10 = methylation percentage (0-100), per ENCODE's bed9+ spec.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            "{} not found. This pipeline only runs on real ENCODE data -- "
            "no synthetic fallback is used.".format(file_path)
        )

    print("Extracting {}:{}-{} from {}...".format(chrom, start, end, file_path))
    chunk_iter = pd.read_csv(file_path, sep="\t", header=None,
                              chunksize=chunksize, low_memory=False)

    region_chunks = []
    for chunk in chunk_iter:
        chunk = chunk.rename(columns={0: "chrom", 1: "pos", 10: "meth_percent"})
        mask = (chunk["chrom"] == chrom) & (chunk["pos"] >= start) & (chunk["pos"] <= end)
        filtered = chunk.loc[mask].copy()
        if not filtered.empty:
            filtered["meth_fraction"] = pd.to_numeric(
                filtered["meth_percent"], errors="coerce"
            ) / 100.0
            region_chunks.append(filtered[["chrom", "pos", "meth_fraction"]])

        # Only stop early once we are on the target chromosome AND already
        # past the end coordinate (bed files are sorted; earlier chromosomes
        # can have positions numerically larger than `end`).
        if not chunk.empty:
            first_chrom = chunk["chrom"].iloc[0]
            first_pos = chunk["pos"].iloc[0]
            if first_chrom == chrom and first_pos > end:
                break

    if not region_chunks:
        raise ValueError("Target region {}:{}-{} not found in {}.".format(
            chrom, start, end, file_path))

    df = (pd.concat(region_chunks)
            .dropna()
            .drop_duplicates("pos")
            .sort_values("pos")
            .reset_index(drop=True))
    print("  -> {} measured CpG sites in window.".format(len(df)))
    return df


def build_dense_landscape(raw_df, start, end, footprint_bp=FOOTPRINT_BP,
                           u_max_kt=U_MAX_KT, d0=D0_BP2_PER_S):
    """Place sparse, irregularly-spaced CpG methylation values onto a dense
    1-bp grid, linearly interpolating across gaps between measured CpGs,
    THEN apply a Gaussian filter in true bp units (this is the fix for the
    "smoothing over array elements instead of base pairs" issue -- see
    module docstring, point 3).

    Returns a DataFrame indexed by every integer bp in [start, end] with
    columns: meth_fraction (interpolated), smooth_meth, U_x (kT), D_x (bp^2/s).
    """
    fine_pos = np.arange(start, end + 1)

    s = pd.Series(raw_df["meth_fraction"].values, index=raw_df["pos"].values)
    s = s[~s.index.duplicated(keep="first")]
    dense = s.reindex(fine_pos)
    dense = dense.interpolate(method="linear", limit_direction="both")
    dense = dense.fillna(dense.mean() if dense.notna().any() else 0.0)

    sigma_bp = footprint_bp / 4.0
    smooth_meth = gaussian_filter1d(dense.values, sigma=sigma_bp)

    U_x = smooth_meth * u_max_kt                  # kT units
    D_x = d0 * np.exp(-U_x)                        # Arrhenius-like scaling, bp^2/s

    out = pd.DataFrame({
        "pos": fine_pos,
        "meth_fraction": dense.values,
        "smooth_meth": smooth_meth,
        "U_x": U_x,
        "D_x": D_x,
    })
    return out


# =====================================================================
# 2. REFERENCE SEQUENCE + E-BOX ANNOTATION (optional; fails gracefully)
# =====================================================================

def fetch_reference_sequence(genome, chrom, start, end, timeout=15):
    """Fetch the hg38 reference sequence for the window from the UCSC REST
    API so we can locate real E-box motifs, rather than picking an
    arbitrary "target site". Returns None (with a warning) if unavailable
    -- the rest of the pipeline does not depend on this succeeding.
    """
    url = "https://api.genome.ucsc.edu/getData/sequence?genome={};chrom={};start={};end={}".format(
        genome, chrom, start, end)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data.get("dna", "").upper()
    except Exception as e:
        print("  (reference sequence fetch skipped: {})".format(e))
        return None


def find_ebox_motifs(sequence, window_start, motif="CACGTG"):
    """Locate canonical MYC:MAX E-box motifs in the fetched sequence.
    CACGTG is palindromic, so scanning one strand is sufficient.
    """
    if sequence is None:
        return []
    positions = []
    idx = sequence.find(motif)
    while idx != -1:
        positions.append(window_start + idx)
        idx = sequence.find(motif, idx + 1)
    return positions


# =====================================================================
# 3. STOCHASTIC SIMULATION (facilitated 1D/3D diffusion)
# =====================================================================

@njit(cache=True)
def _simulate_core(steps, dt, x_min, x_max, U_fine, D_fine, gradU_fine, gradD_fine,
                    d3d, k_off0, k_on, seed):
    """Ito-Langevin integration of 1D sliding coupled to 3D bulk excursions.
    Compiled with numba if available; falls back to interpreted Python
    otherwise (same numerics either way, just slower).
    """
    np.random.seed(seed)
    n = U_fine.shape[0]

    x_t = np.empty(steps)
    state_t = np.empty(steps)

    x_curr = (x_min + x_max) / 2.0
    x_t[0] = x_curr
    state_t[0] = 1.0

    for i in range(1, steps):
        idx = int(round(x_curr - x_min))
        if idx < 0:
            idx = 0
        elif idx > n - 1:
            idx = n - 1

        s_curr = state_t[i - 1]

        if s_curr == 1.0:
            D_val = D_fine[idx]
            drift = gradD_fine[idx] - D_val * gradU_fine[idx]
            diffusion = np.sqrt(2.0 * D_val * dt) * np.random.normal()
            x_next = x_curr + drift * dt + diffusion

            p_off = k_off0 * np.exp(U_fine[idx]) * dt
            s_next = 0.0 if np.random.random() < p_off else 1.0
        else:
            diffusion = np.sqrt(2.0 * d3d * dt) * np.random.normal()
            x_next = x_curr + diffusion

            p_on = k_on * dt
            s_next = 1.0 if np.random.random() < p_on else 0.0

        if x_next < x_min:
            x_next = x_min
        elif x_next > x_max:
            x_next = x_max

        x_t[i] = x_next
        state_t[i] = s_next
        x_curr = x_next

    return x_t, state_t


def simulate_worker(args):
    (worker_id, seed, x_min, x_max, U_fine, D_fine, gradU_fine, gradD_fine,
     steps, dt, d3d, k_off0, k_on) = args
    x_t, state_t = _simulate_core(
        steps, dt, float(x_min), float(x_max),
        U_fine, D_fine, gradU_fine, gradD_fine,
        d3d, k_off0, k_on, int(seed)
    )
    return {"worker": worker_id, "x": x_t, "state": state_t}


def precompute_grids(landscape_df):
    D_fine = np.maximum(landscape_df["D_x"].values, 1e-6)
    U_fine = landscape_df["U_x"].values
    gradU_fine = np.gradient(U_fine)
    gradD_fine = np.gradient(D_fine)
    x_min = landscape_df["pos"].values[0]
    x_max = landscape_df["pos"].values[-1]
    return x_min, x_max, U_fine, D_fine, gradU_fine, gradD_fine


def run_ensemble_parallel(landscape_df, cell_line_name, base_seed=20260728,
                           steps=None, dt=None, d3d=None, k_off0=None, k_on=None,
                           num_workers=None, verbose=True):
    """Kinetic parameters default to the module-level CONFIG values, but can be
    overridden explicitly (e.g. for a parameter sensitivity sweep) without
    relying on mutating module globals -- safe under both 'fork' and 'spawn'
    multiprocessing start methods.
    """
    steps = STEPS if steps is None else steps
    dt = DT_S if dt is None else dt
    d3d = D3D_BP2_PER_S if d3d is None else d3d
    k_off0 = K_OFF_0_PER_S if k_off0 is None else k_off0
    k_on = K_ON_PER_S if k_on is None else k_on
    num_workers = NUM_WORKERS if num_workers is None else num_workers

    x_min, x_max, U_fine, D_fine, gradU_fine, gradD_fine = precompute_grids(landscape_df)

    ss = np.random.SeedSequence(base_seed)
    child_seeds = ss.spawn(num_workers)
    seeds = [int(cs.generate_state(1)[0]) for cs in child_seeds]

    tasks = [(w, seeds[w], x_min, x_max, U_fine, D_fine, gradU_fine, gradD_fine,
              steps, dt, d3d, k_off0, k_on)
             for w in range(num_workers)]

    if verbose:
        engine = "numba-JIT" if NUMBA_AVAILABLE else "pure-NumPy (numba not installed)"
        print("Spawning {} workers for {} ensemble simulation ({}, {} steps, dt={:.2e}s, "
              "d3d={:.1e}, k_off0={:.2f}, k_on={:.2f})...".format(
                  num_workers, cell_line_name, engine, steps, dt, d3d, k_off0, k_on))

    t0 = time.time()
    with mp.Pool(processes=num_workers) as pool:
        results = pool.map(simulate_worker, tasks)
    if verbose:
        print("{} simulation complete in {:.1f}s.".format(cell_line_name, time.time() - t0))
    return results


# =====================================================================
# 4. QUANTITATIVE ANALYSIS
# =====================================================================

def per_worker_stats(results, dt):
    """Compute, per worker (the correct unit of replication), the fraction
    of simulated time spent in the 1D-bound state and the mean 1D dwell
    time. Returns arrays of length NUM_WORKERS for downstream mean +/- SEM.
    """
    frac_bound = np.zeros(len(results))
    mean_dwell = np.zeros(len(results))

    for k, r in enumerate(results):
        state = r["state"]
        frac_bound[k] = np.mean(state == 1.0)

        # contiguous bound-run lengths (in steps -> seconds)
        transitions = np.diff(state.astype(np.int8))
        starts = np.where(transitions == 1)[0] + 1
        ends = np.where(transitions == -1)[0] + 1
        if state[0] == 1.0:
            starts = np.insert(starts, 0, 0)
        if state[-1] == 1.0:
            ends = np.append(ends, len(state))
        run_lengths = (ends - starts) * dt
        mean_dwell[k] = run_lengths.mean() if len(run_lengths) else 0.0

    return frac_bound, mean_dwell


def compare_conditions(label, arr_a, arr_b, name_a="K562", name_b="GM12878"):
    """Welch's t-test (unequal variances) between the two cell lines' per-worker
    values -- the correct test here since the two ensembles can have, and in
    practice do have, different variances. n=NUM_WORKERS per side."""
    t_stat, p_val = stats.ttest_ind(arr_a, arr_b, equal_var=False)
    print("Welch's t-test [{}]: {} vs {}: t={:.2f}, p={:.4f}{}".format(
        label, name_a, name_b, t_stat, p_val,
        "  <- significant at alpha=0.05" if p_val < 0.05 else ""))
    return {"metric": label, "t_stat": float(t_stat), "p_value": float(p_val)}


def summarize(name, frac_bound, mean_dwell):
    n = len(frac_bound)
    fb_mean, fb_sem = frac_bound.mean(), frac_bound.std(ddof=1) / np.sqrt(n)
    dw_mean, dw_sem = mean_dwell.mean(), mean_dwell.std(ddof=1) / np.sqrt(n)
    print("{}: fraction bound = {:.3f} +/- {:.3f} (SEM, n={}); "
          "mean 1D dwell time = {:.3f} +/- {:.3f} s".format(
              name, fb_mean, fb_sem, n, dw_mean, dw_sem))
    return {
        "cell_line": name, "n_workers": n,
        "fraction_bound_mean": fb_mean, "fraction_bound_sem": fb_sem,
        "mean_dwell_s_mean": dw_mean, "mean_dwell_s_sem": dw_sem,
    }


# =====================================================================
# 5. PLOTTING
# =====================================================================

def plot_ensemble_and_landscape(landscape_k562, landscape_gm, results_k562, results_gm,
                                 ebox_positions, out_path="MYC_facilitated_diffusion.png",
                                 max_points_per_worker=20000):
    """NOTE: this plot subsamples points purely for rendering legibility and
    speed -- the quantitative stats (fraction_bound, dwell time, t-tests) are
    always computed from the FULL, unsubsampled trajectories elsewhere in the
    pipeline. At long TOTAL_SIM_TIME_S, plotting every single step produces a
    visually saturated wall of scatter points that doesn't reflect the actual
    fraction-bound numbers -- see PROJECT_NOTES.md.
    """
    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(12, 10), sharex=True,
        gridspec_kw={"height_ratios": [2, 2, 1.5]}
    )

    def scatter_cell(ax, results, bound_color):
        for r in results:
            n = len(r["state"])
            stride = max(1, n // max_points_per_worker)
            idx = np.arange(0, n, stride)
            t = idx * DT_S
            state = r["state"][idx]
            x = r["x"][idx]
            bound = state == 1.0
            ax.scatter(x[bound], t[bound], c=bound_color, s=1.0, alpha=0.15)
            ax.scatter(x[~bound], t[~bound], c="#d95f02", s=1.0, alpha=0.08)

    scatter_cell(ax1, results_k562, "#2b5c8f")
    ax1.set_ylabel("Time (s)")
    ax1.set_title("K562 ensemble kinetics ({} trajectories, subsampled for display)".format(NUM_WORKERS))
    ax1.invert_yaxis()

    scatter_cell(ax2, results_gm, "#4daf4a")
    ax2.set_ylabel("Time (s)")
    ax2.set_title("GM12878 ensemble kinetics ({} trajectories, subsampled for display)".format(NUM_WORKERS))
    ax2.invert_yaxis()

    ax3.plot(landscape_k562["pos"], landscape_k562["smooth_meth"],
              color="#2b5c8f", linewidth=1.5, label="K562 methylation")
    ax3.fill_between(landscape_k562["pos"], landscape_k562["smooth_meth"],
                      color="#2b5c8f", alpha=0.2)
    ax3.plot(landscape_gm["pos"], landscape_gm["smooth_meth"],
              color="#4daf4a", linewidth=1.5, label="GM12878 methylation")
    ax3.fill_between(landscape_gm["pos"], landscape_gm["smooth_meth"],
                      color="#4daf4a", alpha=0.2)

    for i, pos in enumerate(ebox_positions):
        ax3.axvline(pos, color="black", linestyle="--", linewidth=0.8, alpha=0.7,
                    label="CACGTG E-box (hg38)" if i == 0 else None)

    ax3.set_ylabel("Methylation\nfraction")
    ax3.set_xlabel("Genomic position (bp), {}".format(TARGET_CHR))
    ax3.set_ylim(0, 1.05)
    ax3.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print("Saved {}".format(out_path))


def plot_quantitative_summary(stats_k562, stats_gm, out_path="MYC_kinetics_summary.png"):
    labels = [stats_k562["cell_line"], stats_gm["cell_line"]]
    fb_means = [stats_k562["fraction_bound_mean"], stats_gm["fraction_bound_mean"]]
    fb_sems = [stats_k562["fraction_bound_sem"], stats_gm["fraction_bound_sem"]]
    dw_means = [stats_k562["mean_dwell_s_mean"], stats_gm["mean_dwell_s_mean"]]
    dw_sems = [stats_k562["mean_dwell_s_sem"], stats_gm["mean_dwell_s_sem"]]
    colors = ["#2b5c8f", "#4daf4a"]

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(9, 4))

    axA.bar(labels, fb_means, yerr=fb_sems, capsize=6, color=colors)
    axA.set_ylabel("Fraction of time 1D-bound")
    axA.set_title("Time spent sliding vs. in 3D bulk")
    axA.set_ylim(0, 1.0)

    axB.bar(labels, dw_means, yerr=dw_sems, capsize=6, color=colors)
    axB.set_ylabel("Mean 1D dwell time (s)")
    axB.set_title("How long a bound run lasts")

    plt.suptitle("Quantitative comparison across {} independent worker trajectories "
                 "(mean +/- SEM)".format(NUM_WORKERS), fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print("Saved {}".format(out_path))


# =====================================================================
# MAIN
# =====================================================================

if __name__ == "__main__":
    try:
        print("=" * 70)
        print("Numba JIT: {}".format("enabled" if NUMBA_AVAILABLE else
              "NOT installed -- run `pip install numba` for a large speedup"))
        print("Derived timestep: dt = {:.3e} s, steps = {} ({:.1f} simulated seconds/worker)".format(
            DT_S, STEPS, TOTAL_SIM_TIME_S))
        print("=" * 70)

        start_time = time.time()

        # 1. Extract real methylation data and build dense, comparable landscapes
        raw_k562 = extract_encode_landscape(K562_FILE, TARGET_CHR, START_BP, END_BP)
        raw_gm = extract_encode_landscape(GM12878_FILE, TARGET_CHR, START_BP, END_BP)

        landscape_k562 = build_dense_landscape(raw_k562, START_BP, END_BP)
        landscape_gm = build_dense_landscape(raw_gm, START_BP, END_BP)

        # 2. Locate real E-box motifs (best-effort; simulation does not depend on this)
        ref_seq = fetch_reference_sequence(GENOME_BUILD, TARGET_CHR, START_BP, END_BP)
        ebox_positions = find_ebox_motifs(ref_seq, START_BP)
        print("Found {} canonical CACGTG E-box motif(s) in window.".format(len(ebox_positions)))

        # 3. Run parallel ensemble simulations
        results_k562 = run_ensemble_parallel(landscape_k562, "K562", base_seed=20260728)
        results_gm = run_ensemble_parallel(landscape_gm, "GM12878", base_seed=20260729)

        # 4. Quantitative comparison
        fb_k562, dw_k562 = per_worker_stats(results_k562, DT_S)
        fb_gm, dw_gm = per_worker_stats(results_gm, DT_S)
        stats_k562 = summarize("K562", fb_k562, dw_k562)
        stats_gm = summarize("GM12878", fb_gm, dw_gm)

        sig_fraction_bound = compare_conditions("fraction_bound", fb_k562, fb_gm)
        sig_dwell_time = compare_conditions("mean_dwell_time_s", dw_k562, dw_gm)

        with open("MYC_kinetics_summary.json", "w") as f:
            json.dump({
                "config": {
                    "D0_bp2_per_s": D0_BP2_PER_S, "D3D_bp2_per_s": D3D_BP2_PER_S,
                    "U_max_kT": U_MAX_KT, "k_off0_per_s": K_OFF_0_PER_S,
                    "k_on_per_s": K_ON_PER_S, "dt_s": DT_S, "steps": STEPS,
                    "num_workers": NUM_WORKERS,
                },
                "results": [stats_k562, stats_gm],
                "significance_tests": [sig_fraction_bound, sig_dwell_time],
            }, f, indent=2)
        print("Saved MYC_kinetics_summary.json")

        # 5. Visualize
        plot_ensemble_and_landscape(landscape_k562, landscape_gm,
                                     results_k562, results_gm, ebox_positions)
        plot_quantitative_summary(stats_k562, stats_gm)

        print("Total pipeline execution time: {:.2f} seconds".format(time.time() - start_time))

    except Exception as e:
        print("Pipeline error: {}".format(e))
        raise
