#!/usr/bin/env python3
"""
Multi-locus methylation/kinetics generalization test
========================================================

WHY THIS EXISTS
-----------------
The MYC-promoter result (myc_facilitated_diffusion.py) is evidence for
exactly one thing: at ONE 10kb window, in these two cell lines, this model
shows a significant effect. That's a case study, not a generalizable claim.
This script runs the SAME model (same code, same kinetic parameters) across
a panel of independent gene promoters and asks two sharper questions:

  1. Does the effect DIRECTION replicate across independent loci, or was
     MYC a coincidence?
  2. Does the SIZE of the effect scale with the SIZE of the real measured
     methylation difference between K562 and GM12878 at each locus (a
     dose-response relationship)? This is a much stronger claim than any
     single-locus significance test.

IMPORTANT: expected direction is NOT hardcoded per locus. For each locus we
measure the real (K562 - GM12878) methylation difference from the data
itself, and ask whether the (K562 - GM12878) dwell-time difference has the
opposite sign, as the model predicts (more methylation -> shorter dwell).
This is a data-driven test, not one that assumes which cell line will be
more methylated at any given gene -- a locus where the real data reverses
(GM12878 more methylated than K562) is exactly as informative as one where
it doesn't, and MPO is included specifically because it's a plausible
candidate for that reversal (see LOCUS_PANEL below).

LOCUS PANEL (coordinates: GRCh38/hg38, from GeneCards, retrieved 2026)
--------------------------------------------------------------------------
- MYC     chr8:127,735,000-127,745,000   original locus (P0-P2 promoters)
- CDKN2A  chr9:21,991,000-22,001,000     TSS ~21,995,324 (- strand); tumor
          suppressor (p16/INK4a), classically silenced by promoter
          hypermethylation in many cancers
- SOCS1   chr16:11,252,000-11,262,000    TSS ~11,256,556 (- strand);
          commonly hypermethylated in leukemia
- GAPDH   chr12:6,530,000-6,540,000      TSS ~6,534,012 (+ strand);
          housekeeping gene -- NEGATIVE CONTROL: expect small, unmethylated
          in both lines
- ACTB    chr7:5,559,000-5,569,000       TSS ~5,563,902 (- strand);
          housekeeping gene -- NEGATIVE CONTROL, same rationale as GAPDH
- CD19    chr16:28,928,000-28,938,000    TSS ~28,931,965 (+ strand);
          B-lymphocyte lineage marker, actively transcribed in GM12878
- MPO     chr17:58,276,000-58,286,000    TSS ~58,280,935 (- strand);
          myeloid lineage marker -- candidate for a REVERSED direction
          relative to MYC/CD19

These are real genes chosen for a plausible SPREAD of methylation
differences (large in one direction, large in the other, and near-zero) --
not chosen because I already know the simulation result. Verify coordinates
yourself before publishing; a single promoter-annotation source was used
here and TSS locations, especially for alternative promoters, can differ
slightly between annotation databases.

EFFICIENT EXTRACTION
----------------------
Naively, extracting N loci the way myc_facilitated_diffusion.py does would
re-scan the entire genome-wide file from the top for every locus -- for 7
loci spanning up to chr17, that's ~25+ minutes of pure I/O, repeated TWICE
(once per cell line). Instead this script does ONE pass per file, buckets
rows by chromosome into small per-chromosome CSV caches
(./locus_cache/<file>__<chrom>.csv), and re-uses those caches on every
subsequent run. The one-time cost is higher than a single-locus run (it has
to read further into the file, up through chr17 instead of stopping at
chr8) -- expect roughly 10-15 minutes total across both files the FIRST
time you run this. Every run after that (or every additional locus you add
to LOCUS_PANEL on an already-cached chromosome) is fast.

USAGE
-----
    python3 multi_locus_methylation_kinetics.py

Requires myc_facilitated_diffusion.py in the same directory, and:
    ENCFF660IHA.bed.gz               (K562, confirmed correct: CpG methylation)
    GM12878_wgbs_methylation.bed.gz  (GM12878, CpG methylation -- ENCFF570TIL,
                                       fetched via fetch_encode_wgbs.py; see the
                                       correction note by the GM12878_FILE
                                       override below for why this replaced
                                       the original ENCFF910HOG.bed.gz, which
                                       turned out to be CHG, not CpG, data)
"""

import os
import json
import time
import zlib
import urllib.request
import urllib.parse

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

import myc_facilitated_diffusion as m

# --- CORRECTION (2026): GM12878 WGBS file fix -------------------------------
# ENCFF910HOG (this project's original GM12878 WGBS accession, set in
# myc_facilitated_diffusion.py) was discovered via ENCODE's own file page to
# be output_type "methylation state at CHG", not CpG -- a different
# biological signal, not a stale/superseded version of the same one. Every
# GM12878-side methylation number computed before this override used CHG
# values in place of CpG values. K562's file (ENCFF660IHA) was independently
# confirmed correct (output_type "methylation state at CpG") and is
# untouched.
#
# This override points GM12878 at the correct CpG file instead
# (ENCFF570TIL, ENCODE's current preferred_default CpG file for GM12878,
# fetched via fetch_encode_wgbs.py as GM12878_wgbs_methylation.bed.gz).
# Overriding here rather than editing myc_facilitated_diffusion.py directly
# keeps the fix in one auditable place and avoids touching a file not
# in hand for this change.
#
# Using a NEW filename (not overwriting ENCFF910HOG.bed.gz in place) is
# deliberate: cache_path() below derives each chromosome cache's filename
# directly from this string, so a new filename guarantees fresh cache files
# are built from the new data rather than any risk of silently reusing the
# old CHG-derived caches under the old filename.
#
# SANITY CHECK when you run this: the "Building/checking chromosome caches"
# section should print "GM12878_wgbs_methylation.bed.gz", NOT
# "ENCFF910HOG.bed.gz". If it still prints ENCFF910HOG.bed.gz, this override
# did not take effect and the fix is not active -- stop and investigate
# before trusting any output.
m.GM12878_FILE = "GM12878_wgbs_methylation.bed.gz"
# -----------------------------------------------------------------------


CACHE_DIR = "locus_cache"

RANDOM_CONTROL_SEED = 20260729
N_RANDOM_CONTROLS = 12  # more baseline points -> more degrees of freedom for
                         # residual_outlier_test (was 5, giving only 3 dof).
                         # Uses the SAME seed, so the original 5 controls are
                         # an exact subset of these 12 -- nothing discarded,
                         # just extended. Still costs almost nothing extra:
                         # these all land on chromosomes already cached.
WINDOW_SIZE = 10000

N_PEAK_ANCHORED_CONTROLS = 15
# Blind-random 10kb windows mostly land in closed chromatin (accessibility
# peaks are sparse, unlike CpGs, which are genome-wide) -- in the first real
# run, 12 of 18 loci (including most blind random controls) had ZERO
# detected accessibility signal in either cell line, making the accessibility
# validation underpowered. These additional controls are still blind to gene
# identity and to which cell line/direction is expected to differ -- they are
# only constrained to overlap SOME real ATAC-seq peak (from either K562 or
# GM12878), at a RANDOMIZED position within the window (not fixed at center,
# specifically to avoid reintroducing the positional-concentration effect
# tested and rejected for ACTB). This is a standard, defensible practice in
# genomics (restricting a test to detectable/measurable regions), not a
# reintroduction of the gene-selection bias this control panel exists to
# avoid. Requires K562_accessibility_peaks.bed.gz / GM12878_accessibility_
# peaks.bed.gz (from fetch_encode_accessibility.py) to already be present;
# falls back to blind-random-only with a printed note if they aren't.
ACCESSIBILITY_PEAK_FILES = {
    "K562": "K562_accessibility_peaks.bed.gz",
    "GM12878": "GM12878_accessibility_peaks.bed.gz",
}
NARROWPEAK_COLS = ["chrom", "start", "end", "name", "score", "strand",
                    "signalValue", "pValue", "qValue", "peak"]

# Standard hg38 chromosome lengths (bp), for picking random control windows on
# the SAME chromosomes already cached above -- this adds no extra I/O cost.
# These are widely-cited reference lengths; not independently re-verified here.
HG38_CHROM_LENGTHS = {
    "chr7": 159345973, "chr8": 145138636, "chr9": 138394717,
    "chr12": 133275309, "chr16": 90338345, "chr17": 83257441,
}


def _load_accessibility_peaks_for_control_generation():
    if not all(os.path.exists(p) for p in ACCESSIBILITY_PEAK_FILES.values()):
        return None
    frames = []
    for path in ACCESSIBILITY_PEAK_FILES.values():
        df = pd.read_csv(path, sep="\t", header=None, compression="infer")
        df = df.iloc[:, :10]
        df.columns = NARROWPEAK_COLS
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def generate_peak_anchored_control_loci(n, allowed_chroms, seed, existing_windows,
                                         window_size=WINDOW_SIZE, jitter_margin=1000):
    """n 10kb windows, each guaranteed to contain a real ATAC-seq peak (from
    either cell line) at a RANDOM position within the window -- see the
    N_PEAK_ANCHORED_CONTROLS docstring above for the full rationale.
    Restricted to `allowed_chroms` (already-cached chromosomes, no new I/O).
    Returns [] if the accessibility peak files aren't present yet.
    """
    pool = _load_accessibility_peaks_for_control_generation()
    if pool is None:
        return []
    pool = pool[pool["chrom"].isin(allowed_chroms)].reset_index(drop=True)
    if pool.empty:
        return []
    pool["mid"] = ((pool["start"] + pool["end"]) // 2).astype(int)

    rng = np.random.default_rng(seed)
    loci = []
    attempts = 0
    max_attempts = max(200, n * 25)
    while len(loci) < n and attempts < max_attempts:
        attempts += 1
        row = pool.iloc[int(rng.integers(0, len(pool)))]
        offset = int(rng.integers(jitter_margin, window_size - jitter_margin))
        start = int(row["mid"] - offset)
        end = start + window_size
        chrom = row["chrom"]
        overlaps = any(chrom == c and not (end <= s or start >= e) for c, s, e in existing_windows)
        if overlaps:
            continue
        name = "PEAK_{}_{}".format(len(loci) + 1, chrom)
        loci.append({"name": name, "chrom": chrom, "start": start, "end": end})
        existing_windows.append((chrom, start, end))
    if len(loci) < n:
        print("  (only found {}/{} non-overlapping peak-anchored windows after {} attempts)".format(
            len(loci), n, attempts))
    return loci


N_PROMOTER_ANCHORED_CONTROLS = 20
# Tests whether the methylation<->accessibility relationship is stronger
# specifically at real gene promoters (the biologically best-established
# case) than across the general mixed panel. Uses REAL transcription start
# sites from UCSC's ncbiRefSeqCurated track (same REST API already used
# elsewhere in this project for the E-box sequence fetch) -- picked BLIND
# to gene identity (random TSS on the already-used chromosomes, not chosen
# for any expected biological relevance), and still required to overlap
# real accessibility signal (same requirement as the peak-anchored
# controls), so this is directly comparable to, not a replacement for, the
# general panel. Cached locally after the first fetch since TSS positions
# don't change between runs.
TSS_CACHE_FILE = "ucsc_tss_cache.json"


def _fetch_tss_positions_ucsc(chrom, genome="hg38", track="ncbiRefSeqCurated", timeout=60):
    length = HG38_CHROM_LENGTHS.get(chrom)
    if length is None:
        return []
    url = ("https://api.genome.ucsc.edu/getData/track?genome={};track={};chrom={};start=0;end={}"
           ).format(genome, track, chrom, length)
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    records = None
    for v in data.values():
        if isinstance(v, list):
            records = v
            break
    if not records:
        return []
    tss_list = []
    for rec in records:
        try:
            strand = rec.get("strand")
            tx_start, tx_end = int(rec["txStart"]), int(rec["txEnd"])
            tss_list.append(tx_start if strand == "+" else tx_end)
        except (TypeError, ValueError, KeyError):
            continue
    return sorted(set(tss_list))


def _load_or_fetch_all_tss(chroms):
    if os.path.exists(TSS_CACHE_FILE):
        with open(TSS_CACHE_FILE) as f:
            cached = json.load(f)
        if all(c in cached for c in chroms):
            return {c: cached[c] for c in chroms}

    print("Fetching real TSS positions from UCSC (ncbiRefSeqCurated, hg38) "
          "for promoter-anchored controls...")
    result = {}
    for chrom in chroms:
        try:
            tss = _fetch_tss_positions_ucsc(chrom)
            result[chrom] = tss
            print("  {}: {} TSS positions".format(chrom, len(tss)))
        except Exception as e:
            print("  {} TSS fetch failed: {}".format(chrom, e))
            result[chrom] = []
    if any(result.values()):
        with open(TSS_CACHE_FILE, "w") as f:
            json.dump(result, f)
    return result


def generate_promoter_anchored_control_loci(n, allowed_chroms, seed, existing_windows,
                                             window_size=WINDOW_SIZE, jitter_margin=1000):
    """n 10kb windows, each centered (with random offset) on a REAL gene TSS,
    also required to overlap real accessibility signal (same standard as
    the peak-anchored controls). Returns [] gracefully if UCSC or the
    accessibility peak files aren't reachable/present -- see module
    docstring above.
    """
    accessibility_pool = _load_accessibility_peaks_for_control_generation()
    if accessibility_pool is None:
        print("  (no accessibility peak files -- skipping promoter-anchored controls)")
        return []
    accessibility_pool = accessibility_pool[accessibility_pool["chrom"].isin(allowed_chroms)]

    try:
        tss_by_chrom = _load_or_fetch_all_tss(allowed_chroms)
    except Exception as e:
        print("  (UCSC TSS fetch failed entirely: {} -- skipping promoter-anchored controls)".format(e))
        return []

    rng = np.random.default_rng(seed)
    loci = []
    attempts = 0
    max_attempts = max(300, n * 40)
    all_tss = [(c, pos) for c, positions in tss_by_chrom.items() for pos in positions]
    if not all_tss:
        return []

    while len(loci) < n and attempts < max_attempts:
        attempts += 1
        chrom, tss = all_tss[int(rng.integers(0, len(all_tss)))]
        offset = int(rng.integers(jitter_margin, window_size - jitter_margin))
        start = int(tss - offset)
        end = start + window_size
        if any(chrom == c and not (end <= s or start >= e) for c, s, e in existing_windows):
            continue
        sub = accessibility_pool[(accessibility_pool["chrom"] == chrom) &
                                  (accessibility_pool["end"] > start) &
                                  (accessibility_pool["start"] < end)]
        if sub.empty:
            continue  # this TSS window has no detected accessibility -- skip, don't waste a simulation on it
        name = "PROM_{}_{}".format(len(loci) + 1, chrom)
        loci.append({"name": name, "chrom": chrom, "start": start, "end": end})
        existing_windows.append((chrom, start, end))
    if len(loci) < n:
        print("  (only found {}/{} accessible promoter-anchored windows after {} attempts)".format(
            len(loci), n, attempts))
    return loci


def generate_random_control_loci(n=N_RANDOM_CONTROLS, seed=RANDOM_CONTROL_SEED, margin=2_000_000,
                                  n_peak_anchored=N_PEAK_ANCHORED_CONTROLS,
                                  n_promoter_anchored=N_PROMOTER_ANCHORED_CONTROLS):
    """Picks N blind random windows (as before) PLUS n_peak_anchored windows
    guaranteed to overlap real accessibility signal, PLUS n_promoter_anchored
    windows centered on real gene TSS (also accessibility-confirmed). All
    three are still blind to gene identity and to which cell line/direction
    is expected to differ -- see module-level docstrings for the full
    rationale on each.
    """
    rng = np.random.default_rng(seed)
    chroms = sorted({loc["chrom"] for loc in LOCUS_PANEL})
    controls = []
    existing_windows = [(loc["chrom"], loc["start"], loc["end"]) for loc in LOCUS_PANEL]

    for i in range(n):
        chrom = chroms[rng.integers(0, len(chroms))]
        length = HG38_CHROM_LENGTHS.get(chrom)
        if length is None:
            continue
        start = int(rng.integers(margin, length - margin - WINDOW_SIZE))
        end = start + WINDOW_SIZE
        controls.append({"name": "RANDOM_{}_{}".format(i + 1, chrom),
                          "chrom": chrom, "start": start, "end": end})
        existing_windows.append((chrom, start, end))

    peak_controls = generate_peak_anchored_control_loci(
        n_peak_anchored, chroms, seed + 1, existing_windows)
    if peak_controls:
        print("Added {} accessibility-informed control loci (each guaranteed to "
              "overlap a real ATAC-seq peak).".format(len(peak_controls)))
    else:
        print("No accessibility peak files found (run fetch_encode_accessibility.py "
              "first for accessibility-informed controls) -- using blind-random "
              "controls only.")

    promoter_controls = generate_promoter_anchored_control_loci(
        n_promoter_anchored, chroms, seed + 2, existing_windows)
    if promoter_controls:
        print("Added {} promoter-anchored control loci (real TSS, accessibility-"
              "confirmed) for the promoter-restricted validation.".format(len(promoter_controls)))

    return controls + peak_controls + promoter_controls


def diagnose_empty_window(file_path, chrom, start, end, flank=200_000):
    """When a locus comes up with zero CpGs, report the nearest measured CpGs
    on either side so it's possible to tell a coordinate/off-target problem
    apart from a genuine assay coverage gap, without a new full run.
    """
    path = cache_path(file_path, chrom)
    if not os.path.exists(path):
        print("    (no cache to diagnose against)")
        return
    df = pd.read_csv(path)
    nearby = df[(df["pos"] >= start - flank) & (df["pos"] <= end + flank)]
    print("    diagnostic: {} CpGs within +/-{:,}bp of the window on {}".format(
        len(nearby), flank, chrom))
    if not nearby.empty:
        before = nearby[nearby["pos"] < start]
        after = nearby[nearby["pos"] > end]
        if not before.empty:
            print("      nearest CpG before window: pos={}".format(before["pos"].max()))
        if not after.empty:
            print("      nearest CpG after window:  pos={}".format(after["pos"].min()))


LOCUS_PANEL = [
    {"name": "MYC", "chrom": "chr8", "start": 127735000, "end": 127745000},
    {"name": "CDKN2A", "chrom": "chr9", "start": 21991000, "end": 22001000},
    {"name": "SOCS1", "chrom": "chr16", "start": 11252000, "end": 11262000},
    {"name": "GAPDH", "chrom": "chr12", "start": 6530000, "end": 6540000},
    {"name": "ACTB", "chrom": "chr7", "start": 5559000, "end": 5569000},
    {"name": "CD19", "chrom": "chr16", "start": 28928000, "end": 28938000},
    {"name": "MPO", "chrom": "chr17", "start": 58276000, "end": 58286000},
]

CHROM_ORDER = ["chr{}".format(i) for i in range(1, 23)] + ["chrX", "chrY", "chrM"]


def chrom_rank(chrom):
    try:
        return CHROM_ORDER.index(chrom)
    except ValueError:
        return len(CHROM_ORDER)


def cache_path(file_path, chrom):
    base = os.path.splitext(os.path.basename(file_path))[0].replace(".bed", "")
    return os.path.join(CACHE_DIR, "{}__{}.csv".format(base, chrom))


def build_chromosome_caches(file_path, needed_chroms, chunksize=200_000):
    """Streams the file once, bucketing rows for each needed chromosome into
    a cache file. Makes NO assumption about what order chromosomes appear in
    the file (real ENCODE files are not always in chr1..chr22,X,Y order --
    lexicographic sort, e.g. chr1,chr10,chr11,...,chr19,chr2,chr20,..., is
    also common and puts chr7/8/9 near the very end). Instead, since each
    chromosome's rows are still contiguous (just not necessarily in a
    predictable order), a needed chromosome is detected as "done" once we
    observe that we've moved on to a DIFFERENT chromosome after having seen
    some of its rows -- this works regardless of file ordering.
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    needed_chroms = set(needed_chroms)
    missing = {c for c in needed_chroms if not os.path.exists(cache_path(file_path, c))}
    if not missing:
        print("All chromosome caches already exist for {} -- skipping scan.".format(file_path))
        return

    print("Building chromosome caches for {} (need: {})...".format(
        file_path, sorted(missing, key=chrom_rank)))
    buffers = {c: [] for c in missing}
    completed = set()
    prev_last_chrom = None
    t0 = time.time()
    rows_seen = 0

    chunk_iter = pd.read_csv(file_path, sep="\t", header=None, chunksize=chunksize, low_memory=False)
    for chunk in chunk_iter:
        chunk = chunk.rename(columns={0: "chrom", 1: "pos", 10: "meth_percent"})
        rows_seen += len(chunk)

        chunk_chroms_in_order = chunk["chrom"].drop_duplicates().tolist()
        current_last_chrom = chunk_chroms_in_order[-1] if chunk_chroms_in_order else prev_last_chrom

        for c in missing:
            sub = chunk.loc[chunk["chrom"] == c, ["chrom", "pos", "meth_percent"]]
            if not sub.empty:
                buffers[c].append(sub)
            # any needed chromosome we've already collected rows for, that is
            # no longer the trailing (possibly still-in-progress) chromosome
            # of this chunk, has had its full contiguous block read.
            if buffers[c] and c != current_last_chrom:
                completed.add(c)

        prev_last_chrom = current_last_chrom

        if rows_seen % (chunksize * 25) == 0:
            print("  ...scanned {:,} rows, {}/{} needed chromosomes complete ({:.0f}s elapsed)".format(
                rows_seen, len(completed), len(missing), time.time() - t0))

        if completed >= missing:
            print("  all needed chromosomes found complete -- stopping scan early.")
            break

    for c in missing:
        out_path = cache_path(file_path, c)
        if os.path.exists(out_path):
            continue
        if buffers[c]:
            df_c = pd.concat(buffers[c]).drop_duplicates("pos").sort_values("pos")
            df_c.to_csv(out_path, index=False)
            print("  cached {}: {} rows -> {}".format(c, len(df_c), out_path))
        else:
            print("  WARNING: no rows found for {} -- check chromosome naming in the source file.".format(c))

    print("Done caching {} in {:.1f}s ({:,} rows scanned).".format(file_path, time.time() - t0, rows_seen))


def extract_from_chromosome_cache(file_path, chrom, start, end):
    path = cache_path(file_path, chrom)
    if not os.path.exists(path):
        raise FileNotFoundError("No cache for {} on {} -- run build_chromosome_caches first.".format(file_path, chrom))
    df = pd.read_csv(path)
    filtered = df[(df["pos"] >= start) & (df["pos"] <= end)].copy()
    if filtered.empty:
        raise ValueError("No CpGs found in {}:{}-{} (cache: {})".format(chrom, start, end, path))
    filtered["meth_fraction"] = pd.to_numeric(filtered["meth_percent"], errors="coerce") / 100.0
    filtered = filtered.dropna(subset=["meth_fraction"]).drop_duplicates("pos").sort_values("pos")
    return filtered[["chrom", "pos", "meth_fraction"]].reset_index(drop=True)


def stable_seed(*parts):
    """Deterministic, cross-run-stable seed from arbitrary string parts.
    Python's built-in hash() is randomized per-process by default (hash-flood
    protection, PEP 456) -- it looks deterministic but silently isn't, which
    previously made every locus's simulation seed change on every run. zlib's
    crc32 is not subject to that randomization and gives the same integer for
    the same input every time.
    """
    return zlib.crc32("|".join(parts).encode("utf-8")) % (2 ** 31)


def diff_profile_center_concentration(landscape_k562, landscape_gm, start, end):
    """Measures how concentrated the K562-GM12878 methylation DIFFERENCE is
    near the window center -- i.e. near where every simulated trajectory
    starts (see _simulate_core in myc_facilitated_diffusion.py, which always
    starts at (x_min+x_max)/2). A locus whose differential methylation sits
    right at the walker's starting point will produce a bigger kinetic
    effect than the same MEAN difference spread evenly across the window,
    because the walker encounters that barrier immediately and on every
    single trajectory, rather than only some of the time.

    Returns the |K562-GM12878| difference-magnitude-weighted mean distance
    from the window center, normalized to [0, 1] by the window half-width:
      0.0 = all of the differential-methylation signal sits exactly at the
            simulation start point
      1.0 = all of it sits at the window edges, as far from the start point
            as this window allows
    Smaller values mean the effect-relevant signal is concentrated near
    where the walker actually starts.
    """
    pos = landscape_k562["pos"].values
    diff = landscape_k562["smooth_meth"].values - landscape_gm["smooth_meth"].values
    weights = np.abs(diff)
    total_weight = weights.sum()
    center = (start + end) / 2.0
    half_width = (end - start) / 2.0
    if total_weight <= 0 or half_width <= 0:
        return np.nan
    mean_abs_dist = np.sum(weights * np.abs(pos - center)) / total_weight
    return float(mean_abs_dist / half_width)


def run_locus(locus, u_max_kt=None, k_off0=None, k_on=None):
    """u_max_kt/k_off0/k_on default to None, meaning "use myc_facilitated_
    diffusion's module-level defaults" -- identical behavior to before this
    parameter was added. Passing explicit values (e.g. for a parameter
    sensitivity sweep) overrides them for this locus only, without mutating
    any module global, so it's safe to call repeatedly with different
    parameter sets in the same process.
    """
    name, chrom, start, end = locus["name"], locus["chrom"], locus["start"], locus["end"]
    print("\n--- {} ({}:{}-{}) ---".format(name, chrom, start, end))

    raw_k562 = extract_from_chromosome_cache(m.K562_FILE, chrom, start, end)
    raw_gm = extract_from_chromosome_cache(m.GM12878_FILE, chrom, start, end)
    print("  {} CpGs (K562), {} CpGs (GM12878)".format(len(raw_k562), len(raw_gm)))

    landscape_kwargs = {} if u_max_kt is None else {"u_max_kt": u_max_kt}
    landscape_k562 = m.build_dense_landscape(raw_k562, start, end, **landscape_kwargs)
    landscape_gm = m.build_dense_landscape(raw_gm, start, end, **landscape_kwargs)

    meth_k562 = landscape_k562["smooth_meth"].mean()
    meth_gm = landscape_gm["smooth_meth"].mean()
    meth_diff = meth_k562 - meth_gm  # >0 means K562 more methylated here

    center_concentration = diff_profile_center_concentration(landscape_k562, landscape_gm, start, end)

    results_k562 = m.run_ensemble_parallel(landscape_k562, "{} K562".format(name),
                                            base_seed=stable_seed(name, "K562"), verbose=False,
                                            k_off0=k_off0, k_on=k_on)
    results_gm = m.run_ensemble_parallel(landscape_gm, "{} GM12878".format(name),
                                          base_seed=stable_seed(name, "GM12878"), verbose=False,
                                          k_off0=k_off0, k_on=k_on)

    fb_k, dw_k = m.per_worker_stats(results_k562, m.DT_S)
    fb_g, dw_g = m.per_worker_stats(results_gm, m.DT_S)

    sig_fb = m.compare_conditions("fraction_bound", fb_k, fb_g, name_a="K562", name_b="GM12878")
    sig_dw = m.compare_conditions("dwell_time", dw_k, dw_g, name_a="K562", name_b="GM12878")

    dwell_diff = dw_k.mean() - dw_g.mean()
    fb_diff = fb_k.mean() - fb_g.mean()

    # model's prediction: sign(dwell_diff) should be OPPOSITE sign(meth_diff)
    direction_as_predicted = bool(np.sign(dwell_diff) == -np.sign(meth_diff)) if meth_diff != 0 else None

    return {
        "locus": name, "chrom": chrom, "start": start, "end": end,
        "n_cpg_k562": len(raw_k562), "n_cpg_gm12878": len(raw_gm),
        "mean_meth_k562": float(meth_k562), "mean_meth_gm12878": float(meth_gm),
        "meth_diff_k562_minus_gm": float(meth_diff),
        "dwell_k562": float(dw_k.mean()), "dwell_gm12878": float(dw_g.mean()),
        "dwell_diff_k562_minus_gm": float(dwell_diff),
        "dwell_p": sig_dw["p_value"],
        "fraction_bound_k562": float(fb_k.mean()), "fraction_bound_gm12878": float(fb_g.mean()),
        "fraction_bound_diff_k562_minus_gm": float(fb_diff),
        "fraction_bound_p": sig_fb["p_value"],
        "direction_as_predicted": direction_as_predicted,
        "center_concentration": center_concentration,
    }


def residual_outlier_test(df_control, df_gene):
    """Fits a line using ONLY the random control points (the presumed
    genome-wide baseline relationship between methylation difference and
    dwell-time difference), then asks: does each GENE's actual dwell-time
    difference fall outside what that baseline line would predict, given its
    own methylation difference? This is the rigorous version of "does this
    gene look special" -- a gene sitting close to the random-control trend
    line is behaving exactly like a random locus with that much methylation
    difference; a gene far from the line is doing something the baseline
    trend doesn't explain.

    Uses the standard prediction-interval formula for simple linear
    regression: SE_pred(x0) = s * sqrt(1 + 1/n + (x0-xbar)^2/Sxx), then a
    t-test on the residual at each gene's x0 against that prediction SE,
    with degrees of freedom = n_control - 2.

    CAVEAT (important): with only ~5 random control points (3 degrees of
    freedom), this test has very limited statistical power. A gene NOT
    flagged as an outlier here should be read as "not enough data to detect
    a locus-specific effect on top of the baseline", not as proof one
    doesn't exist. Do not over-interpret a small n_control result.
    """
    x_c = df_control["meth_diff_k562_minus_gm"].values
    y_c = df_control["dwell_diff_k562_minus_gm"].values
    n = len(x_c)
    if n < 4:
        print("  Too few random control points (n={}) for a residual outlier test (need >=4).".format(n))
        return None, None

    x_bar = x_c.mean()
    Sxx = np.sum((x_c - x_bar) ** 2)
    if Sxx == 0:
        print("  Random control x-values have no spread -- cannot fit a baseline line.")
        return None, None
    b = np.sum((x_c - x_bar) * (y_c - y_c.mean())) / Sxx
    a = y_c.mean() - b * x_bar
    dof = n - 2
    s = np.sqrt(np.sum((y_c - (a + b * x_c)) ** 2) / dof)

    rows = []
    for _, row in df_gene.iterrows():
        x0, y0 = row["meth_diff_k562_minus_gm"], row["dwell_diff_k562_minus_gm"]
        y_pred = a + b * x0
        se_pred = s * np.sqrt(1 + 1.0 / n + (x0 - x_bar) ** 2 / Sxx)
        resid = y0 - y_pred
        t_stat = resid / se_pred
        p_val = 2 * (1 - stats.t.cdf(abs(t_stat), df=dof))
        rows.append({
            "locus": row["locus"], "meth_diff": x0, "dwell_diff_actual": y0,
            "dwell_diff_predicted_from_random_baseline": y_pred, "residual": resid,
            "se_pred": se_pred, "t_stat": t_stat, "p_value": p_val,
            "outlier_p<0.05": bool(p_val < 0.05),
            "outlier_bonferroni": bool(p_val < 0.05 / len(df_gene)),
        })
    return pd.DataFrame(rows), (a, b, s, dof)


if __name__ == "__main__":
    t0 = time.time()
    control_loci = generate_random_control_loci()
    needed_chroms = sorted({loc["chrom"] for loc in LOCUS_PANEL + control_loci}, key=chrom_rank)

    print("=" * 70)
    print("Building/checking chromosome caches ({} needed: {})".format(
        len(needed_chroms), needed_chroms))
    print("First run: expect this to take longer than a single-locus run,")
    print("since it has to read further into the genome-sorted file.")
    print("=" * 70)
    build_chromosome_caches(m.K562_FILE, needed_chroms)
    build_chromosome_caches(m.GM12878_FILE, needed_chroms)

    def run_panel(panel, panel_name):
        results, failures = [], []
        for locus in panel:
            try:
                r = run_locus(locus)
                results.append(r)
                print("  meth_diff(K562-GM)={:+.3f}  dwell_diff(K562-GM)={:+.3f}s (p={:.4f})  "
                      "as predicted: {}".format(
                          r["meth_diff_k562_minus_gm"], r["dwell_diff_k562_minus_gm"],
                          r["dwell_p"], r["direction_as_predicted"]))
            except Exception as e:
                print("  SKIPPED {}: {}".format(locus["name"], e))
                print("    diagnosing why (K562 side):")
                diagnose_empty_window(m.K562_FILE, locus["chrom"], locus["start"], locus["end"])
                print("    diagnosing why (GM12878 side):")
                diagnose_empty_window(m.GM12878_FILE, locus["chrom"], locus["start"], locus["end"])
                failures.append({"locus": locus["name"], "panel": panel_name, "error": str(e)})
        return results, failures

    print("\n" + "#" * 70)
    print("# GENE PANEL ({} loci)".format(len(LOCUS_PANEL)))
    print("#" * 70)
    gene_results, gene_failures = run_panel(LOCUS_PANEL, "gene")

    print("\n" + "#" * 70)
    print("# RANDOM CONTROL PANEL ({} loci, blind -- no gene/annotation selection)".format(len(control_loci)))
    print("#" * 70)
    control_results, control_failures = run_panel(control_loci, "random_control")

    all_results = gene_results + control_results
    failures = gene_failures + control_failures

    if len(gene_results) < 3:
        print("\nToo few successful gene loci ({}) to compute a cross-locus correlation.".format(len(gene_results)))
    else:
        df = pd.DataFrame(all_results)
        df["panel"] = ["gene"] * len(gene_results) + ["random_control"] * len(control_results)
        df_gene = df[df["panel"] == "gene"]
        df_ctrl = df[df["panel"] == "random_control"]

        def correlate(sub_df, label):
            if len(sub_df) < 3:
                print("  {}: too few loci (n={}) for a correlation.".format(label, len(sub_df)))
                return None
            r, p = stats.pearsonr(sub_df["meth_diff_k562_minus_gm"], sub_df["dwell_diff_k562_minus_gm"])
            n_ok = sub_df["direction_as_predicted"].sum()
            n_tot = sub_df["direction_as_predicted"].notna().sum()
            print("  {}: Pearson r={:.3f}, p={:.4f}  (direction matched: {}/{}, n={})".format(
                label, r, p, n_ok, n_tot, len(sub_df)))
            return r, p

        print("\n" + "=" * 70)
        print("CROSS-LOCUS GENERALIZATION SUMMARY")
        print("-" * 70)
        gene_corr = correlate(df_gene, "Gene panel     ")
        ctrl_corr = correlate(df_ctrl, "Random controls")
        print("-" * 70)
        if ctrl_corr is not None and gene_corr is not None:
            if abs(ctrl_corr[0]) > 0.5 and ctrl_corr[1] < 0.1:
                print("INTERPRETATION: random, non-selected loci show a similarly strong")
                print("pattern. This looks like a GENOME-WIDE baseline methylation")
                print("difference between K562 and GM12878, not gene-specific regulation.")
                print("That is still a real, reportable finding -- just a different and")
                print("more modest claim than 'these specific genes are differentially")
                print("regulated via methylation.' See PROJECT_NOTES.md.")
            else:
                print("INTERPRETATION: random loci do NOT show the same pattern the gene")
                print("panel does -- supports the gene panel result being locus-specific")
                print("rather than a genome-wide artifact.")
        print("=" * 70)

        outlier_df, fit_params = (None, None)
        if len(df_ctrl) >= 4 and not df_gene.empty:
            print("\n" + "-" * 70)
            print("RESIDUAL OUTLIER TEST (genes vs. random-control-only baseline line)")
            print("-" * 70)
            outlier_df, fit_params = residual_outlier_test(df_ctrl, df_gene)
            if outlier_df is not None:
                for _, row in outlier_df.iterrows():
                    flag = ""
                    if row["outlier_bonferroni"]:
                        flag = "  <- outlier (survives Bonferroni correction)"
                    elif row["outlier_p<0.05"]:
                        flag = "  <- outlier at p<0.05 (uncorrected)"
                    print("  {:<10s} residual={:+.4f}s  t={:+.2f}  p={:.4f}{}".format(
                        row["locus"], row["residual"], row["t_stat"], row["p_value"], flag))
                n_dof = fit_params[3]
                print("  (baseline fit from n={} random controls, {} degrees of freedom --".format(
                    len(df_ctrl), n_dof))
                print("   this test has limited power with so few control points; a gene not")
                print("   flagged here means 'not enough data to tell', not 'definitely no effect'.)")
        print("=" * 70)

        concentration_df = None
        if fit_params is not None:
            print("\n" + "-" * 70)
            print("POSITIONAL-CONCENTRATION CHECK")
            print("-" * 70)
            print("Does concentration of the methylation DIFFERENCE near the walker's")
            print("start point (window center) explain residuals from the baseline,")
            print("across ALL {} loci (genes + random controls)?".format(len(df)))

            a, b, s, dof_fit = fit_params
            df["baseline_predicted"] = a + b * df["meth_diff_k562_minus_gm"]
            df["baseline_residual"] = df["dwell_diff_k562_minus_gm"] - df["baseline_predicted"]
            concentration_df = df[["locus", "panel", "center_concentration", "baseline_residual"]].dropna()

            if len(concentration_df) >= 4:
                r_conc, p_conc = stats.pearsonr(concentration_df["center_concentration"],
                                                 concentration_df["baseline_residual"])
                print("  Pearson r={:.3f}, p={:.4f}  (n={})  -- negative r means loci with".format(
                    r_conc, p_conc, len(concentration_df)))
                print("  differential methylation concentrated NEAR the center (small values)")
                print("  tend to have MORE NEGATIVE residuals (bigger-than-predicted effect),")
                print("  which is exactly the mechanism being tested.")

                ctrl_conc = concentration_df.loc[concentration_df["panel"] == "random_control", "center_concentration"]
                for gene_name in df_gene["locus"]:
                    row = concentration_df[concentration_df["locus"] == gene_name]
                    if row.empty or ctrl_conc.empty:
                        continue
                    val = row["center_concentration"].iloc[0]
                    percentile = float((ctrl_conc < val).mean() * 100)
                    print("  {:<10s} center_concentration={:.3f}  ({:.0f}th percentile among "
                          "{} random controls -- lower = more concentrated near center)".format(
                              gene_name, val, percentile, len(ctrl_conc)))
            else:
                print("  Too few loci with a defined concentration metric (n={}) to test.".format(
                    len(concentration_df)))
            print("=" * 70)

        # scatter plot: genes vs random controls, visually distinguished
        fig, ax = plt.subplots(figsize=(7.5, 6.5))
        for sub_df, color, label, marker in [(df_gene, "#2b5c8f", "Gene panel", "o"),
                                               (df_ctrl, "#999999", "Random control", "^")]:
            if sub_df.empty:
                continue
            ax.scatter(sub_df["meth_diff_k562_minus_gm"], sub_df["dwell_diff_k562_minus_gm"],
                       s=60, color=color, label=label, marker=marker, zorder=3)
            for _, row in sub_df.iterrows():
                ax.annotate(row["locus"], (row["meth_diff_k562_minus_gm"], row["dwell_diff_k562_minus_gm"]),
                            textcoords="offset points", xytext=(6, 6), fontsize=8, color=color)

        ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
        ax.axvline(0, color="gray", linewidth=0.8, linestyle="--")

        if len(df_gene) >= 3:
            fit = np.polyfit(df_gene["meth_diff_k562_minus_gm"], df_gene["dwell_diff_k562_minus_gm"], 1)
            x_line = np.linspace(df["meth_diff_k562_minus_gm"].min(), df["meth_diff_k562_minus_gm"].max(), 50)
            ax.plot(x_line, np.polyval(fit, x_line), color="#2b5c8f", linewidth=1.2,
                    linestyle=":", label="gene panel fit")

        if fit_params is not None:
            a, b, s, dof = fit_params
            x_line = np.linspace(df["meth_diff_k562_minus_gm"].min(), df["meth_diff_k562_minus_gm"].max(), 50)
            ax.plot(x_line, a + b * x_line, color="#999999", linewidth=1.5,
                    label="random-control-only baseline")

        if outlier_df is not None:
            flagged = outlier_df[outlier_df["outlier_p<0.05"]]
            if not flagged.empty:
                merged = flagged.merge(df_gene, left_on="locus", right_on="locus")
                ax.scatter(merged["meth_diff_k562_minus_gm"], merged["dwell_diff_k562_minus_gm"],
                           s=180, facecolors="none", edgecolors="red", linewidths=2, zorder=4,
                           label="outlier vs. baseline (p<0.05)")

        ax.set_xlabel("Methylation difference (K562 - GM12878)")
        ax.set_ylabel("1D dwell-time difference (K562 - GM12878, s)")
        title = "Does methylation difference predict dwell-time difference?\n"
        if gene_corr is not None:
            title += "Gene panel: r={:.2f}, p={:.3f} (n={})".format(gene_corr[0], gene_corr[1], len(df_gene))
        if ctrl_corr is not None:
            title += "   |   Random: r={:.2f}, p={:.3f} (n={})".format(ctrl_corr[0], ctrl_corr[1], len(df_ctrl))
        ax.set_title(title, fontsize=10)
        ax.legend()
        plt.tight_layout()
        plt.savefig("multi_locus_dose_response.png", dpi=300)
        plt.close(fig)
        print("Saved multi_locus_dose_response.png")

        if concentration_df is not None and len(concentration_df) >= 4:
            fig2, ax2 = plt.subplots(figsize=(7, 6))
            for panel_name, color, marker in [("gene", "#2b5c8f", "o"), ("random_control", "#999999", "^")]:
                sub = concentration_df[concentration_df["panel"] == panel_name]
                ax2.scatter(sub["center_concentration"], sub["baseline_residual"],
                            color=color, marker=marker, s=60,
                            label="Gene panel" if panel_name == "gene" else "Random control", zorder=3)
                for _, row in sub.iterrows():
                    ax2.annotate(row["locus"], (row["center_concentration"], row["baseline_residual"]),
                                 textcoords="offset points", xytext=(6, 6), fontsize=8, color=color)
            ax2.axhline(0, color="gray", linewidth=0.8, linestyle="--")
            ax2.set_xlabel("Center concentration of |K562-GM12878| methylation difference\n"
                            "(0 = concentrated at walker start point, 1 = at window edges)")
            ax2.set_ylabel("Residual from mean-based baseline (s)\n(more negative = bigger than predicted effect)")
            ax2.set_title("Does WHERE methylation differs (not just how much) explain the outliers?")
            ax2.legend()
            plt.tight_layout()
            plt.savefig("multi_locus_center_concentration.png", dpi=300)
            plt.close(fig2)
            print("Saved multi_locus_center_concentration.png")

        df.to_csv("multi_locus_results.csv", index=False)
        if outlier_df is not None:
            outlier_df.to_csv("multi_locus_residual_outliers.csv", index=False)
            print("Saved multi_locus_residual_outliers.csv")
        if concentration_df is not None:
            concentration_df.to_csv("multi_locus_center_concentration.csv", index=False)
            print("Saved multi_locus_center_concentration.csv")
        with open("multi_locus_summary.json", "w") as f:
            json.dump({
                "loci": all_results, "failures": failures,
                "gene_panel_correlation": {"pearson_r": gene_corr[0], "pearson_p": gene_corr[1]} if gene_corr else None,
                "random_control_correlation": {"pearson_r": ctrl_corr[0], "pearson_p": ctrl_corr[1]} if ctrl_corr else None,
                "residual_outlier_test": outlier_df.to_dict(orient="records") if outlier_df is not None else None,
                "center_concentration": concentration_df.to_dict(orient="records") if concentration_df is not None else None,
            }, f, indent=2)
        print("Saved multi_locus_results.csv, multi_locus_summary.json")

    print("Total wall time: {:.1f}s".format(time.time() - t0))
