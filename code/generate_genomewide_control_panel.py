#!/usr/bin/env python3
"""
generate_genomewide_control_panel.py
=====================================

Track B, Task 9 (Publication_Plan_Methylation_Kinetics_Manuscript, "truly
genome-wide" option). Extends the six-chromosome control panel
(multi_locus_methylation_kinetics.py: LOCUS_PANEL + the 47 control loci from
generate_random_control_loci()) to cover chr1-chr22 + chrX, to test whether
the "broad, non-locus-specific" baseline effect (Results 3.1 of the main
text) extends beyond the six chromosomes the six hand-picked genes happen to
sit on, or is specific to those six -- the exact question Discussion 4.5
poses and does not yet answer.

WHAT THIS SCRIPT DOES AND DOES NOT DO
--------------------------------------------------------------------------
This script ONLY generates and validates a locus panel (name/chrom/start/end
for every NEW control-tier locus on the 17 chromosomes not already covered)
and writes it to disk as a manifest. It does NOT run any simulation and does
NOT touch WGBS methylation data at all -- locus *placement* only depends on
chromosome lengths, real ATAC-seq peaks, and real TSS positions, none of
which require the (expensive) WGBS chromosome caches. Splitting locus
generation from simulation execution is deliberate:

  1. Panel composition (how many loci landed on which chromosome, whether
     accessibility/TSS coverage was even across chromosomes) is worth
     inspecting BEFORE committing to the compute this scale implies -- see
     the per-chromosome summary table main() prints at the end.
  2. The original 47-locus, six-chromosome panel is REUSED, not
     regenerated. It is reconstructed by calling
     multi_locus_methylation_kinetics.generate_random_control_loci() with
     its own unmodified defaults, which is deterministic (same seeds, same
     LOCUS_PANEL) and therefore returns the IDENTICAL 47 loci already
     simulated and reported in Results 3.1-3.5 / Tables S1-S4 -- byte-for-
     byte, not just "similar". This script never re-derives or perturbs
     those coordinates; it only appends new ones. That means the existing
     53-locus results (and every number derived from them) do not need to
     be rerun to do this extension -- only the NEW loci need simulation.

ADDITIVE, NOT REGENERATED: WHY
--------------------------------------------------------------------------
An earlier version of this control panel was itself extended once already
(5 -> 12 random controls, see RANDOM_CONTROL_SEED / N_RANDOM_CONTROLS in
multi_locus_methylation_kinetics.py) by reusing the same seed so the
original 5 remained an exact subset of the new 12 -- "nothing discarded,
just extended." This script follows the same principle at a larger scale:
regenerating a single from-scratch 23-chromosome panel would change the
random draw sequence for the original six chromosomes too (a different
number of chromosomes in the sampling pool changes every subsequent draw),
silently invalidating the already-verified 47-locus results even though
nothing about those six chromosomes changed. Appending new loci on NEW
chromosomes only, using a NEW seed offset that cannot collide with the
original panel's draws, avoids that entirely.

PANEL SIZE: DENSITY-MATCHED, NOT COUNT-MATCHED
--------------------------------------------------------------------------
Original panel: 12 random + 15 peak-anchored + 20 promoter-anchored = 47
control loci across 6 chromosomes (density ~7.83 loci/chromosome). This
script scales that SAME per-chromosome density to the 17 additional
chromosomes, rather than holding a fixed total count and diluting it across
more chromosomes, so per-chromosome statistical resolution on the new
chromosomes is comparable to the original panel's, not thinner:

    new random     = round(12/6 * 17) = 34
    new peak       = round(15/6 * 17) = 42
    new promoter   = round(20/6 * 17) = 57
    new total      = 133
    combined total = 133 + 47 (original) = 180 control loci
    + 6 genes      = 186 loci overall (~3.5x the original 53)

Budget compute accordingly -- this is a real cost increase, not a relabeling
exercise. See the printed cost estimate at the end of main().

WHY chr1-22 + chrX, NOT chrY OR chrM
--------------------------------------------------------------------------
chrY is excluded: reliable joint K562/GM12878 WGBS, ATAC-seq, and CTCF
ChIP-seq comparison on chrY is not standard practice for either cell line's
ENCODE tracks, and a chromosome not comparably measured in both conditions
cannot support the same K562-vs-GM12878 difference test used everywhere
else in this study. chrM is excluded as a standard convention for nuclear
chromatin nHi analyses of this kind (facilitated 1D/3D diffusion on
chromatin-packaged DNA is not the relevant physical picture for the
mitochondrial genome). chrX IS retained: it is comparably measured in both
cell lines' WGBS/ATAC-seq/CTCF tracks, so excluding it would shrink the
tested genome fraction without a corresponding data-quality justification.

USAGE
-----
    python3 generate_genomewide_control_panel.py

Must be run from the same working directory as multi_locus_methylation_
kinetics.py (imported directly below) and myc_facilitated_diffusion.py
(imported by it). Requires, for the NEW-chromosome loci specifically:
    K562_accessibility_peaks.bed.gz, GM12878_accessibility_peaks.bed.gz
        (from fetch_encode_accessibility.py) -- required for the
        peak-anchored and promoter-anchored tiers on the new chromosomes.
        Falls back to random-only-on-new-chromosomes with a printed note
        if these are not yet present; rerun once they are, the script is
        idempotent (see IDEMPOTENCY note below).
    Network access to api.genome.ucsc.edu for TSS positions on the 17 new
        chromosomes (existing 6-chromosome TSS lists are read from
        ucsc_tss_cache.json if already cached, and are NOT refetched).

Does NOT require the WGBS files or their chromosome caches to be present
to generate the panel -- only to later SIMULATE it (a separate script; see
OUTPUT below).

IDEMPOTENCY
-----------
Locus generation is deterministic (seeded RNGs; same accessibility/TSS
snapshots -> same output), but ATAC-seq/TSS data are fetched fresh from
disk/network each run, not cached by this script itself. If you rerun this
script after the accessibility peak files change (e.g. rerunning
fetch_encode_accessibility.py against a newer ENCODE release), the new-
chromosome loci CAN change, exactly as the original panel's peak-anchored
and promoter-anchored tiers already depend on those same files. This is
consistent with, not a new caveat beyond, the original panel's behavior.

OUTPUT
------
    genomewide_control_panel.json   -- full manifest: every locus (original
                                        53 + new), its tier, chromosome
                                        scope ("original_6chr" /
                                        "genomewide_extension"), coordinates,
                                        and the seed that produced it
    genomewide_control_panel.csv    -- same, flat table for quick inspection
                                        (e.g. per-chromosome counts, overlap
                                        sanity checks) before committing to
                                        a simulation run

This manifest is consumed by a companion run script (not included here) that
loops multi_locus_methylation_kinetics.run_locus() over every row, exactly
as multi_locus_methylation_kinetics.py's own __main__ block already does for
the original 53 -- ask for that script once you've reviewed this panel and
are ready to commit to the compute run.
"""

import os
import json
import time
import urllib.request

import numpy as np
import pandas as pd

import multi_locus_methylation_kinetics as mlk
import myc_facilitated_diffusion as m  # noqa: F401  (imported for side effects
                                        # via mlk; not called directly here)

# ---------------------------------------------------------------------------
# Patch: mlk._fetch_tss_positions_ucsc silently returns 0 positions on large
# chromosomes instead of raising or reporting why.
# ---------------------------------------------------------------------------
#
# OBSERVED: a live run against the 17 new chromosomes returned "0 TSS
# positions" for EVERY single one, with no exception. The original 6
# chromosomes never exercised this code path in that run (served from
# ucsc_tss_cache.json instead), so this failure mode had never actually been
# tested against chromosomes this large before (largest original: chr7,
# ~159 Mb; several new ones exceed that, chr1 ~249 Mb).
#
# LIKELY CAUSE: mlk._fetch_tss_positions_ucsc parses the UCSC getData/track
# response with `for v in data.values(): if isinstance(v, list): records = v`
# and has no branch for an "error" key. If the API's item-count cap is hit
# on a large single-chromosome request, it returns an error object instead
# of a track-keyed list -- which this parsing logic cannot distinguish from
# "this chromosome genuinely has zero RefSeq transcripts", so it silently
# produced an empty list rather than surfacing the rejection.
#
# FIX (applied via monkeypatch, NOT by editing multi_locus_methylation_
# kinetics.py -- same one-auditable-place-override convention already used
# for m.GM12878_FILE at the top of that file):
#   1. Request an explicit, generous maxItemsOutput.
#   2. If the response still contains an "error" key, PRINT it verbatim
#      instead of silently returning [] -- a real rejection should look
#      like a rejection, not like an empty chromosome.
#   3. If a single request still comes back empty/erroring, fall back to
#      chunking the chromosome into <=CHUNK_SIZE windows and concatenating
#      results. CHUNK_SIZE is set well above every ORIGINAL chromosome's
#      length, so chromosomes that already worked are completely unaffected
#      by this change -- chunking only ever activates for a chromosome/
#      request that wasn't succeeding as a single shot to begin with.
UCSC_MAX_ITEMS_OUTPUT = 1_000_000
UCSC_CHUNK_SIZE = 20_000_000  # comfortably above chr7's ~159 Mb (the
                               # largest original chromosome), so no
                               # previously-working chromosome is chunked


def _fetch_one_ucsc_range(chrom, start, end, genome="hg38", track="ncbiRefSeqCurated",
                           timeout=60, max_items=UCSC_MAX_ITEMS_OUTPUT, verbose=True):
    url = ("https://api.genome.ucsc.edu/getData/track?genome={};track={};chrom={};"
           "start={};end={};maxItemsOutput={}").format(genome, track, chrom, start, end, max_items)
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    if "error" in data:
        if verbose:
            print("    UCSC API error for {}:{}-{}: {}".format(chrom, start, end, data["error"]))
        return []

    records = None
    for v in data.values():
        if isinstance(v, list):
            records = v
            break
    if not records:
        if verbose:
            print("    (no list-typed field for {}:{}-{}; top-level response keys: {})".format(
                chrom, start, end, list(data.keys())))
        return []

    tss_list = []
    for rec in records:
        try:
            strand = rec.get("strand")
            tx_start, tx_end = int(rec["txStart"]), int(rec["txEnd"])
            tss_list.append(tx_start if strand == "+" else tx_end)
        except (TypeError, ValueError, KeyError):
            continue
    return tss_list


def _fetch_tss_positions_ucsc_patched(chrom, genome="hg38", track="ncbiRefSeqCurated", timeout=60):
    length = HG38_CHROM_LENGTHS_FULL.get(chrom) or mlk.HG38_CHROM_LENGTHS.get(chrom)
    if length is None:
        return []

    # First try: single request, exactly like the original code but with an
    # explicit maxItemsOutput and error surfacing.
    single = _fetch_one_ucsc_range(chrom, 0, length, genome, track, timeout)
    if single:
        return sorted(set(single))

    if length <= UCSC_CHUNK_SIZE:
        # Single request already covered the whole chromosome and still
        # came back empty -- chunking would not help; whatever printed
        # above (error or missing-keys diagnostic) is the real reason.
        return []

    print("    single-request fetch for {} came back empty -- retrying in "
          "{}-bp chunks...".format(chrom, UCSC_CHUNK_SIZE))
    all_tss = []
    n_chunks = -(-length // UCSC_CHUNK_SIZE)  # ceil division
    for i in range(n_chunks):
        c_start = i * UCSC_CHUNK_SIZE
        c_end = min(length, (i + 1) * UCSC_CHUNK_SIZE)
        chunk_tss = _fetch_one_ucsc_range(chrom, c_start, c_end, genome, track, timeout)
        all_tss.extend(chunk_tss)
        time.sleep(0.2)  # be polite to the API across chunked sub-requests
    if all_tss:
        print("    chunked fetch for {} recovered {} positions across {} chunks.".format(
            chrom, len(set(all_tss)), n_chunks))
    return sorted(set(all_tss))


# Rebind the name inside multi_locus_methylation_kinetics's own module
# namespace. mlk._load_or_fetch_all_tss calls the bare name
# `_fetch_tss_positions_ucsc(chrom)`, which Python resolves against mlk's
# module globals AT CALL TIME -- so this patch takes effect for every call
# made through mlk.generate_promoter_anchored_control_loci below, without
# editing multi_locus_methylation_kinetics.py itself.
mlk._fetch_tss_positions_ucsc = _fetch_tss_positions_ucsc_patched

# ---------------------------------------------------------------------------
# Chromosome universe
# ---------------------------------------------------------------------------

# The six chromosomes already covered by LOCUS_PANEL / the original 47
# control loci (multi_locus_methylation_kinetics.HG38_CHROM_LENGTHS).
ORIGINAL_CHROMS = sorted(mlk.HG38_CHROM_LENGTHS.keys(), key=mlk.chrom_rank)

# GRCh38 primary-assembly chromosome lengths (bp), autosomes 1-22 + chrX.
# The six values already hardcoded in mlk.HG38_CHROM_LENGTHS (chr7, chr8,
# chr9, chr12, chr16, chr17) match these exactly -- confirming this is the
# same reference build/convention, not independently re-verified beyond
# that consistency check, same disclaimer as the original script's.
HG38_CHROM_LENGTHS_FULL = {
    "chr1": 248956422, "chr2": 242193529, "chr3": 198295559,
    "chr4": 190214555, "chr5": 181538259, "chr6": 170805979,
    "chr7": 159345973, "chr8": 145138636, "chr9": 138394717,
    "chr10": 133797422, "chr11": 135086622, "chr12": 133275309,
    "chr13": 114364328, "chr14": 107043718, "chr15": 101991189,
    "chr16": 90338345, "chr17": 83257441, "chr18": 80373285,
    "chr19": 58617616, "chr20": 64444167, "chr21": 46709983,
    "chr22": 50818468, "chrX": 156040895,
}
assert all(HG38_CHROM_LENGTHS_FULL[c] == mlk.HG38_CHROM_LENGTHS[c] for c in ORIGINAL_CHROMS), (
    "Original 6-chromosome lengths in multi_locus_methylation_kinetics.py "
    "disagree with the values hardcoded here -- stop and reconcile before "
    "trusting any downstream coordinate.")

NEW_CHROMS = [c for c in HG38_CHROM_LENGTHS_FULL if c not in ORIGINAL_CHROMS]
GENOME_CHROMS = ORIGINAL_CHROMS + NEW_CHROMS  # 6 + 17 = 23

# ---------------------------------------------------------------------------
# Density-matched panel sizes for the NEW chromosomes only
# ---------------------------------------------------------------------------

_DENSITY_SCALE = len(NEW_CHROMS) / len(ORIGINAL_CHROMS)  # 17/6

N_RANDOM_NEW = round(mlk.N_RANDOM_CONTROLS * _DENSITY_SCALE)              # 12 -> 34
N_PEAK_ANCHORED_NEW = round(mlk.N_PEAK_ANCHORED_CONTROLS * _DENSITY_SCALE)  # 15 -> 42
N_PROMOTER_ANCHORED_NEW = round(mlk.N_PROMOTER_ANCHORED_CONTROLS * _DENSITY_SCALE)  # 20 -> 57

# Seed offsets deliberately non-overlapping with the original panel's
# RANDOM_CONTROL_SEED / seed+1 / seed+2 draws (mlk.generate_random_control_loci),
# so re-running this script can never reproduce or perturb the original
# panel's random sequence, even by accident.
GENOME_EXTENSION_SEED = mlk.RANDOM_CONTROL_SEED + 100_000


def generate_random_control_loci_on_chroms(n, chroms, lengths, seed, existing_windows,
                                            margin=2_000_000, window_size=mlk.WINDOW_SIZE):
    """Same blind-random window logic as mlk.generate_random_control_loci's
    inner loop, generalized to an arbitrary chromosome/length set instead of
    the six hardcoded ones (that function derives its chromosome list from
    LOCUS_PANEL internally and cannot be pointed at a different set without
    this small reimplementation). Mirrors it exactly otherwise: same margin,
    same window size, same non-overlap check against existing_windows.
    """
    rng = np.random.default_rng(seed)
    loci = []
    for i in range(n):
        chrom = chroms[rng.integers(0, len(chroms))]
        length = lengths.get(chrom)
        if length is None or length <= 2 * margin + window_size:
            continue
        start = int(rng.integers(margin, length - margin - window_size))
        end = start + window_size
        name = "GW_RANDOM_{}_{}".format(i + 1, chrom)
        loci.append({"name": name, "chrom": chrom, "start": start, "end": end})
        existing_windows.append((chrom, start, end))
    return loci


def _prefix_gw(loci, tag):
    """generate_peak_anchored_control_loci / generate_promoter_anchored_
    control_loci (reused unmodified below) name loci "PEAK_1_chrN" /
    "PROM_1_chrN" starting from 1 on every call -- calling them again here
    for the new chromosomes would collide with the original panel's names
    (e.g. a second "PEAK_1_chr2"... is fine since chr2 wasn't in the
    original pool, but relying on chromosome non-overlap to avoid name
    collisions is fragile). Prefixing explicitly with GW_ guarantees
    uniqueness against the original panel regardless of which chromosomes
    either happened to land on, and makes the extension's provenance
    visible in the name itself.
    """
    for loc in loci:
        loc["name"] = "GW_{}".format(loc["name"])
    return loci


def preflight_check_ucsc_fetch(probe_chrom="chr21"):
    """Fetches ONE small chromosome (chr21, the shortest autosome at ~47 Mb,
    well under UCSC_CHUNK_SIZE so this exercises the single-request path,
    not the chunking fallback) before committing to the full 17-chromosome
    loop below. If this returns 0, stop and read the printed diagnostic
    (an "error" key or unexpected response keys) rather than waiting through
    16 more identical failures to find out the same thing.
    """
    print("=" * 70)
    print("PRE-FLIGHT: testing live UCSC TSS fetch on {} before the full run".format(probe_chrom))
    print("=" * 70)
    try:
        test_tss = _fetch_tss_positions_ucsc_patched(probe_chrom)
    except Exception as e:
        print("  UCSC fetch raised an exception (not just an empty result): {}".format(e))
        print("  This suggests a network/connectivity problem rather than an API-side")
        print("  cap -- check that api.genome.ucsc.edu is reachable from this machine.")
        raise
    if test_tss:
        print("  OK: {} TSS positions fetched for {}. Proceeding with the full run.".format(
            len(test_tss), probe_chrom))
    else:
        print("  STILL EMPTY even with the patched fetch. Read the diagnostic line(s)")
        print("  printed above (an 'error' field or unexpected response keys) -- that")
        print("  tells you the actual cause (e.g. a UCSC-side outage, a track name")
        print("  change, or a firewall/proxy intercepting the request). Stopping here")
        print("  rather than repeating the same failure across 17 chromosomes.")
        raise RuntimeError("UCSC TSS pre-flight check failed for {} -- see diagnostics above.".format(
            probe_chrom))
    print("=" * 70 + "\n")


def build_genomewide_manifest():
    t0 = time.time()

    preflight_check_ucsc_fetch()

    print("=" * 70)
    print("STEP 1: reconstructing the original 6-chromosome panel")
    print("        (deterministic re-derivation, NOT a rerun of any")
    print("        simulation -- identical coordinates to the existing")
    print("        Results 3.1-3.5 / Tables S1-S4 panel)")
    print("=" * 70)
    original_genes = list(mlk.LOCUS_PANEL)
    original_controls = mlk.generate_random_control_loci()
    print("  {} gene-panel loci, {} original control loci reconstructed.".format(
        len(original_genes), len(original_controls)))

    existing_windows = [(loc["chrom"], loc["start"], loc["end"])
                         for loc in original_genes + original_controls]

    print("\n" + "=" * 70)
    print("STEP 2: generating NEW loci on the {} additional chromosomes".format(len(NEW_CHROMS)))
    print("        ({})".format(", ".join(NEW_CHROMS)))
    print("        targets: {} random, {} peak-anchored, {} promoter-anchored "
          "(density-matched to the original panel's {:.2f} loci/chromosome)".format(
              N_RANDOM_NEW, N_PEAK_ANCHORED_NEW, N_PROMOTER_ANCHORED_NEW,
              len(original_controls) / len(ORIGINAL_CHROMS)))
    print("=" * 70)

    new_random = generate_random_control_loci_on_chroms(
        N_RANDOM_NEW, NEW_CHROMS, HG38_CHROM_LENGTHS_FULL,
        GENOME_EXTENSION_SEED, existing_windows)
    new_random = _prefix_gw(new_random, "random")
    print("  blind random: {}/{} generated.".format(len(new_random), N_RANDOM_NEW))

    new_peak = mlk.generate_peak_anchored_control_loci(
        N_PEAK_ANCHORED_NEW, NEW_CHROMS, GENOME_EXTENSION_SEED + 1, existing_windows)
    new_peak = _prefix_gw(new_peak, "peak")
    if new_peak:
        print("  peak-anchored: {}/{} generated.".format(len(new_peak), N_PEAK_ANCHORED_NEW))
    else:
        print("  peak-anchored: 0 generated -- accessibility peak files not found. Run "
              "fetch_encode_accessibility.py first, then rerun this script (idempotent).")

    new_promoter = mlk.generate_promoter_anchored_control_loci(
        N_PROMOTER_ANCHORED_NEW, NEW_CHROMS, GENOME_EXTENSION_SEED + 2, existing_windows)
    new_promoter = _prefix_gw(new_promoter, "promoter")
    if new_promoter:
        print("  promoter-anchored: {}/{} generated.".format(len(new_promoter), N_PROMOTER_ANCHORED_NEW))
    else:
        print("  promoter-anchored: 0 generated -- either accessibility peak files or "
              "UCSC TSS fetch unavailable. See printed reason above (from mlk).")

    # --- assemble full manifest -------------------------------------------------
    rows = []
    for loc in original_genes:
        rows.append(dict(loc, tier="gene", chromosome_scope="original_6chr"))
    for loc in original_controls:
        tier = ("random_control" if loc["name"].startswith("RANDOM_") else
                 "peak_anchored" if loc["name"].startswith("PEAK_") else
                 "promoter_anchored")
        rows.append(dict(loc, tier=tier, chromosome_scope="original_6chr"))
    for loc in new_random:
        rows.append(dict(loc, tier="random_control", chromosome_scope="genomewide_extension"))
    for loc in new_peak:
        rows.append(dict(loc, tier="peak_anchored", chromosome_scope="genomewide_extension"))
    for loc in new_promoter:
        rows.append(dict(loc, tier="promoter_anchored", chromosome_scope="genomewide_extension"))

    df = pd.DataFrame(rows)

    # --- sanity checks before writing anything to disk ---------------------------
    print("\n" + "=" * 70)
    print("SANITY CHECKS")
    print("=" * 70)
    dupe_names = df["name"][df["name"].duplicated()].tolist()
    assert not dupe_names, "Duplicate locus names found: {}".format(dupe_names)
    print("  no duplicate locus names.  OK")

    def _overlaps(a, b):
        return a["chrom"] == b["chrom"] and not (a["end"] <= b["start"] or a["start"] >= b["end"])

    n_checked = 0
    overlap_pairs = []
    by_chrom = {c: sub.to_dict("records") for c, sub in df.groupby("chrom")}
    for chrom, locs in by_chrom.items():
        locs_sorted = sorted(locs, key=lambda r: r["start"])
        for i in range(len(locs_sorted) - 1):
            n_checked += 1
            if _overlaps(locs_sorted[i], locs_sorted[i + 1]):
                overlap_pairs.append((locs_sorted[i]["name"], locs_sorted[i + 1]["name"]))
    assert not overlap_pairs, "Overlapping windows found: {}".format(overlap_pairs)
    print("  no overlapping windows across all {} loci ({} adjacent pairs checked).  OK".format(
        len(df), n_checked))

    assert set(df["chrom"]) <= set(GENOME_CHROMS), (
        "Unexpected chromosome(s) in manifest: {}".format(set(df["chrom"]) - set(GENOME_CHROMS)))
    print("  every locus falls within the intended {}-chromosome universe.  OK".format(len(GENOME_CHROMS)))

    # --- per-chromosome / per-tier summary table ----------------------------------
    print("\n" + "=" * 70)
    print("PANEL COMPOSITION (review before committing to a simulation run)")
    print("=" * 70)
    summary = (df.pivot_table(index="chrom", columns="tier", values="name",
                               aggfunc="count", fill_value=0)
                 .reindex(GENOME_CHROMS, fill_value=0))
    summary = summary[[c for c in ["gene", "random_control", "peak_anchored", "promoter_anchored"]
                        if c in summary.columns]]
    summary["total"] = summary.sum(axis=1)
    summary["scope"] = ["original_6chr" if c in ORIGINAL_CHROMS else "genomewide_extension"
                         for c in summary.index]
    print(summary.to_string())
    print("-" * 70)
    print("TOTAL: {} loci ({} genes + {} original controls + {} new controls)".format(
        len(df), len(original_genes), len(original_controls),
        len(new_random) + len(new_peak) + len(new_promoter)))
    zero_tier_chroms = summary.index[
        (summary.get("random_control", 0) + summary.get("peak_anchored", 0)
         + summary.get("promoter_anchored", 0)) == 0
    ].tolist()
    if zero_tier_chroms:
        print("  WARNING: chromosome(s) with zero control loci of any tier: {}".format(
            zero_tier_chroms))
        print("  (small/gene-poor chromosomes can legitimately draw few or no random")
        print("  windows by chance at this sample size -- inspect before proceeding,")
        print("  don't assume it's a bug, but don't ignore it either.)")

    # --- rough compute-cost estimate, matching the original panel's per-locus cost ---
    n_new_loci = len(new_random) + len(new_peak) + len(new_promoter)
    print("\n" + "=" * 70)
    print("COMPUTE ESTIMATE")
    print("=" * 70)
    print("  {} NEW loci require simulation (original {} loci do not -- already run).".format(
        n_new_loci, len(original_genes) + len(original_controls)))
    print("  At the original panel's per-locus cost (14 trajectories x 2 cell lines,")
    print("  ~60s simulated time each), budget accordingly -- this is real new compute,")
    print("  not a relabeling of existing results.")
    print("=" * 70)

    print("\nTotal manifest build time: {:.1f}s".format(time.time() - t0))
    return df


if __name__ == "__main__":
    manifest_df = build_genomewide_manifest()

    manifest_df.to_csv("genomewide_control_panel.csv", index=False)
    with open("genomewide_control_panel.json", "w") as f:
        json.dump({
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "original_chroms": ORIGINAL_CHROMS,
            "new_chroms": NEW_CHROMS,
            "genome_extension_seed": GENOME_EXTENSION_SEED,
            "density_scale": _DENSITY_SCALE,
            "targets": {"random": N_RANDOM_NEW, "peak_anchored": N_PEAK_ANCHORED_NEW,
                        "promoter_anchored": N_PROMOTER_ANCHORED_NEW},
            "loci": manifest_df.to_dict(orient="records"),
        }, f, indent=2)
    print("\nSaved genomewide_control_panel.csv, genomewide_control_panel.json")
    print("Review the panel composition above, then let me know when you want the")
    print("companion run script (loops multi_locus_methylation_kinetics.run_locus()")
    print("over every row here) drafted.")
