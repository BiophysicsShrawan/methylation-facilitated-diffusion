#!/usr/bin/env python3
"""
Orthogonal validation, take 2: does real CTCF occupancy agree with the model?
==================================================================================

WHY THIS EXISTS
-----------------
validate_accessibility.py tested the model against bulk ATAC-seq accessibility
and found no support under any of three corrections. One explicit, pre-
specified explanation offered in the manuscript's Discussion (4.3) is that
bulk accessibility is a composite signal shaped by many factors, most of
which are not established to be methylation-sensitive -- so a null result
there does not by itself falsify the model's core assumption for a factor
that IS methylation-sensitive.

This script re-runs the same validation logic against real ENCODE CTCF
ChIP-seq occupancy instead. CTCF is a deliberate, non-arbitrary choice: its
core binding motif's methylation sensitivity is one of the best-documented
cases in the literature (manuscript ref [8]), and it is one of the most
heavily ChIP-seq-profiled factors in ENCODE for both K562 and GM12878. If
the model's methylation-repelled-search assumption holds for any real
factor, this is one of the best places to look for it.

Same two-test structure as validate_accessibility.py:
  Test 1: real methylation diff vs. real CTCF occupancy diff (data sanity
          check -- established literature direction: more methylation,
          less CTCF binding)
  Test 2: real CTCF occupancy diff vs. SIMULATED dwell-time diff (the
          actual validation)

Same three corrections carried over (informative subset / rank-normalized /
promoter-restricted), PLUS a new fourth correction specific to this test:
CTCF-MOTIF-RESTRICTED subset. Occupancy differences at loci with no CTCF
motif at all are not a fair test of the model regardless of methylation --
CTCF simply should not bind there, real or simulated. This restricts the
comparison to loci where a real CTCF motif (JASPAR MA0139) is present in
the reference sequence, scored above JASPAR's own recommended relative
threshold.

The motif-restricted correction requires two things this project has not
needed before, fetched live (no hardcoded sequence or matrix data, matching
this project's established convention -- see fetch_encode_accessibility.py,
the UCSC-TSS control tier in multi_locus_methylation_kinetics.py):
  - biopython (`pip install biopython`), for PWM construction and scanning
  - network access to jaspar.genereg.net (motif) and api.genome.ucsc.edu
    (reference sequence per locus window)
If either is unavailable, this correction is SKIPPED with a clear printed
reason -- the other three corrections and both main tests still run and
save normally. This mirrors the graceful-degradation pattern already used
in generate_si_figures.py for figures with missing optional inputs.

REQUIRES
--------
    multi_locus_results_with_accessibility.csv  (from validate_accessibility.py
                                                   -- already has chrom/start/end/
                                                   meth_diff/dwell_diff/panel for
                                                   all 53 loci)
    K562_CTCF_chip_peaks.bed.gz                  (from fetch_encode_ctcf_chip.py)
    GM12878_CTCF_chip_peaks.bed.gz

USAGE
-----
    python3 validate_ctcf_chip.py
    python3 validate_ctcf_chip.py --no-motif-scan            # skip the motif
                                                                # correction outright
    python3 validate_ctcf_chip.py --motif-threshold=0.70      # override the relative
                                                                # PWM-score cutoff (default
                                                                # 0.70; see MOTIF_RELATIVE_
                                                                # THRESHOLD comment -- if a
                                                                # first run reports very few
                                                                # or nearly all loci passing,
                                                                # that is itself a sign to
                                                                # try a different value here,
                                                                # not to trust either extreme)
"""

import sys
import json
import time
import urllib.request
import urllib.parse

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

K562_PEAKS_FILE = "K562_CTCF_chip_peaks.bed.gz"
GM12878_PEAKS_FILE = "GM12878_CTCF_chip_peaks.bed.gz"
RESULTS_CSV = "multi_locus_results_with_accessibility.csv"

JASPAR_MATRIX_ID = "MA0139.1"  # CTCF, JASPAR CORE vertebrates. Note: JASPAR
# lists a few different CTCF binding variants (e.g. MA0139.1 vs .2); MA0139.1
# is the long-established, most widely cited version in the literature and
# is used here for that reason, not because it was checked to be "best".
JASPAR_API_URL = "https://jaspar.elixir.no/api/v1/matrix/{}/".format(JASPAR_MATRIX_ID)
# (jaspar.genereg.net, used in older papers/tutorials, has moved to this
# elixir.no domain -- verified against JASPAR's current documentation and a
# live example response before writing this, rather than assumed.)
UCSC_SEQUENCE_URL = "https://api.genome.ucsc.edu/getData/sequence"

# Fraction of the PWM's max possible score required to call a motif present.
# DEFAULT CHANGED from an initial 0.80 after the first real run on this
# project's 53-locus panel found only 1/53 loci passed it -- 80% of max
# requires a near-exact match to the consensus at nearly every one of
# CTCF's 19 positions, which is stricter than most real, functional CTCF
# sites actually score in practice (the motif has genuine degeneracy at
# several positions). 0.70 is still a commonly-used, non-arbitrary cutoff
# in the motif-scanning literature, but this remains a real modeling choice
# -- override with --motif-threshold=X to try others, and treat the
# resulting subset size as a diagnostic in itself (too few loci pass ->
# still too strict; nearly every locus passes -> too permissive to be a
# real restriction).
MOTIF_RELATIVE_THRESHOLD = 0.70

# narrowPeak (BED6+4): chrom, start, end, name, score, strand, signalValue, pValue, qValue, peak
NARROWPEAK_COLS = ["chrom", "start", "end", "name", "score", "strand",
                    "signalValue", "pValue", "qValue", "peak"]


def load_narrowpeak(path):
    df = pd.read_csv(path, sep="\t", header=None, compression="infer")
    df = df.iloc[:, :10]
    df.columns = NARROWPEAK_COLS
    df["signalValue"] = pd.to_numeric(df["signalValue"], errors="coerce")
    df = df.dropna(subset=["signalValue"])
    return df.sort_values(["chrom", "start"]).reset_index(drop=True)


def occupancy_score(peaks_df, chrom, start, end):
    """Signal-weighted peak coverage density within [start, end) -- same
    definition as validate_accessibility.py's accessibility_score(), kept
    identical on purpose so the two validation signals are computed the
    same way and are directly comparable in the manuscript."""
    sub = peaks_df[(peaks_df["chrom"] == chrom) &
                   (peaks_df["end"] > start) & (peaks_df["start"] < end)]
    if sub.empty:
        return 0.0
    overlap = np.minimum(sub["end"].values, end) - np.maximum(sub["start"].values, start)
    overlap = np.clip(overlap, 0, None)
    score = float(np.sum(overlap * sub["signalValue"].values))
    return score / (end - start)


# ---------------------------------------------------------------------------
# Motif-restricted correction (new). Every piece here is optional and fails
# soft: any missing package or unreachable API degrades to "skip this
# correction", never to a crash of the rest of the script.
# ---------------------------------------------------------------------------

def _try_import_biopython():
    try:
        from Bio.motifs import Motif  # noqa: F401
        from Bio.motifs.matrix import PositionSpecificScoringMatrix  # noqa: F401
        from Bio.Seq import Seq  # noqa: F401
        return True
    except ImportError:
        print("  biopython not installed (`pip install biopython --break-system-packages`)"
              " -- skipping motif-restricted correction.")
        return False


def fetch_ctcf_pwm():
    """Fetches the CTCF position-frequency matrix live from JASPAR (no
    hardcoded matrix values), converts it to a log-odds PWM against a
    uniform 0.25/base background with a small pseudocount, matching
    standard practice and JASPAR's own documented convention."""
    from Bio.motifs.matrix import PositionSpecificScoringMatrix

    req = urllib.request.Request(JASPAR_API_URL, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    pfm_counts = data["pfm"]  # {"A": [...], "C": [...], "G": [...], "T": [...]}
    length = len(pfm_counts["A"])
    pseudocount = 0.8
    background = {"A": 0.25, "C": 0.25, "G": 0.25, "T": 0.25}

    total_per_col = [sum(pfm_counts[b][i] for b in "ACGT") for i in range(length)]
    pssm_values = {b: [] for b in "ACGT"}
    for i in range(length):
        col_total = total_per_col[i] + 4 * pseudocount
        for b in "ACGT":
            freq = (pfm_counts[b][i] + pseudocount) / col_total
            pssm_values[b].append(np.log2(freq / background[b]))

    pssm = PositionSpecificScoringMatrix("ACGT", pssm_values)
    print("  Fetched JASPAR {} (CTCF), motif length {} bp, max score {:.2f}".format(
        JASPAR_MATRIX_ID, length, pssm.max))
    return pssm


def fetch_locus_sequence(chrom, start, end, genome="hg38"):
    """Live-fetches the reference DNA sequence for one window from UCSC's
    REST API -- the same live-query convention already used for the
    promoter-anchored control tier's real TSS lookups in
    multi_locus_methylation_kinetics.py. Only the reference sequence is
    needed (not per-cell-line): CTCF's motif is a property of the DNA
    sequence itself, which K562 and GM12878 share; methylation is what
    differs between them, and is handled separately via the ChIP occupancy
    signal, not via the sequence."""
    url = "{}?genome={};chrom={};start={};end={}".format(
        UCSC_SEQUENCE_URL, genome, chrom, start, end)
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["dna"].upper()


def locus_has_ctcf_motif(pssm, sequence, relative_threshold=MOTIF_RELATIVE_THRESHOLD):
    """True if either strand of `sequence` contains a match scoring at or
    above relative_threshold * pssm.max. Uses biopython's own scanning
    (Bio.Seq reverse_complement + pssm.calculate) rather than a hand-rolled
    scan, since a subtle off-by-one in a hand-rolled PWM scanner would be
    exactly the kind of silent bug this project has caught and fixed before
    (see PROJECT_NOTES.md) and there is no reason to re-risk that here."""
    from Bio.Seq import Seq

    seq = Seq(sequence.replace("N", "A"))  # PSSM scanning requires ACGT only;
    # rare reference N's are replaced with a fixed base rather than dropped,
    # so window coordinates stay aligned with the rest of the pipeline. This
    # can only ever cause a FALSE motif call at the N position itself, never
    # a missed real motif elsewhere in the window, and N's are rare enough
    # in the hg38 reference at these loci that this is not expected to
    # matter in practice -- flagged here rather than silently assumed fine.
    threshold = relative_threshold * pssm.max
    for strand_seq in (seq, seq.reverse_complement()):
        scores = pssm.calculate(strand_seq)
        scores = np.atleast_1d(scores)
        if np.any(scores >= threshold):
            return True
    return False


def build_motif_restricted_subset(df, enabled=True, relative_threshold=MOTIF_RELATIVE_THRESHOLD):
    """Returns (df_motif, subset_description) or (None, reason) if the
    correction could not be computed. Never raises -- every failure mode
    downgrades to a clearly-printed skip."""
    if not enabled:
        return None, "disabled via --no-motif-scan"
    if not _try_import_biopython():
        return None, "biopython not available"

    print("\nBuilding CTCF-motif-restricted subset at {:.0%} relative-score threshold "
          "(live JASPAR + UCSC queries, {} loci -- this makes {} sequence requests, "
          "please be patient)...".format(relative_threshold, len(df), len(df)))
    try:
        pssm = fetch_ctcf_pwm()
    except Exception as e:
        return None, "could not fetch JASPAR PWM ({})".format(e)

    has_motif = []
    max_scores = []
    for _, row in df.iterrows():
        try:
            seq = fetch_locus_sequence(row["chrom"], int(row["start"]), int(row["end"]))
            has_motif.append(locus_has_ctcf_motif(pssm, seq, relative_threshold))
        except Exception as e:
            print("    {}: sequence fetch/scan failed ({}), excluding from motif subset".format(
                row["locus"], e))
            has_motif.append(False)
        time.sleep(1.0)  # be polite to UCSC's API across 53 requests -- some
        # third-party documentation of this API describes a roughly 1
        # request/second rate limit; this was not independently confirmed
        # against UCSC's own docs, so this errs conservative rather than
        # risking 53 rapid-fire requests getting throttled or blocked

    df = df.copy()
    df["has_ctcf_motif"] = has_motif
    n_motif = int(df["has_ctcf_motif"].sum())
    print("  {} of {} loci contain a CTCF motif above the {:.0%} relative-score "
          "threshold.".format(n_motif, len(df), relative_threshold))
    if n_motif == 0 or n_motif == len(df):
        print("  NOTE: {} loci passing is a sign this threshold isn't actually "
              "restricting anything meaningful -- {} is not a real filter if it's "
              "near-universal or near-empty across the panel.".format(
                  "0 of {}".format(len(df)) if n_motif == 0 else "all {}".format(len(df)),
                  relative_threshold))
    if n_motif < 4:
        return None, "only {} loci had a detectable motif at {:.0%} threshold (need >=4)".format(
            n_motif, relative_threshold)
    return df[df["has_ctcf_motif"]].copy(), None


# ---------------------------------------------------------------------------

def report_correlation(subsets, xcol, ycol, expect):
    """subsets: dict of {label: dataframe or None}. Returns a matching dict
    of {label: (r, p) or (None, None)}."""
    out = {}
    for label, sub in subsets.items():
        if sub is None:
            print("  {} subset: not available.".format(label))
            out[label] = (None, None)
            continue
        if len(sub) < 4:
            print("  {} subset (n={}): too few loci to report.".format(label, len(sub)))
            out[label] = (None, None)
            continue
        r, p = stats.pearsonr(sub[xcol], sub[ycol])
        print("  {} subset (n={}): r={:.3f}, p={:.4f}".format(label, len(sub), r, p))
        out[label] = (r, p)
    print("  Expect {}.".format(expect))
    return out


if __name__ == "__main__":
    motif_scan_enabled = "--no-motif-scan" not in sys.argv
    motif_threshold = MOTIF_RELATIVE_THRESHOLD
    for arg in sys.argv[1:]:
        if arg.startswith("--motif-threshold="):
            motif_threshold = float(arg.split("=", 1)[1])
            if not (0.0 < motif_threshold < 1.0):
                raise SystemExit("--motif-threshold must be between 0 and 1, got {}".format(
                    motif_threshold))

    print("Loading real ENCODE CTCF ChIP-seq peak calls...")
    k562_peaks = load_narrowpeak(K562_PEAKS_FILE)
    gm_peaks = load_narrowpeak(GM12878_PEAKS_FILE)
    print("  K562: {} CTCF peaks".format(len(k562_peaks)))
    print("  GM12878: {} CTCF peaks".format(len(gm_peaks)))

    print("Loading existing multi-locus results from {}...".format(RESULTS_CSV))
    df = pd.read_csv(RESULTS_CSV)
    required_cols = {"locus", "chrom", "start", "end", "panel",
                      "meth_diff_k562_minus_gm", "dwell_diff_k562_minus_gm"}
    missing = required_cols - set(df.columns)
    if missing:
        raise SystemExit("multi_locus_results_with_accessibility.csv is missing expected "
                          "columns {} -- run the existing pipeline through "
                          "validate_accessibility.py first.".format(missing))

    df["ctcf_k562"] = df.apply(
        lambda r: occupancy_score(k562_peaks, r["chrom"], r["start"], r["end"]), axis=1)
    df["ctcf_gm12878"] = df.apply(
        lambda r: occupancy_score(gm_peaks, r["chrom"], r["start"], r["end"]), axis=1)
    df["ctcf_diff_k562_minus_gm"] = df["ctcf_k562"] - df["ctcf_gm12878"]

    # Same rank-normalization rationale as validate_accessibility.py: corrects
    # for a possible peak-calling depth difference between the two ENCODE
    # CTCF experiments, independent of any real per-locus biology.
    df["ctcf_k562_rank"] = df["ctcf_k562"].rank(pct=True)
    df["ctcf_gm12878_rank"] = df["ctcf_gm12878"].rank(pct=True)
    df["ctcf_diff_rank_normalized"] = df["ctcf_k562_rank"] - df["ctcf_gm12878_rank"]

    print("\n" + "=" * 70)
    print("PER-LOCUS CTCF OCCUPANCY")
    print("=" * 70)
    for _, row in df.iterrows():
        print("  {:<14s} CTCF K562={:.4f} GM12878={:.4f} raw_diff={:+.4f}  "
              "rank_diff={:+.3f}".format(
                  row["locus"], row["ctcf_k562"], row["ctcf_gm12878"],
                  row["ctcf_diff_k562_minus_gm"], row["ctcf_diff_rank_normalized"]))

    n_k562_lower = int((df["ctcf_diff_k562_minus_gm"] < 0).sum())
    n_k562_higher = int((df["ctcf_diff_k562_minus_gm"] > 0).sum())
    print("\nDirection check: K562 < GM12878 (raw CTCF) at {} loci, K562 > GM12878 at {} "
          "loci.".format(n_k562_lower, n_k562_higher))

    has_signal = (df["ctcf_k562"] != 0) | (df["ctcf_gm12878"] != 0)
    n_zero = int((~has_signal).sum())
    print("\n{} of {} loci have ZERO detected CTCF signal in BOTH cell lines -- excluded "
          "from the informative subset (CTCF peaks are sparser than ATAC peaks, so expect "
          "this to exclude more loci than the accessibility validation did).".format(
              n_zero, len(df)))
    df_signal = df[has_signal].copy()

    is_promoter = (df["panel"] == "gene") | (df["locus"].str.startswith("PROM_"))
    df_promoter = df[is_promoter & has_signal].copy()
    print("{} of {} total loci are promoters; {} of those have detected CTCF signal.".format(
        int(is_promoter.sum()), len(df), len(df_promoter)))

    df_motif, motif_skip_reason = build_motif_restricted_subset(
        df, enabled=motif_scan_enabled, relative_threshold=motif_threshold)
    if df_motif is None:
        print("\nMotif-restricted correction skipped: {}".format(motif_skip_reason))
    else:
        df_motif_signal = df_motif[(df_motif["ctcf_k562"] != 0) | (df_motif["ctcf_gm12878"] != 0)]

    subsets_base = {"full_panel": df, "informative_subset": df_signal,
                     "promoter_restricted": df_promoter}
    subsets_with_motif = dict(subsets_base)
    if df_motif is not None:
        subsets_with_motif["motif_restricted"] = df_motif_signal

    print("\n" + "=" * 70)
    print("TEST 1: real methylation vs. real CTCF occupancy (data sanity check)")
    print("=" * 70)
    print("-- raw CTCF difference --")
    t1_raw = report_correlation(subsets_with_motif, "meth_diff_k562_minus_gm",
                                 "ctcf_diff_k562_minus_gm",
                                 "NEGATIVE r: more K562 methylation should mean less K562 "
                                 "CTCF occupancy, per the established methylation-sensitivity "
                                 "of CTCF's core motif")
    print("\n-- rank-normalized CTCF difference --")
    t1_rank = report_correlation(subsets_with_motif, "meth_diff_k562_minus_gm",
                                  "ctcf_diff_rank_normalized",
                                  "NEGATIVE r (same direction, corrected for assay-depth "
                                  "mismatch between the two ChIP experiments)")

    print("\n" + "=" * 70)
    print("TEST 2: real CTCF occupancy vs. SIMULATED dwell-time difference")
    print("=" * 70)
    print("-- raw CTCF difference --")
    t2_raw = report_correlation(subsets_with_motif, "ctcf_diff_k562_minus_gm",
                                 "dwell_diff_k562_minus_gm",
                                 "POSITIVE r: less K562 CTCF occupancy should correspond to "
                                 "less K562 1D dwell time -- real CTCF occupancy agreeing "
                                 "with what the model predicted")
    print("\n-- rank-normalized CTCF difference --")
    t2_rank = report_correlation(subsets_with_motif, "ctcf_diff_rank_normalized",
                                  "dwell_diff_k562_minus_gm",
                                  "POSITIVE r (same direction, corrected for assay-depth "
                                  "mismatch)")

    if "baseline_residual" in df.columns:
        print("\n" + "=" * 70)
        print("Is ACTB's kinetics residual explained by CTCF occupancy?")
        print("=" * 70)
        ctrl_ctcf = df.loc[df["panel"] == "random_control", "ctcf_diff_k562_minus_gm"]
        for _, row in df[df["panel"] == "gene"].iterrows():
            pct = float((ctrl_ctcf < row["ctcf_diff_k562_minus_gm"]).mean() * 100)
            print("  {:<10s} ctcf_diff={:+.4f}  ({:.0f}th percentile among {} random "
                  "controls)".format(row["locus"], row["ctcf_diff_k562_minus_gm"], pct,
                                      len(ctrl_ctcf)))
        if len(df) >= 4:
            r4, p4 = stats.pearsonr(df["ctcf_diff_k562_minus_gm"], df["baseline_residual"])
            print("  Whole-panel correlation: ctcf_diff vs. baseline_residual: "
                  "r={:.3f}, p={:.4f} (n={})".format(r4, p4, len(df)))

    # --- Plot: same 2x2 raw/rank-normalized layout as accessibility_validation.png,
    # with motif-restricted points additionally ringed if available. ---
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(13, 11))
    for ax, xcol, ycol, xlabel, ylabel, title in [
        (ax1, "meth_diff_k562_minus_gm", "ctcf_diff_k562_minus_gm",
         "Methylation difference (K562-GM12878)", "CTCF occupancy difference, raw (K562-GM12878)",
         "Test 1 (raw): methylation vs. real CTCF occupancy\n(expect negative)"),
        (ax2, "ctcf_diff_k562_minus_gm", "dwell_diff_k562_minus_gm",
         "CTCF occupancy difference, raw (K562-GM12878)", "Simulated dwell-time diff (K562-GM12878, s)",
         "Test 2 (raw): real CTCF occupancy vs. simulated kinetics\n(expect positive)"),
        (ax3, "meth_diff_k562_minus_gm", "ctcf_diff_rank_normalized",
         "Methylation difference (K562-GM12878)", "CTCF occupancy difference, rank-normalized",
         "Test 1 (rank-normalized): corrects for ChIP-depth mismatch\n(expect negative)"),
        (ax4, "ctcf_diff_rank_normalized", "dwell_diff_k562_minus_gm",
         "CTCF occupancy difference, rank-normalized", "Simulated dwell-time diff (K562-GM12878, s)",
         "Test 2 (rank-normalized): corrects for ChIP-depth mismatch\n(expect positive)"),
    ]:
        colors = df["panel"].map({"gene": "#2b5c8f", "random_control": "#999999"})
        ax.scatter(df[xcol], df[ycol], c=colors, s=50, zorder=3)
        if df_motif is not None:
            motif_loci = set(df_motif["locus"])
            in_motif = df["locus"].isin(motif_loci)
            ax.scatter(df.loc[in_motif, xcol], df.loc[in_motif, ycol],
                       facecolors="none", edgecolors="#c0392b", linewidths=1.3, s=100,
                       zorder=4, label="has CTCF motif" if ax is ax1 else None)
        for _, row in df.iterrows():
            ax.annotate(row["locus"], (row[xcol], row[ycol]), textcoords="offset points",
                        xytext=(5, 5), fontsize=6)
        ax.axhline(0, color="gray", linewidth=0.7, linestyle="--")
        ax.axvline(0, color="gray", linewidth=0.7, linestyle="--")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
    if df_motif is not None:
        ax1.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("ctcf_validation.png", dpi=300)
    plt.close(fig)
    print("\nSaved ctcf_validation.png (top row: raw, bottom row: rank-normalized; "
          "red rings: CTCF-motif-restricted subset)" if df_motif is not None else
          "\nSaved ctcf_validation.png (top row: raw, bottom row: rank-normalized)")

    df.to_csv("multi_locus_results_with_ctcf.csv", index=False)

    def _pack(d):
        return {k: {"pearson_r": v[0], "pearson_p": v[1]} for k, v in d.items()}

    with open("ctcf_validation_summary.json", "w") as f:
        json.dump({
            "n_loci_total": len(df), "n_loci_zero_signal_both_lines": n_zero,
            "n_loci_informative_subset": len(df_signal),
            "n_loci_promoter_restricted": len(df_promoter),
            "n_loci_motif_restricted": int(len(df_motif)) if df_motif is not None else None,
            "motif_restricted_skip_reason": motif_skip_reason,
            "motif_relative_threshold_used": motif_threshold if motif_scan_enabled else None,
            "n_loci_k562_lower_raw": n_k562_lower, "n_loci_k562_higher_raw": n_k562_higher,
            "test1_raw": _pack(t1_raw), "test1_rank_normalized": _pack(t1_rank),
            "test2_raw": _pack(t2_raw), "test2_rank_normalized": _pack(t2_rank),
        }, f, indent=2)
    print("Saved multi_locus_results_with_ctcf.csv, ctcf_validation_summary.json")
