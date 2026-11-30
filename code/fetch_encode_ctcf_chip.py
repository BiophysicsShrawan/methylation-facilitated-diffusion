#!/usr/bin/env python3
"""
Fetch real ENCODE CTCF ChIP-seq peak calls for K562 and GM12878
============================================================================

WHY THIS EXISTS
-----------------
The existing accessibility validation (validate_accessibility.py) tests the
model against bulk ATAC-seq, which is a composite signal shaped by many
factors, most of which are not known to be methylation-sensitive. CTCF is
a better-targeted validation signal specifically because methylation of its
core binding motif is one of the most extensively documented cases of
methylation-sensitive TF binding in the literature (see manuscript
Discussion 4.3, ref [8]) -- if the model's central assumption holds for any
real factor, CTCF is one of the best-characterized places to look for it,
and it is also one of the most heavily ChIP-seq-profiled factors in ENCODE
for exactly these two cell lines.

This script follows the SAME matched-pipeline-tier discipline as
fetch_encode_accessibility.py, adapted for TF ChIP-seq rather than
DNase/ATAC: it queries ENCODE live for CTCF ChIP-seq experiments in both
biosamples, and picks peak files using the SAME output_type priority tier
for both cell lines where possible, printing an explicit warning if it
can't (rather than silently comparing an IDR-thresholded call set in one
cell line to a looser one in the other -- the same class of confound the
ATAC-vs-DNase bug in this project's history was about, even though for a
single fixed ChIP target the risk is smaller than mixing assay types).

USAGE
-----
    python3 fetch_encode_ctcf_chip.py

Produces:
    K562_CTCF_chip_peaks.bed.gz
    GM12878_CTCF_chip_peaks.bed.gz

If ENCODE's API details have changed since this was written, the printed
search URLs can be opened directly in a browser -- look for a file with
Format "bed narrowPeak", Assembly "GRCh38", Target "CTCF", then use:
    curl -O -J -L "https://www.encodeproject.org/files/<ACCESSION>/@@download/"
"""

import json
import time
import urllib.parse
import urllib.request

# Priority order for TF ChIP-seq output types (highest confidence first).
# "optimal idr thresholded peaks" / "conservative idr thresholded peaks" are
# the standard ENCODE uniform TF ChIP-seq pipeline's IDR tiers; "replicated"
# and "peaks" are looser fallbacks used only if no IDR-tiered file exists.
OUTPUT_TYPE_PRIORITY = [
    "optimal idr thresholded peaks", "conservative idr thresholded peaks",
    "IDR thresholded peaks", "replicated peaks", "pseudoreplicated peaks",
    "peaks",
]

TARGET_LABEL = "CTCF"
ASSAY_TITLE = "TF ChIP-seq"
BIOSAMPLES = ["K562", "GM12878"]
OUT_PATHS = {"K562": "K562_CTCF_chip_peaks.bed.gz",
             "GM12878": "GM12878_CTCF_chip_peaks.bed.gz"}


def _get_json(url, timeout=30):
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def encode_search_ctcf_experiments(biosample, assembly="GRCh38"):
    url = ("https://www.encodeproject.org/search/?type=Experiment&status=released"
           "&assay_title={}&target.label={}&biosample_ontology.term_name={}"
           "&assembly={}&format=json").format(
        urllib.parse.quote(ASSAY_TITLE), urllib.parse.quote(TARGET_LABEL),
        urllib.parse.quote(biosample), assembly)
    print("  querying: {}".format(url))
    return _get_json(url).get("@graph", [])


def find_best_peak_file(experiment_accession, assembly="GRCh38"):
    url = "https://www.encodeproject.org/experiments/{}/?format=json".format(experiment_accession)
    data = _get_json(url)
    candidates = [
        f for f in data.get("files", [])
        if f.get("file_format") == "bed" and f.get("file_format_type") == "narrowPeak"
        and f.get("assembly") == assembly and f.get("output_type") in OUTPUT_TYPE_PRIORITY
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda f: OUTPUT_TYPE_PRIORITY.index(f["output_type"]))
    return candidates[0]


def find_ctcf_file_for_biosample(biosample):
    """Returns (experiment_accession, file_dict) for the best-tier match, or
    None if no suitable GRCh38 CTCF narrowPeak file exists for this biosample.
    Unlike the accessibility fetcher's assay search, there is only one assay
    type here (TF ChIP-seq) and one target (CTCF), so this tries every
    returned experiment for the biosample rather than trying multiple assays.
    """
    try:
        experiments = encode_search_ctcf_experiments(biosample)
    except Exception as e:
        print("  CTCF search failed for {}: {}".format(biosample, e))
        return None
    print("  {}: {} candidate CTCF ChIP-seq experiment(s)".format(biosample, len(experiments)))
    best = None
    for exp in experiments:
        acc = exp.get("accession")
        if not acc:
            continue
        try:
            f = find_best_peak_file(acc)
        except Exception as e:
            print("    could not inspect {}: {}".format(acc, e))
            continue
        time.sleep(0.2)  # be polite to the API
        if f is None:
            continue
        if best is None or (OUTPUT_TYPE_PRIORITY.index(f["output_type"]) <
                             OUTPUT_TYPE_PRIORITY.index(best[1]["output_type"])):
            best = (acc, f)
    return best


def print_manual_fallback():
    print("\nAutomated CTCF search failed. Manual fallback: open these in a browser,")
    print("look for Format 'bed narrowPeak', Assembly 'GRCh38', Target 'CTCF':")
    for bs in BIOSAMPLES:
        print("  {}: https://www.encodeproject.org/search/?type=Experiment&status=released"
              "&assay_title=TF+ChIP-seq&target.label=CTCF&biosample_ontology.term_name={}"
              "&assembly=GRCh38".format(bs, urllib.parse.quote(bs)))
    print("Then: curl -O -J -L \"https://www.encodeproject.org/files/<ACCESSION>/@@download/\"")
    print("and rename the downloads to K562_CTCF_chip_peaks.bed.gz / "
          "GM12878_CTCF_chip_peaks.bed.gz")


if __name__ == "__main__":
    print("Searching ENCODE for CTCF ChIP-seq peak calls (K562, GM12878, GRCh38)...")
    matches = {}
    for bs in BIOSAMPLES:
        matches[bs] = find_ctcf_file_for_biosample(bs)
        if matches[bs] is None:
            print("  {}: no suitable CTCF ChIP-seq file found.".format(bs))

    if not all(matches.values()):
        print_manual_fallback()
    else:
        tiers = {bs: matches[bs][1]["output_type"] for bs in BIOSAMPLES}
        if len(set(tiers.values())) > 1:
            print("\nWARNING: K562 and GM12878 CTCF peak calls are NOT at the same "
                  "output-type tier:")
            for bs in BIOSAMPLES:
                print("  {}: {}".format(bs, tiers[bs]))
            print("This is a weaker version of the same confound that motivated matching")
            print("assay types for accessibility -- a stricter call set in one cell line")
            print("can look like a real biological difference. Proceeding anyway (CTCF")
            print("has fewer alternative experiments than ATAC/DNase did), but treat any")
            print("K562-vs-GM12878 CTCF difference with more caution than the accessibility")
            print("result, and note this in the manuscript if it's used.")

        all_ok = True
        for bs in BIOSAMPLES:
            exp_acc, f = matches[bs]
            href = f.get("href")
            download_url = "https://www.encodeproject.org" + href
            out_path = OUT_PATHS[bs]
            print("Downloading {} CTCF ChIP-seq file {} (output_type={}) from experiment "
                  "{} -> {}".format(bs, f.get("accession"), f.get("output_type"), exp_acc, out_path))
            try:
                urllib.request.urlretrieve(download_url, out_path)
                print("  saved.")
            except Exception as e:
                print("  download failed: {}".format(e))
                all_ok = False

        if all_ok:
            print("\nBoth CTCF files fetched. Next: python3 validate_ctcf_chip.py")
        else:
            print_manual_fallback()
