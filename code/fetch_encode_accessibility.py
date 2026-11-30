#!/usr/bin/env python3
"""
Fetch real ENCODE chromatin accessibility peak calls for K562 and GM12878
============================================================================

WHY THIS EXISTS
-----------------
Queries the ENCODE REST API directly, rather than hardcoding a specific file
accession -- the earlier ENCFF866WCV 404 in this project happened precisely
because a guessed/remembered accession turned out wrong. Searching live and
picking a file by its actual file_format/output_type/assembly metadata is
more robust, at the cost of a couple of extra API calls.

IMPORTANT: this fetches the SAME assay type (ATAC-seq or DNase-seq) for both
cell lines. An earlier version let each cell line search independently and
fall back to whatever worked, which produced K562-ATAC-seq vs. GM12878-
DNase-seq -- two different measurement technologies being compared as if
they were the same signal. This version checks which assay has a suitable
GRCh38 narrowPeak file for BOTH biosamples before downloading anything, so
the two files that come out are always the same assay type.

USAGE
-----
    python3 fetch_encode_accessibility.py

Produces:
    K562_accessibility_peaks.bed.gz
    GM12878_accessibility_peaks.bed.gz
(both from the SAME assay -- the script prints which one it used)

If this fails (ENCODE occasionally changes API details), the printed search
URL for each cell line can be opened directly in a browser -- look for a
file with Format "bed narrowPeak", Output type "peaks" (or "IDR thresholded
peaks" / "replicated peaks"), Assembly "GRCh38", then use the curl pattern
from earlier in this project:
    curl -O -J -L "https://www.encodeproject.org/files/<ACCESSION>/@@download/"
Make sure both cell lines' manually-downloaded files come from the SAME
assay (both ATAC-seq, or both DNase-seq) -- do not mix them.
"""

import json
import time
import urllib.parse
import urllib.request

OUTPUT_TYPE_PRIORITY = [
    "IDR thresholded peaks", "optimal idr thresholded peaks",
    "replicated peaks", "pseudoreplicated peaks", "peaks",
]

BIOSAMPLES = ["K562", "GM12878"]
OUT_PATHS = {"K562": "K562_accessibility_peaks.bed.gz",
             "GM12878": "GM12878_accessibility_peaks.bed.gz"}


def _get_json(url, timeout=30):
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def encode_search_experiments(assay_title, biosample, assembly="GRCh38"):
    url = ("https://www.encodeproject.org/search/?type=Experiment&status=released"
           "&assay_title={}&biosample_ontology.term_name={}&assembly={}&format=json").format(
        urllib.parse.quote(assay_title), urllib.parse.quote(biosample), assembly)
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


def find_file_for_biosample(assay, biosample):
    """Returns (experiment_accession, file_dict) for the first usable match,
    or None if this assay has no suitable GRCh38 narrowPeak file for this
    biosample."""
    try:
        experiments = encode_search_experiments(assay, biosample)
    except Exception as e:
        print("  {} search failed for {}: {}".format(assay, biosample, e))
        return None
    print("  {} {}: {} candidate experiment(s)".format(biosample, assay, len(experiments)))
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
        if f:
            return acc, f
    return None


def find_matched_assay(biosamples, assays=("ATAC-seq", "DNase-seq")):
    """Finds ONE assay type with a suitable GRCh38 narrowPeak file for EVERY
    biosample given, checking all biosamples before committing to an assay,
    so the two cell lines never end up compared on different assay types.
    """
    for assay in assays:
        print("\nChecking whether {} has usable data for all of: {}".format(assay, biosamples))
        matches = {}
        for bs in biosamples:
            result = find_file_for_biosample(assay, bs)
            matches[bs] = result
            if result is None:
                print("  {}: no suitable {} file found.".format(bs, assay))
        if all(matches.get(bs) for bs in biosamples):
            print("  -> {} has usable data for all biosamples. Using {} for both.".format(assay, assay))
            return assay, matches
        print("  -> {} does not cover all biosamples, trying next assay...".format(assay))
    return None, {}


def print_manual_fallback():
    print("\nAutomated matched-assay search failed. Manual fallback: open these in a")
    print("browser, and use the SAME assay (both ATAC-seq or both DNase-seq) for")
    print("both cell lines -- look for Format 'bed narrowPeak', Assembly 'GRCh38':")
    for bs in BIOSAMPLES:
        print("  {}: https://www.encodeproject.org/search/?type=Experiment&status=released"
              "&assay_title=ATAC-seq&biosample_ontology.term_name={}&assembly=GRCh38".format(
                  bs, urllib.parse.quote(bs)))
    print("Then: curl -O -J -L \"https://www.encodeproject.org/files/<ACCESSION>/@@download/\"")
    print("and rename the downloads to K562_accessibility_peaks.bed.gz / "
          "GM12878_accessibility_peaks.bed.gz")


if __name__ == "__main__":
    assay, matches = find_matched_assay(BIOSAMPLES)

    if assay is None:
        print_manual_fallback()
    else:
        all_ok = True
        for bs in BIOSAMPLES:
            exp_acc, f = matches[bs]
            href = f.get("href")
            download_url = "https://www.encodeproject.org" + href
            out_path = OUT_PATHS[bs]
            print("Downloading {} {} file {} (output_type={}) from experiment {} -> {}".format(
                bs, assay, f.get("accession"), f.get("output_type"), exp_acc, out_path))
            try:
                urllib.request.urlretrieve(download_url, out_path)
                print("  saved.")
            except Exception as e:
                print("  download failed: {}".format(e))
                all_ok = False

        if all_ok:
            print("\nBoth files fetched using the SAME assay ({}). Next: python3 validate_accessibility.py".format(assay))
        else:
            print_manual_fallback()
