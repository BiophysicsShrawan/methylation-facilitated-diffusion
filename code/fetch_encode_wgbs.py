#!/usr/bin/env python3
"""
Fetch real ENCODE WGBS methylation data for any list of cell lines
============================================================================

WHY THIS EXISTS
-----------------
Every other data source in this project (accessibility, CTCF) is fetched
live via the ENCODE REST API, following this project's established
discipline of querying live rather than trusting a remembered or guessed
accession (see fetch_encode_accessibility.py and fetch_encode_ctcf_chip.py,
and PROJECT_NOTES.md's account of an earlier ENCFF866WCV 404 caused by
exactly that mistake). WGBS was the one exception: K562 (ENCFF660IHA) and
GM12878 (ENCFF910HOG) were hardcoded from the start of this project. This
script closes that gap AND generalizes to any biosample list, so the same
logic that fetches K562/GM12878 can fetch a third cell line (e.g. HepG2)
without being rewritten.

BUILT-IN SELF-CHECK: because K562's and GM12878's correct WGBS accessions
are already known (ENCFF660IHA, ENCFF910HOG -- used throughout this
project's existing results), this script checks its own live-query result
against those known-correct answers when either biosample is included, and
prints a clear PASS/MISMATCH. This is a free correctness check on the
query logic itself before trusting it for a biosample (HepG2) that has no
independently-known right answer to check against.

DATA FORMAT: ENCODE WGBS "methylation state at CpG" files are bed9+2
(bed9 plus read-count and percent-methylation columns) -- this is the
"bed9+" format already named in this project's Methods 2.1, produced by
ENCODE's gemBS/Bismark-based WGBS pipeline. This script searches for that
exact ENCODE output_type, not narrowPeak (that vocabulary is specific to
ChIP-seq/ATAC-seq peak calls and does not apply here).

USAGE
-----
    python3 fetch_encode_wgbs.py                      # default: K562, GM12878, HepG2
    python3 fetch_encode_wgbs.py HepG2                 # just one biosample
    python3 fetch_encode_wgbs.py K562 GM12878 HepG2    # explicit list

Produces, per biosample:
    <BIOSAMPLE>_wgbs_methylation.bed.gz

If ENCODE's API details have changed since this was written, the printed
search URL for each biosample can be opened directly in a browser -- look
for a file with Format "bed", Output type "methylation state at CpG",
Assembly "GRCh38", then use:
    curl -O -J -L "https://www.encodeproject.org/files/<ACCESSION>/@@download/"
"""

import sys
import json
import time
import urllib.parse
import urllib.request

ASSAY_TITLE = "WGBS"
OUTPUT_TYPE = "methylation state at CpG"
ASSEMBLY = "GRCh38"

DEFAULT_BIOSAMPLES = ["K562", "GM12878", "HepG2"]

# Free correctness check: these accessions are already known-correct from
# this project's existing, already-published results. If the live query
# picks something different for these two biosamples, that is a signal to
# stop and investigate before trusting the query logic for a new biosample
# with no independently-known answer.
KNOWN_CORRECT_ACCESSIONS = {
    "K562": "ENCFF660IHA",
    "GM12878": "ENCFF910HOG",
}


def _get_json(url, timeout=30):
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def encode_search_wgbs_experiments(biosample, assembly=ASSEMBLY):
    """Two-pronged search. The narrow, fast path filters server-side by
    assay_title=WGBS. A real run of this script found that path missing at
    least one genuine K562 WGBS experiment (the one containing
    ENCFF660IHA, a still-actively-cited accession, not a stale one) --
    so this also runs a broader, unfiltered-by-assay search and inspects
    each experiment's own assay_title/assay_term_name fields client-side
    for anything bisulfite-related, to catch experiments a too-narrow
    server-side filter would silently exclude. Slower (fetches every
    released experiment for the biosample), but correctness matters more
    than speed for a data source the whole analysis depends on."""
    narrow_url = ("https://www.encodeproject.org/search/?type=Experiment&status=released"
                  "&assay_title={}&biosample_ontology.term_name={}&assembly={}&format=json").format(
        urllib.parse.quote(ASSAY_TITLE), urllib.parse.quote(biosample), assembly)
    print("  querying (narrow): {}".format(narrow_url))
    narrow_results = _get_json(narrow_url).get("@graph", [])
    narrow_accessions = {e.get("accession") for e in narrow_results}

    broad_url = ("https://www.encodeproject.org/search/?type=Experiment&status=released"
                 "&biosample_ontology.term_name={}&assembly={}&format=json&limit=all").format(
        urllib.parse.quote(biosample), assembly)
    print("  querying (broad, for cross-check): {}".format(broad_url))
    try:
        broad_results = _get_json(broad_url).get("@graph", [])
    except Exception as e:
        print("  broad cross-check search failed ({}), proceeding with narrow results only".format(e))
        return narrow_results

    extra = []
    for e in broad_results:
        if e.get("accession") in narrow_accessions:
            continue
        assay_text = "{} {}".format(e.get("assay_title", ""), e.get("assay_term_name", "")).lower()
        if "bisulfite" in assay_text or "wgbs" in assay_text:
            extra.append(e)

    if extra:
        print("  NOTE: broad cross-check found {} additional bisulfite-related experiment(s) "
              "that the narrow assay_title=WGBS search missed: {}".format(
                  len(extra), ", ".join(e.get("accession", "?") for e in extra)))
    return narrow_results + extra


def find_methylation_file(experiment_accession, assembly=ASSEMBLY):
    """Returns ALL candidate methylation-state-at-CpG bed files for this
    experiment that are actually current (status == 'released'). A real
    run of this script found FOUR same-output-type files in a single K562
    experiment, all single-replicate -- this is very likely ENCODE's
    normal pattern of keeping old, pipeline-superseded files around with
    status 'archived' rather than deleting them, which this function
    originally did not filter on at all. Also returns each file's
    preferred_default flag, ENCODE's own field for exactly this
    ambiguity (see https://www.encodeproject.org/help -- 'Default/
    recommended files: preferred_default=True'), so the caller can use it
    as the principled tie-breaker instead of a guessed heuristic."""
    url = "https://www.encodeproject.org/experiments/{}/?format=json".format(experiment_accession)
    data = _get_json(url)
    candidates = [
        f for f in data.get("files", [])
        if f.get("file_format") == "bed" and f.get("output_type") == OUTPUT_TYPE
        and f.get("assembly") == assembly
        and f.get("status") == "released"
    ]
    archived_count = sum(
        1 for f in data.get("files", [])
        if f.get("file_format") == "bed" and f.get("output_type") == OUTPUT_TYPE
        and f.get("assembly") == assembly and f.get("status") != "released"
    )
    if archived_count:
        print("    ({} non-released (archived/revoked/other) methylation file(s) "
              "excluded for {})".format(archived_count, experiment_accession))
    return candidates


def find_wgbs_file_for_biosample(biosample):
    """Returns (experiment_accession, file_dict) for the best candidate, or
    None if no suitable file was found. 'Best' here means: a file marked
    preferred_default=True by ENCODE itself (the field ENCODE provides
    specifically to disambiguate multiple valid files of the same
    output_type within one experiment); replicate count is used only as a
    fallback tie-breaker when no file carries that flag, since it is a
    weaker signal than ENCODE's own designation."""
    try:
        experiments = encode_search_wgbs_experiments(biosample)
    except Exception as e:
        print("  WGBS search failed for {}: {}".format(biosample, e))
        return None
    print("  {}: {} candidate WGBS experiment(s)".format(biosample, len(experiments)))

    all_candidates = []
    for exp in experiments:
        acc = exp.get("accession")
        if not acc:
            continue
        try:
            candidates = find_methylation_file(acc)
        except Exception as e:
            print("    could not inspect {}: {}".format(acc, e))
            continue
        time.sleep(0.2)  # be polite to the API
        for f in candidates:
            n_reps = len(f.get("biological_replicates", []) or f.get("replicate", {}).get("biological_replicate_number", [1]))
            is_default = bool(f.get("preferred_default"))
            all_candidates.append((acc, f, n_reps, is_default,
                                    exp.get("lab", {}).get("title", "?") if isinstance(exp.get("lab"), dict) else "?"))

    if not all_candidates:
        return None

    print("  All RELEASED candidate methylation files found for {} (not just the one selected):".format(biosample))
    for acc, f, n_reps, is_default, lab in all_candidates:
        print("    {} from experiment {} (lab: {}, {} replicate(s), preferred_default={})".format(
            f.get("accession", "?"), acc, lab, n_reps, is_default))
    print("  If more than one experiment is listed above, this is exactly the situation "
          "the self-check below is meant to catch -- cross-check against the known "
          "accession manually if the self-check reports a mismatch.")

    defaults = [c for c in all_candidates if c[3]]
    if len(defaults) == 1:
        best = defaults[0]
        print("  Selection rule: exactly one file has preferred_default=True -- using it "
              "(ENCODE's own intended tie-breaker for this situation).")
    elif len(defaults) > 1:
        best = max(defaults, key=lambda c: c[2])
        print("  Selection rule: {} files have preferred_default=True -- picking the one "
              "with the most replicates among them.".format(len(defaults)))
    else:
        best = max(all_candidates, key=lambda c: c[2])
        print("  Selection rule: NO file has preferred_default=True. Falling back to most "
              "replicates, but this is a weaker signal than preferred_default -- if the "
              "self-check below mismatches, this is the first place to look.")

    if best is None:
        return None
    return best[0], best[1]


def print_manual_fallback(biosample):
    print("\nAutomated WGBS search failed for {}. Manual fallback: open this in a browser,".format(biosample))
    print("look for Format 'bed', Output type 'methylation state at CpG', Assembly 'GRCh38':")
    print("  https://www.encodeproject.org/search/?type=Experiment&status=released"
          "&assay_title=WGBS&biosample_ontology.term_name={}&assembly=GRCh38".format(
              urllib.parse.quote(biosample)))
    print("Then: curl -O -J -L \"https://www.encodeproject.org/files/<ACCESSION>/@@download/\"")
    print("and rename the download to {}_wgbs_methylation.bed.gz".format(biosample))


if __name__ == "__main__":
    biosamples = sys.argv[1:] if len(sys.argv) > 1 else DEFAULT_BIOSAMPLES
    print("Fetching WGBS methylation data for: {}".format(", ".join(biosamples)))

    results = {}
    for bs in biosamples:
        print("\n--- {} ---".format(bs))
        result = find_wgbs_file_for_biosample(bs)
        if result is None:
            print("  no suitable WGBS file found.")
            print_manual_fallback(bs)
            continue
        acc, f = result
        results[bs] = (acc, f)

        file_accession = f.get("accession")
        href = f.get("href")
        out_path = "{}_wgbs_methylation.bed.gz".format(bs)

        # Self-check against known-correct accessions where available
        if bs in KNOWN_CORRECT_ACCESSIONS:
            expected = KNOWN_CORRECT_ACCESSIONS[bs]
            if file_accession == expected:
                print("  SELF-CHECK PASSED: live query selected {}, matching the "
                      "already-known-correct accession for {}.".format(file_accession, bs))
            else:
                print("  SELF-CHECK MISMATCH: live query selected {}, but this project's "
                      "existing results used {} for {}. This does not necessarily mean "
                      "either is wrong (ENCODE experiments are sometimes revised, or "
                      "multiple valid replicate-combination files may exist), but "
                      "STOP and compare the two files' metadata before trusting this "
                      "script's selection logic for a biosample with no known answer "
                      "(e.g. HepG2).".format(file_accession, expected, bs))

        download_url = "https://www.encodeproject.org" + href
        print("Downloading {} WGBS file {} (experiment {}) -> {}".format(
            bs, file_accession, acc, out_path))
        try:
            urllib.request.urlretrieve(download_url, out_path)
            print("  saved.")
        except Exception as e:
            print("  download failed: {}".format(e))
            print_manual_fallback(bs)

    print("\nDone. Fetched {} of {} requested biosamples.".format(len(results), len(biosamples)))
    if results:
        print("Next: point multi_locus_methylation_kinetics.py (or an updated version of it)")
        print("at these new files to extract methylation values at the existing 53-locus panel.")
