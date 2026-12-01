#!/usr/bin/env python3
"""
01_provenance.py -- which lab, protocol and processing pipeline produced every
ENCODE file the paper uses, read live from the ENCODE portal.

Checks in particular:
  * the two published CTCF ChIP-seq experiments come from different labs;
  * both WGBS experiments are HAIB, and both CpG files went through the same
    processing (gemBS vs Bismark);
  * the local files are the published accessions (md5).
Writes sk_out/01_provenance.json and sk_out/reports/01_provenance.txt.
"""
import argparse
import json
import os
import re

import sk_common as C

FILES = {
    "WGBS K562 rep1 (published)": "ENCFF660IHA",
    "WGBS GM12878 rep1 (published)": "ENCFF570TIL",
    "WGBS K562 rep2": "ENCFF328NMN",
    "WGBS GM12878 rep2": "ENCFF614QHA",
    "CTCF peaks K562 (published)": "ENCFF042WXA",
    "CTCF peaks GM12878 (published)": "ENCFF138REW",
    "ATAC K562 (published)": "ENCFF798GCW",
    "ATAC GM12878 (published)": "ENCFF487LOB",
}
LOCAL = {"ENCFF660IHA": ["ENCFF660IHA.bed.gz"], "ENCFF570TIL": ["GM12878_wgbs_methylation.bed.gz"],
         "ENCFF042WXA": ["K562_CTCF_chip_peaks.bed.gz"], "ENCFF138REW": ["GM12878_CTCF_chip_peaks.bed.gz"],
         "ENCFF328NMN": ["K562_rep2_ENCFF328NMN.bed.gz"], "ENCFF614QHA": ["GM12878_rep2_ENCFF614QHA.bed.gz"]}
PIPE_RE = re.compile(r"(gemBS|[Bb]ismark|caper_out-wgbs|WGBS (?:paired|single)-end pipeline|ENCODE4 [A-Za-z\- ]*pipeline|"
                     r"TF ChIP-seq pipeline|ChIP-seq pipeline|ATAC-seq pipeline)")


def antibodies(exp):
    out = set()
    for r in exp.get("replicates", []) or []:
        ab = r.get("antibody") if isinstance(r, dict) else None
        if isinstance(ab, dict):
            out.add(ab.get("accession", "?"))
        elif isinstance(ab, str):
            out.add(ab.strip("/").split("/")[-1])
    return sorted(out)


def describe_file(acc, check_md5):
    try:
        f = C.encode_json("/files/{}/".format(acc), frame="embedded")
    except C.urllib.error.HTTPError:
        f = C.encode_file(acc)
    exp_acc = (f.get("dataset") or "").strip("/").split("/")[-1]
    blob = json.dumps(f)
    pipes = sorted(set(PIPE_RE.findall(blob)))
    rec = {"accession": acc, "experiment": exp_acc, "output_type": f.get("output_type"),
           "file_type": f.get("file_type"), "assembly": f.get("assembly"), "status": f.get("status"),
           "biological_replicates": f.get("biological_replicates"), "date_created": f.get("date_created"),
           "lab": C.lab_title(f), "pipelines_mentioned": pipes, "md5sum": f.get("md5sum"),
           "file_size": f.get("file_size"), "preferred_default": f.get("preferred_default")}
    if check_md5:
        local = C.find_first(LOCAL.get(acc, []))
        if local:
            rec["local_file"] = local
            rec["local_md5_matches"] = (C.md5_of(local) == f.get("md5sum"))
    return rec


def describe_experiment(acc):
    try:
        e = C.encode_json("/experiments/{}/".format(acc), frame="embedded")
    except C.urllib.error.HTTPError:
        e = C.experiment(acc)
    award = e.get("award") if isinstance(e.get("award"), dict) else {}
    return {"accession": acc, "assay": e.get("assay_title"), "target": (e.get("target") or {}).get("label")
            if isinstance(e.get("target"), dict) else e.get("target"),
            "biosample": e.get("biosample_summary"), "lab": C.lab_title(e),
            "project": award.get("rfa") or award.get("project"), "date_released": e.get("date_released"),
            "antibodies": antibodies(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-md5", action="store_true", help="skip md5 of local files (saves a minute)")
    a = ap.parse_args()
    C.start_report("01_provenance")
    res = {"files": {}, "experiments": {}}

    C.banner("Files used in the paper")
    for label, acc in FILES.items():
        try:
            r = describe_file(acc, not a.no_md5)
        except Exception as e:
            print("  {:<32} {}: could not read ({})".format(label, acc, e))
            continue
        res["files"][label] = r
        md5 = "" if "local_md5_matches" not in r else ("  local md5 OK" if r["local_md5_matches"] else
                                                        "  LOCAL FILE DIFFERS FROM ENCODE")
        print("  {:<32} {}  exp {}  lab: {}\n      {} / {} / reps {} / created {} / pipeline: {}{}".format(
            label, acc, r["experiment"], r["lab"], r["output_type"], r["file_type"], r["biological_replicates"],
            (r["date_created"] or "")[:10], ", ".join(r["pipelines_mentioned"]) or "not stated", md5))

    C.banner("Experiments")
    exps = {"WGBS K562": "ENCSR765JPC", "WGBS GM12878": "ENCSR890UQO", "ATAC K562": "ENCSR956DNB",
            "ATAC GM12878": "ENCSR095QNB"}
    for pair, d in C.CTCF_PAIRS.items():
        for cell in ("K562", "GM12878"):
            exps["CTCF {} ({} pair)".format(cell, pair)] = d[cell]
    seen = {}
    for label, acc in exps.items():
        try:
            r = seen.get(acc) or describe_experiment(acc)
        except Exception as e:
            print("  {:<28} {}: could not read ({})".format(label, acc, e))
            continue
        seen[acc] = r
        res["experiments"][label] = r
        print("  {:<28} {}  lab: {:<32} {}  released {}  antibody {}".format(
            label, acc, r["lab"], r["project"] or "", (r["date_released"] or "")[:10], ",".join(r["antibodies"]) or "-"))

    C.banner("Verdicts")
    ex = res["experiments"]
    k, g = ex.get("CTCF K562 (orig pair)"), ex.get("CTCF GM12878 (orig pair)")
    if k and g:
        same = k["lab"] == g["lab"]
        res["published_ctcf_same_lab"] = same
        print("  Published CTCF pair from one lab? {}  (K562: {}; GM12878: {})".format(
            "YES" if same else "NO", k["lab"], g["lab"]))
    wk, wg = ex.get("WGBS K562"), ex.get("WGBS GM12878")
    if wk and wg:
        res["wgbs_same_lab"] = wk["lab"] == wg["lab"]
        print("  Both WGBS experiments from one lab? {}  ({}; {})".format(
            "YES" if res["wgbs_same_lab"] else "NO", wk["lab"], wg["lab"]))
    fk, fg = res["files"].get("WGBS K562 rep1 (published)"), res["files"].get("WGBS GM12878 rep1 (published)")
    if fk and fg:
        res["wgbs_same_processing"] = (fk["file_type"] == fg["file_type"] and
                                       fk["pipelines_mentioned"] == fg["pipelines_mentioned"])
        print("  Both CpG files processed the same way? {}  (K562: {} {}; GM12878: {} {})".format(
            "YES" if res["wgbs_same_processing"] else "CHECK", fk["file_type"], fk["pipelines_mentioned"],
            fg["file_type"], fg["pipelines_mentioned"]))
    bad = [lab for lab, r in res["files"].items() if r.get("local_md5_matches") is False]
    if bad:
        print("  WARNING: local files differ from ENCODE: {}".format(", ".join(bad)))
    C.save_json(res, C.out("01_provenance.json"))
    print("\nSaved sk_out/01_provenance.json")


if __name__ == "__main__":
    main()
