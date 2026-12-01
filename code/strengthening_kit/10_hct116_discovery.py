#!/usr/bin/env python3
"""
10_hct116_discovery.py -- what data exist for the causal test
(HCT116 wild type vs DNMT1/DNMT3B double knockout; Maurano et al. 2015).

This step only LISTS what is available, because GEO file formats differ from
study to study and could not be inspected in advance:
  * GEO GSE50610 (Maurano et al.: CTCF ChIP-seq in HCT116 and DKO, plus
    bisulfite data) and GSE58695 (HCT116 / DKO1 WGBS);
  * ENCODE CTCF ChIP-seq and WGBS/RRBS for HCT116.
Send the report (sk_out/reports/10_hct116_discovery.txt); the analysis script
for the chosen files is a short addition once the formats are known.
"""
import re

import sk_common as C

GEO = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={}&targ={}&form=text&view={}"
SERIES = {"GSE50610": "Maurano et al. 2015 (CTCF ChIP-seq HCT116 vs DKO; DNase; bisulfite)",
          "GSE58695": "HCT116 vs DKO1 whole-genome bisulfite sequencing"}


def geo_samples(gse):
    txt = None
    for view in ("brief", "full"):
        try:
            txt = C.http_get(GEO.format(gse, "gsm", view), timeout=90).decode("utf-8", "replace")
        except Exception as e:
            print("  {}: GEO not reachable ({})".format(gse, e))
            return [], []
        if "Sample_supplementary_file" in txt:
            break
    samples, cur = [], None
    for line in txt.splitlines():
        if line.startswith("^SAMPLE"):
            cur = {"accession": line.split("=", 1)[1].strip(), "title": "", "files": [], "characteristics": [],
                   "library": ""}
            samples.append(cur)
        elif cur is None:
            continue
        elif line.startswith("!Sample_title"):
            cur["title"] = line.split("=", 1)[1].strip()
        elif line.startswith("!Sample_supplementary_file"):
            f = line.split("=", 1)[1].strip()
            if f and f.upper() != "NONE":
                cur["files"].append(f)
        elif line.startswith("!Sample_characteristics"):
            cur["characteristics"].append(line.split("=", 1)[1].strip())
        elif line.startswith("!Sample_library_strategy"):
            cur["library"] = line.split("=", 1)[1].strip()
    series_files = []
    try:
        st = C.http_get(GEO.format(gse, "self", "brief"), timeout=90).decode("utf-8", "replace")
        series_files = [l.split("=", 1)[1].strip() for l in st.splitlines() if l.startswith("!Series_supplementary_file")]
    except Exception:
        pass
    return samples, series_files


def https(u):
    return re.sub(r"^ftp://", "https://", u)


def main():
    C.start_report("10_hct116_discovery")
    res = {"geo": {}, "encode": {}}
    for gse, desc in SERIES.items():
        C.banner("{}: {}".format(gse, desc))
        samples, sfiles = geo_samples(gse)
        res["geo"][gse] = {"samples": samples, "series_files": sfiles}
        for s in samples:
            interesting = re.search(r"CTCF|bisulf|methyl|WGBS|RRBS|BS-seq|HCT|DKO", " ".join(
                [s["title"], s["library"]] + s["characteristics"]), re.I)
            if not interesting:
                continue
            print("  {}  {}  [{}]".format(s["accession"], s["title"], s["library"]))
            for f in s["files"]:
                _, size = C.first_working_url([https(f)], timeout=20)
                print("      {}  {}".format(f.rsplit("/", 1)[-1], "{:.2f} GB".format(size / 1e9) if size else ""))
        for f in sfiles:
            _, size = C.first_working_url([https(f)], timeout=20)
            print("  series file: {}  {}".format(f.rsplit("/", 1)[-1], "{:.2f} GB".format(size / 1e9) if size else ""))
    C.banner("ENCODE: HCT116")
    for assay, target in (("TF ChIP-seq", "CTCF"), ("WGBS", None), ("RRBS", None)):
        p = {"assay_title": assay, "biosample_ontology.term_name": "HCT116",
             "field": ["accession", "lab.title", "biosample_summary", "date_released"]}
        if target:
            p["target.label"] = target
        try:
            g = C.encode_search(**p)
        except Exception as e:
            print("  {}: search failed ({})".format(assay, e))
            continue
        res["encode"][assay] = [{"accession": e["accession"], "lab": C.lab_title(e),
                                 "biosample": e.get("biosample_summary")} for e in g]
        print("  {} {}: {}".format(assay, target or "", len(g)))
        for e in g:
            print("    {}  {}  {}".format(e["accession"], C.lab_title(e), e.get("biosample_summary")))
    C.save_json(res, C.out("10_hct116_discovery.json"))
    print("\nSaved sk_out/10_hct116_discovery.json -- send sk_out/reports/10_hct116_discovery.txt")


if __name__ == "__main__":
    main()
