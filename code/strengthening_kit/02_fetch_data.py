#!/usr/bin/env python3
"""
02_fetch_data.py -- download everything the new analyses need into sk_data/.

Sections (all by default; choose with --only a,b,c):
  jaspar  JASPAR matrices MA0139.1 (CTCF) and MA0506.1 (NRF1)                  ~0 MB
  genome  hg38.2bit from UCSC (fast local sequence for the motif scans)       ~0.8 GB
  ctcf    CTCF IDR peaks for the same-lab pairs UW, Broad and UTA             ~0.02 GB
  bigwig  CTCF fold-change bigWigs for the published and UW pairs             ~2-4 GB
  rep2    WGBS replicate 2 for K562 and GM12878, if not already on disk       ~1.3 GB
  lines   WGBS (rep 1) and CTCF peaks for HepG2, A549 and H1                  ~2-4 GB
  nrf1    NRF1 IDR peaks for K562 and GM12878 (one lab)                        ~0.01 GB
  snp     Genome in a Bottle variant calls for NA12878 (= GM12878)            ~0.15 GB
  dbsnp   dbSNP b151 common variants, GRCh38 (covers most K562 germline SNPs) ~1.5 GB
  pmd     common PMD/HMD annotation of Zhou et al. 2018 (hg38)                ~0.01 GB

    python3 strengthening_kit/02_fetch_data.py --plan        # list files and sizes, download nothing
    python3 strengthening_kit/02_fetch_data.py               # download (resumable; re-run after any failure)
    python3 strengthening_kit/02_fetch_data.py --only ctcf,snp,genome
Files already present with the right md5/size are skipped.
"""
import argparse
import os
import re

import sk_common as C

SECTIONS = ["jaspar", "genome", "ctcf", "bigwig", "rep2", "lines", "nrf1", "snp", "dbsnp", "pmd"]
EXCLUDE_WORDS = ("genetically modified", "stably expressing", "treated", "transfected", "knockdown",
                 "knockout", "crispr", "originated from")
_EXP = {}


# ---------------------------------------------------------------------------
# ENCODE file selection
# ---------------------------------------------------------------------------
def exp_json(acc):
    if acc not in _EXP:
        _EXP[acc] = C.experiment(acc)
    return _EXP[acc]


def grch38_released(files):
    return [f for f in files if isinstance(f, dict) and f.get("status") == "released"
            and f.get("assembly") == "GRCh38"]


def peak_files(files):
    return [f for f in grch38_released(files) if f.get("file_format") == "bed"
            and (f.get("file_format_type") or "").lower() == "narrowpeak"
            and (f.get("output_type") or "").lower() in C.PEAK_OUTPUT_PRIORITY]


def date_key(s):
    """Newer dates sort first."""
    digits = re.sub(r"\D", "", s or "")[:14]
    return -int(digits) if digits else 0


def _rank_peak(f):
    return (C.PEAK_OUTPUT_PRIORITY.index(f["output_type"].lower()), not f.get("preferred_default", False),
            -len(f.get("biological_replicates") or []), date_key(f.get("date_created")))


def pick_peak(files, wanted=None):
    c = peak_files(files)
    if wanted:
        c = [f for f in c if f["output_type"].lower() == wanted]
    return sorted(c, key=_rank_peak)[0] if c else None


def common_peak_type(files_a, files_b):
    ta = {f["output_type"].lower() for f in peak_files(files_a)}
    tb = {f["output_type"].lower() for f in peak_files(files_b)}
    for t in C.PEAK_OUTPUT_PRIORITY:
        if t in ta and t in tb:
            return t
    return None


def pick_bigwig(files):
    c = [f for f in grch38_released(files) if f.get("file_format") == "bigWig"
         and (f.get("output_type") or "").lower() == "fold change over control"]
    c.sort(key=lambda f: (not f.get("preferred_default", False), -len(f.get("biological_replicates") or [])))
    return c[0] if c else None


def pick_wgbs(files, rep):
    c = [f for f in grch38_released(files) if f.get("file_format") == "bed"
         and (f.get("output_type") or "") == "methylation state at CpG"
         and (f.get("biological_replicates") or []) == [rep]]
    c.sort(key=lambda f: ("bed9+" not in (f.get("file_type") or ""), not f.get("preferred_default", False),
                          date_key(f.get("date_created"))))
    return c[0] if c else None


def usable(exp_summary):
    s = (exp_summary.get("biosample_summary") or "").lower()
    return not any(w in s for w in EXCLUDE_WORDS)


def search(assay, cell, target=None):
    p = {"assay_title": assay, "biosample_ontology.term_name": cell,
         "field": ["accession", "lab.title", "biosample_summary", "date_released"]}
    if target:
        p["target.label"] = target
    return [e for e in C.encode_search(**p) if usable(e)]


def best_tf_experiment(target, cell, prefer_lab=None):
    """Experiment with GRCh38 IDR peaks; preferred lab first, then output tier, then newest."""
    cands = []
    for e in search("TF ChIP-seq", cell, target):
        try:
            files = exp_json(e["accession"]).get("files", [])
        except Exception:
            continue
        f = pick_peak(files)
        if f is None:
            continue
        cands.append((C.lab_title(e) != prefer_lab if prefer_lab else False, _rank_peak(f)[0],
                      date_key(e.get("date_released")), e, files))
    if not cands:
        return None, None
    cands.sort(key=lambda t: t[:3])
    return cands[0][3], cands[0][4]


# ---------------------------------------------------------------------------
# Plan / execute
# ---------------------------------------------------------------------------
class Plan:
    def __init__(self, dry):
        self.dry = dry
        self.items = []

    def encode(self, label, fobj, path):
        self.items.append((label, path, fobj.get("file_size")))
        if self.dry or (os.path.exists(path) and fobj.get("md5sum") and os.path.getsize(path) == fobj.get("file_size")):
            if not self.dry:
                print("  {} present".format(path))
            return path
        return C.download_encode_file(fobj, path)

    def url(self, label, url, path, size=None):
        self.items.append((label, path, size))
        if self.dry:
            return path
        return C.download(url, path, expected_size=size, label=label)

    def summary(self):
        tot = sum(s or 0 for _, _, s in self.items)
        C.banner("Files ({} planned, {:.1f} GB with known size)".format(len(self.items), tot / 1e9))
        for label, path, size in self.items:
            have = os.path.exists(path)
            print("  {:<46} {:>8} {}  {}".format(label, "{:.2f} GB".format(size / 1e9) if size else "?",
                                                 "[on disk]" if have else "", path))


def rec_of(fobj, path, exp_acc, lab, extra=None):
    r = {"path": path, "accession": fobj.get("accession"), "experiment": exp_acc, "lab": lab,
         "output_type": fobj.get("output_type"), "file_type": fobj.get("file_type"),
         "biological_replicates": fobj.get("biological_replicates")}
    r.update(extra or {})
    return r


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------
def do_jaspar(plan):
    C.banner("JASPAR matrices")
    import sk_genome as G
    for mid in (C.CTCF_MOTIF, C.NRF1["motif"]):
        if plan.dry:
            print("  would fetch {}".format(mid))
            continue
        d = G.load_pfm(mid)
        print("  {} {} (length {}, consensus {})".format(mid, d.get("name"), len(d["pfm"]["A"]), G.consensus(d["pfm"])))


def do_genome(plan):
    C.banner("hg38.2bit")
    url, size = C.first_working_url(C.TWOBIT_URLS)
    if url is None:
        print("  UCSC not reachable; download by hand from {} into {}".format(C.TWOBIT_URLS[0], C.data("hg38.2bit")))
        return
    plan.url("hg38.2bit", url, C.data("hg38.2bit"), size)
    C.update_manifest("annot", "twobit", C.data("hg38.2bit"))


def do_ctcf(plan):
    C.banner("CTCF ChIP-seq peaks, same-lab pairs")
    for cell in ("K562", "GM12878"):
        exp = C.CTCF_PAIRS["orig"][cell]
        try:
            lab = C.lab_title(exp_json(exp))
        except Exception:
            lab = "?"
        C.update_manifest("peaks", "orig:" + cell, {"path": C.PUBLISHED_PEAK_FILES[cell], "experiment": exp,
                                                     "accession": C.PUBLISHED_PEAK_ACCESSIONS[cell], "lab": lab,
                                                     "output_type": "published file"})
    for pair in ("UW", "Broad", "UTA"):
        ea, eb = C.CTCF_PAIRS[pair]["K562"], C.CTCF_PAIRS[pair]["GM12878"]
        try:
            fa, fb = exp_json(ea).get("files", []), exp_json(eb).get("files", [])
        except Exception as e:
            print("  {}: cannot read experiments ({})".format(pair, e))
            continue
        t = common_peak_type(fa, fb)
        # Prefer the output type of the published K562 file, so that the UW pair can reuse it and
        # differs from the published pair only in the GM12878 experiment.
        pub = [f for f in peak_files(fa) if f.get("accession") == C.PUBLISHED_PEAK_ACCESSIONS["K562"]]
        if pub and pub[0]["output_type"].lower() in {f["output_type"].lower() for f in peak_files(fb)}:
            t = pub[0]["output_type"].lower()
        if t is None:
            print("  {}: no GRCh38 IDR peak type available in both experiments -- pair skipped".format(pair))
            continue
        for cell, exp, files in (("K562", ea, fa), ("GM12878", eb, fb)):
            f = pick_peak(files, t)
            if cell == "K562" and pub and pub[0]["output_type"].lower() == t:
                f = pub[0]
            path = C.data("peaks", "CTCF_{}_{}_{}.bed.gz".format(cell, exp, f["accession"]))
            lab = C.lab_title(exp_json(exp))
            print("  {:<6} {:<8} {} {}  ({}, {})".format(pair, cell, exp, f["accession"], f["output_type"], lab))
            plan.encode("CTCF peaks {} {}".format(pair, cell), f, path)
            C.update_manifest("peaks", "{}:{}".format(pair, cell), rec_of(f, path, exp, lab))


def do_bigwig(plan, all_pairs):
    C.banner("CTCF fold-change bigWigs")
    pairs = list(C.CTCF_PAIRS) if all_pairs else C.BIGWIG_PAIRS
    done = set()
    for pair in pairs:
        for cell in ("K562", "GM12878"):
            exp = C.CTCF_PAIRS[pair][cell]
            if exp in done:
                continue
            done.add(exp)
            try:
                f = pick_bigwig(exp_json(exp).get("files", []))
            except Exception as e:
                print("  {} {}: cannot read ({})".format(cell, exp, e))
                continue
            if f is None:
                print("  {} {}: no GRCh38 fold-change bigWig".format(cell, exp))
                continue
            path = C.data("bigwig", "CTCF_{}_{}_{}.bigWig".format(cell, exp, f["accession"]))
            print("  {:<8} {} -> {}".format(cell, exp, f["accession"]))
            plan.encode("CTCF bigWig {} {}".format(cell, exp), f, path)
            C.update_manifest("bigwig", exp, rec_of(f, path, exp, C.lab_title(exp_json(exp))))


def do_rep2(plan):
    C.banner("WGBS replicate 2 (K562, GM12878)")
    for cell, info in C.PUBLISHED_WGBS.items():
        local = C.find_first(info["rep2"][1])
        if local:
            print("  {} rep2 already on disk: {}".format(cell, local))
            C.update_manifest("wgbs", cell, dict(C.manifest().get("wgbs", {}).get(cell, {}),
                                                 rep2={"path": local, "accession": info["rep2"][0]}))
            continue
        try:
            files = exp_json(info["experiment"]).get("files", [])
        except Exception as e:
            print("  {}: cannot read ({})".format(cell, e))
            continue
        f = pick_wgbs(files, 2)
        if f is None:
            print("  {}: no replicate-2 CpG file".format(cell))
            continue
        path = C.data("wgbs", "{}_rep2_{}.bed.gz".format(cell, f["accession"]))
        print("  {} rep2 -> {} ({})".format(cell, f["accession"], f.get("file_type")))
        plan.encode("WGBS {} rep2".format(cell), f, path)
        cur = C.manifest().get("wgbs", {}).get(cell, {})
        cur["rep2"] = rec_of(f, path, info["experiment"], C.lab_title(exp_json(info["experiment"])))
        C.update_manifest("wgbs", cell, cur)


def do_lines(plan):
    C.banner("Other cell lines: WGBS rep 1 and CTCF peaks")
    for cell in C.OTHER_LINES:
        try:
            wexps = search("WGBS", cell)
        except Exception as e:
            print("  {}: ENCODE search failed ({})".format(cell, e))
            continue
        wexps.sort(key=lambda e: C.lab_title(e) != C.PREFERRED_WGBS_LAB)
        wrec = None
        for e in wexps:
            files = exp_json(e["accession"]).get("files", [])
            f = pick_wgbs(files, 1)
            if f:
                path = C.data("wgbs", "{}_rep1_{}.bed.gz".format(cell, f["accession"]))
                lab = C.lab_title(e)
                print("  {:<6} WGBS  {} {}  ({}, {})".format(cell, e["accession"], f["accession"], f.get("file_type"), lab))
                plan.encode("WGBS {} rep1".format(cell), f, path)
                wrec = rec_of(f, path, e["accession"], lab)
                break
        if wrec is None:
            print("  {}: no GRCh38 CpG WGBS file -- line skipped".format(cell))
            continue
        cur = C.manifest().get("wgbs", {}).get(cell, {})
        cur["rep1"] = wrec
        C.update_manifest("wgbs", cell, cur)
        e, files = best_tf_experiment("CTCF", cell, C.PREFERRED_CTCF_LAB)
        if e is None:
            print("  {}: no CTCF ChIP-seq with GRCh38 IDR peaks".format(cell))
            continue
        f = pick_peak(files)
        lab = C.lab_title(e)
        path = C.data("peaks", "CTCF_{}_{}_{}.bed.gz".format(cell, e["accession"], f["accession"]))
        print("  {:<6} CTCF  {} {}  ({}, {})".format(cell, e["accession"], f["accession"], f["output_type"], lab))
        plan.encode("CTCF peaks {}".format(cell), f, path)
        C.update_manifest("peaks", "lines:" + cell, rec_of(f, path, e["accession"], lab))


def do_nrf1(plan):
    C.banner("NRF1 ChIP-seq (K562, GM12878; one lab if possible)")
    by_lab = {}
    for cell in C.NRF1["cells"]:
        try:
            for e in search("TF ChIP-seq", cell, C.NRF1["target"]):
                by_lab.setdefault(C.lab_title(e), {}).setdefault(cell, []).append(e)
        except Exception as ex:
            print("  search failed for {} ({})".format(cell, ex))
            return
    chosen, mixed = {}, False
    for lab, cells in sorted(by_lab.items(), key=lambda kv: -len(kv[1])):
        if all(c in cells for c in C.NRF1["cells"]):
            picks = {}
            for cell in C.NRF1["cells"]:
                best = None
                for e in cells[cell]:
                    files = exp_json(e["accession"]).get("files", [])
                    f = pick_peak(files)
                    if f and (best is None or _rank_peak(f) < _rank_peak(best[1])):
                        best = (e, f)
                if best:
                    picks[cell] = best
            if len(picks) == len(C.NRF1["cells"]):
                chosen = picks
                break
    if not chosen:
        mixed = True
        for cell in C.NRF1["cells"]:
            e, files = best_tf_experiment(C.NRF1["target"], cell)
            if e:
                chosen[cell] = (e, pick_peak(files))
    for cell, (e, f) in chosen.items():
        lab = C.lab_title(e)
        path = C.data("peaks", "NRF1_{}_{}_{}.bed.gz".format(cell, e["accession"], f["accession"]))
        print("  {:<8} {} {}  ({}, {}){}".format(cell, e["accession"], f["accession"], f["output_type"], lab,
                                                 "  [labs differ]" if mixed else ""))
        plan.encode("NRF1 peaks {}".format(cell), f, path)
        C.update_manifest("peaks", "NRF1:" + cell, rec_of(f, path, e["accession"], lab, {"mixed_labs": mixed}))


def do_snp(plan):
    C.banner("Genome in a Bottle NA12878 (GM12878) variant calls")
    for d in C.GIAB_DIRS:
        names = C.list_directory(d, r'(HG001_GRCh38[^"<>\s]*?benchmark\.vcf\.gz)(?!\.)')
        name = names[-1] if names else None
        url, size = C.first_working_url([d + (name or C.GIAB_DEFAULT_NAME)])
        if url:
            plan.url("GIAB HG001 GRCh38 VCF", url, C.data("snp", "giab_HG001_GRCh38.vcf.gz"), size)
            C.update_manifest("snp", "giab", C.data("snp", "giab_HG001_GRCh38.vcf.gz"))
            return
    print("  not reachable; download {} from {} into {}".format(C.GIAB_DEFAULT_NAME, C.GIAB_DIRS[0],
                                                                C.data("snp", "giab_HG001_GRCh38.vcf.gz")))


def do_dbsnp(plan):
    C.banner("dbSNP b151 common variants (GRCh38)")
    url, size = C.first_working_url([C.DBSNP_DIR + n for n in C.DBSNP_NAMES])
    if url is None:
        print("  not reachable; download {} from {} into {} (or skip: --skip-dbsnp)".format(
            C.DBSNP_NAMES[0], C.DBSNP_DIR, C.data("snp", "dbsnp151_common_GRCh38.vcf.gz")))
        return
    plan.url("dbSNP b151 common", url, C.data("snp", "dbsnp151_common_GRCh38.vcf.gz"), size)
    C.update_manifest("snp", "dbsnp", C.data("snp", "dbsnp151_common_GRCh38.vcf.gz"))


def do_pmd(plan):
    C.banner("Common PMD/HMD annotation (Zhou et al. 2018, hg38)")
    url, size = C.first_working_url(C.PMD_URLS)
    if url is None:
        print("  not reachable; get PMD_coordinates_hg38.bed.gz from https://zwdzwd.github.io/pmd into {}".format(
            C.data("annot", "PMD_coordinates_hg38.bed.gz")))
        return
    plan.url("PMD/HMD hg38", url, C.data("annot", "PMD_coordinates_hg38.bed.gz"), size)
    C.update_manifest("annot", "pmd", C.data("annot", "PMD_coordinates_hg38.bed.gz"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(SECTIONS), help="comma list of: " + ", ".join(SECTIONS))
    ap.add_argument("--plan", action="store_true", help="list what would be downloaded, with sizes")
    ap.add_argument("--all-bigwigs", action="store_true", help="bigWigs for the Broad and UTA pairs too")
    ap.add_argument("--skip-dbsnp", action="store_true", help="skip the 1.5-GB dbSNP file")
    a = ap.parse_args()
    C.start_report("02_fetch_data" + ("_plan" if a.plan else ""))
    want = [s.strip() for s in a.only.split(",") if s.strip()]
    if a.skip_dbsnp and "dbsnp" in want:
        want.remove("dbsnp")
    plan = Plan(a.plan)
    jobs = {"jaspar": lambda: do_jaspar(plan), "genome": lambda: do_genome(plan), "ctcf": lambda: do_ctcf(plan),
            "bigwig": lambda: do_bigwig(plan, a.all_bigwigs), "rep2": lambda: do_rep2(plan),
            "lines": lambda: do_lines(plan), "nrf1": lambda: do_nrf1(plan), "snp": lambda: do_snp(plan),
            "dbsnp": lambda: do_dbsnp(plan), "pmd": lambda: do_pmd(plan)}
    failed = []
    for s in SECTIONS:
        if s in want:
            try:
                jobs[s]()
            except Exception as e:
                failed.append(s)
                print("  SECTION {} FAILED: {}: {}".format(s, type(e).__name__, e))
    plan.summary()
    if failed:
        print("\nSections that failed (re-run with --only {}): {}".format(",".join(failed), ", ".join(failed)))
    else:
        print("\nAll requested sections {}.".format("planned" if a.plan else "done"))


if __name__ == "__main__":
    main()
