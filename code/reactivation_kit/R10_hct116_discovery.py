#!/usr/bin/env python3
"""
R10_hct116_discovery.py -- find the public HCT116 demethylation data and write
an editable configuration (rk_out/hct116_config.json) for R11.

Series looked up on GEO (sample titles -> SRX accessions), then checked for
uniformly processed hg38 tracks on ChIP-Atlas:
  GSE50610   Maurano et al. 2015: CTCF ChIP-seq in HCT116 (3 reps) and DNMT1/DNMT3B DKO (2 reps), DNase-seq,
             bisulfite; also the K562 mock / 5-aza-CdR experiment used for development
  GSE182104-GSE182108  Spracklin et al. 2023: HCT116, HCT116 + 5-aza-CdR (48 h) and DKO (CTCF ChIP-seq and more)
  GSE217760  Roseman et al. 2025: CTCF ChIP-seq, DMSO vs DNMT1 inhibitor GSK3484862, in HCT116 and K562
  GSE60106, GSE58695  Blattler et al. 2014 / Lay et al. 2015: WGBS of HCT116 and DKO1
  GSM3317488 an HCT116 WGBS used by Roseman et al.
Plus ENCODE: HCT116 CTCF peaks (excluded as bound), DNase/ATAC signal, WGBS.
Optionally (--scan-chipatlas) the full ChIP-Atlas experiment list for any other HCT 116 data.

Run from meth-data:  python3 reactivation_kit/R10_hct116_discovery.py
If the file exists it is kept and the new proposal goes to hct116_config.new.json (--overwrite to replace;
the replaced file is kept as hct116_config.json.bak-<time>, and section 5 lists what changed).
Network: every GEO, ChIP-Atlas and ENCODE request is retried (RK_DL_TRIES, default 6; waits of RK_DL_WAIT
x attempt seconds, default 30), so a short outage cannot silently drop a series or a replicate. If GEO stays
unreachable, nothing is written; if ChIP-Atlas does, the track is kept (R11 retries the download); if ENCODE
does, the previous run's ENCODE answer is reused.
"""
import argparse
import datetime
import http.client
import io
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile

import rk_common as R
import sk_common as C

GEO = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={}&targ={}&form=text&view=brief"
CA = "https://chip-atlas.dbcls.jp/data/hg38/eachData/"
CA_LISTS = ["https://dbarchive.biosciencedbc.jp/data/chip-atlas/LATEST/chip_atlas_experiment_list.zip",
            "https://chip-atlas.dbcls.jp/data/metadata/experimentList.tab"]
SERIES = {"GSE50610": "Maurano 2015", "GSE182104": "Spracklin 2023", "GSE182105": "Spracklin 2023",
          "GSE182106": "Spracklin 2023", "GSE182107": "Spracklin 2023", "GSE182108": "Spracklin 2023",
          "GSE217760": "Roseman 2025", "GSE60106": "Blattler 2014", "GSE58695": "Lay 2015"}
SAMPLES = {"GSM3317488": "Benoukraf 2018 (HCT116 WGBS)"}
NET_ERRORS = (OSError, http.client.HTTPException)      # timed-out handshake, dropped connection, HTTP 5xx
DEFINITIVE = (400, 401, 403, 404, 410)                 # the server answered: retrying will not change it

RX = {
    "hct": re.compile(r"HCT[\s\-_]?116", re.I),
    "k562": re.compile(r"K[\s\-_]?562", re.I),
    "dko": re.compile(r"(?<![A-Za-z0-9])DKO\d?(?![A-Za-z])|double[\s\-]?knock|"
                      r"DNMT1[^;]{0,20}DNMT3B[^;]{0,6}(KO|-/-|null|knock)|DNMT1/3B", re.I),
    "single_ko": re.compile(r"(?<![A-Za-z0-9])(1KO|3BKO|DNMT1[\s\-]?KO|DNMT3B[\s\-]?KO)(?![A-Za-z])|"
                            r"DNMT1-/-|DNMT3B-/-", re.I),
    "aza": re.compile(r"5[\s\-]?aza|azacyt|decitabine|\bDAC\b|\baza\b", re.I),
    "dnmt1i": re.compile(r"DNMT1i|GSK[\s\-]?3484862|GSK[\s\-]?862|GSK[\s\-]?3685032|DNMT1 inhibit", re.I),
    "ctrl": re.compile(r"DMSO|mock|vehicle|untreated|\bWT\b|wild[\s\-]?type|parental|control", re.I),
    "ctcf": re.compile(r"CTCF", re.I),
    "input": re.compile(r"(?<![A-Za-z])(input|IgG|WCE)(?![A-Za-z])", re.I),     # also matches "_input_"
    "bis": re.compile(r"bisulf|WGBS|BS-?seq|methylC|EM-?seq|RRBS|methylation profil", re.I),
    "dnase": re.compile(r"DNase|\bDHS\b", re.I),
    "atac": re.compile(r"ATAC", re.I),
    "hic": re.compile(r"Hi-?C|HiChIP|LIMe|Micro-?C|Cut-?(and|&)?-?Tag|CutTag|CUT&RUN|CutRun", re.I),
    "rna": re.compile(r"RNA-?seq|mRNA|PRO-?seq|GRO-?seq", re.I),
    "perturbed": re.compile(r"dTAG|degron|auxin|(?<![A-Za-z])IAA(?![A-Za-z])|FKBP|(?<![A-Za-z])AID(?![A-Za-z])|"
                            r"Halo|PROTAC|HTCTCF|knock-?in|knock-?down|siRNA|shRNA|sgRNA|CRISPR|overexpress", re.I),
}


def is_definitive(e):
    return isinstance(e, urllib.error.HTTPError) and e.code in DEFINITIVE


def net_retry(fn, label):
    """fn() again after a network error, waiting RK_DL_WAIT x attempt s (default 30) for up to RK_DL_TRIES tries
    (default 6), as R11 does for downloads. A definitive HTTP answer is raised at once."""
    tries, wait = max(1, int(os.environ.get("RK_DL_TRIES", 6))), float(os.environ.get("RK_DL_WAIT", 30))
    for i in range(tries):
        try:
            return fn()
        except NET_ERRORS as e:
            if is_definitive(e) or i == tries - 1:
                raise
            print("  {} failed ({}); retry {} of {} in {:.0f} s".format(label, e, i + 1, tries - 1, wait * (i + 1)),
                  flush=True)
            time.sleep(wait * (i + 1))


def geo_samples(acc, targ="gsm"):
    txt = net_retry(lambda: C.http_get(GEO.format(acc, targ), timeout=120, tries=4),
                    "GEO " + acc).decode("utf-8", "replace")
    out, cur, subs = [], None, []
    for line in txt.splitlines():
        if line.startswith("^SAMPLE"):
            cur = {"gsm": line.split("=", 1)[1].strip(), "title": "", "srx": None, "text": "", "series": acc}
            out.append(cur)
        elif line.startswith("!Series_relation") and "SuperSeries of" in line:
            m = re.search(r"(GSE\d+)", line)
            if m:
                subs.append(m.group(1))
        elif cur is None:
            continue
        elif line.startswith("!Sample_title"):
            cur["title"] = line.split("=", 1)[1].strip()
            cur["text"] += " " + cur["title"]
        elif line.startswith(("!Sample_source_name", "!Sample_characteristics", "!Sample_library_strategy",
                              "!Sample_description", "!Sample_treatment_protocol")):
            cur["text"] += " ; " + line.split("=", 1)[1].strip()
        elif line.startswith("!Sample_relation") and "SRX" in line:
            m = re.search(r"(SRX\d+)", line)
            if m:
                cur["srx"] = m.group(1)
    return out, subs


def _first(tests, *texts):
    """First label whose test matches, looking at the title before the longer GEO text."""
    for t in texts:
        if not t:
            continue
        for lab, f in tests:
            if f(t):
                return lab
    return None


def classify(s):
    """Condition and assay come from the sample title first: series-wide protocol text (which often mentions every
    treatment used anywhere in the series) is only a fallback, so DMSO controls are not called treated."""
    title, text = s["title"], (s["text"] or s["title"])
    cell = _first([("HCT116", RX["hct"].search), ("K562", RX["k562"].search)], title, text) or "other"
    if cell == "other" and (RX["dko"].search(title) or RX["single_ko"].search(title)):
        cell = "HCT116"                                    # DKO, 1KO and 3BKO are HCT116 derivatives
    if RX["perturbed"].search(title):
        cond = "other perturbation"
    elif RX["dko"].search(title):
        cond = "DKO"
    elif RX["single_ko"].search(title):
        cond = "single KO"
    elif RX["dnmt1i"].search(title):
        cond = "DNMT1i"
    elif RX["aza"].search(title):
        cond = "5-aza"
    else:
        cond = "control"
    assay = _first([("ChIP-bisulfite", lambda t: RX["ctcf"].search(t) and RX["bis"].search(t)),
                    ("input", RX["input"].search), ("Hi-C", RX["hic"].search), ("CTCF", RX["ctcf"].search),
                    ("bisulfite", RX["bis"].search), ("DNase", RX["dnase"].search), ("ATAC", RX["atac"].search),
                    ("RNA", RX["rna"].search)], title, text) or "other"
    s.update({"cell": cell, "condition": cond, "assay": assay})
    return s


def dedupe(samples):
    """A SuperSeries lists the samples of its SubSeries again: keep each SRX (or GSM) once."""
    seen, out = set(), []
    for s in samples:
        k = s.get("srx") or s.get("gsm")
        if k in seen:
            continue
        seen.add(k)
        out.append(s)
    return out


def ca_head(url):
    """True if ChIP-Atlas has the file, False if it answers that it does not; network errors are retried."""
    def probe():
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": C.UA})
        with urllib.request.urlopen(req, timeout=30):
            return True
    try:
        return net_retry(probe, "ChIP-Atlas check of " + url.rsplit("/", 1)[-1])
    except NET_ERRORS as e:
        if is_definitive(e):
            return False
        raise


def relevant(s):
    """Data sets whose ChIP-Atlas track is looked up: CTCF, accessibility and bisulfite in HCT116 (and its
    derivatives), and in K562 for the DNMT1-inhibitor series."""
    return s["assay"] in ("CTCF", "DNase", "ATAC", "bisulfite") and (
        s["cell"] == "HCT116" or (s["cell"] == "K562" and SERIES.get(s["series"]) == "Roseman 2025"))


def ca_available(s):
    if not s.get("srx"):
        return False
    if s["assay"] == "bisulfite":
        u = CA + "bs/methyl/{}.methyl.bw".format(s["srx"])
    else:
        u = CA + "bed05/{}.05.bed".format(s["srx"])
    try:
        return ca_head(u)
    except NET_ERRORS as e:
        s["ca_unverified"] = True
        print("  ChIP-Atlas did not answer for {} ({}); kept as available, R11 retries the download".format(
            s["srx"], e), flush=True)
        return True


def scan_chipatlas_list():
    for url in CA_LISTS:
        try:
            path = C.data("chipatlas_meta", os.path.basename(url))
            C.download(url, path, label="ChIP-Atlas experiment list")
        except Exception as e:
            print("  {}: {}".format(url, e))
            continue
        if path.endswith(".zip"):
            z = zipfile.ZipFile(path)
            name = next(n for n in z.namelist() if not n.endswith("/"))
            fh = io.TextIOWrapper(z.open(name), encoding="utf-8", errors="replace")
        else:
            fh = open(path, encoding="utf-8", errors="replace")
        out = []
        for line in fh:
            if "HCT" not in line:
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 9 or f[1] != "hg38" or not RX["hct"].search(f[5] + " " + f[6]):
                continue
            if f[2] not in ("TFs and others", "ATAC-Seq", "DNase-seq", "Bisulfite-Seq") or \
                    (f[2] == "TFs and others" and f[3].upper() != "CTCF"):
                continue
            m = re.search(r"(GSM\d+)", f[8])
            s = {"srx": f[0], "gsm": m.group(1) if m else "", "title": f[8], "text": " ".join(f[8:]),
                 "series": "ChIP-Atlas list", "ca_log": f[7]}
            s = classify(s)
            if f[2] == "Bisulfite-Seq":
                s["assay"] = "bisulfite"
            elif f[2] == "ATAC-Seq":
                s["assay"] = "ATAC"
            elif f[2] == "DNase-seq":
                s["assay"] = "DNase"
            elif s["assay"] not in ("CTCF",):
                s["assay"] = "CTCF"
            s["chipatlas"] = True
            out.append(s)
        fh.close()
        return out
    return []


def encode_hct116():
    """Network errors propagate (main retries the whole lookup); an empty search is an empty list."""
    res = {"ctcf_peaks": [], "access": [], "wgbs": []}
    exps = C.encode_search(assay_title="TF ChIP-seq", **{"target.label": "CTCF",
                                                          "biosample_ontology.term_name": "HCT116"})
    for e in exps:
        if "genetically modified" in str(e.get("biosample_summary", "")) or "treated" in str(e.get("biosample_summary", "")):
            continue
        f = _encode_pick(e["accession"], lambda f: f.get("file_type", "").startswith("bed") and
                         "idr thresholded peaks" in str(f.get("output_type", "")).lower())
        if f:
            res["ctcf_peaks"].append(f)
    for assay in ("DNase-seq", "ATAC-seq"):
        for e in C.encode_search(assay_title=assay, **{"biosample_ontology.term_name": "HCT116"}):
            if "treated" in str(e.get("biosample_summary", "")) or "modified" in str(e.get("biosample_summary", "")):
                continue
            f = _encode_pick(e["accession"], lambda f: f.get("file_format") == "bigWig" and f.get("output_type") in
                             ("fold change over control", "read-depth normalized signal"))
            if f:
                res["access"].append(dict(f, assay=assay))
    for e in C.encode_search(assay_title="WGBS", **{"biosample_ontology.term_name": "HCT116"}):
        f = _encode_pick(e["accession"], lambda f: f.get("output_type") == "methylation state at CpG" and
                         f.get("file_type", "").startswith("bed"))
        if f:
            res["wgbs"].append(f)
    return res


def _encode_pick(exp_acc, ok):
    try:
        exp = C.experiment(exp_acc)
    except NET_ERRORS as e:
        if is_definitive(e):
            return None
        raise
    files = []
    for f in exp.get("files", []):
        if isinstance(f, str):
            try:
                f = C.encode_json(f)
            except NET_ERRORS as e:
                if is_definitive(e):
                    continue
                raise
        if f.get("assembly") == "GRCh38" and f.get("status") == "released" and ok(f):
            files.append(f)
    if not files:
        return None
    rank = {t: i for i, t in enumerate(C.PEAK_OUTPUT_PRIORITY)}
    files.sort(key=lambda f: (not f.get("preferred_default", False), rank.get(str(f.get("output_type", "")).lower(), 99),
                              -len(f.get("biological_replicates") or [])))
    f = files[0]
    return {"kind": "encode", "accession": f["accession"], "experiment": exp_acc, "href": f.get("href"),
            "md5": f.get("md5sum"), "size": f.get("file_size"), "output_type": f.get("output_type"),
            "file_format": f.get("file_format"), "lab": C.lab_title(exp)}


def stop(why):
    print("STOPPED: {}. Nothing was written and rk_out/hct116_config.json is unchanged; re-run later "
          "(RK_DL_TRIES and RK_DL_WAIT set the retries).".format(why), flush=True)
    sys.exit(1)


def previous_encode():
    """The ENCODE answer of the previous R10 run, used only when ENCODE stays unreachable."""
    enc = (R.load_json(R.out("R10_discovery.json"), default={}) or {}).get("encode")
    return enc if isinstance(enc, dict) and any(enc.values()) else None


def _key(e):
    return e.get("srx") or e.get("accession") or e.get("path") or str(sorted(e.items()))


def compare_configs(old, new, samples):
    """Section 5: what the new configuration adds or drops, with the reason for every dropped data set."""
    info = {s["srx"]: s for s in samples if s.get("srx")}
    unexplained = []

    def why(k):
        s = info.get(k)
        if s is None:
            unexplained.append(k)
            return "not found this time"
        if relevant(s) and not s.get("chipatlas"):
            unexplained.append(k)
            return "no ChIP-Atlas track this time"
        return "now classified {} / {} / {}".format(s["cell"], s["assay"], s["condition"])

    def diff(label, a_list, b_list):
        a, b = [_key(e) for e in a_list], [_key(e) for e in b_list]
        msg = []
        if len(a) > len(set(a)):
            msg.append("{} repeated entr{} removed".format(len(a) - len(set(a)), "y" if len(a) - len(set(a)) == 1
                                                           else "ies"))
        msg += ["dropped {} ({})".format(k, why(k)) for k in dict.fromkeys(a) if k not in b]
        msg += ["added {}".format(k) for k in dict.fromkeys(b) if k not in a]
        if msg:
            print("  {}: {}".format(label, "; ".join(msg)))
        return bool(msg)

    changed = False
    for part in ("meth", "access", "ref_peaks"):
        changed |= diff("pre-treatment " + part, old.get("pretreatment", {}).get(part, []),
                        new["pretreatment"].get(part, []))
    oc, nc = old.get("contrasts", {}), new["contrasts"]
    for nm, c in nc.items():
        if nm not in oc:
            changed = True
            print("  contrast {}: new ({} untreated vs {} treated)".format(nm, len(c["ctrl"]), len(c["trt"])))
            continue
        for part in ("ctrl", "trt", "post_meth"):
            changed |= diff("contrast {} {}".format(nm, part), oc[nm].get(part, []), c.get(part, []))
    for nm, c in oc.items():
        if nm not in nc:
            changed = True
            print("  contrast {}: no longer assembled ({})".format(nm, "; ".join(
                "{} {}".format(k, why(k)) for k in dict.fromkeys(_key(e) for e in c.get("ctrl", []) + c.get("trt", [])))))
    if not changed:
        print("  no change")
    if unexplained:
        print("  CHECK: {} data set(s) used before are missing for a reason other than classification ({}) -- "
              "send this report before trusting the external results".format(len(unexplained),
                                                                               ", ".join(sorted(set(unexplained)))))


def build_config(samples, enc):
    def entry(s):
        return {"kind": "chipatlas", "srx": s["srx"], "gsm": s["gsm"], "title": s["title"], "series": s["series"]}

    by_series = {}
    for s in samples:
        key = SERIES.get(s["series"], s["series"])
        by_series.setdefault(key, []).append(s)
    contrasts = {}
    for study, lst in by_series.items():
        for cell in ("HCT116", "K562"):
            ctcf = [s for s in lst if s["assay"] == "CTCF" and s["cell"] == cell and s.get("chipatlas")]
            if study == "Maurano 2015" and cell == "K562":
                continue                                    # the development set
            ctrl = [s for s in ctcf if s["condition"] == "control"]
            for cond, kind in (("DKO", "genetic: DNMT1/DNMT3B double knockout"), ("5-aza", "chemical: 5-aza-CdR"),
                               ("DNMT1i", "chemical: DNMT1 inhibitor GSK3484862")):
                trt = [s for s in ctcf if s["condition"] == cond]
                if ctrl and trt:
                    name = "{}_{}_{}".format(cell, cond.replace("-", ""), study.replace(" ", ""))
                    post = [entry(s) for s in samples if s["assay"] == "bisulfite" and s["cell"] == cell
                            and s["condition"] == cond and s.get("chipatlas")]
                    contrasts[name] = {"cell": cell, "kind": kind, "study": study, "use": True,
                                       "same_cell_as_training": cell == "K562",
                                       "ctrl": [entry(s) for s in ctrl], "trt": [entry(s) for s in trt],
                                       "post_meth": post[:3]}
    meth = [s for s in samples if s["assay"] == "bisulfite" and s["cell"] == "HCT116" and s["condition"] == "control"
            and s.get("chipatlas")]
    meth.sort(key=lambda s: (s["series"] not in ("GSE60106", "GSE58695"), s["gsm"]))
    acc_ca = [s for s in samples if s["assay"] in ("DNase", "ATAC") and s["cell"] == "HCT116" and
              s["condition"] == "control" and s.get("chipatlas")]
    access = [entry(s) for s in acc_ca[:2]] or enc["access"][:1]
    ref = list(enc["ctcf_peaks"][:3])
    pre = {"meth": [entry(s) for s in meth[:3]] or [dict(f, kind="encode_bed") for f in enc["wgbs"][:2]],
           "access": access, "ref_peaks": ref}
    return {"note": "Edit freely: set use=false to skip a contrast, move SRX entries between lists, or replace any "
                    "entry by {\"path\": \"local file\"} (methylation entries also take \"kind\": encode_bed | "
                    "bismark_cov | chipatlas with \"cover\"). Pre-treatment data must be untreated HCT116.",
            "pretreatment": pre, "contrasts": contrasts}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan-chipatlas", action="store_true", help="also scan the full ChIP-Atlas experiment list")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-encode", action="store_true")
    a = ap.parse_args()
    R.start_report("R10_hct116_discovery")
    R.banner("1. GEO series")
    samples, seen = [], set()
    todo = list(SERIES)
    while todo:
        acc = todo.pop(0)
        if acc in seen:
            continue
        seen.add(acc)
        try:
            lst, subs = geo_samples(acc)
        except NET_ERRORS as e:
            if not is_definitive(e):
                stop("GEO {} did not answer ({})".format(acc, e))
            print("  {} not found at GEO ({})".format(acc, e))
            continue
        if not lst and subs:
            todo += subs
            print("  {} is a SuperSeries of {}".format(acc, ", ".join(subs)))
            for s_ in subs:
                SERIES.setdefault(s_, SERIES.get(acc, acc))
            continue
        print("  {} ({}): {} samples".format(acc, SERIES.get(acc, ""), len(lst)))
        samples += lst
    for gsm, lab in SAMPLES.items():
        try:
            lst, _ = geo_samples(gsm, targ="self")
            for s in lst:
                s["series"] = lab
            samples += lst
            print("  {} ({}): found".format(gsm, lab))
        except NET_ERRORS as e:
            if not is_definitive(e):
                stop("GEO {} did not answer ({})".format(gsm, e))
            print("  {} not found at GEO ({})".format(gsm, e))
    n0 = len(samples)
    samples = [classify(s) for s in dedupe(samples)]
    if len(samples) < n0:
        print("  {} duplicate listings removed (SuperSeries repeat their SubSeries' samples)".format(n0 - len(samples)))
    if a.scan_chipatlas:
        R.banner("1b. ChIP-Atlas experiment list (HCT 116, hg38)")
        known = {s["srx"] for s in samples}
        extra = [s for s in scan_chipatlas_list() if s["srx"] not in known]
        print("  {} further HCT 116 data sets".format(len(extra)))
        samples += extra
    R.banner("2. ChIP-Atlas hg38 tracks (CTCF, DNase, ATAC, bisulfite; HCT116 and the K562 DNMT1i series)")
    for s in samples:
        if relevant(s) and "chipatlas" not in s:
            s["chipatlas"] = ca_available(s)
    print("  {:<10} {:<11} {:<14} {:<8} {:<11} {:<5} {}".format("series", "GSM", "SRX", "cell", "condition", "CA",
                                                                 "assay / title"))
    for s in sorted(samples, key=lambda s: (s["series"], s["gsm"])):
        if s["cell"] in ("HCT116", "K562") and s["assay"] not in ("RNA", "other"):
            print("  {:<10} {:<11} {:<14} {:<8} {:<11} {:<5} {}: {}".format(
                s["series"][:10], s["gsm"], s.get("srx") or "-", s["cell"], s["condition"],
                "?" if s.get("ca_unverified") else "yes" if s.get("chipatlas") else "-", s["assay"],
                s["title"][:70]))
    enc = {"ctcf_peaks": [], "access": [], "wgbs": []}
    if not a.no_encode:
        R.banner("3. ENCODE HCT116")
        try:
            enc = net_retry(encode_hct116, "ENCODE lookup")
        except NET_ERRORS as e:
            enc = previous_encode()
            if enc is None:
                stop("ENCODE did not answer ({})".format(e))
            print("  ENCODE did not answer ({}); reusing the ENCODE files found by the previous run".format(e))
        for k, v in enc.items():
            print("  {}: {}".format(k, ", ".join("{} ({})".format(f["accession"], f.get("output_type")) for f in v) or "none"))
    cfg = build_config(samples, enc)
    R.banner("4. Proposed configuration")
    print("  pre-treatment methylation: {}".format(", ".join(e.get("srx") or e.get("accession", "?") for e in cfg["pretreatment"]["meth"]) or "NONE"))
    print("  accessibility: {}".format(", ".join(e.get("srx") or e.get("accession", "?") for e in cfg["pretreatment"]["access"]) or "NONE"))
    print("  untreated CTCF peak sets (ENCODE): {}".format(", ".join(e["accession"] for e in cfg["pretreatment"]["ref_peaks"]) or "none"))
    for nm, c in cfg["contrasts"].items():
        print("  contrast {}: {} untreated vs {} treated CTCF replicates; post-treatment methylation: {}".format(
            nm, len(c["ctrl"]), len(c["trt"]), len(c["post_meth"])))
    if not cfg["contrasts"]:
        print("  No contrast could be assembled automatically -- send me this report; the table above shows what exists.")
    path = R.out("hct116_config.json")
    R.banner("5. Changes from the existing configuration")
    old = R.load_json(path) if os.path.exists(path) else None
    if old:
        compare_configs(old, cfg, samples)
    else:
        print("  none: first configuration")
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    if os.path.exists(path) and not a.overwrite:
        path = R.out("hct116_config.new.json")
        print("\n  rk_out/hct116_config.json exists and was kept; proposal written to {}".format(path))
    elif os.path.exists(path):
        for p in (path, R.out("R10_discovery.json")):
            if os.path.exists(p):
                shutil.copy2(p, p + ".bak-" + stamp)
        print("\n  previous files kept as rk_out/hct116_config.json.bak-{0} and R10_discovery.json.bak-{0}".format(stamp))
    R.save_json(cfg, path)
    R.save_json({"samples": samples, "encode": enc}, R.out("R10_discovery.json"))
    print("Saved {}".format(path))


if __name__ == "__main__":
    main()
