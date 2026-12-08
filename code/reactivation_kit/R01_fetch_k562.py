#!/usr/bin/env python3
"""
R01_fetch_k562.py -- inputs of the K562 development set, written to the
context file rk_out/contexts/K562_5aza.json that every later step reads.

  * CTCF ChIP-seq, GSE50610 (Maurano et al. 2015): 3 mock and 2 5-aza-CdR replicates, ChIP-Atlas hg38
    peaks (MACS2 q < 1e-5) and RPM bigWigs -- the files step 13 already downloaded are reused;
  * other untreated K562 CTCF peak sets on disk (the published ENCFF042WXA and those 07 downloaded);
  * accessibility: the published K562 ATAC experiment (ENCSR956DNB; file ENCFF798GCW or the experiment's
    GRCh38 fold-change bigWig), or --access PATH;
  * ENCODE hg38 blacklist v2 (Amemiya et al. 2019), hg38.2bit, JASPAR MA0139.1;
  * K562 WGBS rep1 (ENCFF660IHA) and rep2 (ENCFF328NMN) already on disk.

Run from meth-data:  python3 reactivation_kit/R01_fetch_k562.py
"""
import argparse
import glob
import os

import rk_common as R
import sk_common as C
import sk_genome as G
import sk_wgbs as W

CA_BED = "https://chip-atlas.dbcls.jp/data/hg38/eachData/bed05/{}.05.bed"
CA_BW = "https://chip-atlas.dbcls.jp/data/hg38/eachData/bw/{}.bw"
BLACKLIST_URLS = ["https://github.com/Boyle-Lab/Blacklist/raw/master/lists/hg38-blacklist.v2.bed.gz",
                  "https://raw.githubusercontent.com/Boyle-Lab/Blacklist/master/lists/hg38-blacklist.v2.bed.gz"]
ATAC_FILE, ATAC_EXP = "ENCFF798GCW", "ENCSR956DNB"


def chipatlas(srx):
    bed, bw = C.data("chipatlas", srx + ".05.bed"), C.data("chipatlas", srx + ".bw")
    C.download(CA_BED.format(srx), bed, label=srx + " peaks")
    C.download(CA_BW.format(srx), bw, label=srx + " bigWig")
    return {"id": srx, "bed": bed, "bw": bw}


def blacklist():
    p = C.data("annot", "hg38-blacklist.v2.bed.gz")
    if os.path.exists(p):
        print("  {} present".format(p))
        return p
    for u in BLACKLIST_URLS:
        try:
            C.download(u, p, label="ENCODE blacklist v2")
            return p
        except Exception as e:
            print("  {}: {}".format(u, e))
    print("  WARNING: blacklist not available; continuing without it")
    return None


def twobit():
    p = G.find_twobit()
    if p:
        print("  {} present".format(p))
        return p
    url, size = C.first_working_url(C.TWOBIT_URLS)
    if not url:
        raise SystemExit("hg38.2bit not reachable; download it to sk_data/hg38.2bit by hand")
    return C.download(url, C.data("hg38.2bit"), expected_size=size, label="hg38.2bit")


def _bigwig_from_experiment(acc):
    exp = C.experiment(acc)
    files = exp.get("files", [])
    objs = []
    for f in files:
        if isinstance(f, str):
            try:
                f = C.encode_json(f)
            except Exception:
                continue
        objs.append(f)
    cands = [f for f in objs if f.get("file_format") == "bigWig" and f.get("assembly") == "GRCh38"
             and f.get("status") == "released" and f.get("output_type") == "fold change over control"]
    if not cands:
        return None
    pref = [f for f in cands if f.get("preferred_default")]
    return (pref or sorted(cands, key=lambda f: -len(f.get("biological_replicates") or [])))[0]


def accessibility(path):
    if path:
        print("  accessibility: {} (given)".format(path))
        return [path]
    pats = ["*{}*.bigWig".format(ATAC_FILE), "*{}*.bw".format(ATAC_FILE), C.data("access", "*.bigWig"),
            os.path.join(C.DATA_DIR, "**", "*{}*".format(ATAC_FILE))]
    for pat in pats:
        hits = [h for h in sorted(glob.glob(pat, recursive=True)) if h.lower().endswith((".bigwig", ".bw"))]
        if hits:
            print("  accessibility: {} (on disk)".format(hits[0]))
            return [hits[0]]
    try:
        f = C.encode_file(ATAC_FILE)
        if f.get("file_format") != "bigWig":
            print("  {} is a {} ({}); using the experiment's fold-change bigWig".format(
                ATAC_FILE, f.get("file_format"), f.get("output_type")))
            f = _bigwig_from_experiment(ATAC_EXP)
        if f:
            out = C.data("access", "{}.bigWig".format(f["accession"]))
            C.download_encode_file(f, out)
            return [out]
    except Exception as e:
        print("  ENCODE lookup failed: {}".format(e))
    raise SystemExit("No K562 accessibility bigWig. Download the ATAC fold-change bigWig of {} from ENCODE and "
                     "re-run with --access PATH".format(ATAC_EXP))


def ref_peaks():
    out = []
    for p in ["K562_CTCF_chip_peaks.bed.gz"] + sorted(glob.glob(C.data("peaks", "CTCF_K562_*.bed.gz"))):
        if os.path.exists(p) and p not in out:
            out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--srx-mock", default="SRX345869,SRX345870,SRX345871")
    ap.add_argument("--srx-aza", default="SRX345872,SRX345873")
    ap.add_argument("--access", default=None, help="accessibility bigWig to use instead of the ENCODE ATAC")
    a = ap.parse_args()
    R.start_report("R01_fetch_k562")
    R.banner("1. GSE50610 K562 CTCF ChIP-seq (ChIP-Atlas)")
    ctrl = [chipatlas(s) for s in a.srx_mock.split(",")]
    trt = [chipatlas(s) for s in a.srx_aza.split(",")]
    R.banner("2. Genome, motif, blacklist")
    twobit()
    G.load_pfm(R.MOTIF_ID)
    print("  JASPAR {} cached".format(R.MOTIF_ID))
    bl = blacklist()
    R.banner("3. Untreated K562 CTCF peak sets (excluded as bound)")
    rp = ref_peaks()
    for p in rp:
        print("  " + p)
    R.banner("4. Accessibility")
    acc = accessibility(a.access)
    R.banner("5. K562 WGBS")
    files = W.wgbs_files().get("K562", {})
    for rep in ("rep1", "rep2"):
        print("  {}: {}".format(rep, files.get(rep, "MISSING")))
    if "rep1" not in files:
        raise SystemExit("K562 WGBS rep1 (ENCFF660IHA.bed.gz) not found in this folder")
    srcs = [{"kind": "encode_bed", "path": files[r], "name": "K562_" + r} for r in ("rep1", "rep2") if r in files]
    ctx = {"name": "K562_5aza", "cell": "K562", "treatment": "5-aza-CdR 1 uM daily x 3 d (GSE50610)",
           "ctrl": ctrl, "trt": trt, "ref_peaks": rp, "access": acc, "blacklist": bl,
           "meth_sources": srcs, "meth": C.data("meth", "K562_pool"), "post_meth": None}
    R.save_context(ctx)
    print("\nSaved {}".format(R.context_path("K562_5aza")))


if __name__ == "__main__":
    main()
