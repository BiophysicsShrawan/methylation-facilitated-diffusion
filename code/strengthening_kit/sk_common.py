#!/usr/bin/env python3
"""
sk_common.py -- shared configuration and helpers for the strengthening kit.

Every numbered script in this folder is run FROM the meth-data folder, e.g.
    python3 strengthening_kit/05_ctcf_robustness.py
so that the published pipeline modules (myc_facilitated_diffusion.py,
closed_form_checks.py, revision_common.py, ...) and data files are found in
the current directory. Nothing in the published files is modified: every
new download goes to sk_data/, every result to sk_out/.
"""
import os
import sys

# Cap BLAS/OpenMP threads before numpy is imported anywhere (10-core limit).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import glob
import gzip
import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd
from scipy import stats

KIT_DIR = os.path.dirname(os.path.abspath(__file__))
WORK_DIR = os.getcwd()
if WORK_DIR not in sys.path:
    sys.path.insert(1, WORK_DIR)          # the published pipeline modules live here

DATA_DIR = "sk_data"
OUT_DIR = "sk_out"
for _d in (DATA_DIR, OUT_DIR):
    os.makedirs(_d, exist_ok=True)

ENCODE = "https://www.encodeproject.org"
UA = "methylation-fd-strengthening-kit/1.0"
MAIN_CHROMS = ["chr{}".format(i) for i in range(1, 23)] + ["chrX"]
CHROM_ORDER = {c: i for i, c in enumerate(MAIN_CHROMS)}

SEED_SCAN = 20261103          # same seed ctcf_anchored_panel.py used to order the scan
SEED_BOOT = 20261130          # same seed ctcf_scale_followup.py used for its bootstrap
N_BOOT = 2000
HALF_WIN = 5000               # 10-kb window centred on the motif, as published
OCC_FLANK = 50                # published local-occupancy readout (+/- 50 bp)
MOTIF_PAD = 2                 # motif methylation = CpGs in the hit +/- 2 bp, as published
WIDTHS = [25, 50, 100, 250, 500, 1000, 2500, 5000]
MAX_SCAN = 6000               # 2,000 sites per class, as published
MOTIF_THR = 0.80              # min-max relative score, as published
SCAN_FLANK = 50               # motif searched within summit +/- 50 bp, as published

# ---------------------------------------------------------------------------
# What the kit compares
# ---------------------------------------------------------------------------
# CTCF ChIP-seq pairs for K562 vs GM12878. "orig" is the published pair
# (UW in K562, Stanford in GM12878); the other three come from one lab each.
CTCF_PAIRS = {
    "orig":  {"K562": "ENCSR000DWE", "GM12878": "ENCSR000DZN", "lab": "UW (K562) + Stanford (GM12878): published"},
    "UW":    {"K562": "ENCSR000DWE", "GM12878": "ENCSR000DRZ", "lab": "John Stamatoyannopoulos, UW"},
    "Broad": {"K562": "ENCSR000AKO", "GM12878": "ENCSR000AKB", "lab": "Bradley Bernstein, Broad"},
    "UTA":   {"K562": "ENCSR000DMA", "GM12878": "ENCSR000DKV", "lab": "Vishwanath Iyer, UTA"},
}
BIGWIG_PAIRS = ["orig", "UW"]            # fold-change bigWigs downloaded by default for these
PUBLISHED_PEAK_FILES = {"K562": "K562_CTCF_chip_peaks.bed.gz", "GM12878": "GM12878_CTCF_chip_peaks.bed.gz"}
PUBLISHED_PEAK_ACCESSIONS = {"K562": "ENCFF042WXA", "GM12878": "ENCFF138REW"}

# WGBS. K562 and GM12878 use the files already on disk (published analysis);
# the other lines are downloaded from ENCODE (HAIB, the lab that made both
# published WGBS experiments, is preferred).
PUBLISHED_WGBS = {
    "K562": {"experiment": "ENCSR765JPC", "rep1": ("ENCFF660IHA", ["ENCFF660IHA.bed.gz"]),
             "rep2": ("ENCFF328NMN", ["K562_rep2_ENCFF328NMN.bed.gz", "K562_rep2_*.bed.gz", "ENCFF328NMN.bed.gz"])},
    "GM12878": {"experiment": "ENCSR890UQO",
                "rep1": ("ENCFF570TIL", ["GM12878_wgbs_methylation.bed.gz", "ENCFF570TIL.bed.gz"]),
                "rep2": ("ENCFF614QHA", ["GM12878_rep2_ENCFF614QHA.bed.gz", "GM12878_rep2_*.bed.gz", "ENCFF614QHA.bed.gz"])},
}
OTHER_LINES = ["HepG2", "A549", "H1"]   # the three other lines Afek et al. used
PREFERRED_WGBS_LAB = "Richard Myers, HAIB"
PREFERRED_CTCF_LAB = "John Stamatoyannopoulos, UW"

# Second factor
NRF1 = {"target": "NRF1", "motif": "MA0506.1", "cells": ["K562", "GM12878"]}
CTCF_MOTIF = "MA0139.1"

PEAK_OUTPUT_PRIORITY = ["conservative idr thresholded peaks", "optimal idr thresholded peaks",
                        "idr thresholded peaks", "pseudoreplicated peaks", "replicated peaks", "peaks"]

# External annotation sources (tried in order)
TWOBIT_URLS = ["https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.2bit",
               "https://hgdownload.cse.ucsc.edu/goldenPath/hg38/bigZips/hg38.2bit"]
GIAB_DIRS = ["https://ftp-trace.ncbi.nlm.nih.gov/ReferenceSamples/giab/release/NA12878_HG001/latest/GRCh38/",
             "https://ftp-trace.ncbi.nih.gov/giab/ftp/release/NA12878_HG001/latest/GRCh38/"]
GIAB_DEFAULT_NAME = "HG001_GRCh38_1_22_v4.2.1_benchmark.vcf.gz"
DBSNP_DIR = "https://ftp.ncbi.nih.gov/snp/organisms/human_9606_b151_GRCh38p7/VCF/"
DBSNP_NAMES = ["00-common_all.vcf.gz", "common_all_20180418.vcf.gz"]
PMD_URLS = ["https://zwdzwd.s3.amazonaws.com/pmd/PMD_coordinates_hg38.bed.gz",
            "http://zwdzwd.io/pmd/PMD_coordinates_hg38.bed.gz",
            "https://zwdzwd.github.io/pmd/PMD_coordinates_hg38.bed.gz"]
JASPAR_URLS = ["https://jaspar.elixir.no/api/v1/matrix/{}/", "https://jaspar.genereg.net/api/v1/matrix/{}/"]

FETCH_MANIFEST = os.path.join(DATA_DIR, "fetch_manifest.json")


def out(*parts):
    p = os.path.join(OUT_DIR, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def data(*parts):
    p = os.path.join(DATA_DIR, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def max_procs():
    try:
        n = int(os.environ.get("SK_MAX_PROCS", "10"))
    except ValueError:
        n = 10
    return max(1, min(n, os.cpu_count() or 1, 10))


def banner(title):
    line = "=" * 78
    print("\n{}\n{}\n{}".format(line, title, line), flush=True)


class Tee:
    """Mirror stdout to a report file as well as the console."""

    def __init__(self, path):
        self.f = open(path, "w")
        self.stdout = sys.stdout

    def write(self, s):
        self.stdout.write(s)
        self.f.write(s)

    def flush(self):
        self.stdout.flush()
        self.f.flush()


def start_report(name):
    path = out("reports", name + ".txt")
    sys.stdout = Tee(path)
    print("Report: {}   (started {})".format(path, time.strftime("%Y-%m-%d %H:%M:%S")))
    return path


def save_json(obj, path):
    tmp = path + ".part"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def load_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path) as f:
        return json.load(f)


def manifest():
    return load_json(FETCH_MANIFEST, {})


def update_manifest(section, key, value):
    m = manifest()
    m.setdefault(section, {})[key] = value
    save_json(m, FETCH_MANIFEST)


def require_pipeline():
    """Import the published modules from the current folder, or explain."""
    missing = [f for f in ["myc_facilitated_diffusion.py", "closed_form_checks.py", "revision_common.py",
                           "meanfield_and_sparse.py", "multi_locus_methylation_kinetics.py"]
               if not os.path.exists(f)]
    if missing:
        sys.exit("Run this from your meth-data folder (missing here: {}).".format(", ".join(missing)))
    import closed_form_checks as cf      # noqa: E402  (also imports m, rc, msp)
    return cf


def chrom_key(c):
    return CHROM_ORDER.get(c, 999)


def find_first(patterns):
    for p in patterns:
        hits = sorted(glob.glob(p))
        if hits:
            return hits[0]
    return None


# ---------------------------------------------------------------------------
# HTTP / ENCODE
# ---------------------------------------------------------------------------
def http_get(url, timeout=60, accept=None, tries=4):
    last = None
    for attempt in range(tries):
        try:
            hdr = {"User-Agent": UA}
            if accept:
                hdr["Accept"] = accept
            req = urllib.request.Request(url, headers=hdr)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (400, 401, 403, 404):
                raise
            last = e
        except Exception as e:  # network hiccup
            last = e
        time.sleep(2 * (attempt + 1))
    raise last


def get_json(url, timeout=60):
    return json.loads(http_get(url, timeout=timeout, accept="application/json").decode("utf-8"))


def encode_json(path, **params):
    url = path if path.startswith("http") else ENCODE + path
    q = dict(params)
    q.setdefault("format", "json")
    sep = "&" if "?" in url else "?"
    url = url + sep + urllib.parse.urlencode(q, doseq=True)
    return get_json(url)


def encode_search(**params):
    params.setdefault("type", "Experiment")
    params.setdefault("status", "released")
    params.setdefault("limit", "all")
    try:
        return encode_json("/search/", **params).get("@graph", [])
    except urllib.error.HTTPError as e:
        if e.code == 404:          # ENCODE returns 404 for an empty search
            return []
        raise


def experiment(acc):
    return encode_json("/experiments/{}/".format(acc))


def encode_file(acc):
    return encode_json("/files/{}/".format(acc))


def lab_title(obj):
    lab = obj.get("lab")
    if isinstance(lab, dict):
        return lab.get("title") or lab.get("name") or "?"
    return str(lab) if lab else "?"


def md5_of(path, block=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def download(url, out_path, md5=None, expected_size=None, label=None, timeout=120):
    """Streamed download with resume (HTTP Range), optional md5 check.
    Skips if the file exists and (md5 or size) matches."""
    if os.path.exists(out_path):
        if md5 and md5_of(out_path) == md5:
            print("  {} present (md5 OK)".format(out_path))
            return out_path
        if not md5 and (expected_size is None or os.path.getsize(out_path) == expected_size):
            print("  {} present".format(out_path))
            return out_path
        print("  {} present but does not match; re-downloading".format(out_path))
        os.remove(out_path)
    tmp = out_path + ".part"
    have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
    size_txt = "{:.2f} GB".format(expected_size / 1e9) if expected_size else "size unknown"
    print("  downloading {} ({}) -> {}{}".format(label or url, size_txt, out_path,
                                                 "  [resuming at {:.0f} MB]".format(have / 1e6) if have else ""),
          flush=True)
    for attempt in range(5):
        try:
            hdr = {"User-Agent": UA}
            if have:
                hdr["Range"] = "bytes={}-".format(have)
            req = urllib.request.Request(url, headers=hdr)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                code = getattr(r, "status", 200)
                mode = "ab" if (have and code == 206) else "wb"
                if mode == "wb":
                    have = 0
                t0, last = time.time(), time.time()
                with open(tmp, mode) as f:
                    while True:
                        b = r.read(1 << 22)
                        if not b:
                            break
                        f.write(b)
                        have += len(b)
                        if time.time() - last > 30:
                            rate = have / max(1e-9, time.time() - t0) / 1e6
                            print("    {:.0f} MB ({:.1f} MB/s)".format(have / 1e6, rate), flush=True)
                            last = time.time()
            break
        except urllib.error.HTTPError as e:
            if e.code == 416:          # range beyond end: file already complete
                break
            if e.code in (401, 403, 404) or attempt == 4:
                raise
            time.sleep(5 * (attempt + 1))
            have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
        except Exception:
            if attempt == 4:
                raise
            time.sleep(5 * (attempt + 1))
            have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
    if md5:
        got = md5_of(tmp)
        if got != md5:
            os.remove(tmp)
            raise IOError("md5 mismatch for {} ({} vs {}); deleted, re-run to retry".format(out_path, got, md5))
    if expected_size and os.path.getsize(tmp) != expected_size:
        raise IOError("size mismatch for {} ({} vs {} bytes); re-run to resume".format(
            out_path, os.path.getsize(tmp), expected_size))
    os.replace(tmp, out_path)
    print("  done: {} ({:.1f} MB)".format(out_path, os.path.getsize(out_path) / 1e6), flush=True)
    return out_path


def download_encode_file(fobj, out_path):
    url = ENCODE + fobj["href"]
    return download(url, out_path, md5=fobj.get("md5sum"), expected_size=fobj.get("file_size"),
                    label=fobj.get("accession"))


def first_working_url(urls, timeout=30):
    for u in urls:
        try:
            req = urllib.request.Request(u, method="HEAD", headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                size = r.headers.get("Content-Length")
                return u, (int(size) if size and size.isdigit() else None)
        except Exception:
            continue
    return None, None


def list_directory(url, pattern):
    """Return file names in an HTTP directory index that match a regex."""
    try:
        html = http_get(url, timeout=60).decode("utf-8", "replace")
    except Exception:
        return []
    return sorted(set(re.findall(pattern, html)))


# ---------------------------------------------------------------------------
# Statistics (identical definitions to closed_form_checks.py / ctcf_scale_followup.py)
# ---------------------------------------------------------------------------
def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 8:
        return np.nan, np.nan
    r, p = stats.spearmanr(x[ok], y[ok])
    return float(r), float(p)


def _resid(y, zs):
    A = np.column_stack([np.ones(len(y))] + list(zs))
    return y - A @ np.linalg.lstsq(A, y, rcond=None)[0]


def partial_spearman(x, y, zs):
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    rz = [stats.rankdata(z) for z in zs]
    ex, ey = _resid(rx, rz), _resid(ry, rz)
    r = float(np.corrcoef(ex, ey)[0, 1])
    dof = len(x) - 2 - len(zs)
    t = r * np.sqrt(dof / max(1e-12, 1 - r * r))
    return r, float(2 * stats.t.sf(abs(t), dof))


def boot_indices(n, n_boot=N_BOOT, seed=SEED_BOOT):
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def rank_ci(x, y, idx):
    vals = np.array([stats.spearmanr(x[i], y[i])[0] for i in idx])
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(lo), float(hi), vals


def partial_ci(x, y, zs, idx):
    vals = np.array([partial_spearman(x[i], y[i], [z[i] for z in zs])[0] for i in idx])
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(lo), float(hi), vals


def fisher_ci(r, n):
    if not np.isfinite(r) or n < 5:
        return [np.nan, np.nan]
    se = 1.0 / np.sqrt(n - 3)
    z = np.arctanh(np.clip(r, -0.999999, 0.999999))
    return [float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))]


def fmt_r(r, ci=None):
    if r is None or not np.isfinite(r):
        return "   n/a"
    s = "{:+.3f}".format(r)
    if ci is not None and all(np.isfinite(ci)):
        s += " [{:+.3f}, {:+.3f}]".format(ci[0], ci[1])
    return s


def fmt_p(p):
    if p is None or not np.isfinite(p):
        return "n/a"
    return "{:.2g}".format(p)
