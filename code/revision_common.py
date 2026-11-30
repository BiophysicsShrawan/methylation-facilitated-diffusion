#!/usr/bin/env python3
"""
revision_common.py -- shared helpers for the revision scripts.

Put this file (and the other revision_*.py / *_v2.py scripts) in the SAME
folder as myc_facilitated_diffusion.py, multi_locus_methylation_kinetics.py,
locus_cache/ and genomewide_locus_cache/. Nothing here re-downloads WGBS:
it reads the per-chromosome CpG caches the pipeline already built.
"""
import os
import json
import time
import hashlib
import urllib.request
import urllib.parse

import numpy as np
import pandas as pd

import myc_facilitated_diffusion as m
import multi_locus_methylation_kinetics as mlk   # applies the GM12878 CpG-file override

CACHE_DIRS = ["locus_cache", "genomewide_locus_cache"]
K562_FILE = m.K562_FILE              # ENCFF660IHA.bed.gz
GM12878_FILE = m.GM12878_FILE        # GM12878_wgbs_methylation.bed.gz (ENCFF570TIL)
CELL_FILES = {"K562": K562_FILE, "GM12878": GM12878_FILE}
PANEL_CSV = "genomewide_full_panel_results.csv"
MAIN_CHROMS = ["chr{}".format(i) for i in range(1, 23)] + ["chrX"]
ENCODE = "https://www.encodeproject.org"

# GRCh38 primary-assembly chromosome lengths (UCSC hg38 chromInfo)
HG38_LENGTHS = {
    "chr1": 248956422, "chr2": 242193529, "chr3": 198295559, "chr4": 190214555,
    "chr5": 181538259, "chr6": 170805979, "chr7": 159345973, "chr8": 145138636,
    "chr9": 138394717, "chr10": 133797422, "chr11": 135086622, "chr12": 133275309,
    "chr13": 114364328, "chr14": 107043718, "chr15": 101991189, "chr16": 90338345,
    "chr17": 83257441, "chr18": 80373285, "chr19": 58617616, "chr20": 64444167,
    "chr21": 46709983, "chr22": 50818468, "chrX": 156040895,
}


# ---------------------------------------------------------------------------
# WGBS caches
# ---------------------------------------------------------------------------
def find_cache(file_path, chrom, extra_dirs=()):
    base = os.path.splitext(os.path.basename(file_path))[0].replace(".bed", "")
    for d in list(extra_dirs) + CACHE_DIRS:
        p = os.path.join(d, "{}__{}.csv".format(base, chrom))
        if os.path.exists(p):
            return p
    return None


_CPG_MEMO = {}


def load_cpg(file_path, chrom, extra_dirs=()):
    """Returns (positions int64 sorted, methylation fraction float64) for one
    chromosome, from the existing cache. Memoised."""
    key = (file_path, chrom, tuple(extra_dirs))
    if key in _CPG_MEMO:
        return _CPG_MEMO[key]
    p = find_cache(file_path, chrom, extra_dirs)
    if p is None:
        raise FileNotFoundError("No CpG cache for {} {} in {}".format(
            file_path, chrom, list(extra_dirs) + CACHE_DIRS))
    df = pd.read_csv(p, usecols=["pos", "meth_percent"])
    df["meth_percent"] = pd.to_numeric(df["meth_percent"], errors="coerce")
    df = df.dropna().drop_duplicates("pos").sort_values("pos")
    out = (df["pos"].to_numpy(np.int64), df["meth_percent"].to_numpy(float) / 100.0)
    _CPG_MEMO[key] = out
    return out


def cpg_in_window(file_path, chrom, start, end, extra_dirs=()):
    pos, meth = load_cpg(file_path, chrom, extra_dirs)
    i0, i1 = np.searchsorted(pos, start), np.searchsorted(pos, end, side="right")
    return pos[i0:i1], meth[i0:i1]


def raw_df(file_path, chrom, start, end, extra_dirs=()):
    """Same shape as mlk.extract_from_chromosome_cache() output, but searches
    both cache folders (original 6 chromosomes + genome-wide extension)."""
    pos, meth = cpg_in_window(file_path, chrom, start, end, extra_dirs)
    if len(pos) == 0:
        raise ValueError("No CpGs in {}:{}-{}".format(chrom, start, end))
    return pd.DataFrame({"chrom": chrom, "pos": pos, "meth_fraction": meth})


def load_panel(path=PANEL_CSV):
    d = pd.read_csv(path)
    d["is_gene"] = (d["tier"] == "gene").astype(int)
    return d


# ---------------------------------------------------------------------------
# UCSC helpers (chunked, cached)
# ---------------------------------------------------------------------------
def _get_json(url, timeout=60):
    req = urllib.request.Request(url, headers={"Accept": "application/json",
                                               "User-Agent": "methylation-fd-revision/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def ucsc_track_chunked(track, chrom, genome="hg38", chunk=5_000_000):
    """Fetch every record of a UCSC track on one chromosome in 5-Mb chunks
    (whole-chromosome requests can silently return nothing on large
    chromosomes -- the same failure generate_genomewide_control_panel.py
    patched around)."""
    length = HG38_LENGTHS[chrom]
    recs = []
    for s in range(0, length, chunk):
        e = min(length, s + chunk)
        url = ("https://api.genome.ucsc.edu/getData/track?genome={};track={};"
               "chrom={};start={};end={}").format(genome, track, chrom, s, e)
        for attempt in range(3):
            try:
                data = _get_json(url)
                break
            except Exception as ex:  # transient UCSC errors
                if attempt == 2:
                    raise
                time.sleep(3)
        for v in data.values():
            if isinstance(v, list):
                recs.extend(v)
                break
            if isinstance(v, dict) and chrom in v and isinstance(v[chrom], list):
                recs.extend(v[chrom])
                break
    return recs


def all_tss(chroms=MAIN_CHROMS, cache="revision_tss_all_chroms.json"):
    """RefSeq-curated TSS (strand-aware), all main chromosomes, cached."""
    if os.path.exists(cache):
        with open(cache) as f:
            got = json.load(f)
        if all(c in got for c in chroms):
            return {c: got[c] for c in chroms}
    out = {}
    for c in chroms:
        recs = ucsc_track_chunked("ncbiRefSeqCurated", c)
        tss = set()
        for r in recs:
            try:
                tss.add(int(r["txStart"]) if r.get("strand") == "+" else int(r["txEnd"]))
            except (KeyError, TypeError, ValueError):
                pass
        out[c] = sorted(tss)
        print("  TSS {}: {}".format(c, len(out[c])))
    with open(cache, "w") as f:
        json.dump(out, f)
    return out


def cpg_islands(chroms=MAIN_CHROMS, cache="revision_cpg_islands.json"):
    """UCSC cpgIslandExt intervals, cached. Returns {chrom: [[start,end],...]}"""
    if os.path.exists(cache):
        with open(cache) as f:
            got = json.load(f)
        if all(c in got for c in chroms):
            return {c: got[c] for c in chroms}
    out = {}
    for c in chroms:
        recs = ucsc_track_chunked("cpgIslandExt", c)
        out[c] = sorted({(int(r["chromStart"]), int(r["chromEnd"])) for r in recs
                         if "chromStart" in r})
        print("  CGI {}: {}".format(c, len(out[c])))
    with open(cache, "w") as f:
        json.dump(out, f)
    return out


def in_intervals(points, intervals):
    """Boolean array: is each point inside any [start, end) interval."""
    if len(intervals) == 0:
        return np.zeros(len(points), bool)
    iv = np.asarray(intervals, dtype=np.int64)
    starts, ends = iv[:, 0], iv[:, 1]
    idx = np.searchsorted(starts, points, side="right") - 1
    ok = idx >= 0
    res = np.zeros(len(points), bool)
    res[ok] = np.asarray(points)[ok] < ends[idx[ok]]
    return res


# ---------------------------------------------------------------------------
# ENCODE helpers
# ---------------------------------------------------------------------------
def encode_json(path):
    url = path if path.startswith("http") else ENCODE + path
    if "format=json" not in url:
        url += ("&" if "?" in url else "?") + "format=json"
    return _get_json(url)


def experiment_of_file(file_accession):
    return encode_json("/files/{}/".format(file_accession))["dataset"].strip("/").split("/")[-1]


def experiment_files(exp_accession):
    return encode_json("/experiments/{}/".format(exp_accession)).get("files", [])


def md5_of(path, block=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def download_encode_file(fobj, out_path):
    """Download an ENCODE file record (dict with href, md5sum, file_size),
    verify md5. Skips if the file already exists with the right md5."""
    if os.path.exists(out_path) and md5_of(out_path) == fobj.get("md5sum"):
        print("  {} present, md5 OK".format(out_path))
        return out_path
    url = ENCODE + fobj["href"]
    size_gb = (fobj.get("file_size") or 0) / 1e9
    print("  downloading {} ({:.2f} GB) -> {}".format(fobj["accession"], size_gb, out_path))
    tmp = out_path + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "methylation-fd-revision/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            b = r.read(1 << 22)
            if not b:
                break
            f.write(b)
    got = md5_of(tmp)
    if fobj.get("md5sum") and got != fobj["md5sum"]:
        raise IOError("md5 mismatch for {}: {} vs {}".format(out_path, got, fobj["md5sum"]))
    os.replace(tmp, out_path)
    print("  md5 OK ({})".format(got))
    return out_path


def bh(pvals):
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank, i in reversed(list(enumerate(order, start=1))):
        prev = min(prev, p[i] * n / rank)
        q[i] = prev
    return q


# ---------------------------------------------------------------------------
# Ensemble runner with a CPU cap
# ---------------------------------------------------------------------------
def max_procs():
    """Process cap for simulations: env REVISION_MAX_PROCS, default 10."""
    try:
        return max(1, int(os.environ.get("REVISION_MAX_PROCS", "10")))
    except ValueError:
        return 10


def run_ensemble(landscape_df, base_seed, steps=None, dt=None, d3d=None,
                 k_off0=None, k_on=None, num_workers=None):
    """Identical to m.run_ensemble_parallel (same 14 SeedSequence-spawned
    seeds, same task order, same numerics), but runs the 14 trajectories on at
    most max_procs() processes instead of 14. pool.map returns results in task
    order, so the output is bit-identical to the original function."""
    import multiprocessing as mp
    steps = m.STEPS if steps is None else steps
    dt = m.DT_S if dt is None else dt
    d3d = m.D3D_BP2_PER_S if d3d is None else d3d
    k_off0 = m.K_OFF_0_PER_S if k_off0 is None else k_off0
    k_on = m.K_ON_PER_S if k_on is None else k_on
    num_workers = m.NUM_WORKERS if num_workers is None else num_workers
    x_min, x_max, U_fine, D_fine, gradU_fine, gradD_fine = m.precompute_grids(landscape_df)
    ss = np.random.SeedSequence(base_seed)
    seeds = [int(cs.generate_state(1)[0]) for cs in ss.spawn(num_workers)]
    tasks = [(w, seeds[w], x_min, x_max, U_fine, D_fine, gradU_fine, gradD_fine,
              steps, dt, d3d, k_off0, k_on) for w in range(num_workers)]
    with mp.Pool(processes=min(num_workers, max_procs())) as pool:
        return pool.map(m.simulate_worker, tasks)
