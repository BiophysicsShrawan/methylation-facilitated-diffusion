#!/usr/bin/env python3
"""
00_check_setup.py -- what is installed, what is on disk, what is reachable.
Run first, from the meth-data folder:
    python3 strengthening_kit/00_check_setup.py
"""
import importlib
import os
import shutil
import sys

import sk_common as C


def main():
    C.start_report("00_check_setup")
    C.banner("Python and packages")
    print("  Python {}".format(sys.version.split()[0]))
    need = {"numpy": True, "pandas": True, "scipy": True, "statsmodels": True, "Bio": True,
            "pyBigWig": False, "numba": False}
    ok = True
    for mod, required in need.items():
        try:
            m = importlib.import_module(mod)
            print("  {:<12} {}".format(mod, getattr(m, "__version__", "ok")))
        except ImportError:
            print("  {:<12} MISSING{}".format(mod, "   <-- required: python3 -m pip install --user {}".format(
                "biopython" if mod == "Bio" else mod) if required else "   (optional{})".format(
                "; needed for the bigWig occupancy check: pip install --user pyBigWig" if mod == "pyBigWig" else "")))
            ok = ok and not required

    C.banner("Published pipeline files (must be in this folder)")
    files = ["myc_facilitated_diffusion.py", "multi_locus_methylation_kinetics.py", "revision_common.py",
             "meanfield_and_sparse.py", "closed_form_checks.py", "genomewide_full_panel_results.csv",
             "ctcf_anchored_scan.csv", "K562_CTCF_chip_peaks.bed.gz", "GM12878_CTCF_chip_peaks.bed.gz"]
    for f in files:
        there = os.path.exists(f)
        ok = ok and there
        print("  {:<40} {}".format(f, "ok" if there else "MISSING"))
    for f in ["ctcf_scale_summary.json", "closed_form_checks_summary.json", "ctcf_seq_cache.json",
              "revision_tss_all_chroms.json", "meanfield_exact.csv"]:
        print("  {:<40} {}".format(f, "ok" if os.path.exists(f) else "not found (optional)"))

    C.banner("WGBS files")
    for cell, info in C.PUBLISHED_WGBS.items():
        for rep in ("rep1", "rep2"):
            p = C.find_first(info[rep][1])
            print("  {:<8} {}  {}".format(cell, rep, p if p else "not found ({} -- 02_fetch_data.py gets it)".format(
                info[rep][0]) if rep == "rep2" else "MISSING ({})".format(info[rep][0])))
            if rep == "rep1" and not p:
                ok = False

    C.banner("Resources")
    free = shutil.disk_usage(".").free / 1e9
    print("  free disk here: {:.0f} GB (the full run downloads about 8-12 GB; see README)".format(free))
    print("  CPU cores: {}   processes the kit will use: {} (set SK_MAX_PROCS to change, max 10)".format(
        os.cpu_count(), C.max_procs()))

    C.banner("Network")
    for name, url in [("ENCODE", C.ENCODE + "/experiments/ENCSR000DWE/?format=json"),
                      ("UCSC download", C.TWOBIT_URLS[0]),
                      ("JASPAR", C.JASPAR_URLS[0].format(C.CTCF_MOTIF)),
                      ("NCBI (GIAB, dbSNP)", C.GIAB_DIRS[0]),
                      ("PMD annotation", C.PMD_URLS[0])]:
        u, _ = C.first_working_url([url], timeout=20)
        if u is None:
            try:
                C.http_get(url, timeout=20)
                u = url
            except Exception:
                u = None
        print("  {:<20} {}".format(name, "reachable" if u else "NOT reachable"))

    print("\nREADY: {}".format("yes" if ok else "NO -- fix the MISSING items above first"))


if __name__ == "__main__":
    main()
