#!/usr/bin/env python3
"""
Benjamini-Hochberg FDR across the 28 exploratory external-validation correlations
(12 accessibility + 16 CTCF), reproducing Supplementary Table S6 from the exact,
unrounded p-values in the two summary files.

Usage:  python bh_fdr.py [accessibility_validation_summary.json] [ctcf_validation_summary.json]
"""
import json
import sys
import numpy as np

acc_path = sys.argv[1] if len(sys.argv) > 1 else "accessibility_validation_summary.json"
ctcf_path = sys.argv[2] if len(sys.argv) > 2 else "ctcf_validation_summary.json"
acc, ctcf = json.load(open(acc_path)), json.load(open(ctcf_path))

rows = []
for key, val in acc.items():                       # e.g. test1_rank_normalized_informative_subset
    if isinstance(val, dict) and "pearson_p" in val:
        rows.append(("Accessibility", key, val["pearson_r"], val["pearson_p"]))
for test in ("test1_raw", "test1_rank_normalized", "test2_raw", "test2_rank_normalized"):
    for subset in ("full_panel", "informative_subset", "promoter_restricted", "motif_restricted"):
        v = ctcf[test][subset]
        rows.append(("CTCF", f"{test}_{subset}", v["pearson_r"], v["pearson_p"]))

p = np.array([r[3] for r in rows]); m = len(p)
order = np.argsort(p)
q = np.empty(m); running = 1.0
for rank, i in zip(range(m, 0, -1), order[::-1]):  # step-up from the largest p
    running = min(running, p[i] * m / rank)
    q[i] = running

print(f"{m} tests, Benjamini-Hochberg")
print(f"{'validation':14s} {'test / subset':52s} {'r':>7s} {'p':>9s} {'BH q':>7s}")
for (val, name, r, pv), qq in zip(rows, q):
    print(f"{val:14s} {name:52s} {r:+7.2f} {pv:9.4f} {qq:7.3f}{'  *' if qq < 0.05 else ''}")
print("survive q < 0.05:", [f"{v} {n}" for (v, n, _, _), qq in zip(rows, q) if qq < 0.05])
