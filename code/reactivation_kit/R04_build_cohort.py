#!/usr/bin/env python3
"""
R04_build_cohort.py -- the silent-motif cohort, its outcome after treatment
and the pre-treatment features of models A and B (rules in rk_cohort.py).

Run from meth-data:  python3 reactivation_kit/R04_build_cohort.py [--context K562_5aza]
Outputs: rk_out/<context>/cohort.pkl (+ .csv.gz), R04_cohort.json
The outcome counts printed at the end are the power check: send them to me
before running R05-R08 if fewer than ~100 sites gained.
"""
import argparse
import os

import pandas as pd

import rk_cohort as RC
import rk_common as R


def summarise(coh, att, ctx):
    R.banner("Attrition")
    for k, v in att.items():
        if not k.startswith("_"):
            print("  {:<78} {:>10,}".format(k, v))
    R.banner("Outcome after treatment ({})".format(ctx.get("treatment", "")))
    tab = RC.outcome_table(coh)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(tab.to_string(index=False, float_format=lambda v: "{:.4f}".format(v)))
    g = coh[coh.label == "gained"]
    s = coh[coh.label == "silent"]
    R.banner("Gained vs silent (medians)")
    cols = ["motif_rel", "motif_meth_mean", "avg_meth_100", "avg_meth_1kb", "ctrl_rpm", "access", "gain", "gain_se"]
    med = pd.DataFrame({"gained": g[cols].median(), "silent": s[cols].median()})
    print(med.to_string(float_format=lambda v: "{:.3f}".format(v)))
    n_pos = int((coh.label == "gained").sum())
    R.banner("Power check")
    if n_pos < 100:
        print("  Only {} gained sites: model comparisons will be too noisy. Send me this report.".format(n_pos))
    else:
        print("  {} gained sites against {:,} silent: enough for the A/B/C comparison (prevalence {:.2%}).".format(
            n_pos, int((coh.label == "silent").sum()), n_pos / max(1, n_pos + int((coh.label == "silent").sum()))))
    return tab, med


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--context", default="K562_5aza")
    a = ap.parse_args()
    R.start_report("R04_build_cohort_" + a.context)
    ctx = R.load_context(a.context)
    hits = R.load_pkl(R.need(R.out("motifs", "{}_hits.pkl".format(R.MOTIF_ID)), "run R02_motif_scan.py"))
    R.need(os.path.join(ctx["meth"], "meta.json"), "run R03_meth_extract.py")
    R.banner("Building the cohort for {} ({} untreated, {} treated replicates)".format(
        a.context, len(ctx["ctrl"]), len(ctx["trt"])))
    coh, att = RC.build(ctx, hits)
    tab, med = summarise(coh, att, ctx)
    R.save_pkl(coh, R.out(a.context, "cohort.pkl"))
    keep = [c for c in coh.columns if not c.startswith(("ctrl_rpm500_r", "nseq_", "fmeas_"))]
    R.write_table(coh[keep], R.out(a.context, "cohort.csv.gz"), float_format="%.5g")
    R.save_json({"context": ctx, "attrition": att, "outcomes": tab.to_dict("records"),
                 "medians": med.reset_index().to_dict("records"), "settings": R.settings()},
                R.out(a.context, "R04_cohort.json"))
    print("Saved {} ({:,} sites)".format(R.out(a.context, "cohort.pkl"), len(coh)))


if __name__ == "__main__":
    main()
