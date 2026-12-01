#!/usr/bin/env python3
"""
11_collect_results.py -- one compact summary of every step, for pasting back.
Writes sk_out/RESULTS_SUMMARY.txt.
"""
import os
import sys

import numpy as np

import sk_common as C


def j(name):
    return C.load_json(C.out(name), None)


def r3(v):
    if v is None:
        return "n/a"
    if isinstance(v, dict):
        rho = v.get("rho")
        if rho is None or not np.isfinite(rho):
            return "n/a"
        ci = v.get("ci")
        if ci and all(c is not None for c in ci):
            return "{:+.3f} [{:+.2f},{:+.2f}]".format(rho, ci[0], ci[1])
        return "{:+.3f}".format(rho)
    return "{:+.3f}".format(v) if np.isfinite(v) else "n/a"


def head_line(label, h):
    if not h:
        return "  {:<40} n/a".format(label)
    pm = h.get("motif_given_raw50")
    return "  {:<40} n={:<5} motif {:<22} +/-50 {:<22} +/-100 {:<22} motif|+/-50 {}".format(
        label, h.get("n") or 0, r3(h.get("motif")), r3(h.get("raw50")), r3(h.get("raw100")),
        "n/a" if not pm else "{:+.3f} (p={})".format(pm["rho"], C.fmt_p(pm["p"])))


def main():
    lines = []
    P = lines.append
    P("STRENGTHENING KIT -- RESULTS SUMMARY")
    p01 = j("01_provenance.json")
    P("\n[01] Provenance")
    if p01:
        P("  published CTCF pair from one lab: {}".format(p01.get("published_ctcf_same_lab")))
        P("  both WGBS from one lab: {}; same processing: {}".format(p01.get("wgbs_same_lab"), p01.get("wgbs_same_processing")))
        for lab, r in p01.get("files", {}).items():
            P("    {:<32} {} {} | {} | {}{}".format(lab, r["accession"], r["lab"], r["file_type"],
                                                   ",".join(r.get("pipelines_mentioned") or []) or "-",
                                                   "" if "local_md5_matches" not in r else
                                                   (" | md5 OK" if r["local_md5_matches"] else " | MD5 DIFFERS")))
    else:
        P("  not run")
    sc = C.load_json(C.out("scans", "manifest.json"), {}) or {}
    P("\n[03] Scans")
    for name, comp in sc.items():
        dg = comp.get("diagnostics", {})
        P("  {:<28} {} vs {}  labs: {} / {}  scanned {} motif {} motif+CpG {} CpG-free {}".format(
            name, comp["cells"][0], comp["cells"][1], comp["peaks"][0].get("lab", "?"), comp["peaks"][1].get("lab", "?"),
            dg.get("scanned"), dg.get("motif"), dg.get("motif_with_cpg"), dg.get("cpg_free_motif")))
        if comp.get("reproduction", {}).get("available"):
            P("    reproduction of the published scan: {}".format(
                "IDENTICAL" if comp["reproduction"]["identical"] else comp["reproduction"]))
    e04 = j("04_extract.json")
    P("\n[04] Extraction")
    if e04:
        for cell, d in e04.get("cells", {}).items():
            st = d.get("strand_structure", {})
            P("  {:<8} per-strand records: {}  zero-read records: {}  check vs published extract: {}".format(
                cell, st.get("per_strand_records"), d.get("zero_coverage_records"), d.get("check_vs_published_extract")))
    r5 = j("05_ctcf_robustness.json")
    P("\n[05] CTCF robustness")
    if r5:
        a = r5.get("A_reproduction", {})
        P("  A reproduction of Table S17: {}".format(a.get("check")))
        P(head_line("A published sites", a.get("headline")))
        for name, e in (r5.get("B_same_lab_pairs") or {}).items():
            P(head_line("B {} peaks ({})".format(name, " / ".join(e.get("labs", []))), e.get("headline")))
            if e.get("headline_bigwig"):
                P(head_line("B {} bigWig".format(name), e.get("headline_bigwig")))
            uc = e.get("union_classes") or {}
            if uc:
                P("      union classes {}".format(uc))
        for k, e in (r5.get("C_read_depth") or {}).items():
            if k.startswith("reads"):
                P(head_line("C " + k, e.get("headline")))
        if r5.get("C_read_depth"):
            P("      zero-read records in motif windows: {}".format(r5["C_read_depth"].get("zero_read_motif_records")))
        for src, e in (r5.get("D_snps") or {}).items():
            P(head_line("D {} CpGs removed".format(src), e.get("cpg_level")))
            P(head_line("D {} sites removed ({})".format(src, e.get("sites_with_motif_variant")), e.get("site_level")))
        e = r5.get("E_precision") or {}
        if e.get("replicates"):
            t = e["replicates"]["table"]
            P("  E reliability (rep1 vs rep2 differences): " + "; ".join(
                "{} {:.3f}".format(k, v["reliability"]) for k, v in t.items()))
            P("  E disattenuated rho: " + "; ".join("{} {:+.3f}".format(k, v["rho_disattenuated"]) for k, v in t.items()))
            P("  E rep-mean rho: " + "; ".join("{} {:+.3f}".format(k, v["rho_rep_mean"]) for k, v in t.items()))
            dd = e["replicates"]["disattenuated_agreement_raw100_minus_motif"]
            P("  E corrected agreement(+/-100) - agreement(motif) = {:+.3f} [{:+.3f}, {:+.3f}]".format(dd["median"], *dd["ci"]))
        if e.get("replicate2_profile"):
            P(head_line("E replicate 2", e["replicate2_profile"]["headline"]))
        for thr in (10, 20):
            if e.get("motif_cov_ge_{}".format(thr)):
                P(head_line("E motif CpGs >= {} reads".format(thr), e["motif_cov_ge_{}".format(thr)]["headline"]))
        for name, f in (r5.get("F_cpg_free_motifs") or {}).items():
            P("  F {}: CpG-free n={}, motif-CpG n={}".format(name, f["n_free"], f["n_cpg"]))
            for c in ("d_raw50", "d_raw100", "d_occ50"):
                a1, b1 = f["cpg_free"].get(c), f["with_cpg"].get(c)
                dd = f["difference_free_minus_cpg"].get(c)
                P("      {:<9} CpG-free {:<24} with CpG {:<24} diff {}".format(
                    c, r3(a1), r3(b1), "n/a" if not dd else "{:+.3f} [{:+.2f},{:+.2f}]".format(dd["diff"], *dd["ci"])))
        for k, g in (r5.get("G_split_half") or {}).items():
            P("  G {}: chose +/-{} bp; test rho {:+.3f} (motif {:+.3f}, +/-100 {:+.3f})".format(
                k, g["best_half_width"], g["test_rho_best"], g["test_rho_motif"], g["test_rho_raw100"]))
        h = r5.get("H_copy_number")
        if h:
            P("  H copy-number proxy: rho with occupancy {:+.3f}; partials given CN: {}".format(
                h["rho_cn_occupancy"], "; ".join("{} {:+.3f}".format(k, v["partial_given_cn"])
                                                 for k, v in h.items() if isinstance(v, dict))))
        i = r5.get("I_strand_position")
        if i and not i.get("skipped"):
            P("  I positions: " + "; ".join("k{}(H{}) n={} {}".format(p["k"], p["hashimoto_position"], p["n"],
                                                                         r3(p)) for p in i.get("positions", [])))
            if i.get("motif_strand"):
                P("  I motif strand {}; opposite strand {}; partial motif|opp {:+.3f}; opp|motif {:+.3f}".format(
                    r3(i["motif_strand"]), r3(i["opposite_strand"]), i["partial_motif_given_opposite"][0],
                    i["partial_opposite_given_motif"][0]))
            for c, hh in (i.get("hemimethylation") or {}).items():
                P("  I {} |plus-minus| mean {:.3f} vs sampling {:.3f}; >0.3 in {:.1%}".format(
                    c, hh["mean_abs_strand_diff"], hh["mean_expected_from_sampling"], hh["fraction_diff_gt_0.3"]))
        elif i:
            P("  I skipped: {}".format(i.get("strand_structure")))
    else:
        P("  not run")
    r6 = j("06_kinetic_readouts.json")
    P("\n[06] Kinetic readouts")
    if r6:
        st = r6.get("selftest", {})
        P("  self-test: analytic {} ; simulation exact {:.4f} vs sim {:.4f} (z {:+.1f}) {}".format(
            "PASS" if st.get("analytic", {}).get("pass") else "FAIL", st.get("simulation", {}).get("exact", np.nan),
            st.get("simulation", {}).get("simulated", np.nan), st.get("simulation", {}).get("z", np.nan),
            "PASS" if st.get("simulation", {}).get("passed") else "FAIL"))
        res = r6.get("results")
        if res:
            for k, v in res.items():
                if k.startswith("D0_") and k != "D0_dependence":
                    P("  {}: median search K562 {:.3f} s, GM12878 {:.3f} s; median fold diff {:.3f}; rho with dLO {:+.3f}; "
                      "with ChIP {:+.3f}".format(k, v["median_search_K562_s"], v["median_search_GM12878_s"],
                                                 v["median_fold_difference"], v["rho_with_delta_local_occupancy"],
                                                 v["rho_with_chip_occupancy"]))
            P("  D0 dependence: {}".format(res.get("D0_dependence")))
            P("  best scale: search +/-{} bp, local occupancy +/-{} bp; sparse: {}".format(
                res.get("best_scale_search_1e6"), res.get("best_scale_local_occ"), res.get("sparse")))
    else:
        P("  not run")
    r7 = j("07_other_cell_lines.json")
    P("\n[07] Other cell lines")
    if r7:
        for name, e in r7.items():
            if name.startswith("_"):
                continue
            pt = e.get("panel")
            P(head_line("{} vs {} ({})".format(e["cells"][0], e["cells"][1], "same lab" if e["same_lab"] else "mixed labs"),
                        e.get("headline")))
            if pt:
                P("      panel: controls r {:+.3f}; genes r {}; slope p {:.2f}; offset p {:.2f}; mean control dm {:+.3f}".format(
                    pt["controls"]["r"], "{:+.3f}".format(pt["genes"]["r"]) if pt.get("genes") else "n/a",
                    pt["ancova"]["slope_p"], pt["ancova"]["offset_p"], pt["mean_dm_controls"]))
        P("  {}".format(r7.get("_summary")))
    else:
        P("  not run")
    r8 = j("08_nrf1.json")
    P("\n[08] NRF1")
    P(head_line("NRF1 ({})".format(" / ".join(r8.get("labs", []))), r8.get("headline")) if r8 else "  not run")
    r9 = j("09_genome_wide_offset.json")
    P("\n[09] Genome-wide offset")
    if r9:
        P("  bins {}; dm (>=5 reads) mean {:+.3f}, {:.0%} of bins lower in K562".format(
            r9.get("n_bins"), r9["dm_c5"]["mean"], r9["dm_c5"]["fraction_negative"]))
        P("  covariates: " + "; ".join("{} {:+.3f}".format(k, v["rho"]) for k, v in (r9.get("covariates") or {}).items()))
        if r9.get("by_domain"):
            P("  common PMD mean dm {:+.3f} (n={}); common HMD {:+.3f} (n={})".format(
                r9["by_domain"]["common_PMD"]["mean_dm"], r9["by_domain"]["common_PMD"]["n"],
                r9["by_domain"]["common_HMD"]["mean_dm"], r9["by_domain"]["common_HMD"]["n"]))
        if r9.get("rank_regression_r2"):
            P("  rank regression R^2 = {:.2f} ({})".format(r9["rank_regression_r2"]["r2"],
                                                         ", ".join(r9["rank_regression_r2"]["covariates"])))
        if r9.get("panel"):
            P("  panel: {}".format(r9["panel"]))
    else:
        P("  not run")
    r10 = j("10_hct116_discovery.json")
    P("\n[10] HCT116 discovery")
    if r10:
        for gse, g in r10.get("geo", {}).items():
            P("  {}: {} samples, {} series files".format(gse, len(g.get("samples", [])), len(g.get("series_files", []))))
        for assay, lst in r10.get("encode", {}).items():
            P("  ENCODE {}: {}".format(assay, ", ".join("{} ({})".format(e["accession"], e["lab"]) for e in lst) or "none"))
    else:
        P("  not run")
    txt = "\n".join(lines)
    print(txt)
    with open(C.out("RESULTS_SUMMARY.txt"), "w") as f:
        f.write(txt + "\n")
    print("\nWrote sk_out/RESULTS_SUMMARY.txt  -- please send this file (and any step that printed an error).")


if __name__ == "__main__":
    main()
