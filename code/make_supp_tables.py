#!/usr/bin/env python3
"""
make_supp_tables.py -- writes LaTeX for the supplementary tables the main
text cites but the supplement lacks (S8, S9), plus the new gene-vs-control
ANCOVA table (S10). Reads only existing result files.

Inputs: genomewide_correlation_summary.json, multi_locus_mannwhitney_robustness.csv,
        revision_stats_summary.json (from revision_stats.py)
Output: supp_tables_new.tex  (paste into supplementary_nargab.tex, section S3)
"""
import json
import pandas as pd


def fmt_p(p):
    return "{:.4f}".format(p) if p >= 1e-4 else "{:.1e}".format(p)


def table_s8():
    g = json.load(open("genomewide_correlation_summary.json"))
    rows = g["residual_outlier_test_vs_full_baseline"]
    out = [r"\begin{table*}[!t]",
           r"\caption{\textbf{Residual-outlier test against the 178-locus, 23-chromosome control baseline.} "
           r"Same test as Table~S1, with the baseline fitted on all 178 control loci. Bonferroni threshold "
           r"$\alpha=0.05/6\approx0.0083$. No gene-panel locus is a Bonferroni outlier; \textit{ACTB} is "
           r"nominally significant ($p=0.047$), which is expected for one of six tests by chance "
           r"(probability $1-0.95^6\approx0.26$ that at least one of six nulls falls below $p=0.05$).}",
           r"\label{tab:s8}", r"\centering", r"\begin{tabular}{lrrrrrr}", r"\toprule",
           r"Gene & meth.\ diff. & dwell diff.\ (s) & predicted (s) & residual (s) & $t$ & $p$ \\",
           r"\midrule"]
    for r in rows:
        out.append(r"\textit{{{}}} & {:+.3f} & {:+.3f} & {:+.3f} & {:+.3f} & {:+.2f} & {} \\".format(
            r["locus"], r["meth_diff"], r["dwell_diff_actual"],
            r["dwell_diff_predicted_from_random_baseline"], r["residual"], r["t_stat"], fmt_p(r["p_value"])))
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    return "\n".join(out)


def table_s9():
    d = pd.read_csv("multi_locus_mannwhitney_robustness.csv")
    n, agree = len(d), int(d.tests_agree_on_significance.sum())
    dis = d[~d.tests_agree_on_significance]
    dis_txt = "; ".join(r"{} (Welch {:.3f}, M--W {:.3f})".format(
        str(r.locus).replace("_", r"\_"), r.welch_t_p, r.mannwhitney_p) for _, r in dis.iterrows())
    out = [r"\begin{table*}[!t]",
           r"\caption{\textbf{Welch's $t$-test versus Mann--Whitney $U$ test on simulated dwell time, "
           r"all " + str(n) + r" loci.} Both tests compare the 14 per-trajectory dwell times of K562 and "
           r"GM12878 at each locus. The two tests agree on significance at $\alpha=0.05$ at " + str(agree) +
           r" of " + str(n) + r" loci. Disagreements (marked $\dagger$): " + dis_txt + r". Neither test changes any conclusion in the main text, "
           r"which rests on effect sizes and the panel-level correlation rather than locus-level significance calls.}",
           r"\label{tab:s9}", r"\centering\footnotesize", r"\begin{tabular}{lrrrrc}",
           r"\toprule",
           r"Locus & meth.\ diff. & dwell diff.\ (s) & Welch $p$ & M--W $p$ & agree \\",
           r"\midrule"]
    for _, r in d.iterrows():
        name = str(r.locus).replace("_", r"\_")
        out.append(r"{} & {:+.3f} & {:+.3f} & {} & {} & {} \\".format(
            name, r.meth_diff_k562_minus_gm, r.dwell_diff_k562_minus_gm, fmt_p(r.welch_t_p),
            fmt_p(r.mannwhitney_p), "yes" if r.tests_agree_on_significance else r"no$^\dagger$"))
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    return "\n".join(out)


def table_s10():
    s = json.load(open("revision_stats_summary.json"))
    out = [r"\begin{table*}[!t]",
           r"\caption{\textbf{Formal gene-versus-control test (ANCOVA).} Simulated dwell-time difference "
           r"regressed on methylation difference, panel membership (gene vs.\ control) and their "
           r"interaction. The interaction tests whether genes follow a different slope; the additive "
           r"model's panel term tests a constant offset. With six genes and 178 controls the design detects, with 80\% "
           r"power at $\alpha=0.05$, an offset of at least " +
           "{:.3f}".format(s["min_detectable_effect"]["mde_intercept_shift_s"]) + r"~s or a " +
           "{:.2f}".format(s["min_detectable_effect"]["mde_slope_multiplier"]) + r"-fold change in slope (simulation from the "
           r"fitted control model, 400 replicates per grid point; median $|$control dwell-time difference$|$ " +
           "{:.3f}".format(s["min_detectable_effect"]["median_abs_dwell_diff_controls_s"]) + r"~s).}",
           r"\label{tab:s10}", r"\centering", r"\begin{tabular}{lrrr}", r"\toprule",
           r"Panel & slope difference [95\% CI] ($p$) & offset, s [95\% CI] ($p$) & residual SD (s) \\",
           r"\midrule"]
    for a in s["ancova"]:
        out.append(r"{} & {:+.3f} [{:+.3f}, {:+.3f}] ({:.2f}) & {:+.4f} [{:+.4f}, {:+.4f}] ({:.2f}) & {:.4f} \\".format(
            a["panel"], a["slope_diff_gene_minus_control"], *a["slope_diff_ci95"], a["slope_diff_p"],
            a["intercept_shift_s"], *a["intercept_shift_ci95_s"], a["intercept_shift_p"], a["residual_sd_s"]))
    m = s["min_detectable_effect"]
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    return "\n".join(out)


if __name__ == "__main__":
    tex = "% ---- generated by make_supp_tables.py ----\n\n" + table_s8() + "\n" + table_s9() + "\n" + table_s10()
    open("supp_tables_new.tex", "w").write(tex)
    print("Saved supp_tables_new.tex")
