#!/usr/bin/env python3
"""make_supp_tables_v2.py -- Supplementary Tables S11-S14 from the revision
results (run in the folder holding them). Output: supp_tables_v2.tex"""
import json, pandas as pd, numpy as np
from scipy import stats
import statsmodels.formula.api as smf

def pf(p):
    if p == 0: return r"$<10^{-300}$"
    if p >= 1e-3: return "{:.3f}".format(p)
    m, e = "{:.1e}".format(p).split("e"); return r"${}\times10^{{{}}}$".format(m, int(e))

out = []
# ---------- S11 accessibility ----------
a = json.load(open("accessibility_v2_summary.json"))
g = a["genomewide_positive_control"]
t = pd.read_csv("accessibility_v2_tests.csv"); t = t[t.method == "spearman"]
lab = {"all_promoters": "All promoters", "CGI_promoters": "CpG-island promoters", "nonCGI_promoters": "Other promoters"}
L = [r"\begin{table*}[!t]", r"\caption{\textbf{Accessibility: genome-wide positive control and panel tests (ATAC-seq fold change over control).} "
     r"Top: Spearman $\rho$ between promoter (TSS $\pm1$~kb) methylation and $\log_2$ accessibility, within each cell line and for K562-minus-GM12878 differences. "
     r"Bottom: panel tests; Test~1, methylation difference vs accessibility difference (expected negative); Test~2, accessibility difference vs simulated dwell-time difference (model expects positive). "
     r"Methylation in Test~1 is measured in the same window as accessibility. $q$, Benjamini--Hochberg across all 54 panel tests (27 Spearman, 27 Pearson).}",
     r"\label{tab:s11}", r"\centering\small", r"\begin{tabular}{lrrrrr}", r"\toprule",
     r"Promoters & $n$ & K562 $\rho$ & GM12878 $\rho$ & difference $\rho$ & diff.\ $\rho$, $|\Delta m|\geq0.2$ ($n$) \\", r"\midrule"]
for k, v in g.items():
    L.append(r"{} & {:,} & {:+.2f} & {:+.2f} & {:+.2f} & {:+.2f} ({:,}) \\".format(lab[k], v["n"], v["within_K562"][0], v["within_GM12878"][0],
             v["between_delta"][0], v["between_delta_absdmeth_ge_0.2"][0], v["between_delta_absdmeth_ge_0.2"][2]))
L += [r"\midrule", r"Panel subset, window & test & $n$ & $\rho$ & $p$ & $q$ \\", r"\midrule"]
wl = {"W10k": "10 kb", "C1k": r"centre $\pm$1 kb", "TSS1k": r"TSS $\pm$1 kb"}
sl = {"all184": "184 loci", "original53": "53 loci", "promoter+gene": "promoter + gene"}
for _, r in t.iterrows():
    if r.test.startswith("T1") and r.meth_measure == "meth_diff_dense10k":
        continue
    L.append(r"{}, {} & {} & {} & {:+.2f} & {} & {} \\".format(sl[r.subset], wl[r.window], "Test 1" if r.test.startswith("T1") else "Test 2",
             int(r.n), r.r, pf(r.p), pf(r.bh_q)))
L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
out.append("\n".join(L))

# ---------- S12 landscapes (rows = measures, columns = landscapes) ----------
col = {}
for land in ["interp", "sparse"]:
    s_ = pd.read_csv("perworker_{}_locus_summary.csv".format(land)); s_["g"] = (s_.tier == "gene").astype(int)
    js = json.load(open("perworker_{}_summary.json".format(land)))
    ex = (s_.ci95_lo > 0) | (s_.ci95_hi < 0)
    fa = smf.ols("dwell_diff~meth_diff+g", s_).fit(); fi = smf.ols("dwell_diff~meth_diff*g", s_).fit()
    c_ = s_[s_.g == 0]
    col[land] = [
        "{:.3f}".format(s_.dwell_diff.abs().median()),
        "{:.3f}".format(((s_.ci95_hi - s_.ci95_lo) / 2).median()),
        "{}/184".format(int(ex.sum())),
        "{:+.3f} [{:+.3f}, {:+.3f}]".format(js["controls"]["r"], *js["controls"]["ci95"]),
        "{:+.2f} [{:+.2f}, {:+.2f}]".format(js["genes"]["r"], *js["genes"]["ci95"]),
        "{:.0f}\\%".format(100 * (np.sign(c_.dwell_diff) == -np.sign(c_.meth_diff)).mean()),
        "{:+.4f} ({:.2f})".format(fa.params.g, fa.pvalues.g),
        "{:.2f}".format(fi.pvalues["meth_diff:g"])]
names = [r"Median $|\Delta\tau|$ (s)", "Median 95\\% CI half-width (s)", "Loci with CI excluding 0",
         "Controls: $r$ [95\\% CI]", "Genes: $r$ [95\\% CI]", "Direction matched (controls)",
         "Gene offset, s ($p$)", "Gene slope difference, $p$"]
L = [r"\begin{table*}[!t]", r"\caption{\textbf{Interpolated versus sparse methylation landscape, all 184 loci (identical seeds and parameters).} "
     r"$\Delta\tau$: K562-minus-GM12878 dwell-time difference, with Welch--Satterthwaite 95\% CIs from 14 trajectories per cell line. "
     r"Correlations are with each landscape's own window-mean methylation difference. Offset and slope: gene-versus-control analysis of covariance.}",
     r"\label{tab:s12}", r"\centering\small", r"\begin{tabular}{lrr}", r"\toprule",
     r"Measure & Interpolated (main) & Sparse (CpG only) \\", r"\midrule"]
for i, nm in enumerate(names):
    L.append(r"{} & {} & {} \\".format(nm, col["interp"][i], col["sparse"][i]))
L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
out.append("\n".join(L))

# ---------- S13 replicates ----------
f = json.load(open("followup_summary.json"))["B_replicates"]
L = [r"\begin{table*}[!t]", r"\caption{\textbf{Robustness to WGBS biological replicates.} For each K562--GM12878 replicate pairing, the closed-form dwell-time difference $\Delta\tau_{\mathrm{eq}}$ "
     r"was recomputed at all 184 loci from that pairing's methylation, and the gene-versus-control analysis of covariance repeated. "
     r"Replicate~1 files are those of the main analysis.}", r"\label{tab:s13}", r"\centering\small", r"\begin{tabular}{lrrrr}", r"\toprule",
     r"Pairing (K562, GM12878) & $r(\Delta\tau_{\mathrm{eq}},\Delta m)$ & slope $p$ & offset (s) & offset $p$ \\", r"\midrule"]
for r in f["per_pairing"]:
    k = r["pairing"].replace("dtau_", "").split("__")
    L.append(r"{}, {} & {:+.3f} & {:.2f} & {:+.4f} & {:.2f} \\".format(k[0].replace("K562_rep", "rep "), k[1].replace("GM12878_rep", "rep "),
             r["r_with_pairing_meth_diff"], r["ancova_slope_p"], r["ancova_offset_s"], r["ancova_offset_p"]))
L += [r"\midrule", r"\multicolumn{5}{l}{Median per-locus SD across pairings " + "{:.3f}".format(f["median_sd_dtau_across_pairings_s"]) +
      r"~s; simulation SE " + "{:.3f}".format(f["median_sim_se_s"]) + r"~s; sign consistent at " + "{:.1f}".format(100 * f["fraction_sign_consistent"]) + r"\% of loci.} \\",
      r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
out.append("\n".join(L))

# ---------- S14 CTCF ----------
cs = json.load(open("ctcf_anchored_summary.json"))
sc = pd.read_csv("ctcf_anchored_scan.csv")
mc = sc[sc.motif_has_cpg & sc.motif_meth_K562.notna() & sc.motif_meth_GM12878.notna()]
sel = pd.concat([mc[mc.cls == k].sample(n=n, random_state=20261103) for k, n in [("K562_up", 30), ("GM12878_up", 30), ("shared", 20)]])
want = {"{}:{}".format(r.chrom, int(r.motif_center)) for r in sel.itertuples()}
c = pd.read_csv("ctcf_anchored_sim.csv"); c = c[c.site.isin(want)]
def part(x, y, z):
    r = c[[x, y, z]].rank(); rx = smf.ols(f"{x}~{z}", r).fit().resid; ry = smf.ols(f"{y}~{z}", r).fit().resid; return stats.pearsonr(rx, ry)
rng = np.random.default_rng(1)
def boot(x, y):
    v = c[[x, y]].values; return np.percentile([stats.spearmanr(*v[rng.integers(0, len(v), len(v))].T)[0] for _ in range(5000)], [2.5, 97.5])
L = [r"\begin{table*}[!t]", r"\caption{\textbf{Model test at CTCF binding sites.} Spearman correlations. Occupancy: $\log_2$[(K562+1)/(GM12878+1)] ChIP-seq signalValue. "
     r"Motif methylation: K562 minus GM12878, CpGs in the best MA0139.1 hit $\pm2$~bp. Local occupancy: simulated fraction of time bound within 50~bp of the motif centre, K562 minus GM12878. "
     r"Simulated set: 30 K562-higher, 30 GM12878-higher and 20 shared sites; 95\% CIs from 5,000 bootstrap resamples.}", r"\label{tab:s14}", r"\centering\small",
     r"\begin{tabular}{lrrl}", r"\toprule", r"Comparison & $n$ & $\rho$ & $p$ [95\% CI] \\", r"\midrule",
     r"Motif methylation vs occupancy, all scanned sites (positive control) & {:,} & {:+.2f} & {} \\".format(cs["positive_control_all"]["n"], cs["positive_control_all"]["rho"], pf(cs["positive_control_all"]["p"])),
     r"\quad same, $|\Delta m|\geq0.2$ & {} & {:+.2f} & {} \\".format(cs["positive_control_absdmeth_ge_0.2"]["n"], cs["positive_control_absdmeth_ge_0.2"]["rho"], pf(cs["positive_control_absdmeth_ge_0.2"]["p"]))]
for lab_, x, y in [("Motif methylation vs occupancy, simulated set", "motif_meth_diff", "log2_ratio"),
                   ("Local occupancy vs motif methylation (model check)", "local_occ_diff", "motif_meth_diff"),
                   ("Local occupancy vs ChIP-seq occupancy", "local_occ_diff", "log2_ratio"),
                   ("Window dwell time vs ChIP-seq occupancy", "dwell_diff", "log2_ratio")]:
    r, p = stats.spearmanr(c[x], c[y]); lo, hi = boot(x, y)
    L.append(r"{} & {} & {:+.2f} & {} [{:+.2f}, {:+.2f}] \\".format(lab_, len(c), r, pf(p), lo, hi))
r, p = part("local_occ_diff", "log2_ratio", "motif_meth_diff")
L.append(r"Local occupancy vs occupancy, motif methylation partialled out & {} & {:+.2f} & {} \\".format(len(c), r, pf(p)))
L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
out.append("\n".join(L))

open("supp_tables_v2.tex", "w").write("% generated by make_supp_tables_v2.py\n\n" + "\n".join(out))
print("Saved supp_tables_v2.tex")
