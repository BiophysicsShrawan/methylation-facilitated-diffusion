#!/usr/bin/env python3
"""
13_demethylation_test.py -- the causal test. Which methylation, in untreated
K562, predicts where CTCF binding changes after the cells are demethylated:
the motif CpGs or the CpGs within ~100 bp?

Data
  * CTCF ChIP-seq in K562, 3 mock-treated and 2 5-aza-2'-deoxycytidine-treated
    replicates (1 uM daily for 3 days), GEO GSE50610 (Maurano et al. 2015,
    Stamatoyannopoulos lab, the lab of the published K562 CTCF experiment).
    Uniformly processed hg38 peaks (MACS2, q < 1e-5) and RPM coverage bigWigs
    are taken from ChIP-Atlas (Oki et al. 2018; Zou et al. 2024).
  * Baseline methylation: the published K562 WGBS (ENCFF660IHA) and replicate 2.

Design
  Union of peaks of the 5 experiments; summit = maximum of the mean coverage;
  occupancy = mean RPM within the summit +/- 100 bp, averaged over replicates;
  change = log2[(5-aza + 0.1) / (mock + 0.1)]. Classes and the motif scan
  follow the published CTCF analysis (up to 2,000 sites per class, MA0139.1
  within 50 bp of the summit, relative score >= 0.80).
  Agreement = Spearman rho between BASELINE methylation and the change: if
  methylation blocks binding, more baseline methylation should mean more gain
  after demethylation (rho > 0).

Run from meth-data:  python3 strengthening_kit/13_demethylation_test.py
Options: --srx-mock SRX1,SRX2,SRX3 --srx-aza SRX4,SRX5 to give the experiments
by hand if GEO and the ChIP-Atlas list are both unreachable.
"""
import argparse
import io
import os
import re
import zipfile

import numpy as np
import pandas as pd
from scipy import stats

import sk_common as C
import sk_genome as G
import sk_wgbs as W

GSE = "GSE50610"
GEO_SOFT = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={}&targ=gsm&form=text&view=brief"
CA_LISTS = ["https://dbarchive.biosciencedbc.jp/data/chip-atlas/LATEST/chip_atlas_experiment_list.zip",
            "https://chip-atlas.dbcls.jp/data/metadata/experimentList.tab"]
CA_BED = "https://chip-atlas.dbcls.jp/data/hg38/eachData/bed05/{}.05.bed"
CA_BW = "https://chip-atlas.dbcls.jp/data/hg38/eachData/bw/{}.bw"
PC = 0.1                     # pseudocount in RPM (background coverage is ~0.05-0.1 RPM)
FLANK = 100                  # occupancy window around the summit, as in the published analysis
WIDTHS = [25, 50, 100, 250, 500, 1000]
L = 19
N_BOOT = 1000


# ---------------------------------------------------------------------------
# 1. Which experiments?
# ---------------------------------------------------------------------------
def from_geo():
    txt = C.http_get(GEO_SOFT.format(GSE), timeout=120, tries=4).decode("utf-8", "replace")
    out, cur = [], None
    for line in txt.splitlines():
        if line.startswith("^SAMPLE"):
            cur = {"gsm": line.split("=", 1)[1].strip(), "title": "", "srx": None}
            out.append(cur)
        elif cur is None:
            continue
        elif line.startswith("!Sample_title"):
            cur["title"] = line.split("=", 1)[1].strip()
        elif line.startswith("!Sample_relation") and "SRX" in line:
            m = re.search(r"(SRX\d+)", line)
            if m:
                cur["srx"] = m.group(1)
    return out


def from_chip_atlas_list():
    for url in CA_LISTS:
        try:
            raw = C.http_get(url, timeout=300, tries=3)
        except Exception as e:
            print("  {}: {}".format(url, e))
            continue
        if url.endswith(".zip"):
            z = zipfile.ZipFile(io.BytesIO(raw))
            name = next(n for n in z.namelist() if not n.endswith("/"))
            raw = z.read(name)
        out = []
        for line in raw.decode("utf-8", "replace").splitlines():
            if "GSM12246" not in line and GSE not in line:
                continue
            f = line.split("\t")
            if len(f) < 9 or f[1] != "hg38":
                continue
            m = re.search(r"(GSM\d+)", f[8])
            out.append({"gsm": m.group(1) if m else "", "title": f[8], "srx": f[0]})
        if out:
            return out
    return []


def pick(samples):
    """ChIP-seq only: GSE50610 also holds CTCF ChIP-bisulfite libraries (K562-Mock-CTCF-bisulfite_1, ...),
    which ChIP-Atlas does not process as peaks."""
    def ok(s, cond):
        t = s["title"]
        return bool(s["srx"] and re.search(r"K562", t, re.I) and re.search(r"CTCF", t, re.I)
                    and not re.search(r"bisulf|BS-?seq|input|IgG", t, re.I) and re.search(cond, t, re.I))
    return [s for s in samples if ok(s, r"mock")], [s for s in samples if ok(s, r"aza|dac|decitabine")]


def experiments(args):
    if args.srx_mock and args.srx_aza:
        return ([{"gsm": "", "title": "given", "srx": x} for x in args.srx_mock.split(",")],
                [{"gsm": "", "title": "given", "srx": x} for x in args.srx_aza.split(",")])
    for label, fn in (("GEO", from_geo), ("ChIP-Atlas experiment list", from_chip_atlas_list)):
        try:
            samples = fn()
        except Exception as e:
            print("  {} not reachable ({})".format(label, e))
            continue
        mock, aza = pick(samples)
        print("  from {}: {} mock and {} 5-aza K562 CTCF experiments".format(label, len(mock), len(aza)))
        if len(mock) >= 2 and len(aza) >= 2:
            return mock, aza
    raise SystemExit("Could not identify the GSE50610 K562 CTCF experiments. Re-run later, or pass "
                     "--srx-mock and --srx-aza (SRX accessions from the GEO sample pages).")


# ---------------------------------------------------------------------------
# 2. Peaks, summits and occupancy from ChIP-Atlas files
# ---------------------------------------------------------------------------
def read_bed4(path):
    rows = []
    with open(path) as f:
        for line in f:
            if not line.strip() or line.startswith(("track", "browser", "#")):
                continue
            p = line.split("\t")
            rows.append((p[0], int(p[1]), int(p[2])))
    d = pd.DataFrame(rows, columns=["chrom", "start", "end"])
    return d[d.chrom.isin(C.MAIN_CHROMS)]


def union_regions(beds, gap=50):
    allp = pd.concat(beds).sort_values(["chrom", "start"])
    out = []
    for chrom, sub in allp.groupby("chrom", sort=False):
        cs, ce = None, None
        for s, e in zip(sub.start.to_numpy(), sub.end.to_numpy()):
            if cs is None:
                cs, ce = s, e
            elif s <= ce + gap:
                ce = max(ce, e)
            else:
                out.append((chrom, cs, ce))
                cs, ce = s, e
        if cs is not None:
            out.append((chrom, cs, ce))
    return pd.DataFrame(out, columns=["chrom", "start", "end"])


def occupancy(regions, bw_paths):
    import pyBigWig
    bws = [pyBigWig.open(p) for p in bw_paths]
    lens = bws[0].chroms()
    summits, occ = [], [[] for _ in bws]
    for k, r in enumerate(regions.itertuples()):
        n = lens.get(r.chrom)
        if n is None:
            summits.append(-1)
            for o in occ:
                o.append(np.nan)
            continue
        a, b = max(0, r.start - FLANK), min(n, r.end + FLANK)
        prof = []
        for bw in bws:
            try:
                v = np.asarray(bw.values(r.chrom, a, b, numpy=True) if pyBigWig.numpy else bw.values(r.chrom, a, b),
                               float)
            except RuntimeError:
                v = np.zeros(b - a)
            prof.append(np.nan_to_num(v))
        prof = np.array(prof)
        lo, hi = r.start - a, r.end - a
        j = lo + int(np.argmax(prof[:, lo:hi].mean(axis=0)))
        summits.append(a + j)
        w0, w1 = max(0, j - FLANK), min(prof.shape[1], j + FLANK + 1)
        for i in range(len(bws)):
            occ[i].append(float(prof[i, w0:w1].mean()))
        if (k + 1) % 20000 == 0:
            print("    {:,}/{:,} regions".format(k + 1, len(regions)), flush=True)
    for bw in bws:
        bw.close()
    return np.array(summits), np.array(occ)


# ---------------------------------------------------------------------------
# 3. Baseline methylation at each site
# ---------------------------------------------------------------------------
def measures(sites, idx):
    rows = []
    for r in sites.itertuples():
        c, ms = int(r.motif_center), int(r.motif_start)
        rec = {"key": r.key}
        w = W.window(idx, r.chrom, c - max(WIDTHS), c + max(WIDTHS))
        if w is None:
            rows.append(rec)
            continue
        p, f, st = w["pos"], w["frac"], w["strand"]
        mot = (p >= ms - C.MOTIF_PAD) & (p <= ms + L + C.MOTIF_PAD)
        rec["motif"] = float(f[mot].mean()) if mot.any() else np.nan
        for wd in WIDTHS:
            sel = np.abs(p - c) <= wd
            rec["raw{}".format(wd)] = float(f[sel].mean()) if sel.any() else np.nan
        sel = (np.abs(p - c) <= 100) & ~mot
        rec["flank100"] = float(f[sel].mean()) if sel.any() else np.nan
        rec["n100"] = int((np.abs(p - c) <= 100).sum())
        if isinstance(r.motif_strand, str):          # per-position CpG methylation (both strands averaged)
            cg = {}
            for pp, ss, ff in zip(p[mot], st[mot], f[mot]):
                start = pp if ss == 1 else pp - 1
                cg.setdefault(start, []).append(ff)
            for start, vals in cg.items():
                k1 = start - ms + 1 if r.motif_strand == "+" else L - (start + 1 - ms)
                if k1 in (5, 15):
                    rec["k{}".format(k1)] = float(np.mean(vals))
        rows.append(rec)
    return sites.merge(pd.DataFrame(rows), on="key", how="left")


# ---------------------------------------------------------------------------
# 4. Statistics
# ---------------------------------------------------------------------------
def boot(fn, n, seed=C.SEED_BOOT):
    rng = np.random.default_rng(seed)
    v = np.array([fn(rng.integers(0, n, n)) for _ in range(N_BOOT)], float)
    return [float(x) for x in np.nanpercentile(v, [2.5, 97.5])]


def rho(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 30:
        return {"rho": None, "ci": [None, None], "n": int(len(x))}
    return {"rho": float(stats.spearmanr(x, y)[0]), "ci": boot(lambda i: stats.spearmanr(x[i], y[i])[0], len(x)),
            "n": int(len(x))}


def partial(x, y, z):
    x, y, z = (np.asarray(v, float) for v in (x, y, z))
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    x, y, z = x[ok], y[ok], z[ok]
    if len(x) < 30:
        return {"partial": None, "ci": [None, None], "p": None, "n": int(len(x))}
    r, p = C.partial_spearman(x, y, [z])
    return {"partial": float(r), "p": float(p), "n": int(len(x)),
            "ci": boot(lambda i: C.partial_spearman(x[i], y[i], [z[i]])[0], len(x))}


def fr(d, key="rho"):
    return C.fmt_r(d.get(key), d.get("ci")) if d.get(key) is not None else "   n/a"


def analyse(d, d2, res):
    occ = "change"
    cpg = d[d.motif_has_cpg.astype(bool) & d.motif.notna()].copy()
    free = d[d.has_motif.astype(bool) & ~d.motif_has_cpg.astype(bool)].copy()
    out = {"n_motif_cpg": int(len(cpg)), "n_cpg_free": int(len(free))}

    C.banner("Class summary (baseline K562 methylation, median)")
    summ = cpg.groupby("cls").agg(n=("key", "size"), motif=("motif", "median"), raw100=("raw100", "median"),
                                  change=("change", "median"))
    print(summ.to_string(float_format=lambda v: "{:.3f}".format(v)))
    out["class_summary"] = summ.reset_index().to_dict("records")

    C.banner("Motif-CpG sites: baseline methylation vs change after demethylation (n = {})".format(len(cpg)))
    print("  agreement = Spearman rho(baseline methylation, change); > 0 means more methylation, more gain")
    prof = {"motif": rho(cpg.motif, cpg[occ])}
    print("  {:<28} {}".format("motif CpGs (+/-2 bp)", fr(prof["motif"])))
    for wd in WIDTHS:
        prof["raw{}".format(wd)] = rho(cpg["raw{}".format(wd)], cpg[occ])
        print("  {:<28} {}".format("CpG average +/-{} bp".format(wd), fr(prof["raw{}".format(wd)])))
    prof["flank100"] = rho(cpg.flank100, cpg[occ])
    print("  {:<28} {}".format("+/-100 bp, motif removed", fr(prof["flank100"])))
    out["profile_motif_cpg"] = prof
    par = {}
    for name, x, z in (("motif | +/-50", "motif", "raw50"), ("+/-50 | motif", "raw50", "motif"),
                       ("motif | +/-100", "motif", "raw100"), ("+/-100 | motif", "raw100", "motif")):
        par[name] = partial(cpg[x], cpg[occ], cpg[z])
        print("  partial {:<18} {} (p = {})".format(name, fr(par[name], "partial"), C.fmt_p(par[name]["p"])))
    out["partials"] = par
    x1, x2, o = cpg.raw100.to_numpy(), cpg.motif.to_numpy(), cpg[occ].to_numpy()
    ok = np.isfinite(x1) & np.isfinite(x2) & np.isfinite(o)
    dd = stats.spearmanr(x1[ok], o[ok])[0] - stats.spearmanr(x2[ok], o[ok])[0]
    ci = boot(lambda i: stats.spearmanr(x1[ok][i], o[ok][i])[0] - stats.spearmanr(x2[ok][i], o[ok][i])[0], int(ok.sum()))
    out["raw100_minus_motif"] = {"diff": float(dd), "ci": ci}
    print("  agreement(+/-100 bp) - agreement(motif CpGs) = {:+.3f} [{:+.3f}, {:+.3f}]".format(dd, *ci))

    if d2 is not None:
        m = cpg[["key", "motif", "raw100", occ]].merge(d2[["key", "motif", "raw100"]], on="key", suffixes=("", "_r2"))
        m = m.dropna()
        if len(m) >= 30:
            rel = {c: float(stats.spearmanr(m[c], m[c + "_r2"])[0]) for c in ("motif", "raw100")}
            dis = {c: float(stats.spearmanr(m[c], m[occ])[0] / np.sqrt(rel[c])) for c in rel}
            def fn(i):
                v = {}
                for c in ("motif", "raw100"):
                    rr = stats.spearmanr(m[c].to_numpy()[i], m[c + "_r2"].to_numpy()[i])[0]
                    v[c] = stats.spearmanr(m[c].to_numpy()[i], m[occ].to_numpy()[i])[0] / np.sqrt(rr) if rr > 0 else np.nan
                return v["raw100"] - v["motif"]
            ci2 = boot(fn, len(m))
            out["precision"] = {"n": int(len(m)), "reliability": rel, "disattenuated": dis,
                                "diff_disattenuated": {"diff": dis["raw100"] - dis["motif"], "ci": ci2}}
            print("  replicate reliability of baseline methylation: motif {:.3f}, +/-100 bp {:.3f}".format(
                rel["motif"], rel["raw100"]))
            print("  corrected for attenuation: motif {:+.3f}, +/-100 bp {:+.3f}; difference {:+.3f} [{:+.3f}, {:+.3f}]".format(
                dis["motif"], dis["raw100"], dis["raw100"] - dis["motif"], *ci2))

    C.banner("Position-specific motif CpGs (core position 2 = k 5; core position 12 = k 15)")
    pos = {}
    for k in (5, 15):
        col = "k{}".format(k)
        if col not in cpg:
            continue
        g = cpg[cpg[col].notna()]
        pos[col] = {"n": int(len(g)), "rho": rho(g[col], g[occ]), "rho_raw100_same_sites": rho(g.raw100, g[occ]),
                    "partial_given_raw100": partial(g[col], g[occ], g.raw100)}
        print("  k = {:>2}: n = {}; rho {}; +/-100 on the same sites {}; partial | +/-100 {}".format(
            k, len(g), fr(pos[col]["rho"]), fr(pos[col]["rho_raw100_same_sites"]),
            fr(pos[col]["partial_given_raw100"], "partial")))
    out["positions"] = pos

    C.banner("CpG-free motifs (n = {})".format(len(free)))
    pf = {}
    for wd in WIDTHS:
        pf["raw{}".format(wd)] = rho(free["raw{}".format(wd)], free[occ])
        print("  {:<28} {}".format("CpG average +/-{} bp".format(wd), fr(pf["raw{}".format(wd)])))
    out["profile_cpg_free"] = pf
    res["analysis"] = out

    C.banner("Reading")
    a_m, a_r = prof["motif"]["rho"], prof["raw100"]["rho"]
    if a_m is None or a_r is None:
        print("  too few sites")
    elif max(abs(a_m), abs(a_r)) < 0.05:
        print("  Baseline methylation does not predict where CTCF binding changes after demethylation (|rho| < 0.05):\n"
              "  removing methylation did not reactivate binding in proportion to it, consistent with Maurano et al.\n"
              "  and with the cross-cell association being mainly a consequence of binding.")
    else:
        lo, hi = out["raw100_minus_motif"]["ci"]
        if lo > 0:
            print("  The +/-100-bp average predicts the change better than the motif CpGs: regional methylation acts on\n"
                  "  binding, not only as its footprint.")
        elif hi < 0:
            print("  The motif CpGs predict the change better than the +/-100-bp average: the causal effect sits in the\n"
                  "  motif, and the cross-cell +/-100-bp association is then largely a footprint of binding.")
        else:
            print("  Motif CpGs and the +/-100-bp average predict the change about equally (difference CI includes 0).")


def main():
    ap = argparse.ArgumentParser()
    # The five GSE50610 K562 CTCF ChIP-seq experiments of the reported run (GSM1224656-GSM1224660);
    # give --srx-mock "" --srx-aza "" to look them up on GEO instead.
    ap.add_argument("--srx-mock", default="SRX345869,SRX345870,SRX345871")
    ap.add_argument("--srx-aza", default="SRX345872,SRX345873")
    a = ap.parse_args()
    C.start_report("13_demethylation_test")
    res = {}

    C.banner("1. GSE50610 K562 CTCF experiments (mock vs 5-aza-CdR)")
    mock, aza = experiments(a)
    for lab, lst in (("mock", mock), ("5-aza", aza)):
        for s in lst:
            print("  {:<6} {:<12} {:<11} {}".format(lab, s["srx"], s["gsm"], s["title"]))
    res["experiments"] = {"mock": mock, "aza": aza}

    C.banner("2. ChIP-Atlas hg38 peaks (q < 1e-5) and coverage")
    paths = {}
    for s in mock + aza:
        bed = C.data("chipatlas", "{}.05.bed".format(s["srx"]))
        bw = C.data("chipatlas", "{}.bw".format(s["srx"]))
        C.download(CA_BED.format(s["srx"]), bed, label=s["srx"] + " peaks")
        C.download(CA_BW.format(s["srx"]), bw, label=s["srx"] + " bigWig")
        paths[s["srx"]] = (bed, bw)
    beds = [read_bed4(paths[s["srx"]][0]) for s in mock + aza]
    for s, b in zip(mock + aza, beds):
        print("  {}: {:,} peaks".format(s["srx"], len(b)))
    reg = union_regions(beds)
    print("  union: {:,} regions; computing summits and occupancy ...".format(len(reg)))
    summ, occ = occupancy(reg, [paths[s["srx"]][1] for s in mock + aza])
    nm = len(mock)
    u = reg.copy()
    u["summit"] = summ
    u = u[u.summit >= 0].copy()
    occ = occ[:, summ >= 0]
    u["occ_mock"], u["occ_aza"] = occ[:nm].mean(axis=0), occ[nm:].mean(axis=0)
    u["log2_ratio"] = np.log2((u.occ_aza + PC) / (u.occ_mock + PC))
    rep = {}
    if nm >= 2 and occ.shape[0] - nm >= 2:     # replicate agreement of the change
        c1 = np.log2((occ[nm] + PC) / (occ[0] + PC))
        c2 = np.log2((occ[nm + 1] + PC) / (occ[1] + PC))
        rep = {"rho_change_rep1_vs_rep2": float(stats.spearmanr(c1, c2)[0])}
        print("  replicate agreement of the change (aza1/mock1 vs aza2/mock2): rho = {:+.3f}".format(
            rep["rho_change_rep1_vs_rep2"]))
    u["cls"] = np.where(u.log2_ratio >= 1, "aza_up", np.where(u.log2_ratio <= -1, "mock_up",
                        np.where(u.log2_ratio.abs() < 0.3, "shared", "other")))
    print("  classes: {}".format(u.cls.value_counts().to_dict()))
    res["union"] = {"regions": int(len(u)), "classes": u.cls.value_counts().to_dict(), **rep}

    C.banner("3. Motif scan (published rules)")
    pssm = G.load_pssm(C.CTCF_MOTIF)[0]
    seq = G.SeqProvider(quiet=True)
    sc = G.scan_sites(u, pssm, seq, "aza", "mock", label="5-aza")
    sc = sc[sc.has_motif.astype(bool)].copy()
    sc["motif_start"], sc["motif_center"] = sc.motif_start.astype(int), sc.motif_center.astype(int)
    sc["key"] = sc.chrom + ":" + sc.motif_center.astype(str)
    sc = sc.drop_duplicates("key")
    sc["change"] = sc.log2_ratio
    print("  {} motif sites ({} with a motif CpG)".format(len(sc), int(sc.motif_has_cpg.sum())))

    C.banner("4. Baseline K562 methylation around each motif")
    files = W.wgbs_files().get("K562", {})
    iv = W.merge_intervals([(r.chrom, r.motif_center - max(WIDTHS) - 10, r.motif_center + max(WIDTHS) + 10)
                            for r in sc.itertuples()])
    ds = {}
    for rp in ("rep1", "rep2"):
        if rp not in files:
            continue
        outp = C.out("13", "K562_{}_extract.csv.gz".format(rp))
        W.stream_extract(files[rp], iv, outp)
        ds[rp] = measures(sc, W.load_extract(outp))
    d = ds["rep1"]
    d.to_csv(C.out("13", "demethylation_sites.csv"), index=False, float_format="%.6g")
    analyse(d, ds.get("rep2"), res)
    C.save_json(res, C.out("13_demethylation_test.json"))
    print("\nSaved sk_out/13_demethylation_test.json and sk_out/13/demethylation_sites.csv")


if __name__ == "__main__":
    main()
