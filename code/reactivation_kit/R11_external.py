#!/usr/bin/env python3
"""
R11_external.py -- the external test: frozen K562 models applied to HCT116.

For every contrast in rk_out/hct116_config.json (use = true):
  * the same cohort rules as K562 (silent in the untreated HCT116 replicates of that study and in every other
    untreated HCT116 CTCF data set), outcome from the treated replicates;
  * pre-treatment features only: untreated HCT116 WGBS, untreated CTCF signal of the study, HCT116 accessibility;
  * the frozen models and the frozen demethylation scenario (nothing is refitted or re-tuned);
  * three readouts: (1) all sites; (2) sites whose coordinates were never in the K562 training set;
    (3) chromosome-held-out: each site predicted by the K562 fold model that never saw its chromosome.

Run from meth-data:  python3 reactivation_kit/R11_external.py [--only CONTRAST]
"""
import argparse
import os

import numpy as np
import pandas as pd

import rk_cohort as RC
import rk_common as R
import rk_models as RMd
import rk_score as RK
import rk_stats as RS
import sk_common as C

CA = "https://chip-atlas.dbcls.jp/data/hg38/eachData/"
PAIRS = [("B", "A"), ("C", "B"), ("C", "A"), ("Cocc", "B"), ("L1 rule", "A"), ("tree rule", "A"), ("C", "L1 rule")]


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def dl(url, path, label, **kw):
    """C.download with retries: a timed-out handshake or dropped connection is retried (30, 60, 90 ... s;
    RK_DL_TRIES and RK_DL_WAIT change the number of tries and the first wait)."""
    import time
    tries, wait = int(os.environ.get("RK_DL_TRIES", 6)), float(os.environ.get("RK_DL_WAIT", 30))
    for i in range(tries):
        try:
            return C.download(url, path, label=label, **kw)
        except Exception as e:
            if i == tries - 1 or "404" in str(e):
                raise
            print("  {} failed ({}); retry {} of {} in {:.0f} s".format(label, e, i + 1, tries - 1, wait * (i + 1)),
                  flush=True)
            time.sleep(wait * (i + 1))


def unique_entries(lst):
    seen, out = set(), []
    for e in lst:
        k = e.get("srx") or e.get("path") or e.get("accession")
        if k not in seen:
            seen.add(k)
            out.append(e)
    return out


def fetch_chip(e):
    if "path" in e:
        return {"id": os.path.basename(e["path"]), "bed": e["path"], "bw": e.get("bw", e["path"])}
    srx = e["srx"]
    bed, bw = C.data("chipatlas", srx + ".05.bed"), C.data("chipatlas", srx + ".bw")
    dl(CA + "bed05/{}.05.bed".format(srx), bed, srx + " peaks")
    dl(CA + "bw/{}.bw".format(srx), bw, srx + " bigWig")
    return {"id": srx, "bed": bed, "bw": bw, "title": e.get("title", "")}


def fetch_encode(e):
    ext = ".bigWig" if e.get("file_format") == "bigWig" else ".bed.gz"
    p = C.data("encode", e["accession"] + ext)
    dl(C.ENCODE + e["href"], p, e["accession"], md5=e.get("md5"), expected_size=e.get("size"))
    return p


def fetch_track(e):
    """Accessibility or peak entry -> local path (bigWig for accessibility, BED for peaks)."""
    if "path" in e:
        return e["path"]
    if "srx" in e:
        return fetch_chip(e)
    return fetch_encode(e)


def meth_source(e):
    if "path" in e:
        return {"kind": e.get("kind", "encode_bed"), "path": e["path"], "cover": e.get("cover"),
                "name": "ext_" + os.path.basename(e["path"]).split(".")[0]}
    if "srx" in e:
        srx = e["srx"]
        m, cv = C.data("chipatlas_bs", srx + ".methyl.bw"), C.data("chipatlas_bs", srx + ".cover.bw")
        dl(CA + "bs/methyl/{}.methyl.bw".format(srx), m, srx + " methylation")
        try:
            dl(CA + "bs/cover/{}.cover.bw".format(srx), cv, srx + " coverage")
        except Exception as ex:
            print("  no coverage track for {} ({}); reads unknown, depth filter off".format(srx, ex))
            cv = None
        return {"kind": "chipatlas", "path": m, "cover": cv, "name": "HCT116_" + srx}
    return {"kind": "encode_bed", "path": fetch_encode(e), "name": "HCT116_" + e["accession"]}


def build_pretreatment(cfg, force=False):
    import R03_meth_extract as R03
    pre = cfg["pretreatment"]
    if not pre.get("meth"):
        raise SystemExit("hct116_config.json lists no pre-treatment methylation -- edit it (see R10's table)")
    srcs = [meth_source(e) for e in pre["meth"]]
    ctx = {"name": "HCT116_pretreatment", "meth_sources": srcs, "meth": C.data("meth", "HCT116_pool")}
    R.banner("Pre-treatment HCT116 methylation ({} source(s))".format(len(srcs)))
    info = R03.run(ctx, force=force)
    for s in srcs:
        meta = R.load_json(os.path.join(C.data("meth", s["name"]), "meta.json"), {}) or {}
        for src_ in meta.get("sources", []):
            print("  {}: shift {}, values 0-{}, {:,} positions, {:,} at reference CpGs; {:,} CpG units, mean reads {:.1f}"
                  .format(s["name"], src_.get("shift"), int(src_.get("scale") or 1), src_.get("positions", 0) or 0,
                          src_.get("at_cpg", 0) or 0, meta.get("units_kept_reference_cpg", 0), meta.get("mean_cov", 0)))
    access = []
    for e in pre.get("access", []):
        t = fetch_track(e)
        access.append(t["bw"] if isinstance(t, dict) else t)
    if not access:
        raise SystemExit("hct116_config.json lists no accessibility track -- edit it")
    refs = []
    for e in pre.get("ref_peaks", []):
        t = fetch_track(e)
        refs.append(t["bed"] if isinstance(t, dict) else t)
    return ctx["meth"], srcs, access, refs, info


# ---------------------------------------------------------------------------
# Prediction and evaluation
# ---------------------------------------------------------------------------
def design(df, F, spec):
    XA, XB = df[F["A"]].to_numpy(float), df[F["B"]].to_numpy(float)
    if spec == "A":
        return XA
    if spec == "B":
        return XB
    return np.column_stack([XB, df[spec.split(":", 1)[1]].to_numpy(float)])


def apply_frozen(df, fz, rules):
    F = fz["features"]
    sel = fz["selection"]
    P = {}
    specs = {"A": "A", "B": "B", "C": "C:" + sel["final"]["solver"], "Cfix": "C:" + fz["default_solver"],
             "Cocc": "Cocc:" + sel["final"]["occ"], "A_spline": "A", "B_spline": "B",
             "C_spline": "C:" + sel["final"]["solver"]}
    for nm, sp in specs.items():
        if nm in fz["final"]:
            P[nm] = RMd.predict(fz["final"][nm], design(df, F, sp))
    held = {nm: np.full(len(df), np.nan) for nm in ("A", "B", "C")}
    fold = df.chrom.map(fz["fold_map"]).to_numpy()
    for k, models in fz["folds"].items():
        idx = np.flatnonzero(fold == k)
        if len(idx) == 0:
            continue
        sub = df.iloc[idx]
        for nm, sp in (("A", "A"), ("B", "B"), ("C", "C:" + sel["per_fold"][k]["solver"])):
            held[nm][idx] = RMd.predict(models[nm], design(sub, F, sp))
    if rules:
        X = df[rules["cols"]].to_numpy(float)
        P["L1 rule"] = rules["l1"].decision_function(X)
        P["tree rule"] = rules["tree"].predict_proba(X)[:, 1]
    return P, held, fold


def evaluate(df, P, held, train_keys, n_boot):
    lab = df.y.notna().to_numpy()
    y = df.y.to_numpy(float)[lab]
    blocks = R.block_ids(df.chrom[lab], df.motif_center[lab])
    out = {}
    names = [k for k in ("A", "B", "C", "Cfix", "Cocc", "A_spline", "B_spline", "C_spline", "L1 rule", "tree rule")
             if k in P]
    if y.sum() < 10:
        return {"too_few_gained": int(y.sum())}
    sc = {k: P[k][lab] for k in names}
    out["all"] = RS.block_bootstrap(y, sc, blocks, pairs=[p for p in PAIRS if p[0] in sc and p[1] in sc],
                                    n_boot=n_boot)
    unseen = ~df.key[lab].isin(train_keys).to_numpy()
    if y[unseen].sum() >= 10:
        out["unseen_coordinates"] = RS.block_bootstrap(
            y[unseen], {k: v[unseen] for k, v in sc.items()},
            R.block_ids(df.chrom[lab][unseen], df.motif_center[lab][unseen]),
            pairs=[p for p in PAIRS if p[0] in sc and p[1] in sc], n_boot=n_boot)
    out["n_unseen"] = int(unseen.sum())
    hl = {k: v[lab] for k, v in held.items()}
    ok = np.all([np.isfinite(v) for v in hl.values()], axis=0)
    out["chromosome_held_out"] = RS.block_bootstrap(y[ok], {k: v[ok] for k, v in hl.items()}, blocks[ok],
                                                    pairs=[("B", "A"), ("C", "B"), ("C", "A")], n_boot=n_boot)
    strata = RS.make_strata(df[lab])
    out["strata"] = RS.strat_metrics(y, {k: sc[k] for k in ("A", "B", "C")}, strata, blocks,
                                     pairs=[("B", "A"), ("C", "B"), ("C", "A")], n_boot=n_boot)
    hi = df.high_motif_meth[lab].to_numpy(bool)
    if y[hi].sum() >= 10 and (1 - y[hi]).sum() >= 10:
        out["high_motif_meth"] = RS.block_bootstrap(y[hi], {k: sc[k][hi] for k in ("A", "B", "C")},
                                                    R.block_ids(df.chrom[lab][hi], df.motif_center[lab][hi]),
                                                    pairs=[("B", "A"), ("C", "B"), ("C", "A")], n_boot=n_boot)
    msw = RS.matched_strong_weak(y, sc["C"], strata, blocks, n_boot=n_boot)
    msw.pop("labels")
    out["_msw_C"] = msw
    return out


def needed_variants(fz):
    need = {fz["selection"]["final"]["solver"], fz["default_solver"]} | \
        {v["solver"] for v in fz["selection"]["per_fold"].values()}
    return [(f, d0) for f, d0 in R.variants() if R.solver_col(f, d0) in need]


def cached_solver(coh, store, fz, label):
    """Solver scores depend only on the pre-treatment methylation and the site, not on the contrast: computed once
    per store (only the scenarios the frozen models use) and reused. The K562 store is seeded from R05."""
    import hashlib
    var = needed_variants(fz)
    tag = hashlib.sha1(repr((sorted(var), fz["half_window"])).encode()).hexdigest()[:8]
    path = R.out("external", "solver_cache_{}_{}.pkl".format(os.path.basename(os.path.normpath(store)), tag))
    cache = R.load_pkl(path) if os.path.exists(path) else None
    k5 = R.load_context("K562_5aza")
    r05 = R.out("K562_5aza", "solver.pkl")
    if cache is None and os.path.normpath(store) == os.path.normpath(k5["meth"]) and os.path.exists(r05):
        meta = R.load_json(R.out("K562_5aza", "R05_solver.json"), {})
        if meta.get("half_window", R.HALF_WIN) == fz["half_window"]:
            cache = R.load_pkl(r05)
            print("  solver scores seeded from R05 ({:,} K562 sites)".format(len(cache)))
    todo = coh if cache is None else coh[~coh.key.isin(set(cache.key))]
    print("  solver scores: {:,} sites cached, {:,} to compute ({} scenarios)".format(len(coh) - len(todo), len(todo),
                                                                                   len(var)))
    if len(todo):
        new = RK.run(todo, store, half=fz["half_window"], mode="grid", specs=var, label=label)
        cache = new if cache is None else pd.concat([cache, new], ignore_index=True)
        R.save_pkl(cache, path)
    return coh[["key"]].merge(cache, on="key", how="left"), path


def short_label(name, c):
    cond = {"DKO": "DKO", "5aza": "5-aza", "DNMT1i": "DNMT1i"}
    parts = name.split("_")
    return "{} {}\n({})".format(c["cell"], cond.get(parts[1], parts[1]), c.get("study", ""))


def print_eval(name, ev):
    import R06_models as R06
    if "too_few_gained" in ev:
        print("  only {} gained sites -- not evaluated".format(ev["too_few_gained"]))
        return
    if "all" in ev:
        R06.print_boot(ev["all"], "{}: all silent motifs".format(name))
    if "unseen_coordinates" in ev:
        R06.print_boot(ev["unseen_coordinates"], "{}: coordinates never in the K562 training set".format(name))
    if "chromosome_held_out" in ev:
        R06.print_boot(ev["chromosome_held_out"], "{}: chromosome-held-out fold models".format(name))
    for k, v in ev.get("strata", {}).get("diffs", {}).items():
        print("  matched strata {}: dAUC {} (p = {:.3g})".format(k, R.fmt_ci(v["AUC_within"]["est"], v["AUC_within"]["ci"]),
                                                               v["AUC_within"]["p_one_sided"] or np.nan))


def run_contrast(name, c, contrasts, allctrl, store, srcs, access, refs, minfo, hits, bl, fz, rules, a):
    R.banner("Contrast {} ({}; {})".format(name, c["kind"], c.get("study", "")))
    if c["cell"] != "HCT116":
        print("  same cell type as training: reported with the chromosome-held-out fold models only")
    ctrl = allctrl[name]
    trt = [fetch_chip(e) for e in c["trt"]]
    print("  untreated: {}; treated: {}".format(", ".join(r["id"] for r in ctrl), ", ".join(r["id"] for r in trt)))
    other = sorted({r["bed"] for k, v in allctrl.items() if k != name and contrasts[k]["cell"] == c["cell"] for r in v}
                   - {r["bed"] for r in ctrl})
    if c["cell"] == "HCT116":
        ctx_store, ctx_access, ctx_refs, msrc = store, access, refs + other, srcs
    else:
        k5 = R.load_context("K562_5aza")
        ctx_store, ctx_access, ctx_refs, msrc = k5["meth"], k5["access"], k5["ref_peaks"] + other, k5["meth_sources"]
    ctx = {"name": name, "cell": c["cell"], "treatment": c["kind"], "ctrl": ctrl, "trt": trt,
           "ref_peaks": ctx_refs, "access": ctx_access, "blacklist": bl, "meth": ctx_store,
           "meth_sources": msrc, "post_meth": c.get("post_meth")}
    R.save_context(ctx)
    coh, att = RC.build(ctx, hits)
    import R04_build_cohort as R04
    R04.summarise(coh, att, ctx)
    sol, cache_path = cached_solver(coh, ctx_store, fz, name)
    df = coh.merge(sol, on="key", how="left").reset_index(drop=True)
    P, held, fold = apply_frozen(df, fz, rules)
    ev = evaluate(df, P, held, set(fz["train_keys"]), a.n_boot)
    if c["cell"] != "HCT116" and "all" in ev:
        ev = {"chromosome_held_out": ev["chromosome_held_out"], "note": "same cell type as training"}
    print_eval(name, ev)
    os.makedirs(R.out("external", name), exist_ok=True)
    R.save_pkl(coh, R.out("external", name, "cohort.pkl"))
    scen = sorted({fz["selection"]["final"]["solver"], fz["default_solver"]} |
                  {v["solver"] for v in fz["selection"]["per_fold"].values()})
    pr = df[["key", "chrom", "motif_center", "motif_start", "motif_strand", "label", "y", "gain", "gain_z",
             "motif_meth_mean", "avg_meth_100", "avg_meth_1kb", "high_motif_meth", "access_pct"] + scen].copy()
    pr["k562_fold"] = fold
    pr["in_k562_training"] = df.key.isin(set(fz["train_keys"]))
    for k, v in P.items():
        pr["pred_" + k.replace(" ", "_")] = v
    for k, v in held.items():
        pr["heldout_" + k] = v
    R.write_table(pr, R.out("external", name, "predictions.csv.gz"), float_format="%.6g")
    res = {"contrast": name, "config": c, "label_short": short_label(name, c), "attrition": att,
           "outcomes": RC.outcome_table(coh).to_dict("records"), "evaluation": ev, "solver_cache": cache_path,
           "pretreatment_meth": minfo.get("pooled_meta") if c["cell"] == "HCT116" else None}
    if "_msw_C" in ev:
        res["matched_strong_weak"] = {"C": ev.pop("_msw_C")}
    R.save_json(res, R.out("external", name, "R11_external.json"))
    e = ev.get("all") or ev.get("chromosome_held_out")
    if not e:
        return None
    d = e["diffs"].get("C-B", {}).get("AP", {})
    return {"contrast": name, "n": e["n"], "gained": e["n_pos"], "AP_A": e["models"]["A"]["AP"]["est"],
            "AP_B": e["models"]["B"]["AP"]["est"], "AP_C": e["models"]["C"]["AP"]["est"], "dAP_C_B": d.get("est"),
            "dAP_C_B_lo": (d.get("ci") or [None])[0], "dAP_C_B_hi": (d.get("ci") or [None, None])[1]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=R.out("hct116_config.json"))
    ap.add_argument("--only", default=None)
    ap.add_argument("--n-boot", type=int, default=R.N_BOOT)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    R.start_report("R11_external")
    import joblib
    man = R.load_json(R.need(R.out("frozen", "frozen_manifest.json"), "run R06_models.py first"))
    sha = R.file_sha256(man["file"])
    if sha != man["sha256"]:
        raise SystemExit("frozen_models.joblib has changed since R06 (SHA-256 mismatch) -- re-run R06")
    fz = joblib.load(man["file"])
    rules = joblib.load(R.out("frozen", "spacing_rules.joblib")) if os.path.exists(R.out("frozen", "spacing_rules.joblib")) else None
    print("  frozen models verified (SHA-256 {}...); scenario {}; trained on {} ({:,} sites)".format(
        sha[:12], fz["selection"]["final"]["solver"], fz["trained_on"], len(fz["train_keys"])))
    cfg = R.load_json(R.need(a.config, "run R10_hct116_discovery.py and check the file"))
    store, srcs, access, refs, minfo = build_pretreatment(cfg, a.force)
    hits = R.load_pkl(R.need(R.out("motifs", "{}_hits.pkl".format(R.MOTIF_ID)), "run R02_motif_scan.py"))
    bl = R.load_context("K562_5aza").get("blacklist")
    use = {k: v for k, v in cfg["contrasts"].items() if v.get("use", True)}
    if a.only and a.only not in use:
        raise SystemExit("--only {}: not a contrast with use = true in {} ({})".format(a.only, a.config, ", ".join(use)))
    for v in use.values():
        v["ctrl"], v["trt"] = unique_entries(v["ctrl"]), unique_entries(v["trt"])
    allctrl = {}
    for k, v in use.items():       # every study's untreated peaks, so --only builds the same cohort as a full run
        try:
            allctrl[k] = [fetch_chip(e) for e in v["ctrl"]]
        except Exception as ex:
            print("  {}: untreated replicates could not be downloaded ({}) -- contrast skipped, and the other cohorts "
                  "of this cell type cannot exclude the sites bound in them".format(k, ex))
    contrasts = {k: v for k, v in use.items() if a.only in (None, k)}
    summary, failed = [], []
    for name, c in contrasts.items():
        if name not in allctrl:
            failed.append(name)
            continue
        try:
            row = run_contrast(name, c, use, allctrl, store, srcs, access, refs, minfo, hits, bl, fz, rules, a)
            if row:
                summary.append(row)
        except Exception as ex:
            import traceback
            traceback.print_exc()
            print("  CONTRAST {} FAILED ({}); continuing with the next one. Re-run later with --only {}".format(
                name, ex, name), flush=True)
            failed.append(name)
    if summary:
        R.banner("Summary")
        print(pd.DataFrame(summary).to_string(index=False, float_format=lambda v: "{:.4f}".format(v)))
        pd.DataFrame(summary).to_csv(R.out("external", "summary.csv"), index=False)
    if failed:
        print("\n  Failed contrasts: {} -- re-run each with: python3 reactivation_kit/R11_external.py --only NAME".format(
            ", ".join(failed)))
    print("Saved rk_out/external/<contrast>/R11_external.json")


if __name__ == "__main__":
    main()
