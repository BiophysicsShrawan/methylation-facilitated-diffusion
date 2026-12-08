#!/usr/bin/env python3
"""
R12_failures.py -- why do predictions fail? Post-treatment methylation, used
only AFTER prediction, splits the errors of the frozen model C into
  "barely demethylated"      (the +/- 100-bp methylation kept >= 60% of its pre-treatment level), and
  "demethylated but silent"  (it fell below 60%),
for the predicted-gain sites that stayed silent (false positives) and, for comparison, the correctly predicted
gains and the missed gains. Operating point: the top k sites by C, k = number of sites that gained.
An oracle check asks how much post-treatment methylation would add to C (cross-fitted on chromosome folds):
a large gain means the failures are about how well demethylation worked, not about the search model.

Contexts: every external contrast whose config lists post_meth, and K562 if --k562-post lists sources
(e.g. --k562-post SRX... for a ChIP-Atlas bisulfite experiment, or a local file).
Run from meth-data:  python3 reactivation_kit/R12_failures.py
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

import R11_external as R11
import rk_common as R
import rk_meth as RM
import rk_models as RMd
import rk_stats as RS
import sk_common as C

KEEP = 0.6


def post_store(name, entries, force=False):
    import R03_meth_extract as R03
    srcs = []
    for e in entries:
        s = R11.meth_source(e)
        s["name"] = "POST_" + s["name"]
        srcs.append(s)
    ctx = {"name": name, "meth_sources": srcs, "meth": C.data("meth", "POST_" + name)}
    R03.run(ctx, force=force)
    return ctx["meth"]


def site_post(store, df, L=19):
    rows = []
    for chrom in sorted(df.chrom.unique(), key=R.chrom_key):
        sub = df[df.chrom == chrom]
        for r in sub.itertuples():
            c, ms = int(r.motif_center), int(r.motif_start)
            p, m, _ = RM.window(store, chrom, c - 1000, c + 1000)
            mot = (p >= ms - 3) & (p <= ms + L + 2)
            near = np.abs(p - c) <= 100
            rows.append({"key": r.key, "post_motif": float(m[mot].mean()) if mot.any() else np.nan,
                         "post_100": float(m[near].mean()) if near.any() else np.nan,
                         "post_1kb": float(m.mean()) if len(m) else np.nan})
    return pd.DataFrame(rows)


def analyse(name, pred, coh, store_dir, n_boot):
    store = RM.UnitStore(store_dir)
    d = pred[pred.y.notna()].merge(coh[["key", "motif_start"]], on="key", how="left", suffixes=("", "_c"))
    if "motif_start" not in d and "motif_start_c" in d:
        d["motif_start"] = d.motif_start_c
    post = site_post(store, d)
    d = d.merge(post, on="key", how="left")
    d["keep_100"] = d.post_100 / d.avg_meth_100.where(d.avg_meth_100 > 0.05)
    score = d["pred_C"].to_numpy(float)
    y = d.y.to_numpy(float)
    k = int(y.sum())
    top = np.zeros(len(d), bool)
    top[np.argsort(-score, kind="mergesort")[:k]] = True
    d["called"] = top
    grp = np.where(top & (y == 1), "predicted and gained", np.where(top & (y == 0), "predicted, stayed silent",
                   np.where(~top & (y == 1), "missed gain", "correctly silent")))
    d["group"] = grp
    d["barely"] = d.keep_100 >= KEEP
    blocks = R.block_ids(d.chrom, d.motif_center)
    out = {"k": k, "groups": {}}
    R.banner("{}: errors of C at the top-{} operating point".format(name, k))
    print("  {:<26} {:>7} {:>12} {:>12} {:>16} {:>26}".format("group", "sites", "pre +/-100", "post +/-100",
                                                               "kept (median)", "barely demethylated [CI]"))
    rng = np.random.default_rng(R.SEED)
    nb = int(blocks.max()) + 1
    for g in ("predicted and gained", "predicted, stayed silent", "missed gain", "correctly silent"):
        s = (d.group == g).to_numpy() & d.keep_100.notna().to_numpy()
        if s.sum() == 0:
            continue
        br = d.barely.to_numpy(float)
        frac = float(br[s].mean())
        bs = []
        for _ in range(n_boot):
            w = np.bincount(rng.integers(0, nb, nb), minlength=nb)[blocks].astype(float) * s
            bs.append(np.sum(br * w) / max(w.sum(), 1e-300))
        ci = [float(v) for v in np.percentile(bs, [2.5, 97.5])]
        rec = {"n": int(s.sum()), "pre_100": float(d.avg_meth_100[s].median()), "post_100": float(d.post_100[s].median()),
               "kept_median": float(d.keep_100[s].median()), "barely_frac": frac, "barely_ci": ci}
        out["groups"][g] = rec
        print("  {:<26} {:>7,} {:>12.3f} {:>12.3f} {:>16.2f} {:>26}".format(g, rec["n"], rec["pre_100"], rec["post_100"],
                                                                          rec["kept_median"], R.fmt_ci(frac, ci)))
    folds, _ = RMd.assign_folds(d.chrom.to_numpy(), y)
    lc = RMd.logit(score)
    Xo = np.column_stack([lc, np.nan_to_num(d.post_100.to_numpy(float), nan=np.nanmedian(d.post_100)),
                          np.nan_to_num(d.keep_100.to_numpy(float), nan=1.0)])
    from sklearn.linear_model import LogisticRegression
    p0, p1 = np.zeros(len(d)), np.zeros(len(d))
    for g in np.unique(folds):
        tr, te = folds != g, folds == g
        p0[te] = LogisticRegression(max_iter=2000).fit(lc[tr, None], y[tr]).decision_function(lc[te, None])
        p1[te] = LogisticRegression(max_iter=2000).fit(Xo[tr], y[tr]).decision_function(Xo[te])
    bb = RS.block_bootstrap(y, {"C": p0, "C + post-treatment methylation": p1}, blocks,
                            pairs=[("C + post-treatment methylation", "C")], n_boot=n_boot, metrics=("AP", "AUC"))
    dd = bb["diffs"]["C + post-treatment methylation-C"]["AP"]
    out["oracle"] = bb
    print("  oracle: AP {:.4f} -> {:.4f} with post-treatment methylation (dAP {})".format(
        bb["models"]["C"]["AP"]["est"], bb["models"]["C + post-treatment methylation"]["AP"]["est"],
        R.fmt_ci(dd["est"], dd["ci"], 4)))
    R.write_table(d[["key", "chrom", "motif_center", "y", "pred_C", "called", "group", "avg_meth_100", "post_100",
                     "keep_100", "motif_meth_mean", "post_motif", "post_1kb"]],
                  R.out("failures", name + "_sites.csv.gz"), float_format="%.5g")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k562-post", default="", help="comma-separated SRX (ChIP-Atlas bisulfite) or file paths of "
                                                    "post-treatment K562 methylation")
    ap.add_argument("--n-boot", type=int, default=R.N_BOOT)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    R.start_report("R12_failures")
    res = {}
    todo = []
    if a.k562_post:
        ents = [{"path": x} if os.path.exists(x) else {"srx": x} for x in a.k562_post.split(",") if x]
        todo.append(("K562_5aza", ents, R.out("K562_5aza", "predictions.csv.gz"), R.out("K562_5aza", "cohort.pkl")))
    for p in sorted(glob.glob(R.out("external", "*", "R11_external.json"))):
        r = R.load_json(p)
        post = (r.get("config") or {}).get("post_meth") or []
        name = r["contrast"]
        if post:
            todo.append((name, post, R.out("external", name, "predictions.csv.gz"),
                         R.out("external", name, "cohort.pkl")))
        else:
            print("  {}: no post-treatment methylation listed -- skipped".format(name))
    if not todo:
        print("  Nothing to analyse: no context lists post-treatment methylation.")
    for name, ents, pp, cp in todo:
        if not (os.path.exists(pp) and os.path.exists(cp)):
            print("  {}: predictions missing -- run R06 / R11 first".format(name))
            continue
        R.banner("Post-treatment methylation for {}".format(name))
        store = post_store(name, ents, a.force)
        pred = pd.read_csv(pp, dtype={"chrom": str})
        coh = R.load_pkl(cp)
        res[name] = analyse(name, pred, coh, store, a.n_boot)
    R.save_json(res, R.out("failures", "R12_failures.json"))
    print("Saved {}".format(R.out("failures", "R12_failures.json")))


if __name__ == "__main__":
    main()
