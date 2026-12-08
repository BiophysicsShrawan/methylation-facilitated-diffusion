#!/usr/bin/env python3
"""
R03_meth_extract.py -- genome-wide CpG-unit methylation stores for a context
(one store per replicate, then the read-count pool used by every feature).

Run from meth-data:  python3 reactivation_kit/R03_meth_extract.py [--context K562_5aza]
Each WGBS file is read once (~10-20 min per ENCODE file); finished stores are
reused unless --force.
"""
import argparse
import os

import rk_common as R
import rk_meth as RM


def _one(args):
    src, outdir = args
    return RM.build_store([src], outdir, label=src.get("name", ""))


def run(ctx, force=False, procs=None):
    srcs = ctx.get("meth_sources") or []
    if not srcs:
        raise SystemExit("context {} lists no methylation sources".format(ctx["name"]))
    dirs, todo = [], []
    for s in srcs:
        d = R.data("meth", s["name"])
        dirs.append(d)
        if force or not RM.store_ok(d):
            todo.append((s, d))
        else:
            print("  {} up to date -- reusing".format(d))
    if todo:
        n = min(len(todo), procs or R.max_procs(), 3)
        print("  building {} store(s) with {} process(es)".format(len(todo), n))
        if n > 1:
            with R.pool(n) as P:
                P.map(_one, todo, chunksize=1)
        else:
            for t in todo:
                _one(t)
    pooled = ctx["meth"]
    if len(dirs) == 1:
        if force or not RM.store_ok(pooled):
            if os.path.abspath(pooled) != os.path.abspath(dirs[0]):
                RM.pool_stores(dirs, pooled, label=ctx["name"] + " (single source)")
    elif force or todo or not RM.store_ok(pooled):
        RM.pool_stores(dirs, pooled, label=ctx["name"] + " pooled")
    else:
        print("  {} up to date -- reusing".format(pooled))
    agree = {}
    if len(dirs) >= 2:
        agree = RM.replicate_agreement(dirs[0], dirs[1])
        for c, v in agree.items():
            print("  replicate agreement {} (CpGs with >= 5 reads in both): n {:,}, Spearman {:.3f}, mean |diff| {:.3f}"
                  .format(c, v["n"], v["spearman"], v["mean_abs_diff"]))
    return {"stores": dirs, "pooled": pooled, "replicate_agreement": agree,
            "pooled_meta": R.load_json(os.path.join(pooled, "meta.json"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--context", default="K562_5aza")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    R.start_report("R03_meth_extract_" + a.context)
    ctx = R.load_context(a.context)
    R.banner("Methylation stores for {}".format(a.context))
    res = run(ctx, a.force)
    R.save_json(res, R.out(a.context, "R03_meth.json"))
    print("Saved {}".format(R.out(a.context, "R03_meth.json")))


if __name__ == "__main__":
    main()
