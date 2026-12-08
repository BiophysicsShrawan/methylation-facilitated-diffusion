#!/usr/bin/env python3
"""
R13_summary.py -- the supervisor's decision rules applied to the results, and
one zip of everything worth sending (reports, JSON, figure; no large tables).

NAR route, all three needed:
  1. the frozen model beats B on average precision in external data (HCT116);
  2. the gain persists among silent sites matched for motif methylation and accessibility (K562 strata);
  3. the shuffle test shows an interpretable spatial pattern (real > within-band shuffled, localised to bands).
NAR alternative: B ~ C, but a simple spacing rule beats A and transfers to HCT116.
Biophysical Journal: motif methylation + accessibility (A) explain nearly everything; keep the current paper
on occupancy vs search time.

Run from meth-data:  python3 reactivation_kit/R13_summary.py
"""
import glob
import os
import sys
import zipfile

import numpy as np

import rk_common as R


def ci_pos(d):
    return d is not None and d.get("ci") and d["ci"][0] is not None and d["ci"][0] > 0


def ci_neg(d):
    return d is not None and d.get("ci") and d["ci"][1] is not None and d["ci"][1] < 0


def line(label, d, nd=4):
    if not d:
        return "  {:<58} n/a".format(label)
    return "  {:<58} {:>28}  p = {}".format(label, R.fmt_ci(d["est"], d["ci"], nd),
                                          "{:.3g}".format(d["p_one_sided"]) if d.get("p_one_sided") is not None else "n/a")


def main():
    R.start_report("R13_summary")
    k = R.load_json(R.out("K562_5aza", "R06_models.json"))
    if not k:
        raise SystemExit("run R06_models.py first")
    sh = R.load_json(R.out("K562_5aza", "R07_shuffle.json"))
    sp = R.load_json(R.out("K562_5aza", "R08_spacing.json"))
    ext = {}
    for p in sorted(glob.glob(R.out("external", "*", "R11_external.json"))):
        r = R.load_json(p)
        ext[r["contrast"]] = r
    fail = R.load_json(R.out("failures", "R12_failures.json"))
    lin = R.load_json(R.out("K562_5aza", "R14_linear.json"))
    lin_ext = {}
    for p in sorted(glob.glob(R.out("external", "*", "R14_linear.json"))):
        r = R.load_json(p)
        lin_ext[r["contrast"]] = r
    b = k["bootstrap"]
    R.banner("K562 development set (held-out chromosomes)")
    print("  {:,} silent motifs with a binary outcome, {:,} gained ({:.2%}); frozen scenario {}".format(
        b["n"], b["n_pos"], b["prevalence"], k["selection"]["final"]["solver"]))
    for m in ("A", "B", "C", "Cocc"):
        v = b["models"][m]["AP"]
        print("  AP {:<5} {}".format(m, R.fmt_ci(v["est"], v["ci"], 4)))
    dBA = b["diffs"]["B-A"]["AP"]
    dCB = b["diffs"]["C-B"]["AP"]
    print(line("B - A (flank bands add to motif + accessibility)", dBA))
    print(line("C - B (arrival-time feature adds to flank bands)", dCB))
    print(line("C_occ - B (occupancy; expected ~0)", b["diffs"].get("Cocc-B", {}).get("AP")))
    st = k["strata"]["diffs"]
    print(line("matched strata: C - B within-stratum AUC", st["C-B"]["AUC_within"]))
    print(line("matched strata: B - A within-stratum AUC", st["B-A"]["AUC_within"]))
    hi = [v for kk, v in k.get("subgroups", {}).items() if kk.startswith("highly")]
    if hi:
        print(line("highly methylated motifs: C - B", hi[0]["diffs"]["C-B"]["AP"]))
        print(line("highly methylated motifs: B - A", hi[0]["diffs"]["B-A"]["AP"]))
    R.banner("External (frozen models)")
    c1_any, c1_neg, alt_any = False, False, False
    for name, r in ext.items():
        ev = r["evaluation"]
        if "all" not in ev:
            print("  {}: {}".format(name, ev.get("note") or "not evaluated ({} gained)".format(ev.get("too_few_gained"))))
            if "chromosome_held_out" in ev:
                print(line("  {} held-out chromosomes: C - B".format(name), ev["chromosome_held_out"]["diffs"]["C-B"]["AP"]))
            continue
        e = ev["all"]
        print("  {}: {:,} sites, {:,} gained".format(name, e["n"], e["n_pos"]))
        dd = e["diffs"]["C-B"]["AP"]
        print(line("    C - B (all sites)", dd))
        if "unseen_coordinates" in ev:
            print(line("    C - B (coordinates never in training)", ev["unseen_coordinates"]["diffs"]["C-B"]["AP"]))
        print(line("    C - B (chromosome-held-out fold models)", ev["chromosome_held_out"]["diffs"]["C-B"]["AP"]))
        print(line("    B - A (all sites)", e["diffs"]["B-A"]["AP"]))
        if "L1 rule-A" in e["diffs"]:
            print(line("    spacing rule (L1) - A", e["diffs"]["L1 rule-A"]["AP"]))
            alt_any |= ci_pos(e["diffs"]["L1 rule-A"]["AP"])
        if r["config"]["cell"] == "HCT116":
            c1_any |= ci_pos(dd)
            c1_neg |= ci_neg(dd)
    if not ext:
        print("  none yet (run R10 and R11)")
    R.banner("Shuffle test (K562)")
    c3 = False
    if sh:
        s = sh["stacked"]
        n = len(s["joint_null"])
        use_perm = n >= 19 or s.get("p_joint_gauss") is None
        pj = s["p_joint"] if use_perm else s["p_joint_gauss"]
        print("  stacked AP: B alone {:.4f}, real {:.4f}, shuffled {:.4f} +/- {:.4f}; p = {:.3g} ({}, {} shuffles)".format(
            s["B_only"], s["real"], np.mean(s["joint_null"]), np.std(s["joint_null"]), pj,
            "permutation" if use_perm else "predictive t", n))

        def gp(v):
            return v["p_gauss"] if v.get("p_gauss") is not None else v["p"]
        loc = [g for g, v in sh.get("groups", {}).items() if gp(v) < 0.05 and v["mean_drop"] > 0]
        print("  band groups whose arrangement matters (predictive t p < 0.05): {}".format(", ".join(loc) or "none"))
        if "refit" in sh:
            print("  refitted C: real {:.4f} vs shuffled {:.4f}; p = {:.3g}".format(
                sh["refit"]["real"], np.mean(sh["refit"]["joint_null"]), sh["refit"]["p_joint"]))
        c3 = pj < 0.05 and len(loc) > 0
    if sp:
        R.banner("Spacing rules (K562)")
        best = max(((nm, v) for nm, v in sp["profile"].items() if nm.endswith(" bp")), key=lambda t: t[1]["est"])
        print("  band adding most to A on its own: {} (dAP {})".format(best[0], R.fmt_ci(best[1]["est"], best[1]["ci"], 4)))
        rb = sp["rules_bootstrap"]["diffs"]
        print(line("L1 rule - A", rb.get("L1 rule-A", {}).get("AP")))
        print(line("B - L1 rule", rb.get("B-L1 rule", {}).get("AP")))
    if fail:
        R.banner("Failures (post-treatment methylation)")
        for name, f in fail.items():
            g = f["groups"].get("predicted, stayed silent")
            if g:
                print("  {}: of {:,} predicted gains that stayed silent, {:.0%} were barely demethylated".format(
                    name, g["n"], g["barely_frac"]))
            o = f["oracle"]["diffs"]["C + post-treatment methylation-C"]["AP"]
            print(line("  {} oracle: post-treatment methylation adds".format(name), o))
    lin_b_k, lin_c_k, lin_b_e, lin_b_e_neg, lin_c_e, lin_c_e_neg = False, False, False, False, False, False
    if lin:
        R.banner("Same-learner ladder (L1-logistic; diagnostic added after R08 showed the L1 rule beating boosting)")
        lb = lin["bootstrap"]
        for m in ("A", "A_lin", "B_lin", "C_lin", "AS_lin"):
            if m in lb["models"]:
                v = lb["models"][m]["AP"]
                print("  K562 AP {:<7} {}".format(m, R.fmt_ci(v["est"], v["ci"], 4)))
        for k_ in ("B_lin-A_lin", "C_lin-B_lin", "AS_lin-A_lin", "A_lin-A"):
            print(line("K562 " + k_, lb["diffs"].get(k_, {}).get("AP")))
        print(line("K562 matched strata B_lin - A_lin (within AUC)", lin["strata"]["diffs"]["B_lin-A_lin"]["AUC_within"]))
        print(line("K562 matched strata C_lin - B_lin (within AUC)", lin["strata"]["diffs"]["C_lin-B_lin"]["AUC_within"]))
        lin_b_k = ci_pos(lb["diffs"]["B_lin-A_lin"]["AP"])
        lin_c_k = ci_pos(lb["diffs"]["C_lin-B_lin"]["AP"])
        for name, r in lin_ext.items():
            e = r.get("all")
            if not e:
                h = r.get("chromosome_held_out")
                if h and "B_lin-A_lin" in h["diffs"]:
                    print(line("{} (held-out) B_lin - A_lin".format(name), h["diffs"]["B_lin-A_lin"]["AP"]))
                continue
            dd = e["diffs"].get("B_lin-A_lin", {}).get("AP")
            print(line("{} B_lin - A_lin".format(name), dd))
            print(line("{} C_lin - B_lin".format(name), e["diffs"].get("C_lin-B_lin", {}).get("AP")))
            if "unseen_coordinates" in r:
                print(line("{} B_lin - A_lin (coordinates never in training)".format(name),
                           r["unseen_coordinates"]["diffs"].get("B_lin-A_lin", {}).get("AP")))
            if r.get("cell") == "HCT116":
                dc = e["diffs"].get("C_lin-B_lin", {}).get("AP")
                lin_b_e |= ci_pos(dd)
                lin_b_e_neg |= ci_neg(dd)
                lin_c_e |= ci_pos(dc)
                lin_c_e_neg |= ci_neg(dc)
    R.banner("Decision")
    c2 = ci_pos(st["C-B"]["AUC_within"]) or ci_pos(st["C-B"]["AP_within"])
    crit = {"1 frozen C beats B in HCT116": bool(c1_any and not c1_neg) if ext else None,
            "2 gain persists in matched strata (K562)": bool(c2),
            "3 shuffle test shows a spatial pattern": bool(c3) if sh else None}
    for kk, v in crit.items():
        print("  {:<45} {}".format(kk, {True: "MET", False: "not met", None: "not yet tested"}[v]))
    b_gt_a = ci_pos(dBA)
    c_gt_b = ci_pos(dCB)
    transfers = (lin_b_e and not lin_b_e_neg) if lin_ext else alt_any   # the ladder separates bands from learner
    flank_adds = (b_gt_a or lin_b_k) and transfers
    c_adds_lin = lin_c_k and lin_c_e and not lin_c_e_neg                 # linear C > B in K562 and in HCT116
    if lin:
        print("  {:<45} {}".format("flank bands add to A (K562; boosting / linear)", "{} / {}".format(
            "yes" if b_gt_a else "no", "yes" if lin_b_k else "no")))
        print("  {:<45} {}".format("... and transfer to HCT116 (linear ladder)", "yes" if (lin_b_e and not lin_b_e_neg)
                                   else "no"))
        print("  {:<45} {}".format("arrival time adds to bands (boosting / linear)", "{} / {}".format(
            "yes" if c_gt_b else "no", "yes" if lin_c_k else "no")))
        print("  {:<45} {}".format("... and transfers to HCT116 (linear ladder)", "yes" if (lin_c_e and not lin_c_e_neg)
                                   else "no"))
    if all(v is True for v in crit.values()):
        verdict = "NAR: all three criteria met -- the spatial arrangement predicts reactivation beyond B."
    elif flank_adds and not (c_gt_b or lin_c_k):
        verdict = ("NAR alternative: flank methylation adds to motif + accessibility and the frozen rule transfers to "
                   "HCT116, but the arrival-time model adds nothing beyond the bands -- write it as a spacing rule.")
    elif flank_adds and c_adds_lin and not crit["1 frozen C beats B in HCT116"]:
        verdict = ("Between routes: with one linear learner the arrival-time score adds to the flank bands in K562 and "
                   "in HCT116, but the pre-specified boosted C does not beat B -- discuss with your supervisor; the safe "
                   "framing is the NAR alternative (spacing rule), with the arrival-time score as a secondary result.")
    elif not (b_gt_a or lin_b_k):
        verdict = ("Biophysical Journal route: motif methylation and accessibility (model A) explain nearly "
                   "everything; keep the current paper focused on occupancy vs search time.")
    elif any(v is None for v in crit.values()):
        verdict = "Undecided: run the missing parts (R07 / R10-R11 / R14) before choosing."
    elif (c_gt_b or lin_c_k) and crit["1 frozen C beats B in HCT116"] and not crit["3 shuffle test shows a spatial pattern"]:
        verdict = ("Between routes: the arrival-time score adds to B in K562 and in HCT116, but its added value does "
                   "not depend on the arrangement inside the bands -- it works as a physics-based summary of the "
                   "distance profile. Discuss with your supervisor: NAR alternative framing with C as the summary.")
    elif sum(v is True for v in crit.values()) == 2:
        verdict = ("Close to NAR: criterion '{}' is not met -- discuss with your supervisor before choosing between "
                   "NAR and the NAR alternative.".format(next(kk for kk, v in crit.items() if v is not True)))
    elif flank_adds:
        verdict = ("NAR alternative, with a caveat: flank methylation adds to A and transfers to HCT116, but the "
                   "arrival-time score adds to the bands in K562 only -- write it as a spacing rule and report C as "
                   "exploratory.")
    else:
        verdict = ("Mixed: flank methylation adds to A in K562 but does not transfer to HCT116 -- report it as "
                   "exploratory; the current paper plus a short reactivation section.")
    print("\n  " + verdict)
    R.save_json({"criteria": crit, "verdict": verdict}, R.out("R13_summary.json"))
    sys.stdout.flush()                                  # the report itself goes into the zip
    zpath = R.out("reactivation_results.zip")
    pats = ["reports/*.txt", "*.json", "*/*.json", "external/*/*.json", "external/summary.csv", "figures/*",
            "failures/*.json", "contexts/*.json", "*.log"]
    files = sorted({p for pat in pats for p in glob.glob(os.path.join(R.OUT_DIR, pat))
                    if os.path.isfile(p) and os.path.getsize(p) < 50e6 and not p.endswith(".part")})
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, os.path.relpath(p, R.OUT_DIR))
    print("\nSend me: {} ({:.1f} MB)".format(zpath, os.path.getsize(zpath) / 1e6))


if __name__ == "__main__":
    main()
