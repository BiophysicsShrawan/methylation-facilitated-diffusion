#!/usr/bin/env python3
"""
R09_figure.py -- the candidate main figure (full page width, 7.2 in) and its
data table and caption notes.

  a  average precision of A, B and C: K562 held-out chromosomes and every external contrast run so far;
  b  the supervisor's comparison: among silent motifs matched on motif score, accessibility, average
     methylation and motif methylation, the fraction that gained CTCF in the predicted-strong vs
     predicted-weak third (model C), absolute fractions, site counts and 10-Mb block-bootstrap CIs;
  c  shuffle test: C's average precision with real vs within-band shuffled methylation;
  d  where the arrangement matters: AP lost when one band group at a time is shuffled.
Supplementary: AP gained by adding one flank band's methylation to A (reactivation_supp_band_profile.png).

Run from meth-data:  python3 reactivation_kit/R09_figure.py [--context K562_5aza]
Outputs: rk_out/figures/reactivation_main.png, figure_data.csv, caption_notes.txt
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

import rk_common as R

COL = {"A": "#BDBDBD", "B": "#8DA0B3", "C": "#0072B2"}
GREY, DARK = "#9E9E9E", "#404040"
SIZES = (9, 8, 7)                 # base (titles, axis labels), legend/annotation, ticks


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    base, mid, small = SIZES
    plt.rcParams.update({
        "font.size": base, "axes.titlesize": base, "axes.labelsize": base, "legend.fontsize": mid,
        "xtick.labelsize": small, "ytick.labelsize": small, "axes.titleweight": "regular", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.linewidth": 0.8, "lines.linewidth": 1.2})
    return plt


def letter(ax, s):
    ax.text(-0.16, 1.06, s, transform=ax.transAxes, fontsize=SIZES[0] + 1, fontweight="bold", va="bottom", ha="left")


def boot_row(res, model, metric="AP"):
    v = res["models"].get(model, {}).get(metric)
    if not v:
        return np.nan, np.nan, np.nan
    lo, hi = v["ci"] if v["ci"][0] is not None else (np.nan, np.nan)
    return v["est"], lo, hi


def external_results():
    out = []
    for p in sorted(glob.glob(R.out("external", "*", "R11_external.json"))):
        r = R.load_json(p)
        if r and "all" in r.get("evaluation", {}):
            out.append(r)
    return out


def panel_a(ax, k562, ext, rows):
    """One row per data set, in the order and with the labels of panel b, so any number of contrasts fits."""
    sets = [("K562 5-aza\nheld-out", k562["bootstrap"])]
    for r in ext:
        sets.append((tick_label(r).replace("\n", " ", 1), r["evaluation"]["all"]))
    off = {"A": -0.24, "B": 0.0, "C": 0.24}            # y axis inverted: A on top of each row, C at the bottom
    for i, (nm, res) in enumerate(sets):
        for m in ("A", "B", "C"):
            est, lo, hi = boot_row(res, m)
            if not np.isfinite(est):
                continue
            ax.errorbar(est, i + off[m], xerr=[[est - lo], [hi - est]] if np.isfinite(lo) else None, fmt="o",
                        ms=4.5 if m == "C" else 3.5, color=COL[m], ecolor=COL[m], elinewidth=1, capsize=0,
                        zorder=3 if m == "C" else 2, label="model " + m if i == 0 else None)
            rows.append({"panel": "a", "set": nm.replace("\n", " "), "model": m, "AP": est, "lo": lo, "hi": hi,
                         "n": res["n"], "gained": res["n_pos"]})
        prev = res["prevalence"]
        ax.plot([prev, prev], [i - 0.38, i + 0.38], color=GREY, lw=0.9, ls=":", zorder=1,
                label="share gained" if i == 0 else None)
    ax.set_yticks(range(len(sets)))
    ax.set_yticklabels([s[0] for s in sets])
    ax.set_ylim(len(sets) - 0.45, -0.55)                # first data set on top
    ax.set_xlim(0, max(r["hi"] for r in rows if r["panel"] == "a" and np.isfinite(r["hi"])) * 1.08)
    ax.set_xlabel("Average precision")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.27), ncol=2, handletextpad=0.3, columnspacing=1.2,
              borderaxespad=0.0)
    d = k562["bootstrap"]["diffs"].get("C-B", {}).get("AP", {})
    ci = d.get("ci") or [None, None]
    if ci[0] is not None and ci[0] > 0:
        ax.set_title("C beats B on held-out chromosomes")
    elif ci[1] is not None and ci[1] < 0:
        ax.set_title("C falls below B")
    else:
        ax.set_title("C and B predict reactivation alike")


def tick_label(r):
    """Cell / treatment / first author, one short line each."""
    c = r["config"]
    cond = r["contrast"].split("_")[1] if "_" in r["contrast"] else ""
    cond = {"5aza": "5-aza"}.get(cond, cond)
    return "{}\n{}\n{}".format(c["cell"], cond, c.get("study", "").split(" ")[0])


def panel_b(ax, k562, ext, rows):
    sets = [("K562 5-aza\nheld-out", k562["matched_strong_weak"]["C"])]
    for r in ext:
        if "matched_strong_weak" in r and "C" in r["matched_strong_weak"]:
            sets.append((tick_label(r).replace("\n", " ", 1), r["matched_strong_weak"]["C"]))
    h = 0.36
    xmax = 0
    for i, (nm, m) in enumerate(sets):
        for j, (grp, col) in enumerate((("weak", COL["A"]), ("strong", COL["C"]))):
            g = m[grp]
            yy = i + (0.5 - j) * (h + 0.04)            # strong drawn below weak within each group
            lo, hi = g["ci"] if g["ci"][0] is not None else (g["frac"], g["frac"])
            ax.barh(yy, g["frac"], height=h, color=col, edgecolor="none", zorder=2,
                    label=("bottom third (predicted weak)" if grp == "weak" else "top third (predicted strong)")
                    if i == 0 else None)
            ax.errorbar(g["frac"], yy, xerr=[[g["frac"] - lo], [hi - g["frac"]]], fmt="none", ecolor=DARK,
                        elinewidth=0.9, capsize=0, zorder=3)
            ax.text(hi, yy, "  {}  ({:,}/{:,})".format(pct_text(g["frac"]), g["n_gained"], g["n"]), va="center",
                    ha="left", fontsize=SIZES[2], color=DARK)
            xmax = max(xmax, hi)
            rows.append({"panel": "b", "set": nm, "group": "predicted " + grp, "fraction": g["frac"], "lo": lo,
                         "hi": hi, "n": g["n"], "gained": g["n_gained"]})
    ax.set_yticks(range(len(sets)))
    ax.set_yticklabels([s[0] for s in sets])
    ax.set_ylim(len(sets) - 0.45, -0.55)                # first data set on top
    ax.set_xlim(0, xmax * 1.75 + 1e-3)
    ax.set_xlabel("Motifs that gained CTCF")
    ax.xaxis.set_major_formatter(_pct())
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="upper center", bbox_to_anchor=(0.45, -0.27), ncol=1,
              borderaxespad=0.0, handlelength=1.0)
    d = sets[0][1]["difference"]
    ax.set_title("Predicted-strong thirds gain more" if (d["ci"][0] or 0) > 0 else "Matched thirds gain alike")


def _pct():
    """Percent tick labels with as many decimals as the tick step needs (0.05% steps -> 0.05%, 0.10%, ...)."""
    from matplotlib.ticker import Formatter

    class Pct(Formatter):
        def __call__(self, v, pos=None):
            locs = np.sort(np.asarray(getattr(self, "locs", []), float))
            step = float(np.min(np.diff(locs))) * 100 if len(locs) > 1 else abs(v) * 100 or 1.0
            d = next((k for k in range(6) if abs(round(step, k) - step) <= 1e-9 * max(1.0, step)), 6)
            return "{:.{}f}%".format(v * 100, d)
    return Pct()


def pct_text(v):
    """A share as text with two significant digits below 10% (7.8%, 0.058%), one decimal above (21.4%)."""
    v = 100 * v
    return "0%" if v == 0 else "{:.1f}%".format(v) if v >= 10 else "{:.2g}%".format(v)


def shuffle_p(st):
    """Permutation p when it can reach 0.05 (>= 19 shuffles), else the predictive t p."""
    n = len(st["joint_null"])
    if n >= 19 or st.get("p_joint_gauss") is None:
        return st["p_joint"], "permutation, {} shuffles".format(n)
    return st["p_joint_gauss"], "t, {} shuffles".format(n)


def panel_c(ax, sh, rows):
    from matplotlib.ticker import MaxNLocator
    st = sh["stacked"]
    null = np.array(st["joint_null"], float)
    rng = np.random.default_rng(1)
    yj = rng.uniform(-0.18, 0.18, len(null))
    p, how = shuffle_p(st)
    ax.scatter(null, yj, s=12, color=GREY, alpha=0.8, lw=0, zorder=2,
               label="within-band shuffles ({}; p = {:.2g})".format(len(null), p))
    ax.axvline(st["real"], color=COL["C"], lw=1.6, zorder=3, label="observed")
    ax.axvline(st["B_only"], color=DARK, lw=1.0, ls="--", zorder=1, label="B alone")
    rows.append({"panel": "c", "set": "joint", "AP_real": st["real"], "AP_B_only": st["B_only"],
                 "AP_null_mean": float(null.mean()), "p": p, "p_method": how, "n_perm": len(null)})
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.4, 0.4)
    ax.set_xlabel("Average precision, B + solver score")
    lo = min(null.min(), st["B_only"], st["real"])
    hi = max(null.max(), st["B_only"], st["real"])
    pad = (hi - lo) * 0.12 + 1e-4
    ax.set_xlim(lo - pad, hi + pad)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.27), ncol=1, handletextpad=0.4, borderaxespad=0.0)
    if st["real"] > st["B_only"]:
        ax.set_title("Within-band shuffles {} C's gain".format("remove" if p < 0.05 else "keep"))
    else:
        ax.set_title("C does not beat B, shuffled or not")


def band_tick(g):
    """'far (400-1000 bp)' -> 'far' over '0.4-1 kb': short enough for four groups at 7 pt."""
    import re
    name, _, rng_ = g.partition(" (")
    rng_ = rng_.rstrip(")")
    m = re.fullmatch(r"(\d+)-(\d+) bp", rng_)
    if m and int(m.group(2)) >= 1000:
        rng_ = "{:g}-{:g} kb".format(int(m.group(1)) / 1000, int(m.group(2)) / 1000)
    return "{}\n{}".format(name, rng_) if rng_ else name


def panel_d(ax, sh, rows):
    groups = sh.get("groups", {})
    names = list(groups)
    if not names:
        ax.text(0.5, 0.5, "no band-group shuffles", ha="center", transform=ax.transAxes)
        return
    drop = np.array([groups[g]["mean_drop"] for g in names], float)
    ap_ = [np.array(groups[g]["ap"], float) for g in names]
    real = sh["stacked"]["real"]
    lo = np.array([real - np.percentile(v, 97.5) for v in ap_])
    hi = np.array([real - np.percentile(v, 2.5) for v in ap_])
    x = np.arange(len(names))
    ax.axhline(0, color=GREY, lw=0.8, zorder=1)
    jd = real - np.mean(sh["stacked"]["joint_null"])
    ax.axhline(jd, color=COL["C"], lw=0.9, ls="--", zorder=1)
    ax.text(0.03, jd, " all bands shuffled", color=COL["C"], fontsize=SIZES[1], va="bottom", ha="left",
            transform=ax.get_yaxis_transform())                 # x in axes fraction: clear of the y axis
    ax.errorbar(x, drop, yerr=[drop - lo, hi - drop], fmt="o", ms=4.5, color=COL["C"], ecolor=COL["C"],
                elinewidth=1, capsize=0, zorder=3)
    for g, d_, l_, h_ in zip(names, drop, lo, hi):
        rows.append({"panel": "d", "set": g, "AP_drop": d_, "lo": l_, "hi": h_, "p_gauss": groups[g].get("p_gauss"),
                     "n_perm": len(groups[g]["ap"])})
    ax.set_xticks(x)
    ax.set_xticklabels([band_tick(g) for g in names])
    ax.set_ylabel("AP lost when shuffled")
    ax.margins(x=0.08)
    top = max(jd, float(np.nanmax(hi)))
    bot = min(0.0, float(np.nanmin(lo)))
    ax.set_ylim(bot - 0.06 * (top - bot), top + 0.25 * (top - bot))
    sig = [g for g in names if (groups[g].get("p_gauss") or 1) < 0.05 and groups[g]["mean_drop"] > 0]
    ax.set_title("Arrangement matters at {}".format(sig[0].split(" (")[1].rstrip(")")) if len(sig) == 1 else
                 "Arrangement matters in {} band groups".format(len(sig)) if sig else "No band group's arrangement matters")


def supp_profile(plt, sp, path):
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    prof = sp["profile"]
    bands = [k for k in prof if k.endswith(" bp")]
    est = np.array([prof[b]["est"] for b in bands], float)
    lo = np.array([prof[b]["ci"][0] if prof[b]["ci"][0] is not None else np.nan for b in bands], float)
    hi = np.array([prof[b]["ci"][1] if prof[b]["ci"][1] is not None else np.nan for b in bands], float)
    x = np.arange(len(bands))
    ax.axhline(0, color=GREY, lw=0.8, zorder=1)
    ax.errorbar(x, est, yerr=[est - lo, hi - est], fmt="o", ms=4, color=COL["B"], ecolor=COL["B"], elinewidth=1,
                capsize=0, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels([b.replace(" bp", "") for b in bands], rotation=45, ha="right")
    ax.set_xlabel("Flank band (bp from motif edge)")
    ax.set_ylabel("AP gained over A")
    ax.margins(x=0.05)
    best = bands[int(np.nanargmax(est))] if np.isfinite(est).any() else None
    ax.set_title("Band methylation adds most at {}".format(best) if best and lo[bands.index(best)] > 0
                 else "No band adds information alone")
    fig.savefig(path)
    plt.close(fig)
    return pd.DataFrame({"band": bands, "dAP_vs_A": est, "lo": lo, "hi": hi})


def overlap_check(fig, path):
    """Plain-matplotlib version of a layout check: texts whose boxes overlap, and text below 7 pt."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    from matplotlib.text import Text
    ticklabels = set()
    drawn = []
    for ax in fig.axes:
        for axis, k in ((ax.xaxis, 0), (ax.yaxis, 1)):
            lo, hi = sorted(axis.get_view_interval())
            for t in axis.get_ticklabels():
                ticklabels.add(id(t))
                if lo - 1e-12 <= t.get_position()[k] <= hi + 1e-12:
                    drawn.append(t)
    texts = [t for t in fig.findobj(Text) if id(t) not in ticklabels and t.get_visible() and str(t.get_text()).strip()]
    texts += [t for t in drawn if t.get_visible() and str(t.get_text()).strip()]
    boxes = []
    for t in texts:
        try:
            boxes.append((t, t.get_window_extent(r)))
        except Exception:
            pass
    over = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            if a.overlaps(b) and a.width > 0 and b.width > 0:
                over.append((boxes[i][0].get_text()[:30], boxes[j][0].get_text()[:30]))
    small = sorted({t.get_text()[:30] for t, _ in boxes if t.get_fontsize() < 7})
    print("  layout check: {} overlapping text pairs{}; {} texts below 7 pt".format(
        len(over), (": " + "; ".join("'{}' / '{}'".format(*o) for o in over[:6])) if over else "", len(small)))
    from PIL import Image
    im = Image.open(path)
    dpi = im.info.get("dpi", (400,))[0] or 400
    print("  saved width {:.2f} in (target 7.2 in for a full page width)".format(im.size[0] / dpi))
    return over


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--context", default="K562_5aza")
    a = ap.parse_args()
    R.start_report("R09_figure")
    k562 = R.load_json(R.need(R.out(a.context, "R06_models.json"), "run R06_models.py"))
    sh = R.load_json(R.out(a.context, "R07_shuffle.json"))
    sp = R.load_json(R.out(a.context, "R08_spacing.json"))
    ext = external_results()
    plt = style()
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.4))
    rows = []
    panel_a(axs[0, 0], k562, ext, rows)
    panel_b(axs[0, 1], k562, ext, rows)
    if sh:
        panel_c(axs[1, 0], sh, rows)
    else:
        axs[1, 0].text(0.5, 0.5, "run R07_shuffle.py", ha="center", transform=axs[1, 0].transAxes)
    if sh:
        panel_d(axs[1, 1], sh, rows)
    else:
        axs[1, 1].text(0.5, 0.5, "run R07_shuffle.py", ha="center", transform=axs[1, 1].transAxes)
    for ax, s in zip(axs.ravel(), "abcd"):
        letter(ax, s)
    fig.subplots_adjust(hspace=0.78, wspace=0.45)
    os.makedirs(R.out("figures"), exist_ok=True)
    path = R.out("figures", "reactivation_main.png")
    fig.savefig(path)
    overlap_check(fig, path)
    pd.DataFrame(rows).to_csv(R.out("figures", "figure_data.csv"), index=False, float_format="%.6g")
    if sp:
        prof = supp_profile(plt, sp, R.out("figures", "reactivation_supp_band_profile.png"))
        prof.to_csv(R.out("figures", "supp_band_profile_data.csv"), index=False, float_format="%.6g")
    b = k562["bootstrap"]
    notes = [
        "Silent CTCF motifs: MA0139.1 hits (relative score >= 0.80) with no untreated CTCF peak within 200 bp in any "
        "untreated K562 data set, outside the ENCODE blacklist, mappable, with >= 5 measured CpGs within 1 kb.",
        "Gained: treated peak within 200 bp in >= 1 replicate, pooled log2 fold change >= 1 and >= 0.58 in every "
        "treated replicate; silent: no treated peak and log2 < 0.58; ambiguous sites excluded.",
        "K562: n = {:,} motifs, {:,} gained; out-of-fold predictions from 5 chromosome-grouped folds.".format(
            b["n"], b["n_pos"]),
        "Models: A = motif score, untreated CTCF signal, accessibility, motif methylation, CpG density, GC, read depth;"
        " B = A + methylation in 9 distance bands per side (motif +/- 2 bp excluded); C = B + solver-predicted change "
        "in search time under the demethylation scenario {} chosen inside the training chromosomes.".format(
            k562["selection"]["final"]["solver"]),
        "Intervals: 95% percentile intervals from {} resamples of 10-Mb genomic blocks.".format(b["n_boot"]),
        "Panel b: within each stratum (tertiles of motif score, accessibility and +/-1 kb methylation x motif "
        "methylation class), the top and bottom thirds of C's out-of-fold prediction; both groups therefore have the "
        "same stratum composition."]
    if sh:
        notes.append("Panel c: {} joint within-band permutations (CpG positions, motif CpGs and band means fixed); "
                     "C = cross-fitted logistic on logit(B) and the recomputed solver score; n = {:,} sites "
                     "(silent sites subsampled and weighted); p from {}.".format(
                         len(sh["stacked"]["joint_null"]), sh["n"], shuffle_p(sh["stacked"])[1]))
    with open(R.out("figures", "caption_notes.txt"), "w") as f:
        f.write("\n".join(notes) + "\n")
    print("Saved {}, figure_data.csv and caption_notes.txt".format(path))


if __name__ == "__main__":
    main()
