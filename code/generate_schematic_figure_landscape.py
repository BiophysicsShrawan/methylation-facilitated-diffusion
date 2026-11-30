#!/usr/bin/env python3
"""
Study-design figure (Figure 1), landscape layout.
  A  Facilitated-diffusion model on a methylation-derived energy landscape.
  B  Locus panel: 6 named genes + 178 blind control loci on 23 chromosomes,
     positions taken from genomewide_full_panel_results.csv (hg38).

Usage:  python generate_schematic_figure.py genomewide_full_panel_results.csv [out_prefix]
Writes  <out_prefix>.png (600 dpi), .pdf, .tiff
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter1d

csv = sys.argv[1] if len(sys.argv) > 1 else "genomewide_full_panel_results.csv"
out = sys.argv[2] if len(sys.argv) > 2 else "fig0_study_design"

# hg38 chromosome lengths (bp)
HG38 = {"chr1": 248956422, "chr2": 242193529, "chr3": 198295559, "chr4": 190214555,
        "chr5": 181538259, "chr6": 170805979, "chr7": 159345973, "chr8": 145138636,
        "chr9": 138394717, "chr10": 133797422, "chr11": 135086622, "chr12": 133275309,
        "chr13": 114364328, "chr14": 107043718, "chr15": 101991189, "chr16": 90338345,
        "chr17": 83257441, "chr18": 80373285, "chr19": 58617616, "chr20": 64444167,
        "chr21": 46709983, "chr22": 50818468, "chrX": 156040895}
order = list(HG38)

BLUE, PURPLE, RED, GREY = "#2B5C8A", "#7B3A8E", "#D62728", "#C8C8C8"
TIERS = {"peak_anchored":   ("Accessibility-anchored", "s", "#3C9A7B"),
         "promoter_anchored": ("Promoter-anchored",    "D", "#D08A2A"),
         "random_control":  ("Blind random",           "^", "#8A8A8A")}

d = pd.read_csv(csv)
d = d[d.chrom.isin(order)].copy()
n_genes = int((d.tier == "gene").sum())
n_ctrl = int((d.tier != "gene").sum())
n_chr = d.chrom.nunique()
counts = d[d.tier != "gene"].tier.value_counts().to_dict()
n_orig = int(((d.tier != "gene") & (d.chromosome_scope == "original_6chr")).sum())
n_ext = int(((d.tier != "gene") & (d.chromosome_scope != "original_6chr")).sum())

plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
                     "font.size": 9})
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap
LIGHT = "#F3EEF7"

fig = plt.figure(figsize=(12.0, 7.6))
gs = fig.add_gridspec(2, 2, height_ratios=[2.0, 3.9], width_ratios=[4.0, 1.15],
                      hspace=0.28, wspace=0.26, left=0.045, right=0.985, top=0.945, bottom=0.07)

# ------------------------------------------------------------ panel A
ax = fig.add_subplot(gs[0, :])
ax.set_xlim(0, 100); ax.set_ylim(-2.0, 7.8); ax.axis("off")
rng = np.random.default_rng(7)
x = np.linspace(0, 100, 1000)
f = gaussian_filter1d(rng.random(1000), 22, mode="reflect")
f = (f - f.min()) / (f.max() - f.min())
U = 4.2 * f + 0.15
ax.fill_between(x, 0, U, color=PURPLE, alpha=0.14, lw=0)
ax.plot(x, U, color=PURPLE, lw=2.0)
ax.plot([0, 100], [0, 0], color="#333333", lw=3, zorder=1, solid_capstyle="round")

# CpG methylation ticks under the DNA (colour = methylation level f)
cm = LinearSegmentedColormap.from_list("m", ["#E6E0EE", PURPLE])
xs_c = np.sort(rng.uniform(1, 99, 70))
for xc in xs_c:
    v = f[int(xc * 9.99)]
    ax.plot([xc, xc], [-0.15, -0.62], color=cm(v), lw=2.0, solid_capstyle="butt")
    ax.plot(xc, -0.7, "o", ms=3.2, color=cm(v), mec="none")
ax.text(50, -1.45, "CpG sites, shaded by measured methylation (ENCODE WGBS)", ha="center",
        fontsize=8, color="#555", style="italic")

def prot(xc, y=0.0):
    ax.plot(xc, y, "o", ms=10, mfc=BLUE, mec="white", mew=1.5, zorder=5)
slide1 = [6, 13, 20, 27]; slide2 = [62, 69, 76, 83, 90]
for xs in slide1 + slide2:
    prot(xs)
for xs in slide1[:-1] + slide2[:-1]:
    ax.annotate("", xy=(xs + 5.3, 0), xytext=(xs + 1.9, 0),
                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.5, mutation_scale=10))
ax.annotate("", xy=(62, 0.4), xytext=(27.6, 0.4),
            arrowprops=dict(arrowstyle="-|>", color=RED, lw=2.0, ls="--",
                            connectionstyle="arc3,rad=-0.36", mutation_scale=14))
ax.text(16.5, 1.1, "1D sliding", color=BLUE, fontsize=10.5, fontweight="bold", ha="center")
ax.text(44.5, 7.0, "3D bulk diffusion", color=RED, fontsize=10.5, fontweight="bold", ha="center")
ax.text(44.5, 6.25, r"$k_{\mathrm{off}}(x)=k_{\mathrm{off},0}\,e^{+U(x)}$", color=RED, fontsize=9.5, ha="center")
ax.text(44.5, 5.55, r"$k_{\mathrm{on}}$ constant", color=RED, fontsize=9.5, ha="center")
pk = 700 + int(np.argmax(U[700:900]))
ax.annotate("methylation-derived roughness\n" r"$U(x)=U_{\max}\,f(x)$", xy=(x[pk], U[pk]),
            xytext=(83, 6.6), color=PURPLE, fontsize=9.5, ha="center", va="center",
            arrowprops=dict(arrowstyle="-", color=PURPLE, lw=1.0))
box = FancyBboxPatch((0.5, 5.35), 24.5, 2.0, boxstyle="round,pad=0.25,rounding_size=0.5",
                     fc=LIGHT, ec="none")
ax.add_patch(box)
#ax.text(1.8, 6.75, "Sliding on the landscape", fontsize=9, fontweight="bold", color="#333", va="center")
#ax.text(1.8, 6.05, r"$D(x)=D_0\,e^{-U(x)}$", fontsize=11, va="center")
#ax.text(3.0, 6.75, "Sliding on the landscape", fontsize=9, fontweight="bold", color="#333",ha="center", va="center")
#ax.text(3.0, 6.05, r"$D(x)=D_0\,e^{-U(x)}$", fontsize=11, ha="center",va="center")
ax.add_patch(box)

# Get the box's actual horizontal center
x_center = box.get_x() + box.get_width() / 2

ax.text(
    x_center, 6.75,
    "Sliding on the landscape",
    fontsize=9,
    fontweight="bold",
    color="#333",
    ha="center",
    va="center"
)

ax.text(
    x_center, 6.05,
    r"$D(x)=D_0\,e^{-U(x)}$",
    fontsize=11,
    ha="center",
    va="center"
)

# ------------------------------------------------------------ panel B : ideogram
bx = fig.add_subplot(gs[1, 0])
n = len(order)
mb = 1e6
for i, c in enumerate(order):
    L = HG38[c] / mb
    bx.plot([i, i], [0, L], color="#B9B9C4", lw=11.5, solid_capstyle="round", zorder=1)
    bx.plot([i, i], [0, L], color="#E6E6EC", lw=9.5, solid_capstyle="round", zorder=1.1)
#bx.set_xlim(-0.9, n - 0.1); bx.set_ylim(268, -22)
bx.set_xlim(-0.9, n - 0.1); bx.set_ylim(268, -42)
bx.set_xticks(range(n)); bx.set_xticklabels([c.replace("chr", "") for c in order], fontsize=8.5)
bx.set_ylabel("Position (Mb, hg38)")
bx.set_xlabel("Chromosome")
bx.set_yticks([0, 50, 100, 150, 200, 250])
for s in ("top", "right", "bottom"):
    bx.spines[s].set_visible(False)
bx.tick_params(axis="x", length=0, pad=3)
bx.grid(axis="y", color="#EEEEEE", lw=0.6, zorder=0); bx.set_axisbelow(True)
bx.text(-0.9, -34, "", fontsize=1)

LANE = {"peak_anchored": -0.42, "random_control": 0.0, "promoter_anchored": 0.42}
for t, (lab, mk, col) in TIERS.items():
    s = d[d.tier == t]
    pos = (s.start + s.end) / 2 / mb
    xx = np.array([order.index(c) for c in s.chrom]) + LANE[t]
    bx.scatter(xx, pos, marker=mk, s=26, c=col, edgecolors="white", linewidths=0.5, zorder=3)
'''
g = d[d.tier == "gene"]
for _, r in g.iterrows():
    xi, py = order.index(r.chrom), (r.start + r.end) / 2 / mb
    bx.scatter(xi, py, s=95, c=BLUE, edgecolors="white", linewidths=1.2, zorder=6)
    right = r.locus not in ("ACTB", "SOCS1")
    bx.annotate(r.locus, (xi, py), xytext=((10, 0) if right else (-10, 0)), textcoords="offset points",
                ha="left" if right else "right", va="center", fontsize=8, style="italic",
                fontweight="bold", color=BLUE, zorder=7,
                bbox=dict(fc="white", ec=BLUE, lw=0.6, alpha=0.92, pad=1.6, boxstyle="round,pad=0.25"))

g = d[d.tier == "gene"]
LABEL_POS = {"ACTB": (5.55, -25), "MYC": (7.35, -46), "GAPDH": (11.0, -25),
             "SOCS1": (15.35, -25), "CD19": (16.05, -46), "MPO": (16.75, -25)}
for _, r in g.iterrows():
    xi, py = order.index(r.chrom), (r.start + r.end) / 2 / mb
    bx.scatter(xi, py, s=95, c=BLUE, edgecolors="white", linewidths=1.2, zorder=6)
    lx, ly = LABEL_POS.get(r.locus, (xi, -25))
    bx.annotate(r.locus, (xi, py), xytext=(lx, ly), textcoords="data", ha="center", va="center",
                fontsize=8.5, style="italic", fontweight="bold", color=BLUE, zorder=7,
                arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.8, shrinkA=6, shrinkB=5,
                                relpos=(0.5, 0.0)),
                bbox=dict(fc="white", ec=BLUE, lw=0.6, pad=1.4, boxstyle="round,pad=0.25"))
'''

g = d[d.tier == "gene"]
for _, r in g.iterrows():
    xi, py = order.index(r.chrom), (r.start + r.end) / 2 / mb
    bx.scatter(xi, py, s=95, c=BLUE, edgecolors="white", linewidths=1.2, zorder=6)

names = g.groupby("chrom")["locus"].apply(lambda s: " / ".join(s))   # chr16 -> "SOCS1 / CD19"
for c, txt in names.items():
    xi = order.index(c)
    bx.plot([xi, xi], [-6, -17], color=BLUE, lw=1.0, zorder=2)        # short straight stem
    bx.text(xi, -22, txt, ha="center", va="bottom", fontsize=8, style="italic",
            fontweight="bold", color=BLUE, zorder=7)


h = [Line2D([], [], marker="o", ls="", ms=9, mfc=BLUE, mec="white", label=f"Named gene (n={n_genes})")]
for t, (lab, mk, col) in TIERS.items():
    h.append(Line2D([], [], marker=mk, ls="", ms=6.5, mfc=col, mec="white", label=f"{lab} (n={counts.get(t, 0)})"))
bx.legend(handles=h, loc="lower right", bbox_to_anchor=(1.0, 0.0), ncol=1, frameon=True, fontsize=8.5,
          title="Locus class", title_fontsize=9, borderpad=0.8, framealpha=0.95, edgecolor="#DDD")

# ------------------------------------------------------------ panel C : composition
cx = fig.add_subplot(gs[1, 1])
tiers = list(TIERS)
orig = [int(((d.tier == t) & (d.chromosome_scope == "original_6chr")).sum()) for t in tiers]
ext = [int(((d.tier == t) & (d.chromosome_scope != "original_6chr")).sum()) for t in tiers]
yy = np.arange(len(tiers))[::-1]
cx.barh(yy, orig, color=[TIERS[t][2] for t in tiers], height=0.58, edgecolor="white")
cx.barh(yy, ext, left=orig, color=[TIERS[t][2] for t in tiers], height=0.58, alpha=0.45, edgecolor="white")
for y, o, e in zip(yy, orig, ext):
    cx.text(o / 2, y, str(o), ha="center", va="center", color="white", fontsize=8, fontweight="bold")
    cx.text(o + e / 2, y, str(e), ha="center", va="center", color="#222", fontsize=8)
    cx.text(o + e + 2, y, str(o + e), ha="left", va="center", fontsize=9, fontweight="bold")
cx.set_yticks(yy); cx.set_yticklabels(["Accessibility-\nanchored", "Promoter-\nanchored", "Blind\nrandom"], fontsize=8.5)
cx.set_xlim(0, 100); cx.set_xlabel("Control loci")
for s in ("top", "right"):
    cx.spines[s].set_visible(False)
cx.tick_params(axis="y", length=0)
cx.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc="#777", ec="none", label=f"original 6 chr ({n_orig})"),
                   plt.Rectangle((0, 0), 1, 1, fc="#777", alpha=0.45, ec="none", label=f"added chr ({n_ext})")],
          loc="center right", fontsize=7.5, frameon=False, bbox_to_anchor=(1.02, 0.30))

# panel letters / titles
def title(ax_, letter, text, dy=0.012):
    pb = ax_.get_position()
    fig.text(pb.x0 - 0.036 if letter != "C" else pb.x0 - 0.01, pb.y1 + dy, letter, fontsize=16, fontweight="bold", va="bottom")
    fig.text(pb.x0 + (0.0 if letter != "C" else 0.018), pb.y1 + dy, text, fontsize=10.5, fontweight="bold", va="bottom")
title(ax, "A", "Facilitated-diffusion model on a methylation-derived energy landscape", 0.0)
title(bx, "B", f"{n_genes} named genes + {n_ctrl} control loci chosen blind to gene identity, across {n_chr} chromosomes")
title(cx, "C", "Panel composition")

for ext_, kw in (("png", dict(dpi=600)), ("pdf", {}), ("tiff", dict(dpi=300))):
    fig.savefig(f"{out}.{ext_}", facecolor="white", **kw)
print(f"{out}: {n_genes} genes + {n_ctrl} controls ({n_orig} original-6-chr + {n_ext} new) on {n_chr} chromosomes; tiers {counts}")
