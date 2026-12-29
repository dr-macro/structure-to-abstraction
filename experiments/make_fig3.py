"""
Figure 3 of the paper, rebuilt from the figure CSVs with the graph-construction
methods relabelled TNL / ACG / DCG (the CSVs still say TNL / NL / HQ: NL = concept
graphs, union = ACG; HQ = concept graphs, direct = DCG).

Same page geometry, fonts and panel letters as Figure 6
(910 x 244 pt, Arial, three panels). Colours follow the published Figure 3.

a  relations extracted (G2 edges) vs source-graph edges, log-log, one series per
   construction method, dashed identity line, tan band = mean +- SD over graphs with
   more than 150 edges ("~100 relations").
b  G2 edges vs graph size at four brief lengths (mean +- SD over arm x scope cells),
   dashed = mean source-graph edges.
c  precision G2 -> G1 vs graph size at the four lengths.

Data: figdata/{budget_by_edges.csv, brief_length_by_size.csv}
Writes: figures/fig3.{pdf,png}
"""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FIGDATA = HERE.parent / "figdata"
FIGS = HERE.parent / "figures"; FIGS.mkdir(exist_ok=True)
plt.rcParams["font.family"] = "Arial"
INK = "#1c1c1c"
ARMS = {"TNL": ("TNL", "#3C2F70", "o"),
        "NL":  ("ACG", "#1E8C6E", "s"),
        "HQ":  ("DCG", "#E8853A", "^")}
LENS = [130, 600, 1000, 2000]
LEN_COL = {130: "#2E9EC0", 600: "#1E8C6E", 1000: "#F0B429", 2000: "#D7382B"}
LEN_MK = {130: "o", 600: "s", 1000: "P", 2000: "D"}
gen = pd.read_csv(FIGDATA / "budget_by_edges.csv")
coll = pd.read_csv(FIGDATA / "brief_length_by_size.csv")
PAGE_W, PAGE_H = 910 / 72, 244 / 72
AX_LEFTS = [0.0910, 0.4007, 0.7108]
AX_BOTTOM, AX_W, AX_H = 0.2479, 0.2425, 0.5107
LETTER_DX, LETTER_YTOP = -0.0570, 0.8823
fig = plt.figure(figsize=(PAGE_W, PAGE_H))
fig.patch.set_facecolor("white")
axs = [fig.add_axes([lx, AX_BOTTOM, AX_W, AX_H]) for lx in AX_LEFTS]
for ax, lx, letter in zip(axs, AX_LEFTS, "abc"):
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK); ax.spines[s].set_linewidth(1.0)
    ax.tick_params(colors=INK, labelsize=10, length=3, width=1.0)
    fig.text(lx + LETTER_DX, LETTER_YTOP, letter, fontsize=13.5, fontweight="bold",
             color=INK, ha="left", va="top")
# a: relations extracted vs source edges
ax = axs[0]
big = gen[gen.G1_edges > 150]
mu, sd = big.relations_alleged_by_G2.mean(), big.relations_alleged_by_G2.std()
lim = np.array([3, 3200])
ax.plot(lim, lim, color="#9a9aa6", lw=1.2, ls=(0, (4, 3)), zorder=1)
ax.axhspan(mu - sd, mu + sd, color="#f2e6d8", alpha=0.9, zorder=0)
ax.text(4.2, mu, f"~{mu:.0f} relations", fontsize=8, color=INK, ha="left", va="center", zorder=6)
for arm, (lab, col, mk) in ARMS.items():
    s = gen[gen.arm == arm].sort_values("G1_edges")
    ax.plot(s.G1_edges, s.relations_alleged_by_G2, color=col, lw=1.8, marker=mk, ms=5.5,
            markeredgecolor="white", markeredgewidth=0.8, zorder=3, label=lab)
ax.set_xscale("log", base=2); ax.set_yscale("log", base=2)
ax.set_xticks([4, 32, 256, 2048], [4, 32, 256, "2k"]); ax.minorticks_off()
ax.set_yticks([4, 64, 1024], [4, 64, "1k"])
ax.set_xlim(3.2, 3400); ax.set_ylim(3.2, 3400)
ax.set_xlabel("$G_1$ edges", fontsize=10, color=INK)
ax.set_ylabel("$G_2$ edges", fontsize=10, color=INK)
ax.set_title("Relations extracted saturate", fontsize=11.5, color=INK, pad=12)
ax.legend(frameon=False, fontsize=8.5, loc="lower right", labelcolor=INK, handlelength=1.6,
          labelspacing=0.3)
# b: G2 edges vs graph size at four brief lengths
ax = axs[1]
e = coll.groupby("graph_size_nodes")[["edges_mean"]].first()
ax.plot(e.index, e.edges_mean, color="#9a9aa6", lw=1.3, ls=(0, (4, 3)), zorder=2, label="Source graph")
for L in LENS:
    s = coll[coll.brief_length_words == L].sort_values("graph_size_nodes")
    ax.errorbar(s.graph_size_nodes, s.k_mean, yerr=s.k_sd, color=LEN_COL[L], marker=LEN_MK[L],
                ms=5.5, lw=1.8, capsize=2.5, elinewidth=1.0, markeredgecolor="white",
                markeredgewidth=0.8, zorder=3, label=f"{L}w")
ax.set_xscale("log", base=2); ax.set_yscale("log", base=10)
ax.set_xticks([4, 16, 64, 256], [4, 16, 64, 256]); ax.minorticks_off()
ax.set_yticks([5, 30, 200], [5, 30, 200])
ax.set_xlim(3.2, 316); ax.set_ylim(3.5, 600)
ax.set_xlabel("$G_1$ nodes", fontsize=10, color=INK)
ax.set_ylabel("$G_2$ edges", fontsize=10, color=INK)
ax.set_title("Modest gains with summary word length", fontsize=11.5, color=INK, pad=12)
ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncols=2, labelcolor=INK,
          columnspacing=1.0, handlelength=1.6, labelspacing=0.3, bbox_to_anchor=(-0.02, 1.04))
# c: precision vs graph size at four brief lengths
ax = axs[2]
for L in LENS:
    s = coll[coll.brief_length_words == L].sort_values("graph_size_nodes")
    ax.errorbar(s.graph_size_nodes, s.precision_mean, yerr=s.precision_sd, color=LEN_COL[L],
                marker=LEN_MK[L], ms=5.5, lw=1.8, capsize=2.5, elinewidth=1.0,
                markeredgecolor="white", markeredgewidth=0.8, zorder=3, label=f"{L}w")
ax.set_xscale("log", base=2)
ax.set_xticks([4, 16, 64, 256], [4, 16, 64, 256]); ax.minorticks_off()
ax.set_xlim(3.2, 316); ax.set_ylim(0, 1.05); ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
ax.set_xlabel("$G_1$ nodes", fontsize=10, color=INK)
ax.set_ylabel("Precision $G_2 \\rightarrow G_1$", fontsize=10, color=INK)
ax.set_title("Share of $G_2$ edges that are real\nedges of $G_1$", fontsize=11.5, color=INK, pad=8)
ax.legend(frameon=False, fontsize=8.5, loc="lower left", ncols=2, labelcolor=INK,
          columnspacing=1.0, handlelength=1.6, labelspacing=0.3)
fig.savefig(FIGS / "fig3.pdf", facecolor="white")
fig.savefig(FIGS / "fig3.png", dpi=300, facecolor="white")
print("wrote", FIGS / "fig3.pdf", f"(band ~{mu:.0f} +- {sd:.0f})")
