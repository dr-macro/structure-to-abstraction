"""
Figure 6 (Appendix B), on Figure 5's page geometry.

The single-pass whole-brief extractor used throughout the paper (grey) against G0's own
procedure (three passes over ~240-word chunks, G0's admission rule; blue), applied to the
SAME briefs. TNL, four themes.

a, b  relations extracted and end-to-end recovery vs brief length, mean over 4-64 nodes per theme
c     recovery vs graph size with 1000-word briefs, triangles on maxima

Data: figdata/{extractor_control_length.csv, extractor_control_size.csv}
Writes: figures/fig6.{pdf,png}
"""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

HERE = Path(__file__).resolve().parent
M = HERE.parent / "figdata"
FIGS = HERE.parent / "figures"; FIGS.mkdir(exist_ok=True)
plt.rcParams["font.family"] = "Arial"
INK, GREY, BLUE, TEAL = "#1c1c1c", "#9a9aa6", "#2271B2", "#2AA58E"
SCOPE = 4
DRAW_UNION = False
cov = pd.read_csv(M / "extractor_control_size.csv")
ln = pd.read_csv(M / "extractor_control_length.csv")
c = cov[cov.Nscope == SCOPE].sort_values("Ngran"); Nc = (c.Nscope * c.Ngran).values
l = (ln[ln.Nscope == SCOPE].groupby(["extractor", "length"])
     .agg(budget=("budget", "mean"), cov=("cov_abs", "mean")).reset_index())
L = {k: l[l.extractor == k].sort_values("length") for k in ("baseline", "matched_spine", "matched_all")}
# same page and margins as Figure 5 (910 x 244 pt)
PAGE_W, PAGE_H = 910 / 72, 244 / 72
NPANELS = 3
_L0, _GAP, _R = 0.0910, 0.4007 - 0.0910 - 0.2425, 1 - 0.7108 - 0.2425
AX_W = (1 - _L0 - _R - (NPANELS - 1) * _GAP) / NPANELS
AX_LEFTS = [_L0 + i * (AX_W + _GAP) for i in range(NPANELS)]
AX_BOTTOM, AX_H = 0.2479, 0.5107
LETTER_DX, LETTER_YTOP = -0.0570, 0.8823
STY = {"base": dict(color=GREY, lw=2.1, marker="o", ms=5, alpha=0.9, zorder=2),
       "spine": dict(color=BLUE, lw=2.1, marker="o", ms=5, zorder=3),
       "union": dict(color=TEAL, lw=1.9, marker="o", ms=4.2, ls=(0, (3, 1.6)), zorder=3)}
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
# a: relations recovered vs brief length
ax = axs[0]
ax.plot(L["baseline"].length, L["baseline"].budget, **STY["base"])
ax.plot(L["matched_spine"].length, L["matched_spine"].budget, **STY["spine"])


if DRAW_UNION:
    ax.plot(L["matched_all"].length, L["matched_all"].budget, **STY["union"])


ax.set_ylim(0, 310); ax.set_yticks([0, 100, 200, 300])
ax.set_ylabel("Relations recovered in $G_2$", fontsize=10, color=INK)
ax.set_title("Relations vs. brief length", fontsize=11.5, color=INK, pad=12)
# c: recovery vs graph size, triangles on maxima
ax = axs[2]
for key, y in (("base", c.base_cov.values), ("spine", c.m_cov.values), ("union", c.u_cov.values)):
    if key == "union" and not DRAW_UNION:
        continue
    ax.plot(Nc, y, **STY[key])
    i = y.argmax()
    ax.plot(Nc[i], y[i], marker="^", markersize=11, color=STY[key]["color"],
            alpha=STY[key].get("alpha", 1), linestyle="none", zorder=4)
ax.set_xscale("log", base=2)
ax.set_xticks([16, 32, 64, 128, 256], [16, 32, 64, 128, 256])
ax.set_xlim(13, 316); ax.minorticks_off()
ax.set_xlabel("Graph size (nodes)", fontsize=10, color=INK)
ax.set_ylim(0, 0.2155); ax.set_yticks([0.00, 0.06, 0.12, 0.18], ["0.00", "0.06", "0.12", "0.18"])
ax.set_ylabel("Share of edges recovered", fontsize=10, color=INK)
ax.set_title("Recovery vs. graph size", fontsize=11.5, color=INK, pad=12)
# b: recovery vs brief length
ax = axs[1]
ax.plot(L["baseline"].length, L["baseline"]["cov"], **STY["base"])
ax.plot(L["matched_spine"].length, L["matched_spine"]["cov"], **STY["spine"])


if DRAW_UNION:
    ax.plot(L["matched_all"].length, L["matched_all"]["cov"], **STY["union"])


ax.set_ylim(0, 0.2155); ax.set_yticks([0.00, 0.06, 0.12, 0.18], ["0.00", "0.06", "0.12", "0.18"])
ax.set_ylabel("Share of edges recovered", fontsize=10, color=INK)
ax.set_title("Recovery vs. brief length", fontsize=11.5, color=INK, pad=12)




for ax in (axs[0], axs[1]):
    ax.set_xticks([0, 500, 1000, 1500, 2000]); ax.set_xlim(0, 2150)
    ax.set_xlabel("Brief length (words)", fontsize=10, color=INK)
handles = [Line2D([], [], color=GREY, lw=2.1, marker="o", ms=5, alpha=0.9),
           Line2D([], [], color=BLUE, lw=2.1, marker="o", ms=5),
           Line2D([], [], color=TEAL, lw=1.9, marker="o", ms=4.2, ls=(0, (3, 1.6)))]
labels = ["single pass, whole brief (paper)", "G$_0$'s extractor: 3 passes, chunked",
          "G$_0$'s extractor: union of passes"]


if not DRAW_UNION:
    handles, labels = handles[:2], labels[:2]


axs[1].legend(handles, labels, frameon=False, fontsize=8.0, loc="upper left",
              bbox_to_anchor=(-0.02, 1.04), labelspacing=0.35, handlelength=1.7, labelcolor=INK)
fig.savefig(FIGS / "fig6.pdf", facecolor="white")
fig.savefig(FIGS / "fig6.png", dpi=300, facecolor="white")
print("wrote", FIGS / "fig6.pdf")
