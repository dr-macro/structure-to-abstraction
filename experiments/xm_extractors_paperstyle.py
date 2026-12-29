"""
Extractor-swap comparison, geometry-matched to the paper's fig4_ud.pdf.

Panels a/b/c = which LLM wrote the 1000-word brief; coloured lines = which LLM re-extracted
the triples; grey = the gpt-5-mini/gpt-5-mini baseline in every panel. 4-theme cells,
quotient coverage cov_abs, mean over 3 replicates, triangle on each curve's maximum.

Layout is measured from fig4_ud.pdf (910 x 244 pt page, rendered at 200 dpi):
  axes rects (fig fraction): lefts 0.0883 / 0.3981 / 0.7081, bottom 0.2479,
  width 0.2449, height 0.5107; xlim (3.08, 316) so the 4..256 ticks land at the same
  fractions; ylim scaled so the TOP tick sits exactly where the reference's top tick does
  (ours is 0.18 where theirs is 0.12 — the Claude curve needs the headroom).
  Fonts: ticks/labels 10 pt, panel title 11.5 pt, letters 13.5 pt bold.

Usage:  python xm_extractors_paperstyle.py
Writes: out_crossmodel/figs/fig5.{png,pdf}
"""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "out_crossmodel"
FIG = HERE.parent / "figures"; FIG.mkdir(exist_ok=True)
plt.rcParams["font.family"] = "Arial"
GREY = "#9a9aa6"
XCOL = {"gpt-5-mini": "#2271B2", "claude-sonnet-5": "#C63A3A",
        "gpt-4.1-mini": "#2AA58E"}
PANELS = [("a", "gpt-5-mini"), ("b", "claude-sonnet-5"), ("c", "gpt-4.1-mini")]
MODELS = ["gpt-5-mini", "claude-sonnet-5", "gpt-4.1-mini"]
# geometry measured from fig4_ud.pdf
PAGE_W, PAGE_H = 910 / 72, 244 / 72          # exactly 910 x 244 pt
AX_LEFTS = [0.0910, 0.4007, 0.7108]
AX_BOTTOM, AX_W, AX_H = 0.2479, 0.2425, 0.5107
LETTER_DX, LETTER_YTOP = -0.0570, 0.8823     # fig-fraction offset of the bold letter
XLIM = (3.24, 315.6)                          # puts ticks 4/16/64/256 at the ref fractions
YLIM = (0, 0.2155)                            # top tick (0.18) at the ref top-tick fraction
YTICKS = [0.00, 0.06, 0.12, 0.18]
df = pd.read_csv(OUT / "xm_quotient.csv")
df = df[df.Nscope == 4]


def curve(sm, xt):
    sub = df[(df.summarizer == sm) & (df.extractor == xt)]
    return sub.groupby("N").cov_abs.mean().sort_index()


base = curve("gpt-5-mini", "gpt-5-mini")
fig = plt.figure(figsize=(PAGE_W, PAGE_H))
fig.patch.set_facecolor("white")
axs = [fig.add_axes([lx, AX_BOTTOM, AX_W, AX_H]) for lx in AX_LEFTS]
for ax, lx, (letter, model) in zip(axs, AX_LEFTS, PANELS):
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#1c1c1c")
        ax.spines[s].set_linewidth(1.0)
    ax.tick_params(colors="#1c1c1c", labelsize=10, length=3, width=1.0)

    ax.plot(base.index, base.values, color=GREY, linewidth=2.1, marker="o",
            markersize=5, alpha=0.85, zorder=2)
    ax.plot(base.idxmax(), base.max(), marker="^", markersize=11, color=GREY,
            alpha=0.85, linestyle="none", zorder=2)
    for xt in MODELS:
        if model == "gpt-5-mini" and xt == "gpt-5-mini":
            continue                       # identical to the grey baseline
        cur = curve(model, xt)
        if cur.empty:
            continue                       # gpt-4.1-mini -> claude: credit-gap rows
        ax.plot(cur.index, cur.values, color=XCOL[xt], linewidth=2.1, marker="o",
                markersize=5, zorder=3)
        ax.plot(cur.idxmax(), cur.max(), marker="^", markersize=11, color=XCOL[xt],
                linestyle="none", zorder=4)

    ax.set_xscale("log", base=2)
    ax.set_xticks([4, 16, 64, 256], [4, 16, 64, 256])
    ax.set_xlim(*XLIM)
    ax.minorticks_off()
    ax.set_ylim(*YLIM)
    ax.set_yticks(YTICKS, [f"{t:.2f}" for t in YTICKS])
    ax.set_xlabel("Graph size (nodes)", fontsize=10, color="#1c1c1c")
    ax.set_ylabel("Share of edges recovered", fontsize=10, color="#1c1c1c")
    ax.set_title(model, fontsize=11.5, color="#1c1c1c", pad=12)
    fig.text(lx + LETTER_DX, LETTER_YTOP, letter, fontsize=13.5, fontweight="bold",
             color="#1c1c1c", ha="left", va="top")
handles = ([Line2D([], [], color=GREY, lw=2.1, marker="o", ms=5, alpha=0.85)]
           + [Line2D([], [], color=XCOL[m], lw=2.1, marker="o", ms=5) for m in MODELS])
labels = ["baseline (5-mini/5-mini)"] + [f"extract: {m}" for m in MODELS]
axs[0].legend(handles, labels, frameon=False, fontsize=8.5, loc="lower left",
              bbox_to_anchor=(0.02, -0.015), labelspacing=0.35, handlelength=1.7,
              labelcolor="#1c1c1c")
p = FIG / "fig5.png"
fig.savefig(p, dpi=300, facecolor="white")
print("wrote", p)
pp = FIG / "fig5.pdf"
fig.savefig(pp, facecolor="white")
print("wrote", pp)
