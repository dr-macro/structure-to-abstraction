"""The peak, in all three construction methods.

Corpus recovered end to end (G2 -> G0) against source-graph size, one curve per number of
themes, rings on each maximum. Each arm is scored against its own level of abstraction:
TNL against the entity-level corpus graph, NL and HQ against the concept-level NL-512.

NL and HQ share a y scale (same reference); TNL has its own (different reference, different
denominator), so compare shapes across panels, not heights.

Modular wiring, three-word labels, clean graphs, 1000-word briefs, 3 reps. Raw shares.
Usage: python peaks_fig.py
"""

from pathlib import Path
import pandas as pd

import matplotlib; matplotlib.use("Agg")

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures"; OUT.mkdir(exist_ok=True)
INK, MUTED, GRIDC = "#1c1c1f", "#6b6b73", "#e6e6ea"
RAMP = ["#251255", "#6B1D81", "#AE347B", "#ED5A5F"]     # OKLab-validated
SCOPES = [1, 2, 3, 4]
PANELS = [("TNL", "spine", "(a)  TNL — entity graphs"),
          ("NL", "nl512", "(b)  NL — concept graphs (union)"),
          ("HQ", "nl512", "(c)  HQ — concept graphs (direct)")]
frames = {}
for t in ("spine", "nl512"):
    d = pd.read_csv(HERE / "out_spine" / f"quotient_coverage_{t}_g2.csv")
    d = d[(d.C == "c3") & (d.topology == "modular")].copy()
    d["N"] = d.Nscope * d.Ngran
    frames[t] = d
# NL and HQ share the concept-level reference, so give them a common y scale
ymax_nl512 = frames["nl512"][frames["nl512"].arm.isin(["NL", "HQ"])].cov_abs.max() * 1.15
ymax_spine = frames["spine"][frames["spine"].arm == "TNL"].cov_abs.max() * 1.15
fig, axs = plt.subplots(1, 3, figsize=(13.8, 4.15))
fig.patch.set_facecolor("white")
peaks = []
for ax, (arm, target, title) in zip(axs, PANELS):
    ax.set_facecolor("white")
    ax.grid(True, color=GRIDC, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c9c9d0")
    ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
    ax.set_xscale("log", base=2)
    ax.set_xticks([4, 8, 16, 32, 64, 128, 256], [4, 8, 16, 32, 64, 128, 256])
    ax.set_xlabel("size of the source graph G1 (nodes)", fontsize=9.5, color=INK)

    d0 = frames[target]
    d0 = d0[d0.arm == arm]
    refe = int(d0.ref_edges.iloc[0])
    for i, sc in enumerate(SCOPES):
        d = d0[d0.Nscope == sc].sort_values("N")
        ax.plot(d.N, d.cov_abs, color=RAMP[i], linewidth=2.0, marker="o", markersize=5.5,
                markeredgecolor="white", markeredgewidth=1.1, zorder=3,
                label=f"{sc} theme" + ("s" if sc > 1 else ""))
        pk = d.loc[d.cov_abs.idxmax()]
        ax.plot(pk.N, pk.cov_abs, marker="o", markersize=12, markerfacecolor="none",
                markeredgecolor=RAMP[i], markeredgewidth=1.5, zorder=4)
        peaks.append((arm, sc, int(pk.N), float(pk.cov_abs)))
    ax.set_ylim(0, ymax_spine if target == "spine" else ymax_nl512)
    ax.set_ylabel(f"G2 → G0:  corpus recovered end to end\n(share of G0's {refe:,} edges)",
                  fontsize=9.5, color=INK)
    ax.set_title(title, fontsize=11, color=INK, loc="left", fontweight="bold", pad=7)
axs[0].legend(frameon=False, fontsize=8, loc="lower right", ncols=2, labelcolor=INK,
              columnspacing=1.0, handlelength=1.6)
axs[1].text(0.97, 0.95, "partly self-scoring", transform=axs[1].transAxes, ha="right",
            va="top", fontsize=7.6, color=MUTED, style="italic")
lo, hi = min(p[2] for p in peaks), max(p[2] for p in peaks)
fig.suptitle("Every construction method has a best graph size", fontsize=14, color=INK,
             x=0.032, ha="left", y=0.985, fontweight="bold")
fig.text(0.032, 0.925,
         f"Rings mark each curve's maximum; all {len(peaks)} fall between N = {lo} and "
         f"{hi} nodes.  G0 = the arm's own reference (entity-level corpus graph for TNL, "
         f"concept-level NL-512 for NL and HQ),\nso heights are not comparable across "
         f"panels — only shapes are.  NL's graphs are induced subgraphs of NL-512, so that "
         f"panel is partly self-scoring.",
         fontsize=8.4, color=MUTED, ha="left", va="top")
fig.subplots_adjust(left=0.072, right=0.99, top=0.775, bottom=0.145, wspace=0.32)
p = OUT / "fig4.png"
fig.savefig(p, dpi=300, facecolor="white"); plt.close(fig)
print("wrote", p)
print(pd.DataFrame(peaks, columns=["arm", "themes", "peak_N", "value"]).to_string(index=False))
