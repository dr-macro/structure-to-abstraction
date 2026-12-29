"""Regime tables + the average-case G1/G2 pair drawn for each arm and regime.

A regime is a band of source-graph size, not a single cell:
    small  N in  4..16   medium  N in 24..64   large  N in 96..256
which gives 7, 8 and 5 (scope x granularity) cells respectively.

For each arm and regime the script
  1. tabulates mean and median G1/G2 node and edge counts over the cells in the band, and
  2. draws the one cell-and-replicate closest to that regime's mean, so the picture is the
     average case rather than an arbitrary example.

Closeness is the Euclidean distance in log-ratio space over the four counts, which keeps
the comparison scale-fair; the replicate is then the one nearest its own cell's mean.

Drawings follow the house style: no titles, no labels, four theme colours, 400 dpi, with
and without a legend.

Usage: python regime_pairs.py
"""

import sys, json, collections
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx

import matplotlib; matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_pipeline import condition_graph, ctx_names, batch_embed, emb, OUT as SB_OUT

OUT = HERE.parent / "figures" / "graph_pairs"; OUT.mkdir(parents=True, exist_ok=True)
TAB = HERE.parent / "figdata"
TOPO, CLEV = "modular", "c3"
ARMS = [("TNL", "spine"), ("NL", "nl512"), ("HQ", "nl512")]
BANDS = [("small", 0, 16), ("medium", 17, 64), ("large", 65, 300)]
INK = "#1c1c1f"
THEMES = ["t1", "t2", "t3", "t4"]
COL = {"t1": "#00A08A", "t2": "#B40F20", "t3": "#F2AD00", "t4": "#046C9A"}
NORM = {"hormuz_energy": "t1", "hormuz": "t1", "hormuzen": "t1",
        "russia_ukraine_war": "t2", "russia_ukraine": "t2", "russia": "t2",
        "us_china_rivalry": "t3", "us_china_tech": "t3", "us_china": "t3",
        "currency_monetary": "t4", "currency": "t4"}
KEY = ["arm", "Nscope", "Ngran", "topology", "C"]


def settle(G, known):
    out = {n: known.get(n) for n in G}
    for _ in range(4):
        missing = [n for n in G if out.get(n) not in THEMES]
        if not missing:
            break
        for n in missing:
            v = collections.Counter(out[m] for m in G[n] if out.get(m) in THEMES)
            if v:
                out[n] = v.most_common(1)[0][0]
    for n in G:
        if out.get(n) not in THEMES:
            out[n] = THEMES[0]
    return out


def packed_layout(G, seed=11):
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    pos = {}
    p = nx.spring_layout(G.subgraph(comps[0]), seed=seed,
                         k=1.6 / np.sqrt(len(comps[0])), iterations=500)
    xy = np.array(list(p.values())); span = np.ptp(xy, axis=0); span[span == 0] = 1
    tall = 1.55 if len(comps) > 1 else 2.0
    for n, (x, y) in p.items():
        pos[n] = np.array([2 * (x - xy[:, 0].min()) / span[0] - 1,
                           tall * (y - xy[:, 1].min()) / span[1] + 0.05])
    per_row, dx = 8, 2.0 / 8
    for i, cset in enumerate(comps[1:]):
        cx = -1.0 + dx * (i % per_row) + dx / 2
        cy = -0.30 - 0.34 * (i // per_row)
        q = nx.spring_layout(G.subgraph(cset), seed=seed + i, iterations=120)
        qxy = np.array(list(q.values())); s = np.ptp(qxy, axis=0); s[s == 0] = 1
        for n, (x_, y_) in q.items():
            pos[n] = np.array([cx + 0.34 * dx * (2 * (x_ - qxy[:, 0].min()) / s[0] - 1),
                               cy + 0.075 * (2 * (y_ - qxy[:, 1].min()) / s[1] - 1)])
    return pos


def sizing(n, e):
    base = float(np.clip(11000 / max(n, 1), 70, 900))
    ew = float(np.clip(6.0 / np.sqrt(max(n, 1)), 0.35, 1.6))
    ea = float(np.clip(min(1.25 - 0.105 * np.log2(max(n, 2)),
                           6.0 / (max(e, 1) ** 0.45)), 0.05, 0.88))
    return base, ew, ea


handles = [Line2D([], [], marker="o", linestyle="none", markersize=11,
                  markerfacecolor=COL[t], markeredgecolor="#2b2b30", markeredgewidth=0.6,
                  label=f"theme {i + 1}") for i, t in enumerate(THEMES)]


def draw(G, tm, pos, name):
    base, ew, ea = sizing(G.number_of_nodes(), G.number_of_edges())
    for legend in (True, False):
        fig, ax = plt.subplots(figsize=(7.2, 7.7 if legend else 7.2))
        fig.patch.set_facecolor("white"); ax.set_facecolor("white")
        deg = dict(G.degree()); mx = max(max(deg.values()), 1)
        sizes = [base * (0.45 + 0.55 * deg[n] / mx) for n in G]
        nx.draw_networkx_edges(G, pos, ax=ax, width=ew, edge_color="#4a4a52", alpha=ea)
        nx.draw_networkx_nodes(G, pos, ax=ax, node_color=[COL[tm[n]] for n in G],
                               node_size=sizes, edgecolors="#2b2b30",
                               linewidths=0.5 if G.number_of_nodes() < 150 else 0.3)
        ax.set_axis_off(); ax.margins(0.03)
        if legend:
            fig.legend(handles=handles, frameon=False, fontsize=13, ncols=4,
                       labelcolor=INK, loc="lower center", bbox_to_anchor=(0.5, 0.012),
                       columnspacing=2.2, handletextpad=0.5)
            fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.075)
        else:
            fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
        fig.savefig(OUT / f"{name}{'' if legend else '_nolegend'}.png", dpi=400,
                    facecolor="white")
        plt.close(fig)


def g2_from_brief(arm, s, g, rep):
    tag = f"scbrief1000_{arm}_s{s}g{g}_{TOPO}_p0_{CLEV}_r{rep}.json"
    b = json.loads((SB_OUT / "g2" / tag).read_text(encoding="utf-8"))
    G = nx.Graph()
    for t in [x for x in b["triples"] if isinstance(x, dict)]:
        u, v = str(t.get("s", "")).lower().strip(), str(t.get("o", "")).lower().strip()
        if u and v and u != v:
            G.add_edge(u, v)
    return G


# ---------------------------------------------------------------- tables + choice
sv = pd.read_csv(HERE / "out_spine" / "g2_vs_g1.csv")
sv = sv[(sv.C == CLEV) & (sv.topology == TOPO)]
tables, chosen = {}, []
for arm, tgt in ARMS:
    q = pd.read_csv(HERE / "out_spine" / f"quotient_coverage_{tgt}_g2.csv")
    q = q[(q.C == CLEV) & (q.topology == TOPO) & (q.arm == arm)]
    m = (sv[sv.arm == arm][KEY + ["ref_nodes", "ref_edges"]]
         .merge(q[KEY + ["n_cand", "n_cand_edges"]], on=KEY))
    m["N"] = m.Nscope * m.Ngran
    m["regime"] = pd.cut(m.N, [b[1] - 1 for b in BANDS] + [BANDS[-1][2]],
                         labels=[b[0] for b in BANDS])
    cols = ["ref_nodes", "ref_edges", "n_cand", "n_cand_edges"]
    t = m.groupby("regime", observed=True)[cols].agg(["mean", "median"]).round(1)
    t.insert(0, ("cells", ""), m.groupby("regime", observed=True).size())
    tables[arm] = t

    for reg, _, _ in BANDS:
        sub = m[m.regime == reg]
        mu = sub[cols].mean()
        d = np.sqrt(((np.log(sub[cols].clip(lower=1)) - np.log(mu)) ** 2).sum(axis=1))
        pick = sub.loc[d.idxmin()]
        # the replicate closest to that cell's own G2 size
        cand = [(r, g2_from_brief(arm, int(pick.Nscope), int(pick.Ngran), r))
                for r in (0, 1, 2)]
        rep = min(cand, key=lambda rg: abs(rg[1].number_of_nodes() - pick.n_cand)
                  + abs(rg[1].number_of_edges() - pick.n_cand_edges))[0]
        chosen.append(dict(arm=arm, regime=reg, Nscope=int(pick.Nscope),
                           Ngran=int(pick.Ngran), N=int(pick.N), rep=rep,
                           g1n=int(pick.ref_nodes), g1e=int(pick.ref_edges),
                           g2n=round(pick.n_cand, 1), g2e=round(pick.n_cand_edges, 1)))
for arm in tables:
    print(f"===== {arm} =====")
    print(tables[arm].T.to_string())
    print()
ch = pd.DataFrame(chosen)
print("average-case cell drawn for each arm and regime:")
print(ch.to_string(index=False))
ch.to_csv(TAB / "regime_representatives.csv", index=False)
# ---------------------------------------------------------------- draw the pairs
print()
for c in chosen:
    arm, s, g, rep = c["arm"], c["Nscope"], c["Ngran"], c["rep"]
    topos = json.loads((SB_OUT / f"{arm}_topologies.json").read_text())
    clean, dist = condition_graph(arm, s, g, TOPO, 0.0, ctx_names(arm), topos)
    lab = {n["id"]: (dist.names.get(n["id"], {}).get(CLEV, "") or n["id"])
           for n in dist.nodes}
    theme = {n["id"]: NORM.get(n["theme"], "t1") for n in dist.nodes}
    G1 = nx.Graph(); G1.add_nodes_from(lab)
    for u, v, _ in dist.edges:
        if u in lab and v in lab and u != v:
            G1.add_edge(u, v)
    G2 = g2_from_brief(arm, s, g, rep)

    ids = sorted(lab)
    g1_txt = [str(lab[i]).lower().strip() for i in ids]
    g2_txt = list(G2.nodes)
    batch_embed(g1_txt + g2_txt)
    S = np.stack([emb(t) for t in g2_txt]) @ np.stack([emb(t) for t in g1_txt]).T
    t2 = {n: theme[ids[S[i].argmax()]] for i, n in enumerate(g2_txt)}

    draw(G1, settle(G1, theme),
         nx.spring_layout(G1, seed=3, k=1.9 / np.sqrt(G1.number_of_nodes()),
                          iterations=500), f"avg_G1_{arm}_{c['regime']}")
    draw(G2, settle(G2, t2), packed_layout(G2), f"avg_G2_{arm}_{c['regime']}")
    print(f"{arm:4} {c['regime']:7} s{s}g{g} rep{rep}   "
          f"G1 {G1.number_of_nodes():4d}n/{G1.number_of_edges():5d}e   "
          f"G2 {G2.number_of_nodes():4d}n/{G2.number_of_edges():4d}e  "
          f"({nx.number_connected_components(G2)} components)")
