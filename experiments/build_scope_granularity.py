"""
Nscope x Ngranularity graph matrix from the existing reservoirs.

Distinction: Ngranularity = nodes PER core (how deep each theme goes, by within-theme
importance rank); Nscope = how many core graphs are merged (nested theme chain, so scope
effects are monotone: hormuz -> +russia -> +us_china -> +currency). The existing battery
ladder is the diagonal slice Nscope=4 x Ngranularity=N/4; this builds the full matrix
Nscope in {1,2,3,4} x Ngranularity in {4,8,16,32,64,128} per arm as induced subgraphs of
each arm's reservoir (NL graph512_modular, TNL triples_nl_modular, HQ graph_N256 ranked by
P=AS*PS). HQ caps at Ngranularity=64 (64/theme in its deepest reservoir).

Outputs: out_scope/{arm}_s{S}_g{G}.json  {arm, Nscope, Ngranularity, themes, nodes, edges}
         out_scope/index.json            per-cell n/e/components summary
Usage:   python build_scope_granularity.py [build|viz|all]
"""
from __future__ import annotations


import json, re, sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import networkx as nx

HERE = Path(__file__).resolve().parent
OUT = HERE / "out_scope"; OUT.mkdir(exist_ok=True)
FIG = OUT / "figs"; FIG.mkdir(exist_ok=True)
SCOPES = [1, 2, 3, 4]
GRANS = [4, 8, 16, 32, 64, 128]
# canonical nested chain, matched by keyword (theme ids differ slightly across arms)
CHAIN = ["hormuz", "russia", "us_china", "currency"]
CCOLOR = {"hormuz": "#d62728", "russia": "#1f77b4", "us_china": "#2ca02c", "currency": "#9467bd"}


def canon_of(theme: str) -> str:
    for c in CHAIN:
        if c in theme:
            return c
    raise ValueError(f"unmatched theme {theme}")


def _strip(s):
    return re.sub(r"^\s*\[[^\]]*\]\s*", "", str(s)).strip()


# ---- loaders: -> ({canon: [node dicts ranked by importance]}, [(u,v,strength)]) ----
def load_nl():
    g = json.loads((HERE / "out_v4" / "graph512_modular.json").read_text(encoding="utf-8"))
    ctx = json.loads((HERE / "out_v4" / "context_512.json").read_text(encoding="utf-8"))
    by: dict = {c: [] for c in CHAIN}
    for n in g["nodes"]:
        rec = ctx.get(f'{n["theme"]}::{n["cidx"]}', {})
        by[canon_of(n["theme"])].append({"id": n["id"], "theme": n["theme"], "cidx": n["cidx"],
                                         "name": _strip(rec.get("c3", n["id"]))})
    for c in CHAIN:
        by[c].sort(key=lambda nd: nd["cidx"])
    edges = [(e["u"], e["v"], int(e.get("strength", 2))) for e in g["edges"]]
    return by, edges


def load_tnl():
    g = json.loads((HERE / "out_triplesnl" / "triples_nl_modular.json").read_text(encoding="utf-8"))
    by: dict = {c: [] for c in CHAIN}
    for n in g["nodes"]:
        by[canon_of(n["theme"])].append({"id": n["id"], "theme": n["theme"], "cidx": n["cidx"],
                                         "name": n["name"]})
    for c in CHAIN:
        by[c].sort(key=lambda nd: nd["cidx"])
    edges = [(e["u"], e["v"], int(e["strength"])) for e in g["edges"]]
    return by, edges


def load_hq():
    g = json.loads((HERE / "out_resgen" / "reservoir" / "graph_N256.json").read_text(encoding="utf-8"))
    from context_hq import rank_by_theme
    by_theme = rank_by_theme(g["nodes"])
    by: dict = {c: [] for c in CHAIN}
    for theme, nds in by_theme.items():
        for i, nd in enumerate(nds):
            by[canon_of(theme)].append({"id": nd["id"], "theme": theme, "cidx": i,
                                        "name": _strip(nd["name"])})
    for c in CHAIN:
        by[c].sort(key=lambda nd: nd["cidx"])
    edges = [(e["u"], e["v"], int(e["strength"])) for e in g["edges"]]
    return by, edges


ARMS = {"NL": load_nl, "TNL": load_tnl, "HQ": load_hq}


def _stitch(nodes, sub, ncomp_before):
    """Connect stray components with minimal strength-2 bridges (as
    build_triplesnl_topologies.stitch_connect): the small component's highest-degree node
    joins the giant's highest-degree node, preferring a cross-theme anchor. Bridges are
    marked "stitch": true so they stay distinguishable from real reservoir edges."""
    theme_of = {nd["id"]: nd["theme"] for nd in nodes}
    G = nx.Graph(); G.add_nodes_from(theme_of)
    G.add_edges_from((e["u"], e["v"]) for e in sub)
    added = []
    while nx.number_connected_components(G) > 1:
        comps = sorted(nx.connected_components(G), key=len, reverse=True)
        giant, out = comps[0], comps[1]
        deg = dict(G.degree())
        o = max(out, key=lambda n: deg.get(n, 0))
        cand = [n for n in giant if theme_of[n] != theme_of[o]] or list(giant)
        anchor = max(cand, key=lambda n: deg.get(n, 0))
        G.add_edge(o, anchor)
        added.append({"u": o, "v": anchor, "strength": 2, "stitch": True})
    return sub + added, added


def _components(by, edges, cores, g):
    keep = {nd["id"] for c in cores for nd in by[c][:g]}
    G = nx.Graph(); G.add_nodes_from(keep)
    G.add_edges_from((u, v) for u, v, _ in edges if u in keep and v in keep and u != v)
    return nx.number_connected_components(G)


def build():
    """Greedy connectivity-aware chain per (arm, granularity): the canonical next core is
    taken when the merged graph stays connected; otherwise every remaining core is tried
    and the one giving the fewest components wins (chains stay nested within a column)."""
    index = []
    for arm, loader in ARMS.items():
        by, edges = loader()
        budget = {c: len(by[c]) for c in CHAIN}
        print(f"[{arm}] per-core budget: {budget}")
        for g in GRANS:
            avail = [c for c in CHAIN if budget[c] >= g]
            chain = []
            for s in SCOPES:
                remaining = [c for c in avail if c not in chain]
                if not remaining:
                    print(f"  skip s{s} g{g}: insufficient cores with >= {g} nodes")
                    continue
                pick, ncomp = remaining[0], _components(by, edges, chain + [remaining[0]], g)
                if ncomp > 1 and len(remaining) > 1:
                    # swap ONLY if some other core actually yields a CONNECTED merge —
                    # a marginal component reduction is not worth scrambling the chain
                    scored = sorted(((c, _components(by, edges, chain + [c], g))
                                     for c in remaining), key=lambda x: (x[1], CHAIN.index(x[0])))
                    if scored[0][1] == 1:
                        print(f"  s{s} g{g}: '{pick}' loose ({ncomp} comp) -> "
                              f"swapped in '{scored[0][0]}' (connected)")
                        pick, ncomp = scored[0]
                chain.append(pick)
                cores = list(chain)
                nodes = [nd for c in cores for nd in by[c][:g]]
                keep = {nd["id"] for nd in nodes}
                sub = [{"u": u, "v": v, "strength": w} for u, v, w in edges
                       if u in keep and v in keep and u != v]
                sub, stitched = _stitch(nodes, sub, ncomp) if ncomp > 1 else (sub, [])
                if stitched:
                    print(f"  s{s} g{g}: stitched {len(stitched)} bridge(s) "
                          f"({ncomp} comp -> 1)")
                payload = {"arm": arm, "Nscope": s, "Ngranularity": g, "themes": cores,
                           "n_nodes": len(nodes), "n_edges": len(sub), "n_components": 1,
                           "n_stitch": len(stitched), "nodes": nodes, "edges": sub}
                (OUT / f"{arm}_s{s}_g{g}.json").write_text(json.dumps(payload, indent=1),
                                                           encoding="utf-8")
                index.append({"arm": arm, "Nscope": s, "Ngranularity": g, "themes": "+".join(cores),
                              "n_nodes": len(nodes), "n_edges": len(sub), "n_components": 1,
                              "n_stitch": len(stitched),
                              "mean_degree": round(2 * len(sub) / max(len(nodes), 1), 2)})
        done = [r for r in index if r["arm"] == arm]
        print(f"  built {len(done)} cells")
    (OUT / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    print(f"saved {len(index)} graphs + index.json")


def viz():
    for arm in ARMS:
        cells = sorted(OUT.glob(f"{arm}_s*_g*.json"))
        if not cells:
            continue
        grans = [g for g in GRANS if (OUT / f"{arm}_s1_g{g}.json").exists()]
        fig, axes = plt.subplots(len(SCOPES), len(grans),
                                 figsize=(4.6 * len(grans), 4.3 * len(SCOPES)), squeeze=False)
        for i, s in enumerate(SCOPES):
            for j, g in enumerate(grans):
                ax = axes[i][j]
                p = OUT / f"{arm}_s{s}_g{g}.json"
                if not p.exists():
                    ax.axis("off"); continue
                d = json.loads(p.read_text(encoding="utf-8"))
                G = nx.Graph()
                G.add_nodes_from(nd["id"] for nd in d["nodes"])
                G.add_edges_from((e["u"], e["v"]) for e in d["edges"])
                pos = nx.spring_layout(G, k=1.9 / np.sqrt(max(len(G), 1)), seed=7, iterations=120)
                deg = dict(G.degree())
                real = [(e["u"], e["v"]) for e in d["edges"] if not e.get("stitch")]
                bridges = [(e["u"], e["v"]) for e in d["edges"] if e.get("stitch")]
                nx.draw_networkx_edges(G, pos, edgelist=real, ax=ax, edge_color="#bbbbbb",
                                       width=0.5, alpha=0.6)
                if bridges:
                    nx.draw_networkx_edges(G, pos, edgelist=bridges, ax=ax, edge_color="#b2182b",
                                           style="dashed", width=1.2, alpha=0.9)
                for nd_c in d["themes"]:
                    ns = [nd["id"] for nd in d["nodes"] if canon_of(nd["theme"]) == nd_c]
                    nx.draw_networkx_nodes(G, pos, nodelist=ns, node_color=CCOLOR[nd_c],
                                           node_size=[14 + 26 * np.sqrt(deg.get(n, 0)) for n in ns],
                                           edgecolors="white", linewidths=0.3, ax=ax)
                if g <= 16:                                  # small panels: label everything
                    labs = {nd["id"]: nd["name"] for nd in d["nodes"]}
                    nx.draw_networkx_labels(G, pos, labels=labs, font_size=5, ax=ax)
                else:                                        # large: label hubs only
                    name = {nd["id"]: nd["name"] for nd in d["nodes"]}
                    hubs = sorted(G.nodes, key=lambda n: -deg.get(n, 0))[:10]
                    nx.draw_networkx_labels(G, pos, labels={n: name[n] for n in hubs},
                                            font_size=5.5, ax=ax)
                st = f", {d['n_stitch']} stitch" if d.get("n_stitch") else ""
                ax.set_title(f"s={s} g={g} — {d['n_nodes']}n/{d['n_edges']}e{st}", fontsize=9)
                ax.axis("off")
        handles = [plt.Line2D([], [], marker="o", color="w", ms=9, markerfacecolor=CCOLOR[c],
                              label=c) for c in CHAIN]
        fig.legend(handles=handles, loc="upper right", ncol=4, fontsize=10, frameon=False)
        fig.suptitle(f"{arm} — Nscope (rows: nested theme chain) x Ngranularity (cols: nodes/core)",
                     fontsize=15, y=1.005)
        fig.tight_layout(rect=[0, 0, 1, 0.99])
        out = FIG / f"scope_granularity_{arm}.png"
        fig.savefig(out, dpi=125, bbox_inches="tight"); plt.close(fig)
        print(f"saved {out}")


def main(argv):
    cmd = argv[0] if argv else "all"
    if cmd in ("build", "all"):
        build()
    if cmd in ("viz", "all"):
        viz()


if __name__ == "__main__":
    main(sys.argv[1:])
