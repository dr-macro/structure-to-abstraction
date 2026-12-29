"""
Step 2 for triples-NL: nested balanced prefixes + the same 5 topologies as the NL build.

Ranks entities by DEGREE within each theme (the importance analog of NL's Vester P), takes
balanced nested prefixes (top-N/4 per theme), and builds modular / hierarchical / hub / er /
subgroups at each N, matched to the modular edge count — exactly as build_512_topologies does,
so triples-NL is schema-compatible with out_v4/graph512_*.json. Capped at N<=64 (the clean,
well-connected ceiling: hormuz has only ~22 degree->=2 entities).

Outputs (out_triplesnl/):
  triples_nl_modular.json     nodes(+cidx, degree) / edges(strength,relation,kind) / prefixes / themes
  triples_nl_topologies.json  {N: {modular, hierarchical, hub, er, subgroups}}
"""
from __future__ import annotations


import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import networkx as nx
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# kgcollapse (random-graph generators) is a separate package, needed only for the
# hierarchical / hub / er controls. Every result in the paper uses the modular graphs.
try:
    from kgcollapse.graphs.topologies import (
        _sample_weighted_exact, _all_pairs, _is_connected, generate_er_edges,
        generate_hub_like_edges)
    HAVE_KGCOLLAPSE = True
except ImportError:
    HAVE_KGCOLLAPSE = False
    generate_er_edges = generate_hub_like_edges = None

OUT = HERE / "out_triplesnl"
FIG = OUT / "figs"; FIG.mkdir(exist_ok=True)
THEMES = ["hormuz_energy", "russia_ukraine_war", "us_china_rivalry", "currency_monetary"]
TCOLOR = {"hormuz_energy": "#d62728", "russia_ukraine_war": "#1f77b4",
          "us_china_rivalry": "#2ca02c", "currency_monetary": "#9467bd"}
SIZES = [16, 32, 64, 128, 256, 512]
SEED = 20260822
HIER_CFG = {"within_subgroup_weight": 14.0, "within_concept_weight": 4.0, "between_concept_weight": 1.0}


def canon(u, v):
    return (u, v) if u <= v else (v, u)


def fiedler_split(A: np.ndarray) -> np.ndarray:
    k = A.shape[0]
    if k < 2:
        return np.zeros(k, int)
    S = np.maximum(A, A.T).astype(float); np.fill_diagonal(S, 0)
    L = np.diag(S.sum(1)) - S
    w, v = np.linalg.eigh(L)
    fied = v[:, 1]
    lab = (fied > np.median(fied)).astype(int)
    if lab.sum() in (0, k):
        lab = (np.arange(k) >= k // 2).astype(int)
    return lab


def hierarchical_grounded(node_ids, theme_of, subgroup_of, m, seed, attempts=600):
    pairs = _all_pairs(node_ids)

    def w(a, b):
        if subgroup_of[a] == subgroup_of[b]:
            return HIER_CFG["within_subgroup_weight"]
        if theme_of[a] == theme_of[b]:
            return HIER_CFG["within_concept_weight"]
        return HIER_CFG["between_concept_weight"]

    weights = np.array([w(a, b) for a, b in pairs], float)
    last = None
    for att in range(attempts):
        rng = np.random.default_rng((int(seed) + 196613 * att) & 0xFFFFFFFF)
        edges = sorted(_sample_weighted_exact(rng, pairs, weights, m)); last = edges
        if _is_connected(node_ids, edges):
            return edges, True
    return last, False


def stitch_connect(pref, edges, deg, theme_of):
    """Connect isolated nodes/components of the modular subgraph with strength-2 bridges,
    joining a small component's highest-degree node to the giant's — prefer cross-theme."""
    G = nx.Graph(); G.add_nodes_from(pref); G.add_edges_from(edges)
    extra = []
    while nx.number_connected_components(G) > 1:
        comps = sorted(nx.connected_components(G), key=len, reverse=True)
        giant = comps[0]
        out = comps[1]
        o = max(out, key=lambda n: deg.get(n, 0))
        # nearest anchor in the giant, preferring a different theme (a real bridge)
        cand = [n for n in giant if theme_of[n] != theme_of[o]] or list(giant)
        gnode = max(cand, key=lambda n: deg.get(n, 0))
        G.add_edge(o, gnode); extra.append(canon(o, gnode))
    return extra


def build_modular():
    g = json.loads((OUT / "triples_nl_reservoir.json").read_text(encoding="utf-8"))
    by = defaultdict(list)
    for n in g["nodes"]:
        by[n["theme"]].append(n)
    cidx, nodes_out = {}, []
    for t in THEMES:
        ns = sorted(by[t], key=lambda n: (-n["degree"], -n["count"], n["id"]))
        for i, n in enumerate(ns):
            cidx[n["id"]] = i
            nodes_out.append({"id": n["id"], "theme": t, "name": n["name"],
                              "cidx": i, "degree": n["degree"]})
    counts = {t: len(by[t]) for t in THEMES}
    ladder = [N for N in SIZES if all(counts[t] >= N // 4 for t in THEMES)]
    print(f"per-theme entities: {counts} -> balanced ladder {ladder}")
    prefixes = {N: [n["id"] for n in nodes_out if n["cidx"] < N // 4] for N in ladder}
    payload = {"arm": "triples_nl", "themes": THEMES,
               "nodes": nodes_out, "edges": g["edges"], "prefixes": prefixes}
    (OUT / "triples_nl_modular.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"modular: {len(nodes_out)} ranked nodes; prefixes " +
          ", ".join(f"N{N}={len(prefixes[N])}" for N in ladder))
    return payload


def build_topologies():
    g = json.loads((OUT / "triples_nl_modular.json").read_text(encoding="utf-8"))
    theme_of = {n["id"]: n["theme"] for n in g["nodes"]}
    deg = {n["id"]: n["degree"] for n in g["nodes"]}
    prefixes = g["prefixes"]
    und = {}
    for e in g["edges"]:
        if e["u"] != e["v"]:
            k = canon(e["u"], e["v"]); und[k] = max(und.get(k, 0), int(e["strength"]))
    real = set(und)

    out = {}
    for N in sorted(int(k) for k in prefixes):
        pref = prefixes[str(N)] if str(N) in prefixes else prefixes[N]
        pset = set(pref)
        modu = sorted({e for e in real if e[0] in pset and e[1] in pset})
        extra = stitch_connect(pref, modu, deg, theme_of)   # connect components
        modu = sorted(set(modu) | set(extra))
        m = len(modu)
        if not HAVE_KGCOLLAPSE:
            out[str(N)] = {"modular": [list(e) for e in modu]}
            continue
        # grounded subgroups per theme via Fiedler bisection of within-theme adjacency
        subgroup_of = {}
        for t in THEMES:
            tn = sorted([n for n in pref if theme_of[n] == t])
            idx = {nid: i for i, nid in enumerate(tn)}
            A = np.zeros((len(tn), len(tn)))
            for (a, b) in modu:
                if a in idx and b in idx:
                    A[idx[a], idx[b]] = A[idx[b], idx[a]] = 1
            lab = fiedler_split(A)
            for nid, l in zip(tn, lab):
                subgroup_of[nid] = f"{t}_s{int(l)}"
        hier, conn = hierarchical_grounded(pref, theme_of, subgroup_of, m, SEED + N)
        hub, _ = generate_hub_like_edges(pref, m, SEED + N, {"attachment_m": max(2, round(m / len(pref)))})
        try:                                             # sparse graphs can't make a connected G(n,m)
            er, _ = generate_er_edges(pref, m, SEED + N, True, 600)
        except Exception:
            er, _ = generate_er_edges(pref, m, SEED + N, False, 600)
        out[str(N)] = {
            "modular": [list(e) for e in modu],
            "hierarchical": [list(e) for e in hier],
            "hub": [[str(a), str(b)] for a, b in hub],
            "er": [[str(a), str(b)] for a, b in er],
            "subgroups": subgroup_of,
        }
        print(f"N={N:<3} m={m:<4} (mean deg {2*m/len(pref):.1f}, {len(extra)} stitch)  "
              f"hier_conn={conn} |hub|={len(hub)} |er|={len(er)}", flush=True)
    (OUT / "triples_nl_topologies.json").write_text(json.dumps(out), encoding="utf-8")
    print("saved triples_nl_topologies.json")


def viz_sizes():
    g = json.loads((OUT / "triples_nl_modular.json").read_text(encoding="utf-8"))
    topo = json.loads((OUT / "triples_nl_topologies.json").read_text(encoding="utf-8"))
    nb = {n["id"]: n for n in g["nodes"]}
    sizes = sorted(int(k) for k in g["prefixes"])[:4]
    fig, axes = plt.subplots(1, len(sizes), figsize=(10 * len(sizes), 10.5), squeeze=False)
    for ax, N in zip(axes[0], sizes):
        pref = g["prefixes"][str(N)]
        edges = [tuple(e) for e in topo[str(N)]["modular"]]
        G = nx.Graph(); G.add_nodes_from(pref); G.add_edges_from(edges)
        pos = nx.spring_layout(G, k=2.4 / np.sqrt(len(pref)), seed=7, iterations=200)
        deg = dict(G.degree())
        nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#bbbbbb", width=0.8, alpha=0.6)
        for t in THEMES:
            ns = [n for n in pref if nb[n]["theme"] == t]
            nx.draw_networkx_nodes(G, pos, nodelist=ns, node_color=TCOLOR[t],
                                   node_size=[70 + 60 * np.sqrt(deg.get(n, 0)) for n in ns],
                                   edgecolors="white", linewidths=0.6, ax=ax,
                                   label=t.replace("_", " "))
        lab = {n: nb[n]["name"] for n in sorted(pref, key=lambda n: -deg.get(n, 0))[:min(N, 18)]}
        nx.draw_networkx_labels(G, pos, labels=lab, font_size=8 if N < 64 else 7, ax=ax)
        ncomp = nx.number_connected_components(G)
        ax.set_title(f"triples-NL modular N={N} — {len(pref)} nodes, {G.number_of_edges()} edges, "
                     f"{ncomp} comp", fontsize=14)
        ax.axis("off")
        if N == 16:
            ax.legend(scatterpoints=1, fontsize=11, loc="upper left")
    fig.suptitle("Triples-NL — sized modular graphs (degree-ranked balanced prefixes, capped at N=64)",
                 fontsize=17, y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "triples_nl_sizes.png", dpi=140, bbox_inches="tight")
    print(f"saved {FIG / 'triples_nl_sizes.png'}")


def main(argv):
    cmd = argv[0] if argv else "all"
    if cmd in ("modular", "all"):
        build_modular()
    if cmd in ("topologies", "all"):
        build_topologies()
    if cmd in ("viz", "all"):
        viz_sizes()


if __name__ == "__main__":
    main(sys.argv[1:])
