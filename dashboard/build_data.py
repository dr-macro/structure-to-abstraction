"""
Data for the Graph Linkage Explorer: G0, every TNL source graph G1 and, for each of its three
1000-word briefs, two re-extracted graphs G2 (the single-pass extraction used in the main
text and the chunked 3-pass control of Appendix B), plus nearest-neighbour label matches
between every pair of graphs, so the page can recompute recovery at any threshold.

Reads the pipeline's outputs and embedding cache; run run_pipeline.py and
extractor_control.py first.

Usage: python build_data.py [--out <dir>]      writes <dir>/data/{g0,index,s?g?}.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import networkx as nx
import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent / "experiments"
sys.path.insert(0, str(EXP)); sys.path.insert(0, str(EXP.parent))
import reference_graphs as RG                                          # noqa: E402
from run_pipeline import cell_graph, ctx_names, batch_embed, emb       # noqa: E402

ARM = "TNL"
G2DIR = EXP / "out_scope_battery" / "g2"
MATCHED = EXP / "out_extractor_control" / "matched_edges.json"
SCOPES, GRANS, REPS = [1, 2, 3, 4], [4, 8, 16, 32, 64], [0, 1, 2]
THEMES = ["hormuz", "russia", "us_china", "currency"]       # index 4 = none / cross


def theme_ix(t) -> int:
    t = str(t)
    for i, k in enumerate(THEMES):
        if k.split("_")[0] in t:
            return i
    return 4


def embed(labels):
    labels = [str(x).lower().strip() for x in labels]
    batch_embed(labels)
    return np.stack([emb(x) for x in labels]) if labels else np.zeros((0, 1536))


def layout(n, edges, seed=7, init=None, iters=120):
    G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from((a, b) for a, b in edges)
    if n == 0:
        return []
    pos = nx.spring_layout(G, k=1.9 / np.sqrt(max(n, 1)), seed=seed, iterations=iters, pos=init)
    P = np.array([pos[i] for i in range(n)])
    # spring packs the core and flings stray components outward: compress radii so the core
    # opens up and the strays come in, then scale to the unit box
    P = P - np.median(P, axis=0)
    r = np.linalg.norm(P, axis=1, keepdims=True) + 1e-9
    P = P / r * (r / r.max()) ** 0.55
    lo, hi = P.min(axis=0), P.max(axis=0)
    P = (P - lo) / np.maximum(hi - lo, 1e-9)
    return [[round(float(x), 3), round(float(y), 3)] for x, y in P]


def best(A, B):
    """For each row of A: index of the nearest row of B and the cosine x100."""
    if len(A) == 0 or len(B) == 0:
        return [[-1, 0]] * len(A)
    S = A @ B.T
    return [[int(j), int(round(100 * float(v)))] for j, v in zip(S.argmax(1), S.max(1))]


def pair(A, B):
    return {"ab": best(A, B), "ba": best(B, A)}


def graph(labels, edges, themes, extra=None):
    g = {"labels": labels, "theme": themes, "edges": edges,
         "pos": layout(len(labels), [(e[0], e[1]) for e in edges])}
    if extra:
        g.update(extra)
    return g


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(HERE))
    out = Path(ap.parse_args().out) / "data"; out.mkdir(parents=True, exist_ok=True)

    sp = RG.Spine()
    ids = list(sp.ids); pos0 = {n: i for i, n in enumerate(ids)}
    lab0 = [str(sp.display[i]) for i in ids]
    th0 = [theme_ix(sp.theme.get(i, "none")) for i in ids]
    V0 = embed(lab0)
    e0 = sorted({tuple(sorted((pos0[u], pos0[v]))) for u, v in sp.eset if u != v})
    # theme-anchored start so the four clusters land in separate quadrants
    rng = np.random.default_rng(7)
    anchor = {0: (-1, 1), 1: (1, 1), 2: (1, -1), 3: (-1, -1), 4: (0, 0)}
    init = {i: np.array(anchor[t]) + rng.normal(0, 0.35, 2) for i, t in enumerate(th0)}
    g0 = {"labels": lab0, "theme": th0, "edges": [list(e) for e in e0],
          "pos": layout(len(ids), e0, init=init, iters=80)}
    (out / "g0.json").write_text(json.dumps(g0, ensure_ascii=False), encoding="utf-8")
    print("g0", len(lab0), len(e0), flush=True)

    matched = json.loads(MATCHED.read_text(encoding="utf-8"))
    ctx = ctx_names(ARM)
    index = []
    for s in SCOPES:
        for g in GRANS:
            gph = cell_graph(ARM, s, g, ctx)
            nid = [n["id"] for n in gph.nodes]; p1 = {n: i for i, n in enumerate(nid)}
            lab1 = [(gph.names.get(n, {}).get("c3", "") or n) for n in nid]
            th1 = [theme_ix(n["theme"]) for n in gph.nodes]
            e1 = sorted({tuple(sorted((p1[u], p1[v]))) for u, v, _ in gph.edges if u != v})
            V1 = embed(lab1)
            cell = {"s": s, "g": g, "g1": graph(lab1, [list(e) for e in e1], th1),
                    "m_g0_g1": pair(V0, V1), "reps": []}
            for r in REPS:
                p = G2DIR / f"scbrief1000_{ARM}_s{s}g{g}_modular_p0_c3_r{r}.json"
                mk = f"s{s}g{g}r{r}"
                if not p.exists() or mk not in matched:
                    continue
                d = json.loads(p.read_text(encoding="utf-8"))
                # single-pass (paper): distinct lower-cased endpoint strings, undirected pairs
                labs, ix, es = [], {}, {}
                for t in d["triples"]:
                    a, b = str(t.get("s", "")).lower().strip(), str(t.get("o", "")).lower().strip()
                    if not a or not b or a == b:
                        continue
                    for x in (a, b):
                        if x not in ix:
                            ix[x] = len(labs); labs.append(x)
                    k = tuple(sorted((ix[a], ix[b])))
                    es.setdefault(k, []).append(str(t.get("r", "")))
                Vs = embed(labs)
                ths = [th0[j] if v >= 45 else 4 for j, v in best(Vs, V0)]
                gs = graph(labs, [[a, b, "; ".join(dict.fromkeys(rs))[:80]] for (a, b), rs in sorted(es.items())], ths)
                # chunked 3-pass (G0's instrument): canonicalised terms, tier per pair
                labu, ixu, eu = [], {}, {}
                for e in matched[mk]["edges"]:
                    a, b = e["s"], e["o"]
                    if a == b:
                        continue
                    for x in (a, b):
                        if x not in ixu:
                            ixu[x] = len(labu); labu.append(x)
                    k = tuple(sorted((ixu[a], ixu[b])))
                    c = eu.setdefault(k, [0, 0])
                    c[0] = max(c[0], int(e["tier"] == "spine")); c[1] += int(e["weight"])
                Vu = embed(labu)
                thu = [th0[j] if v >= 45 else 4 for j, v in best(Vu, V0)]
                gu = graph(labu, [[a, b, c[0], c[1]] for (a, b), c in sorted(eu.items())], thu)
                cell["reps"].append({
                    "rep": r, "brief": d["brief"], "g2s": gs, "g2u": gu,
                    "m_g0_g2s": pair(V0, Vs), "m_g0_g2u": pair(V0, Vu),
                    "m_g1_g2s": pair(V1, Vs), "m_g1_g2u": pair(V1, Vu),
                    "m_g2s_g2u": pair(Vs, Vu)})
            (out / f"s{s}g{g}.json").write_text(json.dumps(cell, ensure_ascii=False, separators=(",", ":")),
                                                encoding="utf-8")
            index.append({"s": s, "g": g, "reps": [x["rep"] for x in cell["reps"]]})
            print(f"s{s}g{g}: G1 {len(lab1)}/{len(e1)}  reps {len(cell['reps'])}", flush=True)
    (out / "index.json").write_text(json.dumps(index), encoding="utf-8")


if __name__ == "__main__":
    main()
