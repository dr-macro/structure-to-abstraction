"""
Build the 5 topologies for HQ at N=16/32/64/128 (HQ only had 'modular' via its reservoir).
Reuses the generators + helpers from build_triplesnl_topologies. Output: out_resgen/hq_topologies.json
= {N: {modular, hierarchical, hub, er, subgroups}} — same schema as graph512_topologies.json.
"""
from __future__ import annotations


import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import networkx as nx

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import build_triplesnl_topologies as T

OUT = HERE / "out_resgen"
SIZES = [16, 32, 64, 128, 256]


def main():
    out = {}
    for N in SIZES:
        g = json.loads((OUT / "reservoir" / f"graph_N{N}.json").read_text())
        nodes = [n["id"] for n in g["nodes"]]
        theme_of = {n["id"]: n["theme"] for n in g["nodes"]}
        und = {}
        for e in g["edges"]:
            if e["u"] != e["v"]:
                k = T.canon(e["u"], e["v"]); und[k] = max(und.get(k, 0), int(e["strength"]))
        modu = sorted(und)
        G = nx.Graph(); G.add_nodes_from(nodes); G.add_edges_from(modu)
        extra = T.stitch_connect(nodes, modu, dict(G.degree()), theme_of)
        modu = sorted(set(modu) | set(extra)); m = len(modu)
        if not T.HAVE_KGCOLLAPSE:
            out[str(N)] = {"modular": [list(e) for e in modu]}
            continue
        subgroup_of = {}
        by_t = defaultdict(list)
        for nid in nodes:
            by_t[theme_of[nid]].append(nid)
        for t, tn in by_t.items():
            tn = sorted(tn); idx = {nid: i for i, nid in enumerate(tn)}
            A = np.zeros((len(tn), len(tn)))
            for (a, b) in modu:
                if a in idx and b in idx:
                    A[idx[a], idx[b]] = A[idx[b], idx[a]] = 1
            lab = T.fiedler_split(A)
            for nid, l in zip(tn, lab):
                subgroup_of[nid] = f"{t}_s{int(l)}"
        hier, conn = T.hierarchical_grounded(nodes, theme_of, subgroup_of, m, T.SEED + N)
        hub, _ = T.generate_hub_like_edges(nodes, m, T.SEED + N, {"attachment_m": max(2, round(m / len(nodes)))})
        try:
            er, _ = T.generate_er_edges(nodes, m, T.SEED + N, True, 600)
        except Exception:
            er, _ = T.generate_er_edges(nodes, m, T.SEED + N, False, 600)
        out[str(N)] = {"modular": [list(e) for e in modu],
                       "hierarchical": [list(e) for e in hier],
                       "hub": [[str(a), str(b)] for a, b in hub],
                       "er": [[str(a), str(b)] for a, b in er],
                       "subgroups": subgroup_of}
        print(f"N={N:<4} nodes={len(nodes)} m={m:<4} hier_conn={conn} |hub|={len(hub)} |er|={len(er)}", flush=True)
    (OUT / "hq_topologies.json").write_text(json.dumps(out))
    print("saved hq_topologies.json")


if __name__ == "__main__":
    main()
