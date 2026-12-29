"""
Stage 3: build the 4 topologies at every nested prefix N=16..512.

  modular      = the REAL grounded causal edges among the prefix nodes
                 (within-theme + RowFill cross-theme bridges), undirected/deduped.
  hierarchical = paper's exact weighted-sampling generator, but with GROUNDED
                 sub-groups: each theme's prefix nodes are split by SPECTRAL
                 BISECTION (Fiedler vector) of its within-theme causal submatrix,
                 not the random i%2. within_subgroup >> within_theme >> between.
  hub          = Barabasi-Albert (generate_hub_like_edges), matched edge budget.
  er           = G(n,m) (generate_er_edges), matched edge budget.

All matched to the modular undirected edge count m at that N. Output:
  out_v4/graph512_topologies.json = {N: {topology: [[u,v], ...]}}
"""
from __future__ import annotations


import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import vester_core as vc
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

OUT = HERE / "out_v4"
RES = OUT / "reservoir"
THEMES = ["hormuz_energy", "russia_ukraine", "us_china_tech", "currency_monetary"]
SIZES = [16, 32, 64, 128, 256, 512]
SEED = 20260818
HIER_CFG = {"within_subgroup_weight": 14.0, "within_concept_weight": 4.0, "between_concept_weight": 1.0}


def fiedler_split(A: np.ndarray) -> np.ndarray:
    """Spectral bisection: sign of the Fiedler vector of the symmetrized submatrix."""
    k = A.shape[0]
    if k < 2:
        return np.zeros(k, int)
    S = np.maximum(A, A.T).astype(float)
    np.fill_diagonal(S, 0)
    L = np.diag(S.sum(1)) - S
    w, v = np.linalg.eigh(L)
    fied = v[:, 1] if k > 1 else v[:, 0]
    lab = (fied > np.median(fied)).astype(int)   # median split -> balanced halves
    if lab.sum() in (0, k):                       # degenerate -> split by index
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
        edges = sorted(_sample_weighted_exact(rng, pairs, weights, m))
        last = edges
        if _is_connected(node_ids, edges):
            return edges, True
    return last, False


def canon(u, v):
    return (u, v) if u <= v else (v, u)


def main():
    g = json.loads((OUT / "graph512_modular.json").read_text())
    nodes = {n["id"]: n for n in g["nodes"]}
    theme_of = {n["id"]: n["theme"] for n in g["nodes"]}
    cidx_of = {n["id"]: n["cidx"] for n in g["nodes"]}
    prefixes = g["prefixes"]
    # undirected real-causal edges
    real = sorted({canon(e["u"], e["v"]) for e in g["edges"] if e["u"] != e["v"]})
    coreM = {t: np.asarray(vc.CoreOntology.load(RES / f"{t}_core_512.json").M, float) for t in THEMES}

    out = {}
    for N in SIZES:
        pref = prefixes[str(N)]
        pset = set(pref)
        modu = sorted({e for e in real if e[0] in pset and e[1] in pset})
        m = len(modu)
        if not HAVE_KGCOLLAPSE:
            out[str(N)] = {"modular": [list(e) for e in modu]}
            continue
        # grounded subgroups per theme via Fiedler bisection of within-theme submatrix
        subgroup_of = {}
        for t in THEMES:
            tn = sorted([nid for nid in pref if theme_of[nid] == t], key=lambda x: cidx_of[x])
            k = len(tn)
            idx = [cidx_of[nid] for nid in tn]
            A = coreM[t][np.ix_(idx, idx)]
            lab = fiedler_split(A)
            for nid, l in zip(tn, lab):
                subgroup_of[nid] = f"{t}_s{int(l)}"
        hier, conn = hierarchical_grounded(pref, theme_of, subgroup_of, m, SEED + N)
        hub, _ = generate_hub_like_edges(pref, m, SEED + N, {"attachment_m": max(2, round(m / len(pref)))})
        er, _ = generate_er_edges(pref, m, SEED + N, True, 600)
        out[str(N)] = {
            "modular": [list(e) for e in modu],
            "hierarchical": [list(e) for e in hier],
            "hub": [[str(a), str(b)] for a, b in hub],
            "er": [[str(a), str(b)] for a, b in er],
            "subgroups": subgroup_of,
        }
        deg = 2 * m / len(pref)
        print(f"N={N:<4} m={m:<5} (mean deg {deg:.1f})  hier_connected={conn}  "
              f"|hub|={len(hub)} |er|={len(er)}", flush=True)
    (OUT / "graph512_topologies.json").write_text(json.dumps(out))
    print("saved graph512_topologies.json")


if __name__ == "__main__":
    main()
