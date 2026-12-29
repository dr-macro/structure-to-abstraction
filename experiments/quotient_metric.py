"""The end-to-end recovery metric as a function: rec(G2, G0) by quotient coverage.
Same computation as quotient_grid.score, for callers that bring their own graph.
"""
from __future__ import annotations


import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_pipeline import batch_embed, emb
import reference_graphs as RG

TAU = 0.45
# --------------------------------------------------------------------------- #
# references, loaded once
# --------------------------------------------------------------------------- #
_REF: dict = {}


def ref(name):
    if name not in _REF:
        r = RG.TARGETS[name]()
        _REF[name] = {"V": r.V, "ids": list(r.ids), "eset": set(r.eset),
                      "pos": {n: i for i, n in enumerate(r.ids)}}
    return _REF[name]


def quotient_cov_abs(cand_labels: dict, cand_edges: list, refname: str,
                     rng=None, nperm: int = 5) -> dict:
    """cov_abs = share of G0 edges recovered by G2 as a quotient. Mirrors quotient_grid.score
    but takes the reference explicitly. Returns cov_abs plus its chance level er_abs."""
    R = ref(refname)
    V, eset, pos, NE = R["V"], R["eset"], R["pos"], len(R["eset"])
    ids = sorted(cand_labels)
    if not ids:
        return {"cov_abs": 0.0, "er_abs": 0.0, "n_blocks": 0, "assigned_frac": 0.0}
    ix = {n: i for i, n in enumerate(ids)}
    txt = [str(cand_labels[i]).lower().strip() for i in ids]
    batch_embed(txt)
    M = np.stack([emb(t) for t in txt])
    Nc = len(ids)
    S = V @ M.T
    best, bestv = S.argmax(1), S.max(1)
    block = np.where(bestv >= TAU, best, -1)
    cc = set()
    for u, v in cand_edges:
        if u in ix and v in ix and ix[u] != ix[v]:
            cc.add(min(ix[u], ix[v]) * Nc + max(ix[u], ix[v]))
    codes = np.array(sorted(cc), dtype=np.int64) if cc else np.array([], dtype=np.int64)

    def cov_of(blk):
        c = 0
        for (u, v) in eset:
            bu, bv = blk[pos[u]], blk[pos[v]]
            if bu < 0 or bv < 0 or bu == bv:
                continue
            if (min(bu, bv) * Nc + max(bu, bv)) in cc:
                c += 1
        return c

    cov = cov_of(block)
    asg = np.where(block >= 0)[0]
    rng = rng or np.random.default_rng(7)
    ers = []
    for _ in range(nperm):
        nb = np.full(len(pos), -1, dtype=block.dtype)
        nb[rng.permutation(asg)] = block[asg]
        ers.append(cov_of(nb) / NE)
    return {"cov_abs": round(cov / NE, 5), "er_abs": round(float(np.mean(ers)), 5),
            "n_blocks": int(len({b for b in block[asg].tolist()})),
            "assigned_frac": round(len(asg) / len(pos), 4)}
