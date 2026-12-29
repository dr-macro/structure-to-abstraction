"""Quotient-coverage grid: arm x topology x Nscope x Ngranularity x C, p=0.

G0 = the reference, chosen with the first CLI arg:
       spine  - 977 entity-level nodes / 1,095 edges, corroborated over 1,097 headlines
       nl512  - 512 concept-level nodes / 4,554 edges, the NL Vester reservoir
G1 = the source graphs themselves
G2 = the graphs re-extracted from the 1000-word briefs written from G1
     (candidate nodes = the distinct entity strings in the triples; 3 reps per condition,
      metrics computed per rep then averaged)

Every G0 node is assigned to its nearest candidate node (cosine >= TAU), so each candidate
node owns a BLOCK of reference nodes and the candidate is scored as a quotient (contraction)
of G0. Each reference edge lands in exactly one bin: covered / absorbed (both ends in one
block) / missed / out-of-scope (an endpoint reaches no block).

Usage: python quotient_grid.py [spine|nl512] [g1|g2]
Writes out_spine/quotient_coverage_{target}_{stage}.csv
"""

import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_pipeline import (
    condition_graph, ctx_names, batch_embed, emb, SCOPES, GRANS, TOPOS, OUT as SB_OUT)
import reference_graphs as RG

TAU = 0.45
NPERM = 5
ARMS = ["NL", "HQ", "TNL"]
OUT = HERE / "out_spine"
G2DIR = SB_OUT / "g2"
TARGET = sys.argv[1] if len(sys.argv) > 1 else "spine"
STAGE = sys.argv[2] if len(sys.argv) > 2 else "g1"
assert TARGET in RG.TARGETS, f"target must be one of {list(RG.TARGETS)}"
assert STAGE in ("g1", "g2")
REF = RG.TARGETS[TARGET]()
V = REF.V
NREF, NE = len(REF.ids), len(REF.eset)
pos = {n: i for i, n in enumerate(REF.ids)}
EDG = np.array([[pos[u], pos[v]] for (u, v) in REF.eset])
EU, EV = EDG[:, 0], EDG[:, 1]
_EC = {}


def E(t):
    if t not in _EC:
        _EC[t] = emb(t)
    return _EC[t]


def classify(block, cedge_codes, Nc):
    bu, bv = block[EU], block[EV]
    oos = (bu < 0) | (bv < 0)
    same = (~oos) & (bu == bv)
    live = (~oos) & (~same)
    lo = np.minimum(bu[live], bv[live]); hi = np.maximum(bu[live], bv[live])
    cov = int(np.isin(lo.astype(np.int64) * Nc + hi, cedge_codes).sum())
    return cov, int(same.sum()), int(live.sum()) - cov, int(oos.sum())


def score(labels, edges, rng):
    """labels: {node_id: label str}; edges: [(node_id, node_id), ...]."""
    ids = sorted(labels); ix = {n: i for i, n in enumerate(ids)}
    txt = [str(labels[i]).lower().strip() for i in ids]
    batch_embed(txt)
    M = np.stack([E(t) for t in txt]); Nc = len(ids)
    S = V @ M.T
    best, bestv = S.argmax(1), S.max(1)
    block = np.where(bestv >= TAU, best, -1)
    cc = set()
    for u, v in edges:
        if u not in ix or v not in ix:
            continue
        a, b = ix[u], ix[v]
        if a != b:
            cc.add(min(a, b) * Nc + max(a, b))
    codes = np.array(sorted(cc), dtype=np.int64) if cc else np.array([], dtype=np.int64)

    cov, absb, miss, oos = classify(block, codes, Nc)
    asg = np.where(block >= 0)[0]
    ers = []
    for _ in range(NPERM):
        nb = np.full(NREF, -1, dtype=block.dtype)
        nb[rng.permutation(asg)] = block[asg]
        ers.append(classify(nb, codes, Nc)[0] / NE)
    er = float(np.mean(ers))
    nblk = len(set(block[asg].tolist()))
    return dict(n_cand=Nc, n_cand_edges=len(cc), n_blocks=nblk,
                n_assigned=len(asg), assigned_frac=len(asg) / NREF,
                mean_block=len(asg) / max(nblk, 1),
                covered=cov, absorbed=absb, missed=miss, oos=oos,
                cov_abs=cov / NE, cov_rel=cov / max(cov + miss, 1),
                absorb_frac=absb / NE, er_abs=er, net=cov / NE - er)


BASE = dict(pair=None, target=TARGET, ref_nodes=NREF, ref_edges=NE, p=0.0)
CS = ("c1", "c3")
NUM = ["n_cand", "n_cand_edges", "n_blocks", "n_assigned", "assigned_frac", "mean_block",
       "covered", "absorbed", "missed", "oos", "cov_abs", "cov_rel", "absorb_frac",
       "er_abs", "net"]


def run_g1(rng):
    ctxs = {a: ctx_names(a) for a in ARMS}
    topos = {a: json.loads((SB_OUT / f"{a}_topologies.json").read_text()) for a in ARMS}
    jobs = [(a, s, g, tp, C) for a in ARMS for s in SCOPES for g in GRANS for tp in TOPOS
            for C in CS if f"s{s}_g{g}" in topos[a]]
    print(f"G1: {len(jobs)} cells", flush=True)
    rows = []
    for i, (a, s, g, tp, C) in enumerate(jobs):
        clean, dist = condition_graph(a, s, g, tp, 0.0, ctxs[a], topos[a])
        lab = {n["id"]: (dist.names.get(n["id"], {}).get(C, "") or n["id"])
               for n in dist.nodes}
        ed = [(u, v) for u, v, _ in dist.edges if u in lab and v in lab]
        r = score(lab, ed, rng)
        rows.append({**BASE, "pair": "G1->G0", "arm": a, "Nscope": s, "Ngran": g,
                     "topology": tp, "C": C, "n_reps": 1, **r})
        if (i + 1) % 60 == 0:
            print(f"  {i+1}/{len(jobs)}", flush=True)
    return pd.DataFrame(rows)


def run_g2(rng):
    files = (sorted(G2DIR.glob("scbrief1000_*_p0_c1_r*.json"))
             + sorted(G2DIR.glob("scbrief1000_*_p0_c3_r*.json")))   # p=0, both C
    per = {}
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("C") not in CS or float(d.get("p", 1)) != 0.0:
            continue
        per.setdefault((d["arm"], d["Nscope"], d["Ngranularity"], d["topology"], d["C"]),
                       []).append(d)
    print(f"G2: {len(per)} cells, {sum(len(v) for v in per.values())} briefs", flush=True)
    rows = []
    for i, (k, ds) in enumerate(sorted(per.items())):
        a, s, g, tp, C = k
        reps = []
        for d in ds:
            trip = [t for t in d.get("triples", []) if isinstance(t, dict)]
            # candidate nodes = the distinct entity strings the extractor returned
            lab = {}
            for t in trip:
                for side in ("s", "o"):
                    v = str(t.get(side, "")).lower().strip()
                    if v:
                        lab[v] = v
            ed = [(str(t.get("s", "")).lower().strip(), str(t.get("o", "")).lower().strip())
                  for t in trip]
            ed = [(u, v) for u, v in ed if u and v]
            if not lab:
                continue
            reps.append(score(lab, ed, rng))
        if not reps:
            continue
        avg = {c: float(np.mean([r[c] for r in reps])) for c in NUM}
        rows.append({**BASE, "pair": "G2->G0", "arm": a, "Nscope": s, "Ngran": g,
                     "topology": tp, "C": C, "n_reps": len(reps), **avg})
        if (i + 1) % 60 == 0:
            print(f"  {i+1}/{len(per)}", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    t0 = time.time()
    print(f"target={TARGET} ({NREF} nodes / {NE} edges)  stage={STAGE}", flush=True)
    df = run_g1(rng) if STAGE == "g1" else run_g2(rng)
    for c in NUM:
        df[c] = df[c].round(5)
    p = OUT / f"quotient_coverage_{TARGET}_{STAGE}.csv"
    df.to_csv(p, index=False)
    print(f"wrote {p} ({len(df)} rows, {time.time()-t0:.0f}s)")
