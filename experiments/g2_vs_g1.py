"""G2 -> G1: the same five measures, but with each cell's own G1 as the reference.

This is the internal round trip. The reference is no longer a fixed corpus graph - it is the
source graph the brief was written from - so ref_nodes / ref_edges vary cell to cell and the
absolute measures (rec_glob, cov_abs) are normalised per cell.

  quotient map : each G1 node -> its nearest G2 node (cosine >= TAU); G2 is a quotient of G1
                 -> assigned_frac, cov_rel, cov_abs
  argmax map   : each G2 label -> its nearest G1 node
                 -> rec_glob = cap / |G1 edges|, prec_glob = cap / k

C3 labels, clean (p=0), 1000-word briefs, 3 reps averaged.
Usage: python g2_vs_g1.py [arms...]   (default: all three)
Writes out_spine/g2_vs_g1.csv
"""

import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_pipeline import condition_graph, ctx_names, batch_embed, emb, OUT as SB_OUT

TAU = 0.45
OUT = HERE / "out_spine"
G2DIR = SB_OUT / "g2"
ARMS = sys.argv[1:] or ["NL", "HQ", "TNL"]
_EC = {}


def E(t):
    if t not in _EC:
        _EC[t] = emb(t)
    return _EC[t]


def _c(u, v):
    return (u, v) if u <= v else (v, u)


def build_g1(arm, s, g, tp, ctxs, topos, C="c3"):
    """Reference = the source graph, at context level C."""
    clean, dist = condition_graph(arm, s, g, tp, 0.0, ctxs, topos)
    lab = {n["id"]: (dist.names.get(n["id"], {}).get(C, "") or n["id"]) for n in dist.nodes}
    ids = sorted(lab)
    eset = {_c(u, v) for u, v, _ in dist.edges if u in lab and v in lab and u != v}
    txt = [str(lab[i]).lower().strip() for i in ids]
    batch_embed(txt)
    V = np.stack([E(t) for t in txt])
    pos = {n: i for i, n in enumerate(ids)}
    return ids, eset, V, pos


def score(ids, eset, V, pos, cand_lab, cand_edges):
    """cand_lab: {node: label}; cand_edges: [(node, node), ...]. Reference is G1."""
    NREF, NE = len(ids), len(eset)
    cids = sorted(cand_lab); cix = {n: i for i, n in enumerate(cids)}
    ctxt = [str(cand_lab[i]).lower().strip() for i in cids]
    batch_embed(ctxt)
    M = np.stack([E(t) for t in ctxt]); Nc = len(cids)
    S = V @ M.T                                     # (NREF, Nc)

    # ---- quotient map: each G1 node -> nearest G2 node ----
    block = np.where(S.max(1) >= TAU, S.argmax(1), -1)
    cc = set()
    for u, v in cand_edges:
        if u in cix and v in cix and cix[u] != cix[v]:
            cc.add(_c(cix[u], cix[v]))
    covered = absorbed = missed = oos = 0
    for (u, v) in eset:
        bu, bv = block[pos[u]], block[pos[v]]
        if bu < 0 or bv < 0:
            oos += 1
        elif bu == bv:
            absorbed += 1
        elif _c(bu, bv) in cc:
            covered += 1
        else:
            missed += 1
    n_assigned = int((block >= 0).sum())

    # ---- argmax map: each G2 label -> nearest G1 node ----
    T = S.T                                         # (Nc, NREF)
    best = np.where(T.max(1) >= TAU, T.argmax(1), -1)
    pairs = set()
    for u, v in cand_edges:
        if u not in cix or v not in cix:
            continue
        a, b = best[cix[u]], best[cix[v]]
        if a >= 0 and b >= 0 and a != b:
            pairs.add(_c(ids[a], ids[b]))
    cap = pairs & eset
    return dict(ref_nodes=NREF, ref_edges=NE, n_cand=Nc,
                n_assigned=n_assigned, assigned_frac=n_assigned / max(NREF, 1),
                covered=covered, absorbed=absorbed, missed=missed, oos=oos,
                cov_abs=covered / max(NE, 1), cov_rel=covered / max(covered + missed, 1),
                k=len(pairs), cap_glob=len(cap),
                rec_glob=len(cap) / max(NE, 1),
                prec_glob=len(cap) / len(pairs) if pairs else np.nan)


NUM = ["ref_nodes", "ref_edges", "n_cand", "n_assigned", "assigned_frac", "covered",
       "absorbed", "missed", "oos", "cov_abs", "cov_rel", "k", "cap_glob", "rec_glob",
       "prec_glob"]


if __name__ == "__main__":
    t0 = time.time()
    ctxs = {a: ctx_names(a) for a in ARMS}
    topos = {a: json.loads((SB_OUT / f"{a}_topologies.json").read_text()) for a in ARMS}
    # index the G2 briefs by condition
    per = {}
    for f in (sorted(G2DIR.glob("scbrief1000_*_p0_c1_r*.json"))
              + sorted(G2DIR.glob("scbrief1000_*_p0_c3_r*.json"))):
        d = json.loads(f.read_text(encoding="utf-8"))
        if d["arm"] not in ARMS or d.get("C") not in ("c1", "c3") or float(d.get("p", 1)) != 0.0:
            continue
        per.setdefault((d["arm"], d["Nscope"], d["Ngranularity"], d["topology"], d["C"]), []).append(d)
    print(f"{len(per)} conditions, {sum(len(v) for v in per.values())} briefs "
          f"({time.time()-t0:.0f}s to index)", flush=True)

    rows = []
    for i, (kk, ds) in enumerate(sorted(per.items())):
        a, s, g, tp, C = kk
        ids, eset, V, pos = build_g1(a, s, g, tp, ctxs[a], topos[a], C)
        if not eset:
            continue
        reps = []
        for d in ds:
            trip = [t for t in d.get("triples", []) if isinstance(t, dict)]
            lab = {}
            for t in trip:
                for side in ("s", "o"):
                    v = str(t.get(side, "")).lower().strip()
                    if v:
                        lab[v] = v
            ed = [(str(t.get("s", "")).lower().strip(), str(t.get("o", "")).lower().strip())
                  for t in trip]
            ed = [(u, v) for u, v in ed if u and v]
            if lab:
                reps.append(score(ids, eset, V, pos, lab, ed))
        if not reps:
            continue
        avg = {c: float(np.nanmean([r[c] for r in reps])) for c in NUM}
        rows.append(dict(pair="G2->G1", arm=a, Nscope=s, Ngran=g, topology=tp, C=C,
                         p=0.0, n_reps=len(reps), **avg))
        if (i + 1) % 40 == 0:
            print(f"  {i+1}/{len(per)}  {time.time()-t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    for c in NUM:
        df[c] = df[c].round(5)
    p = OUT / "g2_vs_g1.csv"
    df.to_csv(p, index=False)
    print(f"wrote {p} ({len(df)} rows, {time.time()-t0:.0f}s)")
