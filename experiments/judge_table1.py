"""LLM validation of the edge classification.

Sample unmatched relations (G2 pairs that are NOT a literal G1 edge) from three graph-size
regimes, across construction methods and runs, and have an LLM classify each blind to the
graph size into four buckets:
  direct         restates a graph edge, allowing synonym/paraphrase of the node names
                 (this is the matching-failure case the structural heuristic cannot see)
  path-supported endpoints joined by a short chain of edges
  abstractive    summarizes several graph edges into one higher-level relationship
  unsupported    the graph gives no reasonable basis

Each prompt shows one G1 graph (its C3 node labels + undirected edges) and a batch of the
relations sampled from it; the model never sees N or the regime label. We then tabulate
regime x LLM-label, and cross-tabulate the LLM label against the structural heuristic bucket.

Purely reuses cached G2 extractions; the only new calls are the judge.
Table 1 uses --per 140.
Usage: python judge_table1.py --per 140 [--dry]
Writes out_spine/judge_pool.csv (the sample) and out_spine/judge_labels.csv (with LLM labels).
"""

import sys, json, argparse, random, time
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_pipeline import (
    condition_graph, ctx_names, batch_embed, emb, SCOPES, GRANS, OUT as SB_OUT)
from llm_client import chat, parse_json

TAU = 0.45
G2DIR = SB_OUT / "g2"
ARMS = ["TNL", "NL", "HQ"]
REGIME = {**{n: "small" for n in (4, 8, 12, 16)},
          **{n: "medium" for n in (32, 48, 64)},
          **{n: "large" for n in (128, 192, 256)}}   # 24 and 96 excluded (boundary)


def _c(u, v):
    return (u, v) if u <= v else (v, u)


def build(arm, s, g, ctxs, topos):
    _, dist = condition_graph(arm, s, g, "modular", 0.0, ctxs, topos)
    lab = {n["id"]: (dist.names.get(n["id"], {}).get("c3", "") or n["id"]) for n in dist.nodes}
    ids = sorted(lab)
    eset = {_c(u, v) for u, v, _ in dist.edges if u in lab and v in lab and u != v}
    adj = {}
    for (u, v) in eset:
        adj.setdefault(u, set()).add(v); adj.setdefault(v, set()).add(u)
    txt = [str(lab[i]).lower().strip() for i in ids]
    batch_embed(txt)
    V = np.stack([emb(t) for t in txt])
    return ids, lab, eset, adj, V


def within3(a, b, adj):
    seen, fr = {a}, {a}
    for _ in range(3):
        nxt = set()
        for x in fr:
            for y in adj.get(x, ()):
                if y == b:
                    return True
                if y not in seen:
                    seen.add(y); nxt.add(y)
        fr = nxt
        if not fr:
            break
    return False


def heuristic(a, b, eset, adj):
    if _c(a, b) in eset:
        return "literal"
    cn = len(adj.get(a, set()) & adj.get(b, set()))
    if cn >= 2:
        return "abstractive"
    if cn == 1 or within3(a, b, adj):
        return "derivable"
    return "unsupported"


def pool():
    ctxs = {a: ctx_names(a) for a in ARMS}
    topos = {a: json.loads((SB_OUT / f"{a}_topologies.json").read_text()) for a in ARMS}
    recs = []
    for arm in ARMS:
        for s in SCOPES:
            for g in GRANS:
                if f"s{s}_g{g}" not in topos[arm] or (s * g) not in REGIME:
                    continue
                ids, lab, eset, adj, V = build(arm, s, g, ctxs[arm], topos[arm])
                for rep in range(3):
                    f = G2DIR / f"scbrief1000_{arm}_s{s}g{g}_modular_p0_c3_r{rep}.json"
                    if not f.exists():
                        continue
                    d = json.loads(f.read_text(encoding="utf-8"))
                    trip = [t for t in d.get("triples", []) if isinstance(t, dict)]
                    ent = sorted({str(t[k]).lower().strip() for t in trip
                                  for k in ("s", "o") if str(t.get(k, "")).strip()})
                    if not ent:
                        continue
                    batch_embed(ent)
                    M = np.stack([emb(e) for e in ent])
                    Sm = M @ V.T; bi, bv = Sm.argmax(1), Sm.max(1)
                    gid = {e: (ids[bi[i]] if bv[i] >= TAU else None)
                           for i, e in enumerate(ent)}
                    seen = set()
                    for t in trip:
                        s_ = str(t.get("s", "")).strip(); o_ = str(t.get("o", "")).strip()
                        if not s_ or not o_:
                            continue
                        a, b = gid.get(s_.lower()), gid.get(o_.lower())
                        if a is not None and b is not None and a == b:
                            continue                         # collapsed, skip
                        if a is not None and b is not None:
                            if _c(a, b) in eset:
                                continue                     # literal, we sample non-literal
                            key = _c(a, b)
                            if key in seen:
                                continue
                            seen.add(key)
                            hb = heuristic(a, b, eset, adj)
                            recs.append(dict(arm=arm, s=s, g=g, rep=rep, N=s * g,
                                             regime=REGIME[s * g], subj=s_, obj=o_,
                                             a_lab=lab[a], b_lab=lab[b], heuristic=hb,
                                             grounded=1))
                        else:
                            key = ("UNG", s_.lower(), o_.lower())
                            if key in seen:
                                continue
                            seen.add(key)
                            recs.append(dict(arm=arm, s=s, g=g, rep=rep, N=s * g,
                                             regime=REGIME[s * g], subj=s_, obj=o_,
                                             a_lab="", b_lab="", heuristic="ungroundable",
                                             grounded=0))
    return pd.DataFrame(recs)


GRAPHS = {}


def graph_block(arm, s, g, ctxs, topos):
    key = (arm, s, g)
    if key not in GRAPHS:
        ids, lab, eset, adj, V = build(arm, s, g, ctxs, topos)
        nodes = ", ".join(sorted(lab[i] for i in ids))
        edges = "; ".join(f"{lab[u]} — {lab[v]}" for (u, v) in sorted(eset))
        GRAPHS[key] = (nodes, edges)
    return GRAPHS[key]


JUDGE_SYS = ("You classify how each asserted relation relates to a given knowledge graph. "
             "Answer only from the graph shown. Return strict JSON.")


def judge_cell(arm, s, g, rep, sub, ctxs, topos):
    nodes, edges = graph_block(arm, s, g, ctxs[arm], topos[arm])
    rels = "\n".join(f"{i+1}. {r.subj}  —  {r.obj}" for i, (_, r) in enumerate(sub.iterrows()))
    user = (
        "A knowledge graph is given as an undirected node list and edge list. A summary of "
        "this graph asserted the relations below (each is a pair of items asserted to be "
        "related). For each relation, classify it as exactly one of:\n"
        "  direct: it restates an edge present in the graph, allowing for synonyms or "
        "paraphrases of the node names.\n"
        "  path-supported: the two items are not directly linked, but are connected through "
        "a short chain of edges in the graph.\n"
        "  abstractive: it summarizes several of the graph's edges into one higher-level "
        "relationship.\n"
        "  unsupported: the graph gives no reasonable basis for the relation.\n\n"
        f"NODES: {nodes}\n\nEDGES: {edges}\n\nRELATIONS:\n{rels}\n\n"
        'Return JSON: {"labels": ["direct"|"path-supported"|"abstractive"|"unsupported", '
        "...]} with one label per relation, in order.")
    tag = f"judge_{arm}_s{s}g{g}_r{rep}_{len(sub)}"
    out = parse_json(chat(JUDGE_SYS, user, tag, max_tokens=1500)).get("labels", [])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=140)
    ap.add_argument("--percell", type=int, default=4)
    ap.add_argument("--dry", action="store_true")
    A = ap.parse_args()
    rng = random.Random(11)

    P = pool()
    P.to_csv(HERE / "out_spine" / "judge_pool.csv", index=False)
    print("pool sizes by regime x grounded:")
    print(P.groupby(["regime", "grounded"]).size().unstack(fill_value=0).to_string())
    print("\npool by regime x arm:")
    print(P.groupby(["regime", "arm"]).size().unstack(fill_value=0).to_string())

    # sample: <=percell per (arm,s,g,rep) cell, quota `per` per regime, interleave arms
    sample = []
    for reg in ("small", "medium", "large"):
        sub = P[P.regime == reg]
        by_cell = {k: v.index.tolist() for k, v in sub.groupby(["arm", "s", "g", "rep"])}
        cells = list(by_cell); rng.shuffle(cells)
        picked = []
        while cells and len(picked) < A.per:
            for ck in list(cells):
                idxs = by_cell[ck]
                if not idxs:
                    cells.remove(ck); continue
                take = rng.sample(idxs, min(A.percell, len(idxs)))
                for t in take:
                    idxs.remove(t)
                picked += take
                if len(picked) >= A.per:
                    break
        sample += picked[:A.per]
    S = P.loc[sample].copy()
    print(f"\nsampled {len(S)} relations ({S.regime.value_counts().to_dict()})")
    if A.dry:
        S.to_csv(HERE / "out_spine" / "judge_labels.csv", index=False)
        print("dry run: wrote sample without LLM labels"); sys.exit()

    ctxs = {a: ctx_names(a) for a in ARMS}
    topos = {a: json.loads((SB_OUT / f"{a}_topologies.json").read_text()) for a in ARMS}
    labels = [None] * len(S)
    S = S.reset_index(drop=True)
    t0 = time.time(); nc = 0
    for (arm, s, g, rep), grp in S.groupby(["arm", "s", "g", "rep"]):
        out = judge_cell(arm, s, g, rep, grp, ctxs, topos)
        for j, (pos, _) in enumerate(grp.iterrows()):
            labels[pos] = out[j] if j < len(out) else None
        nc += 1
        if nc % 10 == 0:
            print(f"  {nc} cells judged  {time.time()-t0:.0f}s", flush=True)
    S["llm_label"] = labels
    S.to_csv(HERE / "out_spine" / "judge_labels.csv", index=False)
    print(f"\nwrote judge_labels.csv ({len(S)} rows, {time.time()-t0:.0f}s)")
    good = S[S.llm_label.notna()]
    print("\n=== LLM label distribution by regime (share) ===")
    tab = (good.groupby("regime").llm_label.value_counts(normalize=True)
           .unstack(fill_value=0).reindex(["small", "medium", "large"]))
    print(tab.round(3).to_string())
    print(f"\n(n per regime: {good.groupby('regime').size().to_dict()})")
