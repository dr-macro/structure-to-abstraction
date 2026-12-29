"""The graph -> text -> graph pipeline on every (scope x granularity) cell.

  scope S       in {1,2,3,4}         number of themes
  granularity g in {4,8,16,32,64}    nodes per theme
  topology      modular (the built graph) plus edge-count-matched hierarchical / hub / er

For each source graph G1 an LLM writes a 1000-word brief, and an independent call
re-extracts (s, r, o) triples from that brief, which define G2. Three replicates per cell.
The main results use modular topology and the three-word node labels (c3).

G1 cells come from build_scope_granularity.py (out_scope/{arm}_s{S}_g{G}.json).
Arms: TNL (entity graphs), NL (= ACG in the paper), HQ (= DCG in the paper).

Usage: python run_pipeline.py graphs|briefs|all [--arm TNL] [--r 3]
Outputs: out_scope_battery/{arm}_topologies.json, out_scope_battery/g2/*.json
"""
from __future__ import annotations


import argparse, hashlib, json, re, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from graph_type import Graph
from build_scope_granularity import canon_of
from build_triplesnl_topologies import (
    fiedler_split, hierarchical_grounded, generate_hub_like_edges, generate_er_edges,
    canon, HAVE_KGCOLLAPSE)
from llm_client import chat, chat_model, parse_json, client

OUT = HERE / "out_scope_battery"; OUT.mkdir(exist_ok=True)
SCOPES = [1, 2, 3, 4]
GRANS = [4, 8, 16, 32, 64]
TOPOS = ["modular", "hierarchical", "hub", "er"]
SUM_CS = ["c1", "c3"]
SUM_WORDS = "950-1050"
SEED = 20260826
SIM_MIN = 0.45
CANON_LABEL = {"hormuz": "Strait of Hormuz / energy", "russia": "Russia-Ukraine war",
               "us_china": "US-China rivalry", "currency": "currency / monetary policy"}


# --------------------------- graphs & labels ------------------------------- #
def load_cell(arm, s, g):
    d = json.loads((HERE / "out_scope" / f"{arm}_s{s}_g{g}.json").read_text(encoding="utf-8"))
    return d


def ctx_names(arm):
    if arm == "NL":
        ctx = json.loads((HERE / "out_v4" / "context_512.json").read_text(encoding="utf-8"))
    elif arm == "TNL":
        ctx = json.loads((HERE / "out_triplesnl" / "context_triplesnl.json").read_text(encoding="utf-8"))
    else:
        ctx = json.loads((HERE / "out_resgen" / "context_hq_N256.json").read_text(encoding="utf-8"))
    return ctx


def _strip(sx):
    return re.sub(r"\[[^\]]*\]", "", str(sx)).strip().lower()


def cell_graph(arm, s, g, ctx) -> Graph:
    d = load_cell(arm, s, g)
    nodes, names = [], {}
    for nd in d["nodes"]:
        rec = ctx.get(f'{nd["theme"]}::{nd["cidx"]}', {})
        names[nd["id"]] = {c: _strip(rec.get(c, nd.get("name", nd["id"]))) for c in ("c1", "c2", "c3")}
        nodes.append({"id": nd["id"], "theme": nd["theme"]})
    edges = [(e["u"], e["v"], int(e.get("strength", 2))) for e in d["edges"]]
    return Graph(nodes=nodes, edges=edges, names=names,
                 meta={"arm": arm, "s": s, "g": g, "themes": d["themes"]})


def build_topologies(arm):
    """Edge-count-matched hierarchical/hub/er per (s,g) cell; modular = the built cell."""
    ctx = ctx_names(arm)
    out = {}
    for s in SCOPES:
        for g in GRANS:
            p = HERE / "out_scope" / f"{arm}_s{s}_g{g}.json"
            if not p.exists():
                continue
            G0 = cell_graph(arm, s, g, ctx)
            ids = [n["id"] for n in G0.nodes]
            theme_of = G0.theme_of()
            und = {}
            for u, v, w in G0.edges:
                if u != v:
                    und[canon(u, v)] = max(und.get(canon(u, v), 0), w)
            m = len(und)
            if not HAVE_KGCOLLAPSE:
                out[f"s{s}_g{g}"] = {"modular": [[a, b] for a, b in sorted(und)]}
                continue
            deg = G0.degree()
            subgroup_of = {}
            for t in set(theme_of.values()):
                tn = sorted([n for n in ids if theme_of[n] == t])
                idx = {nid: i for i, nid in enumerate(tn)}
                A = np.zeros((len(tn), len(tn)))
                for (a, b) in und:
                    if a in idx and b in idx:
                        A[idx[a], idx[b]] = A[idx[b], idx[a]] = 1
                for nid, l in zip(tn, fiedler_split(A)):
                    subgroup_of[nid] = f"{t}_s{int(l)}"
            hier, _ = hierarchical_grounded(ids, theme_of, subgroup_of, m, SEED + 17 * s + g)
            hub, _ = generate_hub_like_edges(ids, m, SEED + 17 * s + g,
                                             {"attachment_m": max(2, round(m / max(len(ids), 1)))})
            try:
                er, _ = generate_er_edges(ids, m, SEED + 17 * s + g, True, 400)
            except Exception:
                er, _ = generate_er_edges(ids, m, SEED + 17 * s + g, False, 400)
            out[f"s{s}_g{g}"] = {"modular": [[a, b] for a, b in sorted(und)],
                                 "hierarchical": [list(e) for e in hier],
                                 "hub": [[str(a), str(b)] for a, b in hub],
                                 "er": [[str(a), str(b)] for a, b in er]}
            print(f"  {arm} s{s} g{g}: {len(ids)}n m={m}", flush=True)
    (OUT / f"{arm}_topologies.json").write_text(json.dumps(out), encoding="utf-8")
    print(f"saved {OUT / f'{arm}_topologies.json'} ({len(out)} cells)")


def condition_graph(arm, s, g, topo, p, ctx, topos) -> tuple[Graph, Graph]:
    """The source graph G1 for one condition; topology edges replace modular ones.
    Returned twice, and p is always 0: both are kept for call compatibility."""
    G0 = cell_graph(arm, s, g, ctx)
    if topo != "modular":
        pairs = topos[f"s{s}_g{g}"][topo]
        G0 = Graph(nodes=G0.nodes, edges=[(a, b, 2) for a, b in pairs], names=G0.names,
                   meta=dict(G0.meta))
    return G0, G0


def scope_brief(gph: Graph, context, tag, words=SUM_WORDS):
    """The brief-generation prompt (Appendix C.1)."""
    lab = {n["id"]: (gph.names.get(n["id"], {}).get(context, "") or n["id"]) for n in gph.nodes}
    world = ", ".join(CANON_LABEL[t if t in CANON_LABEL else canon_of(t)]
                      for t in gph.meta.get("themes", []))
    edges = [f"{lab[u]} --influences--> {lab[v]}" for u, v, _ in gph.edges]
    user = (f"This knowledge graph spans: {world}. NODES are variables/entities; EDGES are the "
            f"stated relationships. Using ONLY this graph, summarize the OVERALL situation in "
            f"depth: main actors/factors, how they drive each other, and how the themes "
            f"connect.\n\n"
            f"NODES:\n{', '.join(lab[n['id']] for n in gph.nodes)}\n\nEDGES:\n"
            + "\n".join(edges) + f'\n\nReturn JSON: {{"brief": "<{words} word brief>"}}')
    system = (f"You write a thorough factual situation brief, {words} words, concrete, "
              "no preamble. Return strict JSON only.")
    return parse_json(chat(system, user, tag, max_tokens=6000)).get("brief", "")


# ---- batched embeddings with an on-disk cache ---- #
EMB = HERE / "emb_cache"; EMB.mkdir(exist_ok=True)


def batch_embed(texts):
    texts = [t for t in dict.fromkeys(texts)]
    missing = [t for t in texts
               if not (EMB / f"{hashlib.sha256(t.encode('utf-8')).hexdigest()[:24]}.json").exists()]
    for i in range(0, len(missing), 256):
        chunk = missing[i:i + 256]
        r = client.embeddings.create(model="text-embedding-3-small",
                                     input=[t[:8000] for t in chunk])
        for t, dd in zip(chunk, r.data):
            (EMB / f"{hashlib.sha256(t.encode('utf-8')).hexdigest()[:24]}.json").write_text(
                json.dumps(dd.embedding))


def emb(t):
    p = EMB / f"{hashlib.sha256(t.encode('utf-8')).hexdigest()[:24]}.json"
    v = np.array(json.loads(p.read_text()))
    return v / (np.linalg.norm(v) + 1e-9)


def _c(u, v):
    return (u, v) if u <= v else (v, u)


def match_to_source(triples, target: Graph, context):
    """Map each triple's endpoints to their nearest source node (cosine >= SIM_MIN).
    k = distinct node pairs the brief asserts; precision = share of them that are G1 edges."""
    lab = {n["id"]: (target.names.get(n["id"], {}).get(context, "") or n["id"])
           for n in target.nodes}
    batch_embed(list(lab.values()) + [e.lower() for t in triples for e in (t[0], t[2])])
    ids = list(lab)
    V = np.stack([emb(lab[i]) for i in ids]) if ids else np.zeros((0, 1))
    pairs = set()
    for s0, _, o in triples:
        cs, co = V @ emb(s0.lower()), V @ emb(o.lower())
        if len(cs) == 0 or cs.max() < SIM_MIN or co.max() < SIM_MIN:
            continue
        nu, nv = ids[int(cs.argmax())], ids[int(co.argmax())]
        if nu != nv:
            pairs.add(_c(nu, nv))
    k = len(pairs)
    if k == 0:
        return {"k": 0, "precision": np.nan}
    captured = pairs & {_c(u, v) for u, v, _ in target.edges}
    return {"k": k, "precision": round(len(captured) / k, 3)}


def extract_triples(brief: str, tag: str, model: str) -> list[tuple[str, str, str]]:
    """The single-pass re-extraction prompt (Appendix C.1)."""
    user = ("Extract the factual (subject, relation, object) triples asserted in this brief. "
            "Subjects/objects are the named entities or variables; keep their wording. "
            "Only relations the text actually asserts.\n\nBRIEF:\n" + brief +
            '\n\nReturn JSON: {"triples": [{"s": "...", "r": "...", "o": "..."}, ...]}')
    pred = parse_json(chat_model(model, "You extract knowledge-graph triples. JSON only.",
                                 user, tag, max_tokens=3000))
    out = []
    for t in pred.get("triples", []) or []:
        if not isinstance(t, dict):       # malformed item (bare string) — skip, don't crash
            continue
        s, r, o = (str(t.get(k, "")).strip() for k in ("s", "r", "o"))
        if s and o and s.lower() != o.lower():
            out.append((s, r, o))
    return out


# --------------------------------- stages ---------------------------------- #
def conditions(ps):
    for s in SCOPES:
        for g in GRANS:
            for topo in TOPOS:
                for p in [0.0] + ps:
                    yield s, g, topo, p


def stage_briefs(arm, R):
    """Write every cell's brief + re-extracted triples (G2) to
    out_scope_battery/g2/{tag}.json, plus g2_index_{arm}.csv. Resumable via the LLM cache."""
    import pandas as pd
    ctx = ctx_names(arm)
    topos = json.loads((OUT / f"{arm}_topologies.json").read_text())
    G2DIR = OUT / "g2"; G2DIR.mkdir(exist_ok=True)
    idx = []
    for s, g, topo, p in conditions([]):
        if topo not in topos.get(f"s{s}_g{g}", {}):
            continue
        for C in SUM_CS:
            for rep in range(R):
                tag = f"scbrief1000_{arm}_s{s}g{g}_{topo}_p{p:g}_{C}_r{rep}"
                clean, dist = condition_graph(arm, s, g, topo, p, ctx, topos)
                brief = scope_brief(dist, C, tag)
                if not brief.strip():
                    continue
                triples = extract_triples(brief, "rtx_" + tag, "gpt-5-mini")
                payload = {"arm": arm, "Nscope": s, "Ngranularity": g, "topology": topo,
                           "p": p, "C": C, "rep": rep, "tag": tag,
                           "themes": dist.meta.get("themes", []),
                           "source_n_nodes": len(dist.nodes), "source_n_edges": len(dist.edges),
                           "brief": brief, "n_triples": len(triples),
                           "triples": [{"s": a, "r": r0, "o": b} for a, r0, b in triples]}
                (G2DIR / f"{tag}.json").write_text(json.dumps(payload, indent=1),
                                                   encoding="utf-8")
                idx.append({k: payload[k] for k in ("arm", "Nscope", "Ngranularity",
                                                    "topology", "p", "C", "rep",
                                                    "n_triples", "tag")})
    pd.DataFrame(idx).to_csv(OUT / f"g2_index_{arm}.csv", index=False)
    print(f"exported {len(idx)} briefs+G2 graphs -> {G2DIR} (+ g2_index_{arm}.csv)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["graphs", "briefs", "all"])
    ap.add_argument("--arm", default="NL")
    ap.add_argument("--r", type=int, default=3)
    a = ap.parse_args()
    if a.stage in ("graphs", "all"):
        build_topologies(a.arm)
    if a.stage in ("briefs", "all"):
        stage_briefs(a.arm, a.r)


if __name__ == "__main__":
    main()
