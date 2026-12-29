"""Extractor control (Appendix B, Figure 6c): re-extract G2 from every TNL brief with G0's own
multi-pass, chunked procedure instead of the single whole-brief call.

Same prompt object, system message, model, temperature, entity-merge judge, relation
classifier and admission rule as G0, imported from spine_multitheme / dynamics_tests /
everything_graph_*:

  G0 (spine_multitheme.py)                   G2 here
  ----------------------------------------   ------------------------------------------
  20 headlines/call  (~240 words)             8 brief sentences/call (~170 words)
  gpt-5-mini, temperature 0.0, 3 reps        identical, 3 passes per brief
  entity merge: cos>=.55, LLM same/diff      identical judge (gpt-4o-mini)
  relation classes -> causal only            identical; G0's mapping reused for known verbs
  admission: n_sources>=2 | weight>=2 |      identical rule (co-occurrence = same sentence,
             anchors + cooc>=1                 as G0's was same headline)

The prompt still says "news headlines": it is kept verbatim so that only the text differs.
Scoring is unchanged (quotient_metric.quotient_cov_abs). Two edge sets are kept: `spine`
(G0's admission rule applied to G2; the blue line) and `all` (every causal pair).

TNL only: the concept-level reference is generated rather than extracted, so it has no
extraction procedure to match.

Usage:  python extractor_control.py extract|build|recovery|all [--sents 8] [--passes 3]
Writes: out_extractor_control/{cache/, matched_edges.json, matched_covabs_vs_baseline.csv}
"""
from __future__ import annotations


import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT))

import dynamics_tests as dt
import vester_core as vc
import everything_graph_categorize as ec
import everything_graph_layers as egl
import spine_multitheme as SM
from everything_graph_stability import _chat_json

ARM = "TNL"
G2DIR = HERE / "out_scope_battery" / "g2"
OUT = HERE / "out_extractor_control"; OUT.mkdir(parents=True, exist_ok=True)
CACHE = OUT / "cache"; CACHE.mkdir(exist_ok=True)
SCOPES, GRANS, BRIEF_REPS = [1, 2, 3, 4], [4, 8, 16, 32, 64], [0, 1, 2]
WORKERS = 8
_norm = SM._norm


# --------------------------------------------------------------------------- #
def sentences(brief: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", str(brief)) if s.strip()]


def load_brief(s, g, r):
    p = G2DIR / f"scbrief1000_{ARM}_s{s}g{g}_modular_p0_c3_r{r}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8")).get("brief", "")


def _cached(key: str, fn):
    p = CACHE / (hashlib.sha256(key.encode()).hexdigest()[:24] + ".json")
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    out = fn()
    p.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


# --------------------------------------------------------------------------- #
# stage 1: extract with G0's instrument, `passes` independent times per brief
# --------------------------------------------------------------------------- #
def extract_brief(s, g, r, sents_per_batch, passes):
    brief = load_brief(s, g, r)
    if not brief:
        return None
    x = extract_text(brief, f"{ARM}|s{s}g{g}r{r}", sents_per_batch, passes)
    x.update({"Nscope": s, "Ngran": g, "brief_rep": r})
    return x


def extract_text(brief, tag, sents_per_batch, passes):
    """G0's instrument applied to arbitrary brief text. `tag` scopes the cache; the batch text
    is part of the key too, so different briefs never collide."""
    sents = sentences(brief)
    batches = [(i, sents[i:i + sents_per_batch]) for i in range(0, len(sents), sents_per_batch)]
    client = dt.get_client()

    def one(args):
        k, (start, batch) = args
        key = f"matched|{tag}|pass{k}|b{start}|n{sents_per_batch}|" + "\n".join(batch)

        def call():
            raw = _chat_json(client, SM.EXTRACT_MODEL, dt._triple_prompt(batch),
                             system=dt._TRIPLE_SYS, temperature=0.0)
            ents = [str(x).strip() for x in (raw.get("entities") or []) if str(x).strip()]
            trs = []
            for t in (raw.get("triples") or []):
                s_, r_, o_ = (str(t.get(k_, "")).strip() for k_ in ("s", "r", "o"))
                if s_ and r_ and o_:
                    hl = t.get("headline")
                    trs.append({"s": s_, "r": r_, "o": o_,
                                "sent_idx": start + hl if isinstance(hl, int) else None})
            return {"entities": ents, "triples": trs}
        return k, _cached(key, call)

    jobs = [(k, b) for k in range(passes) for b in batches]
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        res = list(ex.map(one, jobs))
    reps = []
    for k in range(passes):
        ec_, tr = Counter(), []
        for kk, d in res:
            if kk == k:
                ec_.update(d["entities"]); tr.extend(d["triples"])
        reps.append({"entity_counts": dict(ec_), "triples": tr})
    return {"n_sentences": len(sents), "n_batches": len(batches),
            "words_per_batch": float(np.mean([len(" ".join(b).split()) for _, b in batches])),
            "reps": reps}


def stage_extract(sents_per_batch, passes):
    allx = {}
    for s in SCOPES:
        for g in GRANS:
            for r in BRIEF_REPS:
                x = extract_brief(s, g, r, sents_per_batch, passes)
                if x:
                    allx[f"s{s}g{g}r{r}"] = x
            print(f"  extracted s{s} g{g}", flush=True)
    (OUT / "matched_extractions.json").write_text(json.dumps(allx, ensure_ascii=False),
                                                   encoding="utf-8")
    n = sum(len(x["reps"][0]["triples"]) for x in allx.values())
    print(f"saved matched_extractions.json ({len(allx)} briefs, ~{n} triples in pass 1)")
    return allx


# --------------------------------------------------------------------------- #
# stage 2: G0's canonicalisation, relation filter and tier rule -- per brief
# --------------------------------------------------------------------------- #
def samas(nodes: list[str], tag: str, cos_min=0.55, max_pairs=400) -> dict:
    """G0's entity merge: embedding candidates at cos>=.55, LLM same/different judge with
    egl.SAMAS_SYS, union-find with the same chaining guard. Per brief (its entity pool)."""
    nodes = sorted(set(nodes))
    if len(nodes) < 2:
        return {}

    def run():
        client = dt.get_client()
        E = vc.embed_texts(client, nodes)
        sims = E @ E.T
        cand = [(float(sims[i, j]), i, j) for i in range(len(nodes))
                for j in range(i + 1, len(nodes)) if sims[i, j] >= cos_min]
        cand.sort(reverse=True); cand = cand[:max_pairs]
        verdicts = {}
        for b in range(0, len(cand), 50):
            chunk = cand[b:b + 50]
            lines = "\n".join(f"{k}. '{nodes[i]}'  vs  '{nodes[j]}'"
                              for k, (c, i, j) in enumerate(chunk))
            raw = _chat_json(client, SM.CLS_MODEL,
                             "For each pair, answer same or different. Return strict JSON "
                             '{"labels": {"<index>": "same|different"}}.\n\nPAIRS:\n' + lines,
                             system=egl.SAMAS_SYS, temperature=0.0, seed=7)
            labels = raw.get("labels", raw)
            for k, (c, i, j) in enumerate(chunk):
                v = str(labels.get(str(k), labels.get(k, "different"))).strip().lower()
                verdicts[f"{i}|{j}"] = {"a": nodes[i], "b": nodes[j], "same": v == "same"}
        return {"pairs": verdicts}

    data = _cached(f"samas|{tag}|" + "|".join(nodes), run)
    parent = {}

    def f(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for pr in data["pairs"].values():
        if pr["same"]:
            ra, rb = f(_norm(pr["a"])), f(_norm(pr["b"]))
            if ra != rb:
                parent[ra] = rb
    clusters = defaultdict(list)
    for k in list(parent):
        clusters[f(k)].append(k)
    amap = {}
    for rep, mem in clusters.items():
        if len(mem) > SM.ALIAS_MAX_CLUSTER:
            continue
        for m in mem:
            amap[m] = rep
    return amap


def build_edges(reps, sents, key, cats):
    """G0's canonicalisation + causal filter + tier rule on one brief's extraction passes.
    Returns {"edges": [...], "n_entities_canon", "n_alias_merges"}."""
    pool = set()
    for rep in reps:
        pool |= set(rep["entity_counts"])
    amap = samas(sorted(pool), tag=key)
    canon = lambda e: amap.get(_norm(e), _norm(e))
    surfaces = defaultdict(Counter); node_reps = defaultdict(set)
    agg = defaultdict(lambda: {"w": 0, "sources": set()})
    for k, rep in enumerate(reps):
        ents = set(rep["entity_counts"])
        for e in ents:
            node_reps[canon(e)].add(k); surfaces[canon(e)][e] += 1
        for t in rep["triples"]:
            if t["s"] not in ents or t["o"] not in ents:
                continue
            a, b = canon(t["s"]), canon(t["o"])
            if cats.get(_norm(t["r"])) != "causal" or a == b:
                continue
            agg[(a, b)]["w"] += 1; agg[(a, b)]["sources"].add(k)
    # co-occurrence = same SENTENCE (G0: same headline), via G0's own mention index
    mentions = SM._mention_index(sents, {rep_: set(c) for rep_, c in surfaces.items()})
    by_sent = defaultdict(set)
    for e, idxs in mentions.items():
        for i in idxs:
            by_sent[i].add(e)
    cooc = Counter()
    for es in by_sent.values():
        for u, v in combinations(sorted(es), 2):
            cooc[frozenset((u, v))] += 1
    anchors = {n for n, rp in node_reps.items() if len(rp) >= 2}
    edges = []
    for (a, b), e in agg.items():
        c = cooc.get(frozenset((a, b)), 0)
        spine = (len(e["sources"]) >= 2 or e["w"] >= 2
                 or (a in anchors and b in anchors and c >= 1))
        edges.append({"s": a, "o": b, "weight": e["w"], "n_sources": len(e["sources"]),
                      "cooc": c, "tier": "spine" if spine else "periphery"})
    return {"edges": edges, "n_entities_canon": len(node_reps), "n_alias_merges": len(amap)}


def relation_cats(all_reps, cache_name="matched_g2_relation_categories.json"):
    """G0's relation mapping, extended with the identical classifier for verbs G0 never saw.
    Pass EVERY brief's passes at once: ec.classify_relations returns its cache untouched when
    the file exists, so a mapping built on fewer verbs would silently drop later ones."""
    g0cats = json.loads((ec.OUTDIR / "spine4_relation_categories.json")
                        .read_text(encoding="utf-8"))["mapping"]
    rels = set()
    for rep in all_reps:
        ents = set(rep["entity_counts"])
        for t in rep["triples"]:
            if t["s"] in ents and t["o"] in ents:
                rr = _norm(t["r"])
                if rr:
                    rels.add(rr)
    new = sorted(r for r in rels if r not in g0cats)
    print(f"[cats] {len(rels)} relation verbs, {len(new)} not in G0's mapping", flush=True)
    cats = dict(g0cats)
    if new:
        cpath = ec.OUTDIR / cache_name
        have = (json.loads(cpath.read_text(encoding="utf-8"))["mapping"]
                if cpath.exists() else {})
        force = any(r not in have for r in new)
        cats.update(ec.classify_relations(new, model=SM.CLS_MODEL, force=force,
                                          cache_name=cache_name))
        cats.update({r: c for r, c in have.items() if r not in cats})
    return cats


def stage_build():
    allx = json.loads((OUT / "matched_extractions.json").read_text(encoding="utf-8"))
    # relation categories: reuse G0's mapping, classify only verbs G0 never saw
    g0cats = json.loads((ec.OUTDIR / "spine4_relation_categories.json")
                        .read_text(encoding="utf-8"))["mapping"]
    rels = set()
    for x in allx.values():
        for rep in x["reps"]:
            ents = set(rep["entity_counts"])
            for t in rep["triples"]:
                if t["s"] in ents and t["o"] in ents:
                    rr = _norm(t["r"])
                    if rr:
                        rels.add(rr)
    new = sorted(r for r in rels if r not in g0cats)
    print(f"[build] {len(rels)} relation verbs, {len(new)} not in G0's mapping -> classifying")
    cats = dict(g0cats)
    if new:
        # ec.classify_relations returns its cache file untouched whenever it exists, so a
        # mapping built on a smaller verb set would silently leave later verbs unmapped
        # (-> treated as non-causal -> dropped). Re-run with force when coverage is short.
        cpath = ec.OUTDIR / "matched_g2_relation_categories.json"
        have = (json.loads(cpath.read_text(encoding="utf-8"))["mapping"]
                if cpath.exists() else {})
        force = any(r not in have for r in new)
        cats.update(ec.classify_relations(new, model=SM.CLS_MODEL, force=force,
                                          cache_name="matched_g2_relation_categories.json"))
        cats.update({r: c for r, c in have.items() if r not in cats})

    edges_out = {}
    for key, x in allx.items():
        s, g, r = x["Nscope"], x["Ngran"], x["brief_rep"]
        built = build_edges(x["reps"], sentences(load_brief(s, g, r)), key, cats)
        edges_out[key] = {"Nscope": s, "Ngran": g, "brief_rep": r, **built}
        print(f"  built {key}: {len(built['edges'])} causal pairs, "
              f"{sum(e['tier']=='spine' for e in built['edges'])} spine-tier", flush=True)
    (OUT / "matched_edges.json").write_text(json.dumps(edges_out, ensure_ascii=False),
                                             encoding="utf-8")
    print(f"saved matched_edges.json")
    return edges_out


# --------------------------------------------------------------------------- #
# stage 3: end-to-end recovery
# --------------------------------------------------------------------------- #
def stage_covabs():
    """rec(G2, G0) for the multi-pass G2, next to the single-pass baseline. One difference is
    inherent: these G2 nodes are entity-merged (as G0's were), the baseline's are raw
    strings, so the candidate set is smaller and its blocks larger."""
    from quotient_metric import quotient_cov_abs
    edges_out = json.loads((OUT / "matched_edges.json").read_text(encoding="utf-8"))
    rows = []
    for key, x in edges_out.items():
        s, g, r = x["Nscope"], x["Ngran"], x["brief_rep"]
        for tier, sel in [("spine", [e for e in x["edges"] if e["tier"] == "spine"]),
                          ("all", x["edges"])]:
            pairs = {tuple(sorted((e["s"], e["o"]))) for e in sel}
            lab = {t: t for pr in pairs for t in pr}
            if not lab:
                continue
            q = quotient_cov_abs(lab, list(pairs), "spine", rng=np.random.default_rng(s * 100 + g))
            rows.append({"Nscope": s, "Ngran": g, "N": s * g, "brief_rep": r, "tier": tier,
                         "n_cand": len(lab), "cov_abs": q["cov_abs"], "er_abs": q["er_abs"],
                         "net": q["cov_abs"] - q["er_abs"]})
        print(f"  cov_abs {key}", flush=True)
    m = pd.DataFrame(rows)
    m.to_csv(OUT / "matched_covabs.csv", index=False)
    b = pd.read_csv(HERE / "out_spine" / "quotient_coverage_spine_g2.csv")
    b = b[(b.arm == ARM) & (b.C == "c3") & (b.topology == "modular")]
    base = b.groupby(["Nscope", "Ngran"]).agg(base_cov=("cov_abs", "mean"),
                                              base_er=("er_abs", "mean"), base_ncand=("n_cand", "mean"))
    sp = m[m.tier == "spine"].groupby(["Nscope", "Ngran"]).agg(m_cov=("cov_abs", "mean"),
                                                                 m_er=("er_abs", "mean"), m_ncand=("n_cand", "mean"))
    al = m[m.tier == "all"].groupby(["Nscope", "Ngran"]).agg(u_cov=("cov_abs", "mean"))
    t = base.join(sp).join(al).reset_index()
    t.to_csv(OUT / "matched_covabs_vs_baseline.csv", index=False)
    print("\n=== TNL cov_abs G2->G0 (paper's quotient metric): baseline vs matched ===")
    print(t.round(4).to_string(index=False))
    print("\n=== by granularity (mean over scopes) ===")
    print(t.groupby("Ngran")[["base_ncand", "m_ncand", "base_cov", "m_cov", "u_cov",
                              "base_er", "m_er"]].mean().round(4).to_string())
    print("\n=== does the cov_abs peak move? (granularity at max, per scope) ===")
    for s_, d in t.groupby("Nscope"):
        d = d.set_index("Ngran")
        print(f"  scope {s_}: baseline g={int(d.base_cov.idxmax())}  matched-spine g={int(d.m_cov.idxmax())}  "
              f"matched-all g={int(d.u_cov.idxmax())}")
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "build", "recovery", "all"])
    ap.add_argument("--sents", type=int, default=8)
    ap.add_argument("--passes", type=int, default=3)
    a = ap.parse_args()
    if a.cmd in ("extract", "all"):
        stage_extract(a.sents, a.passes)
    if a.cmd in ("build", "all"):
        stage_build()
    if a.cmd in ("recovery", "all"):
        stage_covabs()


if __name__ == "__main__":
    main()
