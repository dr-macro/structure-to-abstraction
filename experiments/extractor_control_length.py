"""Extractor control on the brief-length sweep (Appendix B, Figures 6a and 6b): the same 130 /
600 / 1000 / 2000-word TNL briefs, read by the single-pass extractor and by G0's multi-pass
chunked procedure, scored side by side.

Briefs and single-pass extractions come from length_sweep.py's cache and are never
regenerated: a missing one is skipped. Only the multi-pass extraction makes new calls.

Per brief x {baseline, matched_spine, matched_all}:
    budget   distinct relations
    cov_abs  end-to-end recovery rec(G2, G0)

Usage:  python extractor_control_length.py [--sents 8] [--passes 3]
Writes: out_extractor_control/length/matched_length.csv
"""
from __future__ import annotations


import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))

import extractor_control as M
import length_sweep as TL
from run_pipeline import condition_graph, ctx_names, extract_triples, OUT as SB
from quotient_metric import quotient_cov_abs
from llm_client import CACHE, chat_model, parse_json

ARM = "TNL"
OUT = M.OUT / "length"; OUT.mkdir(parents=True, exist_ok=True)
LENGTHS = ["130", "600", "1000", "2000"]
SCOPES, GRANS, REPS = [1, 4], [4, 8, 16, 32, 64], [0, 1, 2]
XSYS = "You extract knowledge-graph triples. JSON only."
LC = {130: "#999999", 600: "#1f77b4", 1000: "#2ca02c", 2000: "#d62728"}


def _is_cached(model, system, user, tag):
    k = hashlib.sha256(json.dumps([model, system, user, tag]).encode()).hexdigest()[:32]
    return (CACHE / f"{k}.json").exists()


def _pairs(triples):
    out = set()
    for t in triples:
        if isinstance(t, dict):
            s, o = t.get("s", ""), t.get("o", "")
        else:
            s, o = t[0], t[2]
        s, o = str(s).lower().strip(), str(o).lower().strip()
        if s and o and s != o:
            out.add(tuple(sorted((s, o))))
    return out


def brief_and_baseline(dist, s, g, L, rep):
    """The cached length-sweep brief and its cached baseline extraction; None if either is
    not in cache (never regenerated)."""
    lab = {n["id"]: (dist.names.get(n["id"], {}).get("c3", "") or n["id"]) for n in dist.nodes}
    tag = f"slbrief{L}_{ARM}_s{s}g{g}_modular_p0_c3_r{rep}"
    words = TL.LENGTHS[L]
    sysp = (f"You write a thorough factual situation brief, {words} words, concrete, "
            "no preamble. Return strict JSON only.")
    user = (f"This knowledge graph spans: {TL.world_of(dist.meta.get('themes', []))}. NODES are "
            f"variables/entities; EDGES are the stated relationships. Using ONLY this graph, "
            f"summarize the OVERALL situation in depth: main actors/factors, how they drive "
            f"each other, and how the themes connect.\n\nNODES:\n"
            + ", ".join(lab[n["id"]] for n in dist.nodes) + "\n\nEDGES:\n"
            + "\n".join(f"{lab[u]} --influences--> {lab[v]}" for u, v, _ in dist.edges)
            + f'\n\nReturn JSON: {{"brief": "<{words} word brief>"}}')
    if not _is_cached("gpt-5-mini", sysp, user, tag):
        return None
    brief = parse_json(chat_model("gpt-5-mini", sysp, user, tag, max_tokens=TL.MAXTOK[L])).get("brief", "")
    xu = ("Extract the factual (subject, relation, object) triples asserted in this brief. "
          "Subjects/objects are the named entities or variables; keep their wording. "
          "Only relations the text actually asserts.\n\nBRIEF:\n" + brief +
          '\n\nReturn JSON: {"triples": [{"s": "...", "r": "...", "o": "..."}, ...]}')
    if not _is_cached("gpt-5-mini", XSYS, xu, "rtx_" + tag):
        return None
    base_tr = extract_triples(brief, "rtx_" + tag, "gpt-5-mini")
    return brief, base_tr


def run(sents_per_batch, passes, brief_workers=4, build_workers=6):
    """Phased, parallel across briefs. Extraction: an outer pool of `brief_workers` briefs,
    each running M.extract_text's own 8-thread inner pool (so <= 32 requests in flight;
    vc._call_with_retry backs off on 429s). Relation classification is a barrier -- it needs
    every brief's verbs at once. Entity-merge judging and scoring are then pooled across
    briefs too; both were fully sequential before and dominated wall-clock."""
    from concurrent.futures import ThreadPoolExecutor
    ctx = ctx_names(ARM)
    topos = json.loads((SB / f"{ARM}_topologies.json").read_text())

    # phase A -- briefs + baseline extractions, all cache reads
    items = []
    for s in SCOPES:
        for g in GRANS:
            clean, dist = condition_graph(ARM, s, g, "modular", 0.0, ctx, topos)
            for L in LENGTHS:
                for rep in REPS:
                    got = brief_and_baseline(dist, s, g, L, rep)
                    if not got:
                        print(f"  skip s{s}g{g} L{L} r{rep}: not in cache", flush=True)
                        continue
                    brief, base_tr = got
                    items.append({"key": f"{ARM}|L{L}|s{s}g{g}r{rep}", "s": s, "g": g,
                                  "L": int(L), "rep": rep, "dist": dist, "brief": brief,
                                  "base_tr": base_tr})
    print(f"phase A: {len(items)} briefs from cache", flush=True)

    # phase B -- G0-instrument extraction, parallel across briefs
    done = [0]

    def _extract(it):
        it["x"] = M.extract_text(it["brief"], it["key"], sents_per_batch, passes)
        done[0] += 1
        if done[0] % 10 == 0:
            print(f"  extracted {done[0]}/{len(items)}", flush=True)
        return it
    with ThreadPoolExecutor(max_workers=brief_workers) as ex:
        items = list(ex.map(_extract, items))
    print("phase B: extraction complete", flush=True)

    # phase C -- relation classification (barrier: needs every verb)
    cats = M.relation_cats([rep for it in items for rep in it["x"]["reps"]],
                           cache_name="matched_length_relation_categories.json")

    # phase D -- entity merge + tier rule, parallel across briefs
    def _build(it):
        it["built"] = M.build_edges(it["x"]["reps"], M.sentences(it["brief"]), it["key"], cats)
        return it
    with ThreadPoolExecutor(max_workers=build_workers) as ex:
        items = list(ex.map(_build, items))
    print("phase D: build complete", flush=True)

    # phase E -- scoring, parallel across briefs
    def _score_item(it):
        s, g, L, rep, dist, built = it["s"], it["g"], it["L"], it["rep"], it["dist"], it["built"]
        out = []
        g1E = {tuple(sorted((u, v))) for u, v, _ in dist.edges if u != v}
        sets = {"baseline": _pairs(it["base_tr"]),
                "matched_spine": {tuple(sorted((e["s"], e["o"]))) for e in built["edges"]
                                  if e["tier"] == "spine"},
                "matched_all": {tuple(sorted((e["s"], e["o"]))) for e in built["edges"]}}
        for name, pairs in sets.items():
            row = {"Nscope": s, "Ngran": g, "N": s * g, "length": L, "rep": rep,
                   "extractor": name, "brief_words": len(it["brief"].split()),
                   "g1_edges": len(g1E), "budget": len(pairs),
                   "words_per_batch": it["x"]["words_per_batch"], "n_batches": it["x"]["n_batches"]}
            if pairs:
                lab = {t: t for pr in pairs for t in pr}
                q = quotient_cov_abs(lab, list(pairs), "spine", rng=np.random.default_rng(s * 100 + g + L))
                row.update({"cov_abs": q["cov_abs"], "er_abs": q["er_abs"]})
            out.append(row)
        return out

    rows = []
    with ThreadPoolExecutor(max_workers=build_workers) as ex:
        for i, out in enumerate(ex.map(_score_item, items)):
            rows.extend(out)
            if (i + 1) % 20 == 0:
                print(f"  scored {i+1}/{len(items)}", flush=True)
    print("phase E: scoring complete", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "matched_length.csv", index=False)
    print(f"saved {OUT/'matched_length.csv'} ({len(df)} rows)")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sents", type=int, default=8)
    ap.add_argument("--passes", type=int, default=3)
    a = ap.parse_args()
    run(a.sents, a.passes)


if __name__ == "__main__":
    main()
