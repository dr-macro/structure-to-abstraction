"""Brief-length sweep (Figure 3b, 3c): the same source graphs summarised at ~130, 600, 1000
and 2000 words. Cells: modular, c3 labels, scope {1,4} x granularity {4,8,16,32,64}, 3 reps.

  k          distinct source-node pairs the brief asserts
  precision  share of those pairs that are real edges of the source graph

Usage: python length_sweep.py [--arm NL|TNL|HQ] [--lengths 130,600,1000,2000]
                              [--scopes 1,4] [--grans 4,8,16,32,64] [--reps 3] [--workers 6]
Writes out_scope_battery/length_sweep_{ARM}.csv
"""
from __future__ import annotations


import argparse, json, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_pipeline import (
    condition_graph, ctx_names, match_to_source, extract_triples, canon_of, CANON_LABEL,
    OUT)
from llm_client import chat_model, parse_json

ARM = "NL"
SCOPES = [1, 4]
GRANS = [4, 8, 16, 32, 64]
R = 3
LENGTHS = {"130": "110-140", "600": "550-650", "1000": "950-1050", "2000": "1900-2100"}
MAXTOK = {"130": 1500, "600": 4000, "1000": 6000, "2000": 10000}


def world_of(themes):
    return ", ".join(CANON_LABEL[t if t in CANON_LABEL else canon_of(t)] for t in themes)


def brief_len(gph, words, tag, maxtok):
    lab = {n["id"]: (gph.names.get(n["id"], {}).get("c3", "") or n["id"]) for n in gph.nodes}
    sysp = (f"You write a thorough factual situation brief, {words} words, concrete, "
            "no preamble. Return strict JSON only.")
    user = (f"This knowledge graph spans: {world_of(gph.meta.get('themes', []))}. NODES are "
            f"variables/entities; EDGES are the stated relationships. Using ONLY this graph, "
            f"summarize the OVERALL situation in depth: main actors/factors, how they drive "
            f"each other, and how the themes connect.\n\nNODES:\n"
            + ", ".join(lab[n["id"]] for n in gph.nodes) + "\n\nEDGES:\n"
            + "\n".join(f"{lab[u]} --influences--> {lab[v]}" for u, v, _ in gph.edges)
            + f'\n\nReturn JSON: {{"brief": "<{words} word brief>"}}')
    return parse_json(chat_model("gpt-5-mini", sysp, user, tag,
                                 max_tokens=maxtok)).get("brief", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default=ARM)
    ap.add_argument("--lengths", default=",".join(LENGTHS))
    ap.add_argument("--scopes", default=",".join(map(str, SCOPES)))
    ap.add_argument("--grans", default=",".join(map(str, GRANS)))
    ap.add_argument("--reps", type=int, default=R)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    arm = a.arm
    lengths = [L for L in a.lengths.split(",") if L]
    scopes = [int(x) for x in a.scopes.split(",")]
    grans = [int(x) for x in a.grans.split(",")]

    ctx = ctx_names(arm)
    topos = json.loads((OUT / f"{arm}_topologies.json").read_text())
    jobs = [(s, g, L, rep) for s in scopes for g in grans for L in lengths
            for rep in range(a.reps)]
    print(f"{arm}: {len(jobs)} cells", flush=True)

    def cell(job):
        s, g, L, rep = job
        clean, dist = condition_graph(arm, s, g, "modular", 0.0, ctx, topos)
        tag = f"slbrief{L}_{arm}_s{s}g{g}_modular_p0_c3_r{rep}"
        brief = brief_len(dist, LENGTHS[L], tag, MAXTOK[L])
        row = {"arm": arm, "Nscope": s, "Ngran": g, "length": L, "rep": rep,
               "n_nodes": len(dist.nodes), "n_edges": len(dist.edges)}
        if not brief.strip():
            return row
        triples = extract_triples(brief, "rtx_" + tag, "gpt-5-mini")
        sc = match_to_source(triples, dist, "c3")
        return {**row, "brief_words": len(brief.split()), "n_triples": len(triples), **sc}

    rows = []
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for fut in as_completed([ex.submit(cell, j) for j in jobs]):
            rows.append(fut.result())
            if len(rows) % 20 == 0:
                print(f"  {len(rows)}/{len(jobs)}", flush=True)
    df = pd.DataFrame(rows)
    df["length"] = pd.Categorical(df["length"], categories=lengths, ordered=True)
    df = df.sort_values(["Nscope", "Ngran", "length", "rep"])
    csv = OUT / f"length_sweep_{arm}.csv"
    df.to_csv(csv, index=False)
    print("actual words:", df.groupby("length", observed=True)["brief_words"]
          .mean().round(0).to_dict())
    for metric in ("precision", "k"):
        print(f"\n=== {metric}: mean by Ngran x Nscope x length ===")
        print(df.pivot_table(index="Ngran", columns=["Nscope", "length"], values=metric,
                             aggfunc="mean", observed=True).round(3).to_string())

    print(f"\nsaved {csv}")


if __name__ == "__main__":
    main()
