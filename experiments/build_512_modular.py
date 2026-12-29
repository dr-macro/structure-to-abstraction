"""
Stage 2: RowFill cross-theme bridges and assemble the connected 512-node
REAL-CAUSAL MODULAR graph.

- Loads the 4 theme reservoir sub-cores (128 concepts each).
- Block-diagonal merge -> 512 nodes with within-theme causal edges.
- RowFill the cross-theme off-blocks among the top-64-by-P concepts per theme
  (256 source rows, each scoring the 3x64 cross-theme targets). Per-row disk
  cache -> resumable + monitorable. Same grounded method as the original
  4-core merge (coc_kge.llm_row_fill_prompt), one LLM call per source concept.
- Assemble modular512 = block-diagonal + bridges; guarantee cross-theme
  connectivity with a minimal semantic stitch if RowFill leaves a theme isolated.
- Save graph512_modular.json (namespaced nodes + intra/bridge edges) and the
  balanced nested prefixes (top-N/4 concepts per theme) for N=16..512.
"""
from __future__ import annotations


import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np, pandas as pd, networkx as nx
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

import vester_core as vc
import dynamics_tests as dt
from coc_kge import llm_row_fill_prompt, parse_row_impacts
from openai import OpenAI

OUT = HERE / "out_v4"
RES = OUT / "reservoir"
RFCACHE = OUT / "rowfill512_cache"
RFCACHE.mkdir(parents=True, exist_ok=True)
THEMES = ["hormuz_energy", "russia_ukraine", "us_china_tech", "currency_monetary"]
K_BRIDGE = 64
MODEL = vc.DEFAULT_MODEL
SIZES = [16, 32, 64, 128, 256, 512]
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def slice_core(core, k: int):
    """Top-k concepts (already P-sorted) as a standalone CoreOntology."""
    ids = core.var_ids[:k]
    M = np.asarray(core.M, float)[:k, :k]
    var_names = {i: core.var_names[i] for i in ids}
    variables = [dict(v) for v in core.variables[:k]]
    AS, PS, med_AS, med_PS, roles = vc._roles(M, ids, var_names)
    G = nx.DiGraph()
    for n, i in enumerate(ids):
        G.add_node(i, name=var_names[i], kind="variable", AS=int(AS[n]), PS=int(PS[n]))
    for a in range(k):
        for b in range(k):
            if a != b and M[a, b] >= 2:
                G.add_edge(ids[a], ids[b], strength=int(M[a, b]), sign="?", edge_kind="intra_causal")
    return vc.CoreOntology(
        label=core.label, as_of=None, model=core.model,
        system_description=dict(core.system_description),
        variables=variables, var_ids=list(ids), var_names=var_names,
        crit_matrix=pd.DataFrame(index=ids), M=M, impact_df=pd.DataFrame(M, index=ids, columns=ids),
        AS=AS, PS=PS, med_AS=med_AS, med_PS=med_PS, roles=roles, graph=G,
        catalysts=[], catalysts_df=pd.DataFrame())


def _rowfill_one(job, min_strength=1):
    """Compute+cache one cross-core source row. job carries everything it needs."""
    sid, src, targets, known_intra, title, aliases = job
    cache = RFCACHE / f"{sid}.json"
    if cache.exists():
        return sid, 0
    prompt = llm_row_fill_prompt(title, src, targets, known_intra=known_intra)
    try:
        raw = vc.llm_json(client, MODEL, prompt, system=dt._TRIPLE_SYS, temperature=0.1)
    except Exception as e:
        print(f"  ROW-ERR {sid}: {e}", flush=True); return sid, -1
    rec = parse_row_impacts(raw, source_id=sid,
                            valid_targets={t["id"] for t in targets}, aliases=aliases)
    parsed = {k: v for k, v in rec.items() if int(v.get("strength", 0)) >= min_strength}
    if raw:  # never cache an empty response
        cache.write_text(json.dumps(parsed))
    return sid, len(parsed)


def rowfill_cached(merged, *, min_strength=1, workers=10):
    """One LLM call per cross-core source row, run concurrently, cached to disk."""
    parent = {v["id"]: v.get("parent_core", "") for v in merged.variables}
    local = {v["id"]: v.get("local_id", v["id"]) for v in merged.variables}
    aliases = {v["id"]: v["id"] for v in merged.variables}
    for v in merged.variables:
        if v.get("local_id"):
            aliases[v["local_id"]] = v["id"]
    idx = {vid: i for i, vid in enumerate(merged.var_ids)}
    M = np.asarray(merged.M, float)
    title = merged.narrative_title
    jobs = []
    for src in merged.variables:
        sid = src["id"]; sc = parent[sid]
        targets = [t for t in merged.variables if t["id"] != sid and parent[t["id"]] != sc]
        if not targets:
            continue
        known_intra = [(t["id"], int(M[idx[sid], idx[t["id"]]])) for t in merged.variables
                       if parent[t["id"]] == sc and t["id"] != sid and M[idx[sid], idx[t["id"]]] > 0]
        jobs.append((sid, src, targets, known_intra, title, aliases))
    todo = [j for j in jobs if not (RFCACHE / f"{j[0]}.json").exists()]
    print(f"  {len(jobs)} cross-theme rows, {len(todo)} to compute ({workers}-way)...", flush=True)
    done, t0 = 0, time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for _ in as_completed([ex.submit(_rowfill_one, j, min_strength) for j in todo]):
            done += 1
            if done % 20 == 0:
                print(f"  rowfill {done}/{len(todo)} rows, {time.time()-t0:.0f}s", flush=True)
    bridges = []
    for sid, src, targets, ki, title, al in jobs:
        cache = RFCACHE / f"{sid}.json"
        if not cache.exists():
            continue
        sc = parent[sid]
        for tid, v in json.loads(cache.read_text()).items():
            s = int(v.get("strength", 0))
            if s >= min_strength and parent.get(tid, "") != sc:
                bridges.append({"source_core": sc, "target_core": parent[tid],
                                "source_variable": local[sid], "target_variable": local[tid],
                                "sign": v.get("sign", "?"), "strength": s,
                                "mechanism": v.get("mechanism", ""), "source_method": "RowFill"})
    return bridges


def ensure_cross_theme_connected(modular, full_cores):
    """If RowFill leaves a theme block isolated, stitch its top concept to the
    nearest other-theme top concept (strength-2 bridge)."""
    Gu = modular.graph.to_undirected()
    if nx.number_connected_components(Gu) == 1:
        return []
    ns = {(v["parent_core"], v["local_id"]): v["id"] for v in modular.variables}
    extra = []
    while nx.number_connected_components(Gu) > 1:
        comps = sorted(nx.connected_components(Gu), key=len, reverse=True)
        giant, out = comps[0], list(comps[1])
        o = max(out, key=lambda n: modular.graph.nodes[n].get("AS", 0) + modular.graph.nodes[n].get("PS", 0))
        g = max(giant, key=lambda n: modular.graph.nodes[n].get("AS", 0) + modular.graph.nodes[n].get("PS", 0))
        modular.graph.add_edge(o, g, strength=2, sign="?", edge_kind="cross_causal", source_method="stitch")
        Gu.add_edge(o, g); extra.append((o, g))
    return extra


def main():
    full = {t: vc.CoreOntology.load(RES / f"{t}_core_512.json") for t in THEMES}
    reduced = {t: slice_core(full[t], K_BRIDGE) for t in THEMES}
    merged_red = dt.merge_n_cores_as_ontology(reduced, bridges=None, label="coc512_reduced")
    print(f"reduced merge: {merged_red.N} nodes; RowFilling cross-theme (top-{K_BRIDGE}/theme)...", flush=True)
    bridges = rowfill_cached(merged_red)
    (OUT / "bridges_512.json").write_text(json.dumps(bridges, indent=1))
    print(f"RowFill done: {len(bridges)} cross-theme bridges", flush=True)

    modular = dt.merge_n_cores_as_ontology(full, bridges=bridges, label="coc512_modular")
    stitches = ensure_cross_theme_connected(modular, full)
    G = modular.graph
    n_intra = sum(1 for _, _, d in G.edges(data=True) if d.get("edge_kind") == "intra_causal")
    n_bridge = G.number_of_edges() - n_intra
    print(f"MODULAR 512: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges "
          f"({n_intra} intra, {n_bridge} cross-theme incl {len(stitches)} stitch), "
          f"{nx.number_connected_components(G.to_undirected())} component", flush=True)

    # ---- serialize graph + balanced nested prefixes ----
    node_theme = {v["id"]: v["parent_core"] for v in modular.variables}
    node_local = {v["id"]: v["local_id"] for v in modular.variables}
    P = {v["id"]: int(modular.AS[i]) * int(modular.PS[i]) for i, v in enumerate(modular.variables)}
    nodes = [{"id": v["id"], "theme": v["parent_core"], "name": modular.var_names[v["id"]].split("] ", 1)[-1],
              "cidx": int(v["local_id"][1:]), "P": P[v["id"]]} for v in modular.variables]
    edges = [{"u": u, "v": w, "strength": int(d.get("strength", 1)), "sign": d.get("sign", "?"),
              "kind": "bridge" if d.get("edge_kind") in ("cross_causal", "from_matrix") and node_theme[u] != node_theme[w]
                      else "intra"} for u, w, d in G.edges(data=True)]
    prefixes = {N: [v["id"] for v in modular.variables if int(v["local_id"][1:]) < N // 4] for N in SIZES}
    (OUT / "graph512_modular.json").write_text(json.dumps(
        {"nodes": nodes, "edges": edges, "prefixes": prefixes, "themes": THEMES}, indent=1))
    print("saved graph512_modular.json", flush=True)

    # ---- visualize ----
    TC = {"hormuz_energy": "#1f77b4", "russia_ukraine": "#d62728",
          "us_china_tech": "#2ca02c", "currency_monetary": "#9467bd"}
    Gu = G.to_undirected()
    pos = nx.spring_layout(Gu, k=.06, iterations=70, seed=7)
    deg = dict(Gu.degree())
    fig, ax = plt.subplots(figsize=(20, 18))
    intra = [(u, w) for u, w, d in G.edges(data=True) if node_theme[u] == node_theme[w]]
    cross = [(u, w) for u, w, d in G.edges(data=True) if node_theme[u] != node_theme[w]]
    nx.draw_networkx_edges(Gu, pos, edgelist=intra, ax=ax, edge_color="#d0d0d0", width=.3, alpha=.35)
    nx.draw_networkx_edges(Gu, pos, edgelist=cross, ax=ax, edge_color="#111111", width=.7, alpha=.6)
    ax.scatter([pos[n][0] for n in Gu], [pos[n][1] for n in Gu],
               c=[TC[node_theme[n]] for n in Gu], s=[12 + 7 * deg[n] for n in Gu],
               edgecolors="white", linewidths=.2, zorder=3)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([0], [0], marker="o", ls="", mfc=TC[t], mec="w", label=t) for t in THEMES]
              + [Line2D([0], [0], color="#111", label=f"cross-theme bridge ({n_bridge})")], fontsize=11, loc="upper left")
    ax.set_title(f"REAL-CAUSAL MODULAR graph, N=512 — 4 grounded theme-cores (128 each), "
                 f"{n_intra} within-theme + {n_bridge} RowFill cross-theme edges, 1 component", fontsize=13)
    ax.axis("off"); fig.tight_layout()
    fig.savefig(OUT / "figs/graph512_modular.png", dpi=130, bbox_inches="tight")
    print("saved figs/graph512_modular.png", flush=True)
    print("BUILD-COMPLETE", flush=True)


if __name__ == "__main__":
    main()
