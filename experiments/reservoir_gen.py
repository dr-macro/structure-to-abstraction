"""
Reservoir-from-directly-generated-cores  (NL replication, new graph-generation method).

Instead of building the N=512 reservoir by *union of small cores* (build_512_cores.py),
this asks GPT to generate each themed Vester core *directly* at the target size, then
merges the four same-size cores with the row-wise (RowFill) approach -> the reservoir.

Pipeline (mirrors core_of_cores_v2.ipynb Parts 2-3, then diverges at core build):

  setup      : broad corpus -> BERTopic (40 topics) -> LLM geo-filter -> 5 salient
               ISSUES (the "core of cores") -> 5-node geo_core -> route each issue to
               its BERTopic topics -> per-issue headline set. Pick the top-4 issues by
               headline count as the merge themes. Cached to out_resgen/setup.json.

  cores S..  : for each of the 4 themes and each size s, build_core_ontology-style:
                 Step1 system description  (1 call, from headlines)
                 Step2 EXACTLY s variables (1 call; count-checked + topped-up)
                 Step4 impact matrix       (1 call if s<=SINGLE_CALL_MAX,
                                            else row-blocks of BLOCK_ROWS -> robust at s=128)
                 Step6 signs               (only s<=SIGN_MAX; else sign="?")
               with_catalysts=False, run_retention=False (exactly s nodes).
               Cached to out_resgen/cores/{theme}_N{s}.json.

  reservoir N: reservoir N = merge of the 4 themed cores of size N//4.
               block-diagonal merge (dynamics_tests.merge_n_cores_as_ontology) +
               cached/parallel RowFill of the cross-theme off-blocks
               (coc_kge.llm_row_fill_prompt) -> bridges -> reassemble + connectivity
               stitch. Cached to out_resgen/reservoir/graph_N{N}.json.

Reservoir sizes 16/32/64/128/512  <-  core sizes 4/8/16/32/128.

Usage (run from the repo root, catalyst/):
  python experiments/reservoir_gen.py setup
  python experiments/reservoir_gen.py cores 4,8,16,32,128
  python experiments/reservoir_gen.py reservoir 16,32,64,128,512
"""
from __future__ import annotations


import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # build_coc_pipeline / vester_core use cwd-relative kg/ + data/

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

import vester_core as vc
import build_coc_pipeline as bcp
import dynamics_tests as dt
from coc_kge import llm_row_fill_prompt, parse_row_impacts

# --------------------------------------------------------------------------- #
# knobs
# --------------------------------------------------------------------------- #
LOOKBACK_DAYS = 15          # broad corpus window (notebook default is 3; widened for richer 128-cores)
N_THEMES = 4                # merged themes per reservoir (top-N by headline count)
RES_SIZES = [16, 32, 64, 128, 512]
CORE_SIZES = sorted({n // N_THEMES for n in RES_SIZES})   # -> [4, 8, 16, 32, 128]
SINGLE_CALL_MAX = 32        # <= : one Step-4 call; > : row-blocks
BLOCK_ROWS = 16             # source rows per Step-4 call for the big cores
SIGN_MAX = 32               # <= : run Step-6 signs; > : sign="?"
EDGE_THRESHOLD = 2
MAX_ISSUE_HEADLINES = 400   # cap per-theme headlines fed to Step1/Step2
MIN_ISSUE_HEADLINES = 20    # ignore issues with too little signal for a theme
ROWFILL_WORKERS = 8
BRIDGE_MIN_STRENGTH = 2     # keep cross-theme bridges with strength >= this (raw RowFill
# preferred merge themes (mirror the original 512 build): keyword priority buckets
PREFER_THEMES = [
    ("hormuz", "iran", "opec", "gulf", "strait", "persian"),
    ("russia", "ukraine", "nato", "kyiv", "moscow", "donbas"),
    ("china", "tech", "semic", "chip", "export_control", "taiwan"),
    ("monet", "currenc", "market", "fx", "fiscal", "bond", "dollar"),
]
MODEL = vc.DEFAULT_MODEL
SYS_MSG = vc.DEFAULT_PROMPTS.sys_msg
OUT = HERE / "out_resgen"
CORES_DIR = OUT / "cores"
RES_DIR = OUT / "reservoir"
FIG_DIR = OUT / "figs"
for d in (OUT, CORES_DIR, RES_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)
ROLE_COLOR = {
    "active (lever)": "#2ca02c", "critical (risk)": "#d62728",
    "reactive (sensor)": "#17becf", "buffering (inert)": "#cccccc",
}
SIGN_EDGE = {"+": "#1a9850", "-": "#d73027", "?": "#7a7a7a"}
THEME_PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]


def _draw_signed_edges(D, pos, ax, *, directed=True, wscale=1.0, alpha=0.85):
    """Draw a DiGraph's edges coloured by sign (+/-/?) with width scaled by strength."""
    for sign, color in SIGN_EDGE.items():
        el = [(u, v) for u, v, d in D.edges(data=True) if d.get("sign", "?") == sign]
        if not el:
            continue
        widths = [wscale * (0.6 + 0.8 * int(D[u][v].get("strength", 1) or 1)) for u, v in el]
        kw = dict(edgelist=el, ax=ax, edge_color=color, width=widths, alpha=alpha, arrows=directed)
        if directed:
            kw.update(arrowsize=12, connectionstyle="arc3,rad=0.07",
                      min_source_margin=6, min_target_margin=9)
        nx.draw_networkx_edges(D, pos, **kw)


def _edge_legend(ax):
    from matplotlib.lines import Line2D
    ax.legend(handles=[
        Line2D([0], [0], color=SIGN_EDGE["+"], lw=2.4, label="+ amplifying"),
        Line2D([0], [0], color=SIGN_EDGE["-"], lw=2.4, label="− dampening"),
        Line2D([0], [0], color=SIGN_EDGE["?"], lw=2.4, label="? ambiguous"),
    ] + [
        Line2D([0], [0], marker="o", ls="", mfc=c, mec="black", ms=9, label=r)
        for r, c in ROLE_COLOR.items()
    ], loc="upper left", fontsize=8, framealpha=0.9)


# --------------------------------------------------------------------------- #
# STAGE 1 — setup: core of cores + per-theme headline sets  (BERTopic)
# --------------------------------------------------------------------------- #
def stage_setup():
    client = vc._make_client()
    articles, window_days = bcp.load_corpus(lookback_days=LOOKBACK_DAYS)
    stamp = window_days[1].isoformat()

    topic_model, topic_catalog = bcp.fit_bertopic(articles)
    geo_topic_ids, geo_articles, geo_headlines = bcp.filter_geo_topics(
        articles, topic_catalog, client=client)
    if not geo_headlines:
        raise RuntimeError("No geopolitical headlines after topic filter.")

    # ---- the core of cores: 5 salient issues -> 5-node geo core ----
    geo_issues = bcp.extract_geo_issues(geo_headlines, window_days, client=client)
    geo_core = bcp.build_geo_core(geo_headlines, geo_issues, window_days,
                                  client=client, stamp=stamp)
    geo_core.save(CORES_DIR, stamp="geo")
    _plot_single_core(geo_core, "core of cores (5 issues)", FIG_DIR / "geo_core.png")

    # ---- route each issue to BERTopic topics -> its headline set ----
    issue_to_topics = bcp.route_issues_to_topics(geo_core, topic_catalog, articles, client=client)

    issue_headlines: dict[str, list[str]] = {}
    counts: dict[str, int] = {}
    for v in geo_core.variables:
        iid = v["id"]
        tids = issue_to_topics.get(iid, [])
        sel = (articles[articles["topic"].isin(tids)] if tids else articles.iloc[0:0])
        sel = sel.drop_duplicates(subset=["_clean"]).sort_values("file_date")
        hls = sel["_clean"].tolist()
        if len(hls) > MAX_ISSUE_HEADLINES:
            hls = hls[-MAX_ISSUE_HEADLINES:]
        issue_headlines[iid] = hls
        counts[iid] = len(hls)

    # theme selection: prefer the original-512 themes via keyword priority
    # (hormuz/iran, russia/ukraine, china/tech, monetary), then top-count fallback.
    def _match(bucket):
        for v in geo_core.variables:
            hay = (v["id"] + " " + v.get("name", "")).lower()
            if any(k in hay for k in bucket) and counts.get(v["id"], 0) >= MIN_ISSUE_HEADLINES:
                return v["id"]
        return None

    chosen_ids: list[str] = []
    for bucket in PREFER_THEMES:
        mid = _match(bucket)
        if mid and mid not in chosen_ids:
            chosen_ids.append(mid)
    for v in sorted(geo_core.variables, key=lambda v: counts[v["id"]], reverse=True):
        if len(chosen_ids) >= N_THEMES:
            break
        if v["id"] not in chosen_ids and counts.get(v["id"], 0) >= MIN_ISSUE_HEADLINES:
            chosen_ids.append(v["id"])
    chosen_ids = chosen_ids[:N_THEMES]

    id2v = {v["id"]: v for v in geo_core.variables}
    themes = [{"id": iid, "name": id2v[iid].get("name", iid),
               "description": id2v[iid].get("description", ""), "n_headlines": counts[iid]}
              for iid in chosen_ids]

    print(f"\nChosen {N_THEMES} merge themes (priority-matched):")
    for t in themes:
        print(f"  [{t['id']}] {t['name']}  ({t['n_headlines']} headlines)")
    dropped = [v["id"] for v in geo_core.variables if v["id"] not in chosen_ids]
    print(f"  dropped from merge: {dropped}")

    setup = {
        "window_days": [str(window_days[0]), str(window_days[1])],
        "lookback_days": LOOKBACK_DAYS,
        "themes": themes,
        "issue_headlines": issue_headlines,          # ALL issues (future-proof swaps)
        "all_issue_counts": counts,
    }
    (OUT / "setup.json").write_text(json.dumps(setup, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nsaved {OUT/'setup.json'}  (window {window_days[0]}..{window_days[1]})")
    return setup


def _load_setup() -> dict:
    p = OUT / "setup.json"
    if not p.exists():
        raise FileNotFoundError("run `setup` first (out_resgen/setup.json missing)")
    return json.loads(p.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# STAGE 2 — directly generate a themed Vester core at a given size
# --------------------------------------------------------------------------- #
def _step4_rowblocks(client, variables, sysdesc, *, block_rows=BLOCK_ROWS):
    """Robust Step-4 for large N: score the impact matrix in blocks of source rows.
    Every call sees ALL variables as targets; only the source rows are partitioned."""
    var_ids = [v["id"] for v in variables]
    idx = {vid: i for i, vid in enumerate(var_ids)}
    N = len(var_ids)
    M = np.zeros((N, N), dtype=int)
    title = sysdesc.get("narrative_title", "")
    tgt_block = "\n".join(f"- {v['id']}: {v['name']} — {v.get('description', '')}" for v in variables)

    for bi in range(0, N, block_rows):
        block = variables[bi:bi + block_rows]
        src_block = "\n".join(f"- {v['id']}: {v['name']}" for v in block)
        prompt = f"""Step 4 of the Sensitivity Model — Impact Matrix (row block {bi//block_rows + 1}).

For the system "{title}", score the DIRECT effect of each SOURCE variable (row) on
EVERY target variable (column):
  0 = no direct effect, 1 = weak, 2 = medium, 3 = strong
Self-impact is 0. Be conservative: only direct effects, not chains. Most cells are 0.

Return strict JSON (include every SOURCE id; omit a target to mean 0; NO rationale):
{{ "matrix": {{ "<source_id>": {{ "<target_id>": <int 0..3>, ... }}, ... }} }}

ALL VARIABLES (valid target ids):
{tgt_block}

SOURCE ROWS to score (one object per id):
{src_block}
"""
        raw = vc.llm_json(client, MODEL, prompt, system=SYS_MSG, temperature=0.1)
        matrix = raw.get("matrix", {}) or {}
        for v in block:
            i = idx[v["id"]]
            row = matrix.get(v["id"], {}) or {}
            if not isinstance(row, dict):
                continue
            for tid, s in row.items():
                j = idx.get(tid)
                if j is None or j == i:
                    continue
                try:
                    M[i, j] = int(s)
                except (TypeError, ValueError):
                    pass
        print(f"      step4 rows {bi}-{bi+len(block)-1}/{N} filled", flush=True)

    M = np.clip(M, 0, 3)
    var_names = {v["id"]: v["name"] for v in variables}
    return M, pd.DataFrame(M, index=var_ids, columns=var_ids), var_ids, var_names


def _ensure_n_variables(variables, core_n, client, sysdesc, headline_block, *, max_attempts=3):
    """Top up the Step-2 list to EXACTLY core_n distinct variables (count-check)."""
    attempts = 0
    while len(variables) < core_n and attempts < max_attempts:
        need = core_n - len(variables)
        existing = "\n".join(f"- {v['id']}: {v['name']}" for v in variables)
        prompt = f"""Extend the following system with {need} ADDITIONAL distinct abstract
core variables (each a STATE or PROCESS that varies continuously; NEVER a named
entity; all at the same level of aggregation). Do NOT duplicate or paraphrase any
existing variable.

SYSTEM: {sysdesc.get('narrative_title','')} — {sysdesc.get('narrative_summary','')}

EXISTING VARIABLES (do not repeat):
{existing}

Return strict JSON: {{ "variables": [ {{"id","name","description","kind","ontology_type"}} ] }}

HEADLINES:
{headline_block}
"""
        try:
            raw = vc.llm_json(client, MODEL, prompt, system=SYS_MSG, temperature=0.3)
        except Exception as e:
            print(f"      top-up call failed: {e}")
            break
        extra = raw.get("variables", []) or []
        variables = vc._normalize_variables(list(variables) + list(extra), None)
        attempts += 1
    return variables[:core_n]


def gen_core(theme: dict, headlines: list[str], core_n: int, window_days, client):
    """Directly generate one themed Vester core of size core_n from its headlines."""
    label = f"{theme['id']}_N{core_n}"
    cache = CORES_DIR / f"{label}.json"
    if cache.exists():
        print(f"    reuse {cache.name}")
        return vc.CoreOntology.load(cache)

    headlines = [str(h) for h in headlines if str(h).strip()]
    headline_block = "\n\n".join(headlines)
    wl = (str(window_days[0]), str(window_days[1]))
    print(f"    build {label}: {len(headlines)} headlines", flush=True)

    # Step 1 — system description (from headlines, unless a framing is seeded)
    if theme.get("system"):
        sysdesc = dict(theme["system"])          # seeded framing (e.g. energy vs standoff)
    else:
        sysdesc = vc._step1_system_description(client, MODEL, vc.DEFAULT_PROMPTS, headline_block, wl)
    # keep the theme identity anchored on the issue
    sysdesc.setdefault("theme_id", theme["id"])

    # Step 2 — EXACTLY core_n variables (single call) + count-check top-up
    variables = vc._step2_core_variables(client, MODEL, vc.DEFAULT_PROMPTS, sysdesc, headline_block, core_n)
    if len(variables) < core_n:
        print(f"      step2 returned {len(variables)}/{core_n}; topping up", flush=True)
        variables = _ensure_n_variables(variables, core_n, client, sysdesc, headline_block)
    variables = variables[:core_n]

    # Step 4 — impact matrix (single call small N, row-blocks large N)
    if core_n <= SINGLE_CALL_MAX:
        M, impact_df, var_ids, var_names = vc._step4_impact_matrix(
            client, MODEL, vc.DEFAULT_PROMPTS, variables, sysdesc)
    else:
        M, impact_df, var_ids, var_names = _step4_rowblocks(client, variables, sysdesc)

    AS, PS, med_AS, med_PS, roles = vc._roles(M, var_ids, var_names)

    # Step 6 — signs (small cores only)
    if core_n <= SIGN_MAX:
        graph = vc._step6_effect_graph(client, MODEL, vc.DEFAULT_PROMPTS, variables,
                                       var_ids, var_names, M, AS, PS, EDGE_THRESHOLD)
    else:
        graph = nx.DiGraph()
        idx = {vid: i for i, vid in enumerate(var_ids)}
        for v in variables:
            i = idx[v["id"]]
            graph.add_node(v["id"], name=v["name"], kind=v.get("kind", ""),
                           AS=int(AS[i]), PS=int(PS[i]))
        for i, ri in enumerate(var_ids):
            for j, cj in enumerate(var_ids):
                if i != j and M[i, j] >= EDGE_THRESHOLD:
                    graph.add_edge(ri, cj, strength=int(M[i, j]), sign="?")

    core = vc.CoreOntology(
        label=label, as_of=window_days[1], model=MODEL, system_description=sysdesc,
        variables=variables, var_ids=var_ids, var_names=var_names,
        crit_matrix=pd.DataFrame(index=var_ids), M=M, impact_df=impact_df,
        AS=AS, PS=PS, med_AS=med_AS, med_PS=med_PS, roles=roles, graph=graph,
        catalysts=[], catalysts_df=pd.DataFrame())
    cache.write_text(json.dumps(core.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    nedges = graph.number_of_edges()
    ncomp = nx.number_connected_components(graph.to_undirected()) if core_n else 0
    print(f"      -> {core_n} vars, {nedges} edges, {ncomp} comp", flush=True)
    return core


def stage_cores(sizes: list[int]):
    setup = _load_setup()
    window_days = [pd.to_datetime(d).date() for d in setup["window_days"]]
    themes = setup["themes"]

    def _build(t, s):
        client = vc._make_client()  # own client per thread
        return t["id"], gen_core(t, setup["issue_headlines"][t["id"]], s, window_days, client)

    for s in sizes:
        print(f"\n{'='*60}\nCORES size {s}\n{'='*60}", flush=True)
        cores = {}
        with ThreadPoolExecutor(max_workers=len(themes)) as ex:
            futs = {ex.submit(_build, t, s): t["id"] for t in themes}
            for fut in as_completed(futs):
                tid, core = fut.result()
                cores[tid] = core
        cores = {t["id"]: cores[t["id"]] for t in themes}  # restore theme order
        _plot_cores_grid(cores, s, FIG_DIR / f"cores_N{s}.png")


# --------------------------------------------------------------------------- #
# STAGE 3 — reservoir: block-diagonal merge + row-wise (RowFill) cross-theme
# --------------------------------------------------------------------------- #
def _rowfill_cached(merged, cache_dir: Path, *, cache_min=1, bridge_min=BRIDGE_MIN_STRENGTH,
                    workers=ROWFILL_WORKERS):
    """One LLM call per cross-core source row, parallel + per-row disk cache.

    The cache stores every bridge with strength >= cache_min (default 1); the returned
    bridge list is thresholded at bridge_min (default 2) for a modular reservoir. Re-running
    with a different bridge_min re-derives from cache with no new API calls."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    client = vc._make_client()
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
        jobs.append((sid, src, targets, known_intra))

    def _one(job):
        sid, src, targets, known_intra = job
        cf = cache_dir / f"{sid}.json"
        if cf.exists():
            return sid, 0
        prompt = llm_row_fill_prompt(title, src, targets, known_intra=known_intra)
        try:
            raw = vc.llm_json(client, MODEL, prompt, system=SYS_MSG, temperature=0.1)
        except Exception as e:
            print(f"    ROW-ERR {sid}: {e}", flush=True)
            return sid, -1
        rec = parse_row_impacts(raw, source_id=sid,
                                valid_targets={t["id"] for t in targets}, aliases=aliases)
        parsed = {k: v for k, v in rec.items() if int(v.get("strength", 0)) >= cache_min}
        if raw:
            cf.write_text(json.dumps(parsed))
        return sid, len(parsed)

    todo = [j for j in jobs if not (cache_dir / f"{j[0]}.json").exists()]
    print(f"  {len(jobs)} cross-theme rows, {len(todo)} to compute ({workers}-way)...", flush=True)
    done, t0 = 0, time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for _ in as_completed([ex.submit(_one, j) for j in todo]):
            done += 1
            if done % 20 == 0:
                print(f"    rowfill {done}/{len(todo)}  {time.time()-t0:.0f}s", flush=True)

    bridges = []
    for sid, src, targets, ki in jobs:
        cf = cache_dir / f"{sid}.json"
        if not cf.exists():
            continue
        sc = parent[sid]
        for tid, v in json.loads(cf.read_text()).items():
            s = int(v.get("strength", 0))
            if s >= bridge_min and parent.get(tid, "") != sc:
                bridges.append({"source_core": sc, "target_core": parent[tid],
                                "source_variable": local[sid], "target_variable": local[tid],
                                "sign": v.get("sign", "?"), "strength": s,
                                "mechanism": v.get("mechanism", ""), "source_method": "RowFill"})
    return bridges


def _ensure_connected(modular):
    """If RowFill leaves a theme isolated, stitch top concepts (strength-2 bridge)."""
    Gu = modular.graph.to_undirected()
    extra = []
    while nx.number_connected_components(Gu) > 1:
        comps = sorted(nx.connected_components(Gu), key=len, reverse=True)
        giant, out = comps[0], list(comps[1])
        o = max(out, key=lambda n: modular.graph.nodes[n].get("AS", 0) + modular.graph.nodes[n].get("PS", 0))
        g = max(giant, key=lambda n: modular.graph.nodes[n].get("AS", 0) + modular.graph.nodes[n].get("PS", 0))
        modular.graph.add_edge(o, g, strength=2, sign="?", edge_kind="cross_causal", source_method="stitch")
        Gu.add_edge(o, g); extra.append((o, g))
    return extra


def stage_reservoir(res_sizes: list[int]):
    setup = _load_setup()
    themes = [t["id"] for t in setup["themes"]]
    for N in res_sizes:
        s = N // N_THEMES
        print(f"\n{'='*60}\nRESERVOIR N={N}  ({N_THEMES} cores x {s})\n{'='*60}")
        cores = {}
        ok = True
        for tid in themes:
            cp = CORES_DIR / f"{tid}_N{s}.json"
            if not cp.exists():
                print(f"  MISSING core {cp.name} — run `cores {s}` first"); ok = False; break
            cores[tid] = vc.CoreOntology.load(cp)
        if not ok:
            continue

        merged0 = dt.merge_n_cores_as_ontology(cores, bridges=None, label=f"resv_{N}_blockdiag")
        bridges = _rowfill_cached(merged0, RES_DIR / f"rowfill_N{N}")
        print(f"  RowFill -> {len(bridges)} cross-theme bridges", flush=True)

        modular = dt.merge_n_cores_as_ontology(cores, bridges=bridges, label=f"resv_{N}")
        stitches = _ensure_connected(modular)
        G = modular.graph
        node_theme = {v["id"]: v["parent_core"] for v in modular.variables}
        Gu = G.to_undirected()
        n_cross = sum(1 for u, w in G.edges() if node_theme[u] != node_theme[w])
        n_intra = G.number_of_edges() - n_cross
        ncomp = nx.number_connected_components(Gu)
        import networkx.algorithms.community as nx_comm
        comms: dict = {}
        for v in modular.variables:
            comms.setdefault(v["parent_core"], set()).add(v["id"])
        Q = nx_comm.modularity(Gu, list(comms.values()))
        print(f"  RESERVOIR {N}: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges "
              f"({n_intra} intra, {n_cross} cross incl {len(stitches)} stitch), "
              f"{ncomp} comp, Q={Q:.3f}", flush=True)
        payload = {
            "N": N, "themes": themes, "n_bridges": len(bridges), "stitches": len(stitches),
            "n_intra": n_intra, "n_cross": n_cross, "n_components": ncomp,
            "modularity_Q": round(float(Q), 4), "bridge_min_strength": BRIDGE_MIN_STRENGTH,
            "nodes": [{"id": v["id"], "theme": v["parent_core"], "name": modular.var_names[v["id"]],
                       "AS": int(modular.AS[i]), "PS": int(modular.PS[i])}
                      for i, v in enumerate(modular.variables)],
            "edges": [{"u": u, "v": w, "strength": int(d.get("strength", 1)), "sign": d.get("sign", "?"),
                       "kind": "intra" if node_theme[u] == node_theme[w] else "cross"}
                      for u, w, d in G.edges(data=True)],
        }
        (RES_DIR / f"graph_N{N}.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
        _plot_reservoir(modular, N, node_theme, n_cross, FIG_DIR / f"reservoir_N{N}.png", Q=Q)


# --------------------------------------------------------------------------- #
# plotting
# --------------------------------------------------------------------------- #
def _plot_single_core(core, title, out):
    D = core.graph
    fig, ax = plt.subplots(figsize=(9, 8))
    if D.number_of_nodes():
        Gu = D.to_undirected()
        pos = nx.spring_layout(Gu, k=0.7, iterations=140, seed=3)
        deg = dict(Gu.degree())
        _draw_signed_edges(D, pos, ax, directed=True, wscale=1.3, alpha=0.9)
        colors = [ROLE_COLOR.get(core.roles.loc[n, "role"], "#cccccc") if n in core.roles.index else "#ccc"
                  for n in D]
        ax.scatter([pos[n][0] for n in D], [pos[n][1] for n in D], c=colors,
                   s=[170 + 45 * deg[n] for n in D], edgecolors="black", linewidths=0.7, zorder=3)
        for n in D:
            ax.text(pos[n][0], pos[n][1] + 0.04, core.var_names.get(n, n)[:24], fontsize=8, ha="center", zorder=4)
        _edge_legend(ax)
    ax.set_title(f"{title} — {core.N} nodes, {core.graph.number_of_edges()} edges")
    ax.axis("off"); fig.tight_layout(); fig.savefig(out, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"  saved {out}")


def _plot_cores_grid(cores: dict, size, out):
    ncols = 2; nrows = int(np.ceil(len(cores) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11 * ncols, 9 * nrows))
    axes = np.atleast_1d(axes).ravel()
    label_top = min(16, size)
    directed = size <= 32
    wscale = 1.3 if size <= 8 else (1.0 if size <= 16 else 0.7)
    ealpha = 0.9 if size <= 16 else 0.6
    for ai, (ax, (tid, core)) in enumerate(zip(axes, cores.items())):
        D = core.graph
        Gu = D.to_undirected()
        if D.number_of_nodes():
            pos = nx.spring_layout(Gu, k=0.6, iterations=120, seed=3)
            deg = dict(Gu.degree())
            _draw_signed_edges(D if directed else Gu, pos, ax,
                               directed=directed, wscale=wscale, alpha=ealpha)
            colors = [ROLE_COLOR.get(core.roles.loc[n, "role"], "#cccccc") if n in core.roles.index else "#ccc"
                      for n in D]
            ax.scatter([pos[n][0] for n in D], [pos[n][1] for n in D], c=colors,
                       s=[80 + 30 * deg[n] for n in D], edgecolors="black", linewidths=0.4, zorder=3)
            for n in sorted(D, key=lambda x: -deg[x])[:label_top]:
                ax.text(pos[n][0], pos[n][1] + 0.025, core.var_names.get(n, n)[:20],
                        fontsize=7, ha="center", zorder=4)
        ncomp = nx.number_connected_components(Gu) if D.number_of_nodes() else 0
        ax.set_title(f"{tid}  (N={core.N}, {core.graph.number_of_edges()} edges, {ncomp} comp)", fontsize=11)
        ax.axis("off")
        if ai == 0:
            _edge_legend(ax)
    for ax in axes[len(cores):]:
        ax.axis("off")
    arrow_note = "arrows = direction, " if directed else ""
    fig.suptitle(f"Directly-generated theme cores — size {size}  "
                 f"(node colour = Vester role; {arrow_note}edge colour = sign, width = strength)",
                 y=1.0, fontsize=14)
    fig.tight_layout(); fig.savefig(out, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"  saved {out}")


def _plot_reservoir(modular, N, node_theme, n_cross, out, *, Q=None):
    themes = list(dict.fromkeys(node_theme.values()))
    tc = {t: THEME_PALETTE[i % len(THEME_PALETTE)] for i, t in enumerate(themes)}
    G = modular.graph
    Gu = G.to_undirected()
    k = 0.6 / np.sqrt(max(G.number_of_nodes(), 1)) if N > 64 else 0.5
    pos = nx.spring_layout(Gu, k=k, iterations=90 if N <= 128 else 60, seed=7)
    deg = dict(Gu.degree())
    fig, ax = plt.subplots(figsize=(16, 14))
    intra = [(u, w) for u, w, d in G.edges(data=True) if node_theme[u] == node_theme[w]]
    cross = [(u, w) for u, w, d in G.edges(data=True) if node_theme[u] != node_theme[w]]
    iw = 0.35 + 0.35 * (128 / max(G.number_of_nodes(), 1))  # thinner as N grows
    nx.draw_networkx_edges(Gu, pos, edgelist=intra, ax=ax, edge_color="#9aa5b1",
                           width=iw, alpha=0.55)
    nx.draw_networkx_edges(Gu, pos, edgelist=cross, ax=ax, edge_color="#111111",
                           width=1.4 if N <= 128 else 1.0, alpha=0.85)
    ax.scatter([pos[n][0] for n in Gu], [pos[n][1] for n in Gu],
               c=[tc[node_theme[n]] for n in Gu],
               s=[30 + 12 * deg[n] for n in Gu], edgecolors="white", linewidths=0.3, zorder=3)
    if N <= 64:
        for n in Gu:
            ax.text(pos[n][0], pos[n][1] + 0.02, modular.var_names.get(n, n).split("] ")[-1][:16],
                    fontsize=6, ha="center")
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker="o", ls="", mfc=tc[t], mec="w", label=t) for t in themes]
    handles.append(Line2D([0], [0], color="#111", label=f"cross-theme bridge ({n_cross})"))
    ax.legend(handles=handles, loc="upper left", fontsize=10)
    ncomp = nx.number_connected_components(Gu)
    qtxt = f", Q={Q:.2f}" if Q is not None else ""
    ax.set_title(f"RESERVOIR N={N} — {N_THEMES} directly-generated cores of {N//N_THEMES}, "
                 f"row-wise merge (bridges≥{BRIDGE_MIN_STRENGTH}): {len(intra)} intra + {n_cross} cross, "
                 f"{ncomp} comp{qtxt}", fontsize=13)
    ax.axis("off"); fig.tight_layout(); fig.savefig(out, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"  saved {out}")


def stage_replot(sizes: list[int]):
    """Re-render figures from cached cores/reservoirs (no API calls)."""
    geo_path = CORES_DIR / "geo_core_geo.json"
    if geo_path.exists():
        _plot_single_core(vc.CoreOntology.load(geo_path), "core of cores (5 issues)",
                          FIG_DIR / "geo_core.png")
    setup = _load_setup()
    themes = [t["id"] for t in setup["themes"]]
    for s in sizes:
        cores = {}
        for tid in themes:
            cp = CORES_DIR / f"{tid}_N{s}.json"
            if cp.exists():
                cores[tid] = vc.CoreOntology.load(cp)
        if cores:
            _plot_cores_grid(cores, s, FIG_DIR / f"cores_N{s}.png")
        else:
            print(f"  no cached cores at size {s}")


# --------------------------------------------------------------------------- #
def main(argv):
    if not argv:
        print(__doc__); return 0
    cmd = argv[0]
    rest = argv[1] if len(argv) > 1 else ""
    sizes = [int(x) for x in rest.split(",") if x.strip()] if rest else None
    if cmd == "setup":
        stage_setup()
    elif cmd == "cores":
        stage_cores(sizes or CORE_SIZES)
    elif cmd == "reservoir":
        stage_reservoir(sizes or RES_SIZES)
    elif cmd == "replot":
        stage_replot(sizes or CORE_SIZES)
    else:
        print(f"unknown command {cmd!r}; use setup | cores | reservoir | replot"); return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
