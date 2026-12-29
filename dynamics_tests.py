"""Dynamics tests for core_of_cores_v2 — helper module.

Backs `core_of_cores_dynamics.ipynb`. Every expensive (LLM) result is cached to
`dynamics_out/` so the notebook re-runs cheaply and deterministically. Delete a
cache file to force recompute.

Sections
--------
T1  stability      : build the same Vester core N times on identical input.
T2  microfoundations: entity/triple "everything" graph vs aggregated Vester core.
T3  merge-5 (RowFill): block-diagonal N-core merge + per-row cross-core fill + QA.
T4  scenario trees : per-catalyst causal scenario trees ending in asset impacts.

Run `python dynamics_tests.py <t1|t2|t3|t4|all>` to (re)populate caches.
"""
from __future__ import annotations


import glob
import json
from datetime import timedelta
from pathlib import Path
from typing import Optional, Sequence
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "dynamics_out"
OUT.mkdir(exist_ok=True)
# The five sub-cores of the 2026-08-12 geo-core run (Part 3 of the pipeline).
FIVE_CORES = [
    "hormuz_standoff",
    "russia_ukraine_war",
    "us_china_tech_trade",
    "cross_strait_taiwan",
    "global_currency_shifts",
]
# ------------------------------------------------------------------ plumbing --
_ENV_LOADED = False


def load_env() -> None:
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    _ENV_LOADED = True


def get_client():
    load_env()
    import vester_core as vc
    return vc._make_client()


def _read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, obj) -> Path:
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    return Path(path)


# Snapshot the cached RowFill bridges (t3_rowfill_bridges_{a,b}.json) were built on.  Bridges name
# variables by local id, so they only map onto cores from this snapshot.
T3_STAMP = "2026-08-12"


def load_five_cores(stamp: Optional[str] = None) -> dict:
    """Load the five cached sub-cores: each one's snapshot for `stamp` (YYYY-MM-DD), or the
    latest snapshot of each when stamp is None."""
    import vester_core as vc
    cores = {}
    for name in FIVE_CORES:
        matches = sorted(glob.glob(str(ROOT / "kg" / f"{name}_core_*.json")))
        if not matches:
            raise FileNotFoundError(f"No cached core for {name} in kg/")
        if stamp is None:
            path = matches[-1]
        else:
            path = ROOT / "kg" / f"{name}_core_{stamp}.json"
            if not path.exists():
                have = ", ".join(Path(m).stem.rsplit("_", 1)[-1] for m in matches[-5:])
                raise FileNotFoundError(f"No {name} core for {stamp} in kg/ (latest snapshots: {have})")
        cores[name] = vc.CoreOntology.load(path)
    return cores


# =============================================================== T1: HEADLINES =
HORMUZ_PATTERN = (
    r"hormuz|iran|tehran|strait|persian gulf|revolutionary guard|irgc|"
    r"gulf of oman|houthi|red sea|opec|oil tanker|nuclear talks"
)


def build_topic_headlines(
    pattern: str = HORMUZ_PATTERN,
    lookback_days: int = 25,
    cap: int = 500,
    cache_name: str = "t12_hormuz_headlines.json",
    min_len: int = 25,
) -> dict:
    """Deterministic topic headline set (dated). Cached so T1/T2 share input."""
    cache = OUT / cache_name
    if cache.exists():
        return _read_json(cache)

    import build_news_kg as kg
    items = kg._discover_article_files()
    latest = items[-1][0]
    cutoff = latest - timedelta(days=lookback_days - 1)
    frames = []
    for d, p in items:
        if d < cutoff:
            continue
        try:
            df = pd.read_csv(p)
        except Exception:
            continue
        df["_date"] = d
        frames.append(df)
    A = pd.concat(frames, ignore_index=True)
    A["title"] = A["title"].fillna("")
    A["_clean"] = A["title"].map(kg._clean_title)
    A = A[A["_clean"].str.len() >= min_len]
    mask = A["_clean"].str.lower().str.contains(pattern, regex=True)
    A = A[mask].drop_duplicates(subset=["_clean"])
    # deterministic order: by date then cleaned title; keep most recent `cap`
    A = A.sort_values(["_date", "_clean"]).reset_index(drop=True)
    if len(A) > cap:
        A = A.tail(cap).reset_index(drop=True)
    payload = {
        "pattern": pattern,
        "lookback_days": lookback_days,
        "window": [str(A["_date"].min().date()), str(A["_date"].max().date())],
        "n": int(len(A)),
        "headlines": A["_clean"].tolist(),
        "dated": [[str(d.date()), h] for d, h in zip(A["_date"], A["_clean"])],
    }
    _write_json(cache, payload)
    return payload


# ============================================================ T1: STABILITY ===
def build_stability_runs(
    n_runs: int = 5,
    core_n: int = 16,
    model: Optional[str] = None,
    temperature_note: str = "pipeline defaults",
    force: bool = False,
) -> list:
    """Build the same Vester core `n_runs` times on identical headlines.

    Uses DEFAULT_PROMPTS (the sub-core prompt set), no seed variables, full
    Step-2 extraction — so run-to-run differences reflect true LLM variability.
    Catalysts are skipped (graph-focused). Each run cached to dynamics_out/.
    """
    import vester_core as vc
    model = model or vc.DEFAULT_MODEL
    data = build_topic_headlines()
    headlines = data["headlines"]
    client = get_client()

    cores = []
    for i in range(n_runs):
        cache = OUT / f"t1_run{i}_core.json"
        if cache.exists() and not force:
            cores.append(vc.CoreOntology.load(cache))
            print(f"[T1] run {i}: loaded cache ({cache.name})")
            continue
        print(f"[T1] run {i}: building core over {len(headlines)} headlines "
              f"({model}, core_n={core_n}) ...")
        core = vc.build_core_ontology(
            headlines,
            core_n=core_n,
            edge_threshold=2,
            with_catalysts=False,
            model=model,
            label=f"t1_hormuz_run{i}",
            client=client,
            show_progress=False,
        )
        _write_json(cache, core.to_dict())
        cores.append(core)
        print(f"[T1] run {i}: N={core.N} vars, {core.graph.number_of_edges()} edges")
    return cores


def build_provider_stability_runs(
    model: str,
    pattern: str,
    *,
    backend: str = "openai",
    n_runs: int = 5,
    core_n: int = 16,
    force: bool = False,
    claude_max_tokens: int = 40000,
    claude_effort: Optional[str] = "medium",
) -> list:
    """Build the same Vester core `n_runs` times with a given model/provider, on the
    fixed Hormuz headlines. `pattern` is a cache stem taking `{i}` (e.g.
    "t5b_gpt_run{i}"). backend: "openai" (get_client) or "claude" (ClaudeClient).
    Identical settings across providers so the only variable is the model.

    For thinking-heavy Claude models (Sonnet/Opus), a generous max_tokens + bounded
    effort keeps the large impact-matrix JSON from being truncated by thinking spend.
    """
    import vester_core as vc
    data = build_topic_headlines()
    headlines = data["headlines"]
    if backend == "claude":
        import llm_backends as lb
        client = lb.ClaudeClient(max_tokens=claude_max_tokens, effort=claude_effort)
    else:
        client = get_client()

    cores = []
    for i in range(n_runs):
        cache = OUT / f"{pattern.format(i=i)}_core.json"
        if cache.exists() and not force:
            cores.append(vc.CoreOntology.load(cache))
            print(f"[{pattern.format(i=i)}] loaded cache")
            continue
        print(f"[{pattern.format(i=i)}] building over {len(headlines)} headlines "
              f"({model}, core_n={core_n}) ...")
        core = vc.build_core_ontology(
            headlines, core_n=core_n, edge_threshold=2, with_catalysts=False,
            model=model, label=pattern.format(i=i), client=client, show_progress=False,
        )
        _write_json(cache, core.to_dict())
        cores.append(core)
        print(f"[{pattern.format(i=i)}] N={core.N} vars, {core.graph.number_of_edges()} edges")
    return cores


def build_claude_stability_runs(n_runs=5, core_n=16, model="claude-haiku-4-5", force=False):
    """T5 back-compat: 5 Claude cores cached as t5_claude_run{i}."""
    return build_provider_stability_runs(model, "t5_claude_run{i}", backend="claude",
                                         n_runs=n_runs, core_n=core_n, force=force)


def cross_model_report(force: bool = False, cache_name: str = "t5_cross_model.json",
                       gpt_pattern: str = "t1_run{i}", claude_pattern: str = "t5_claude_run{i}",
                       gpt_model: str = "gpt-5-mini", claude_model: str = "claude-haiku-4-5",
                       n_runs: int = 5) -> dict:
    """Blocked within/between-model stability from 5 GPT + 5 Claude cores.

    Uses a NEUTRAL third-party embedder (OpenAI text-embedding-3-small) for the
    optimal variable matching, so neither model's phrasing is advantaged. Reports
    the semantic-Jaccard matrix blocked into within-GPT / within-Claude / cross,
    plus role agreement, granularity, and cross-model consensus concepts. Works for
    any GPT/Claude model pair via the pattern args.
    """
    cache = OUT / cache_name
    if cache.exists() and not force:
        return _read_json(cache)

    import numpy as np
    import vester_core as vc
    from scipy.optimize import linear_sum_assignment
    from sklearn.cluster import AgglomerativeClustering
    from collections import Counter

    gpt = [vc.CoreOntology.load(OUT / f"{gpt_pattern.format(i=i)}_core.json") for i in range(n_runs)]
    claude = [vc.CoreOntology.load(OUT / f"{claude_pattern.format(i=i)}_core.json") for i in range(n_runs)]
    cores = gpt + claude
    labels = ["gpt"] * len(gpt) + ["claude"] * len(claude)
    n = len(cores)
    client = get_client()  # OpenAI — neutral matcher

    run_vecs, run_labels, run_roles = [], [], []
    for c in cores:
        texts, labs, roles = [], [], []
        for vid in c.var_ids:
            v = next((x for x in c.variables if x["id"] == vid), {})
            texts.append(f"{c.var_names.get(vid, vid)}: {v.get('description', '')}")
            labs.append(c.var_names.get(vid, vid))
            roles.append(str(c.roles.loc[vid, "role"]).split(" ")[0]
                         if vid in c.roles.index else "?")
        run_vecs.append(vc.embed_texts(client, texts))
        run_labels.append(labs)
        run_roles.append(roles)

    thr = 0.55
    sem = np.ones((n, n))
    role_ag = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            S = run_vecs[i] @ run_vecs[j].T
            ri, cj = linear_sum_assignment(-S)
            good = S[ri, cj] >= thr
            inter = int(good.sum())
            union = len(run_labels[i]) + len(run_labels[j]) - inter
            sem[i, j] = inter / union if union else 1.0
            agrees = [run_roles[i][a] == run_roles[j][b]
                      for a, b, g in zip(ri, cj, good) if g]
            role_ag[i, j] = float(np.mean(agrees)) if agrees else np.nan

    gi = [k for k in range(n) if labels[k] == "gpt"]
    ci = [k for k in range(n) if labels[k] == "claude"]

    def block_mean(M, rows, cols, drop_diag):
        vals = []
        for a in rows:
            for b in cols:
                if drop_diag and a == b:
                    continue
                if not np.isnan(M[a, b]):
                    vals.append(M[a, b])
        return float(np.mean(vals)) if vals else float("nan")

    # cross-model consensus: cluster ALL variables, see which concepts appear in
    # both a GPT run and a Claude run
    allvecs = np.vstack(run_vecs)
    owner = []
    for k, labs in enumerate(run_labels):
        owner += [labels[k]] * len(labs)
    cl = AgglomerativeClustering(n_clusters=None, distance_threshold=0.45,
                                 metric="cosine", linkage="average").fit(allvecs)
    from collections import defaultdict
    clusters = defaultdict(list)
    for idx, lab in enumerate(cl.labels_):
        clusters[lab].append(idx)
    shared = []
    all_labels_flat = [x for labs in run_labels for x in labs]
    for _lab, idxs in clusters.items():
        owners = {owner[i] for i in idxs}
        if "gpt" in owners and "claude" in owners:
            reps = [all_labels_flat[i] for i in idxs]
            shared.append(min(reps, key=len))

    def role_dist(idxs):
        c = Counter()
        for k in idxs:
            c.update(run_roles[k])
        return dict(c)

    out = {
        "labels": labels,
        "gpt_model": gpt_model,
        "claude_model": claude_model,
        "semantic_jaccard": sem.tolist(),
        "within_gpt": block_mean(sem, gi, gi, True),
        "within_claude": block_mean(sem, ci, ci, True),
        "cross_model": block_mean(sem, gi, ci, False),
        "role_agree_within_gpt": block_mean(role_ag, gi, gi, True),
        "role_agree_within_claude": block_mean(role_ag, ci, ci, True),
        "role_agree_cross": block_mean(role_ag, gi, ci, False),
        "gpt_var_counts": [cores[k].N for k in gi],
        "claude_var_counts": [cores[k].N for k in ci],
        "gpt_role_dist": role_dist(gi),
        "claude_role_dist": role_dist(ci),
        "n_cross_model_consensus": len(shared),
        "cross_model_consensus": sorted(shared),
    }
    _write_json(cache, out)
    return out


def _canon(name: str) -> str:
    import re
    return re.sub(r"[^a-z0-9]+", " ", str(name).lower()).strip()


def stability_report(cores: list) -> dict:
    """Quantify run-to-run variability across the N stability cores.

    Metrics: variable-count spread, cross-run variable-name matching (canonical),
    role-distribution stability, and pairwise structural similarity of the signed
    effect graphs (edge Jaccard on canonical-name endpoints).
    """
    n = len(cores)
    var_counts = [c.N for c in cores]

    # canonical variable-name sets per run
    name_sets = []
    for c in cores:
        names = {_canon(c.var_names.get(v, v)) for v in c.var_ids}
        name_sets.append(names)

    # variable-name overlap (Jaccard) pairwise
    def jac(a, b):
        return len(a & b) / len(a | b) if (a | b) else 1.0

    var_jac = np.ones((n, n))
    for i in range(n):
        for j in range(n):
            var_jac[i, j] = jac(name_sets[i], name_sets[j])

    # names present in ALL runs / in a majority
    from collections import Counter
    cnt = Counter()
    for s in name_sets:
        cnt.update(s)
    universal = [k for k, v in cnt.items() if v == n]
    majority = [k for k, v in cnt.items() if v >= (n // 2 + 1)]

    # role distribution per run
    role_rows = []
    for i, c in enumerate(cores):
        rc = c.roles["role"].value_counts().to_dict() if "role" in c.roles else {}
        role_rows.append({"run": i, "N": c.N, **rc})
    roles_df = pd.DataFrame(role_rows).fillna(0)

    # edge Jaccard on canonical endpoints (direction-preserving)
    def edge_set(c):
        cm = {v: _canon(c.var_names.get(v, v)) for v in c.var_ids}
        return {(cm[u], cm[v]) for u, v in c.graph.edges()
                if u in cm and v in cm}

    esets = [edge_set(c) for c in cores]
    edge_jac = np.ones((n, n))
    for i in range(n):
        for j in range(n):
            edge_jac[i, j] = jac(esets[i], esets[j])

    def offdiag_mean(M):
        m = M.copy().astype(float)
        idx = ~np.eye(n, dtype=bool)
        return float(m[idx].mean())

    return {
        "n_runs": n,
        "var_counts": var_counts,
        "var_name_jaccard": var_jac,
        "var_name_jaccard_mean": offdiag_mean(var_jac),
        "edge_jaccard": edge_jac,
        "edge_jaccard_mean": offdiag_mean(edge_jac),
        "universal_vars": sorted(universal),
        "majority_vars": sorted(majority),
        "n_universal": len(universal),
        "roles_df": roles_df,
        "name_sets": [sorted(s) for s in name_sets],
    }


# ==================================================== T2: MICROFOUNDATIONS ===
_TRIPLE_SYS = (
    "You are an information-extraction engine. From news headlines you extract "
    "concrete named entities and factual/causal triples. You never invent facts "
    "not supported by a headline."
)


def _triple_prompt(batch: list[str]) -> str:
    numbered = "\n".join(f"{i}. {h}" for i, h in enumerate(batch))
    return f"""Extract structured knowledge from these {len(batch)} news headlines.

For the WHOLE batch return:
  entities : every distinct named entity mentioned (countries, leaders, orgs,
             companies, weapons, commodities, places, agreements). Canonicalize
             obvious variants (e.g. "US"/"United States" -> "United States").
  triples  : (subject, relation, object) facts/causal links stated or strongly
             implied. relation is a short verb phrase (e.g. "sanctions",
             "threatens", "raises price of", "supports"). Both subject and object
             must be entities from your entities list.

Return strict JSON:
{{
  "entities": ["<entity>", ...],
  "triples": [{{"s": "<entity>", "r": "<relation>", "o": "<entity>",
               "headline": <int index>}}, ...]
}}

HEADLINES:
{numbered}
"""


def extract_entities_triples(
    headlines: Optional[Sequence[str]] = None,
    batch_size: int = 20,
    model: Optional[str] = None,
    force: bool = False,
    cache_name: str = "t2_triples.json",
) -> dict:
    """Extract every entity + every triple across the topic headlines (batched)."""
    cache = OUT / cache_name
    if cache.exists() and not force:
        return _read_json(cache)

    import vester_core as vc
    model = model or vc.DEFAULT_MODEL
    if headlines is None:
        headlines = build_topic_headlines()["headlines"]
    headlines = list(headlines)
    client = get_client()

    all_entities: dict[str, int] = {}
    all_triples: list[dict] = []
    n_batches = (len(headlines) + batch_size - 1) // batch_size
    for b in range(n_batches):
        batch = headlines[b * batch_size:(b + 1) * batch_size]
        try:
            raw = vc.llm_json(client, model, _triple_prompt(batch),
                              system=_TRIPLE_SYS, temperature=0.0)
        except Exception as e:
            print(f"[T2] batch {b}/{n_batches} failed: {e}")
            continue
        for ent in raw.get("entities", []) or []:
            e = str(ent).strip()
            if e:
                all_entities[e] = all_entities.get(e, 0) + 1
        for t in raw.get("triples", []) or []:
            s, r, o = str(t.get("s", "")).strip(), str(t.get("r", "")).strip(), str(t.get("o", "")).strip()
            if s and r and o:
                hl_idx = t.get("headline")
                gi = b * batch_size + hl_idx if isinstance(hl_idx, int) else None
                all_triples.append({"s": s, "r": r, "o": o, "headline_idx": gi})
        print(f"[T2] batch {b + 1}/{n_batches}: +{len(raw.get('entities', []) or [])} ents, "
              f"+{len(raw.get('triples', []) or [])} triples "
              f"(tot {len(all_entities)} ents / {len(all_triples)} triples)")

    payload = {
        "model": model,
        "n_headlines": len(headlines),
        "n_entities": len(all_entities),
        "n_triples": len(all_triples),
        "entity_counts": all_entities,
        "triples": all_triples,
    }
    _write_json(cache, payload)
    return payload


def build_everything_graph(payload: dict):
    """Directed multigraph over entities from the extracted triples."""
    import networkx as nx
    G = nx.MultiDiGraph()
    for ent, cnt in payload["entity_counts"].items():
        G.add_node(ent, count=cnt)
    for t in payload["triples"]:
        if t["s"] in G and t["o"] in G:
            G.add_edge(t["s"], t["o"], relation=t["r"])
    deg = dict(G.degree())
    top = sorted(deg.items(), key=lambda kv: kv[1], reverse=True)[:25]
    stats = {
        "n_entities": G.number_of_nodes(),
        "n_triples": G.number_of_edges(),
        "avg_degree": (2 * G.number_of_edges() / G.number_of_nodes()) if G.number_of_nodes() else 0,
        "n_components": nx.number_weakly_connected_components(G),
        "top_entities": top,
    }
    return G, stats


# ================================================ T3: MERGE-5 via ROWFILL ====
def _uniq_prefix(core_id: str, used: set) -> str:
    import re
    base = re.sub(r"[^a-z0-9]+", "", core_id.lower())[:8] or "core"
    p = base
    k = 1
    while p in used:
        p = f"{base}{k}"
        k += 1
    used.add(p)
    return p


def merge_n_cores_as_ontology(
    cores: dict,
    bridges: Optional[Sequence[dict]] = None,
    label: str = "coc5_merge",
    edge_threshold: int = 2,
):
    """Block-diagonal merge of N Vester sub-cores into one CoreOntology.

    Generalizes coc_modular.merge_two_cores_as_ontology. Variables are namespaced
    ``{prefix}__{local_id}`` and carry ``parent_core`` / ``local_id`` so that
    coc_kge.fill_merged_matrix_per_row can fill the cross-core off-blocks.
    """
    import networkx as nx
    import vester_core as vc

    order = list(cores.keys())
    used: set = set()
    pref = {cid: _uniq_prefix(cid, used) for cid in order}

    variables, var_ids, var_names = [], [], {}
    local_to_ns: dict = {}
    for cid in order:
        sub = cores[cid]
        for v in sub.variables:
            nid = f"{pref[cid]}__{v['id']}"
            local_to_ns[(cid, v["id"])] = nid
            nv = dict(v)
            nv["id"] = nid
            nv["name"] = f"[{pref[cid]}] {v.get('name', v['id'])}"
            nv["parent_core"] = cid
            nv["local_id"] = v["id"]
            variables.append(nv)
            var_ids.append(nid)
            var_names[nid] = nv["name"]

    N = len(var_ids)
    idx = {vid: i for i, vid in enumerate(var_ids)}
    M = np.zeros((N, N), dtype=float)
    # block-diagonal local matrices
    off = 0
    for cid in order:
        sub = cores[cid]
        n = sub.N
        M[off:off + n, off:off + n] = np.asarray(sub.M, dtype=float)
        off += n

    bridge_edges = []
    for b in bridges or []:
        sc, tc = b.get("source_core"), b.get("target_core")
        s_loc = str(b.get("source_variable") or b.get("source_variable_id") or "")
        t_loc = str(b.get("target_variable") or b.get("target_variable_id") or "")
        src = local_to_ns.get((sc, s_loc))
        tgt = local_to_ns.get((tc, t_loc))
        if src is None or tgt is None:
            continue
        strength = int(b.get("strength", 1) or 1)
        i, j = idx[src], idx[tgt]
        M[i, j] = max(M[i, j], strength)
        bridge_edges.append((src, tgt, strength, b.get("sign", "?"), b))

    M = np.clip(M, 0, 3)
    impact_df = pd.DataFrame(M, index=var_ids, columns=var_ids)
    AS, PS, med_AS, med_PS, roles = vc._roles(M, var_ids, var_names)

    G = nx.DiGraph()
    parent_of = {v["id"]: v["parent_core"] for v in variables}
    for vid in var_ids:
        i = idx[vid]
        G.add_node(vid, name=var_names[vid], kind="variable",
                   AS=int(AS[i]), PS=int(PS[i]), parent_core=parent_of[vid])
    for cid in order:
        sub = cores[cid]
        for u, w, d in sub.graph.edges(data=True):
            su, sw = f"{pref[cid]}__{u}", f"{pref[cid]}__{w}"
            if su in G and sw in G:
                G.add_edge(su, sw, strength=int(d.get("strength", 1)),
                           sign=d.get("sign", "?"), edge_kind="intra_causal")
    for i, ri in enumerate(var_ids):
        for j, cj in enumerate(var_ids):
            if i == j or M[i, j] < edge_threshold:
                continue
            if not G.has_edge(ri, cj):
                G.add_edge(ri, cj, strength=int(M[i, j]), sign="?", edge_kind="from_matrix")
    for src, tgt, strength, sign, b in bridge_edges:
        G.add_edge(src, tgt, strength=strength, sign=sign, edge_kind="cross_causal",
                   mechanism=b.get("mechanism", ""),
                   confidence=float(b.get("confidence", 0.5) or 0.5),
                   predicted=bool(b.get("source_method") or b.get("predicted")),
                   source_method=str(b.get("source_method") or ""))

    catalysts = []
    for cid in order:
        sub = cores[cid]
        for c in sub.catalysts:
            new_id = f"{pref[cid]}__{c['id']}"
            affected = []
            for a in c.get("affected", []):
                ns = local_to_ns.get((cid, a.get("variable_id")))
                if ns:
                    affected.append({**a, "variable_id": ns})
            catalysts.append({**c, "id": new_id,
                              "title": f"[{pref[cid]}] {c.get('title', new_id)}",
                              "affected": affected, "parent_core": cid})
    catalysts_df = vc._score_catalysts(catalysts, var_ids, AS, PS) if catalysts else pd.DataFrame()

    return vc.CoreOntology(
        label=label,
        as_of=next((getattr(cores[c], "as_of", None) for c in order
                    if getattr(cores[c], "as_of", None)), None),
        model=next((getattr(cores[c], "model", "") for c in order), ""),
        system_description={
            "narrative_title": f"Core of {len(order)} cores: " + " ⊕ ".join(order),
            "narrative_summary": (
                f"Block-diagonal merge of {len(order)} sub-cores "
                f"with {len(bridge_edges)} cross-core bridges."),
            "merged_cores": order,
            "prefixes": pref,
            "n_bridges": len(bridge_edges),
        },
        variables=variables, var_ids=var_ids, var_names=var_names,
        crit_matrix=pd.DataFrame(index=var_ids), M=M, impact_df=impact_df,
        AS=AS, PS=PS, med_AS=med_AS, med_PS=med_PS, roles=roles, graph=G,
        catalysts=catalysts, catalysts_df=catalysts_df,
    )


def run_rowfill_merge(cores: Optional[dict] = None, tag: str = "a",
                      model: Optional[str] = None, force: bool = False,
                      stamp: Optional[str] = T3_STAMP) -> dict:
    """Build block-diagonal 5-core merge, then RowFill cross-core off-blocks.

    Without `cores`, loads the `stamp` snapshot (default: the one the cached bridges were built
    on; None = latest).  Warns if cached bridges name variables the cores do not have."""
    import coc_kge as ck
    import vester_core as vc
    model = model or vc.DEFAULT_MODEL
    if cores is None:
        cores = load_five_cores(stamp)

    merged0 = merge_n_cores_as_ontology(cores, bridges=None, label="coc5_blockdiag")

    cache = OUT / f"t3_rowfill_bridges_{tag}.json"
    if cache.exists() and not force:
        bridges = _read_json(cache)
        print(f"[T3-{tag}] loaded {len(bridges)} cached rowfill bridges")
        ids = {c: {v["id"] for v in core.variables} for c, core in cores.items()}
        lost = sum(1 for b in bridges
                   if b.get("source_variable") not in ids.get(b.get("source_core"), ())
                   or b.get("target_variable") not in ids.get(b.get("target_core"), ()))
        if lost:
            print(f"[T3-{tag}] WARNING: {lost} of {len(bridges)} cached bridges do not map onto these cores "
                  f"and will be dropped; the cache was built on the {T3_STAMP} snapshot")
    else:
        client = get_client()
        print(f"[T3-{tag}] RowFill over {merged0.N} rows ({model}) ...")
        _M, bridges, log_df = ck.fill_merged_matrix_per_row(
            merged0, client, model=model, system=_TRIPLE_SYS,
            cross_core_only=True, min_strength=1, temperature=0.1, verbose=True,
        )
        _write_json(cache, bridges)
        log_df.to_csv(OUT / f"t3_rowfill_log_{tag}.csv", index=False)
        print(f"[T3-{tag}] {len(bridges)} cross-core bridges filled")

    merged5 = merge_n_cores_as_ontology(cores, bridges=bridges, label=f"coc5_rowfill_{tag}")
    return {"merged0": merged0, "merged5": merged5, "bridges": bridges, "cores": cores}


def graph_quality_battery(merged0, merged5, bridges: list, cores: dict) -> dict:
    """Multi-dimensional quality metrics for the merged 5-core graph (no gold)."""
    import networkx as nx
    order = list(cores.keys())
    parent = {v["id"]: v["parent_core"] for v in merged5.variables}

    G = merged5.graph
    intra = [(u, v) for u, v, d in G.edges(data=True) if d.get("edge_kind") == "intra_causal"]
    cross = [(u, v) for u, v, d in G.edges(data=True) if d.get("edge_kind") == "cross_causal"]

    # cross-core pair coverage (ordered pairs among cores)
    pair_counts = {}
    for u, v in cross:
        pair_counts[(parent[u], parent[v])] = pair_counts.get((parent[u], parent[v]), 0) + 1
    n_possible_pairs = len(order) * (len(order) - 1)
    covered_pairs = len(pair_counts)

    # connectivity
    UG = G.to_undirected()
    n_wcc = nx.number_weakly_connected_components(G)

    # feedback loops (bounded) + cross-core loops
    try:
        cycles = list(nx.simple_cycles(G, length_bound=4))
    except TypeError:  # older networkx without length_bound
        cycles = [c for c in nx.simple_cycles(G) if len(c) <= 4]
    cross_core_cycles = [c for c in cycles if len({parent[n] for n in c}) >= 2]

    # role shift local(block-diag) -> global(with bridges)
    r0 = merged0.roles["role"] if "role" in merged0.roles else pd.Series(dtype=str)
    r5 = merged5.roles["role"] if "role" in merged5.roles else pd.Series(dtype=str)
    # roles frames may be sorted differently; align on index before comparing
    if len(r0) == len(r5) and len(r0):
        r5a = r5.reindex(r0.index)
        shifted = int((r0.astype(str).values != r5a.astype(str).values).sum())
    else:
        shifted = None

    # degree outliers (mega-hubs from bridges)
    cross_out = {}
    cross_in = {}
    for u, v in cross:
        cross_out[u] = cross_out.get(u, 0) + 1
        cross_in[v] = cross_in.get(v, 0) + 1
    max_bridge_out = max(cross_out.values()) if cross_out else 0
    max_bridge_in = max(cross_in.values()) if cross_in else 0

    # sign balance of bridges + reciprocal-sign consistency
    signs = [b.get("sign", "?") for b in bridges]
    n_pos = signs.count("+")
    n_neg = signs.count("-")
    bridge_pairs = {(b["source_core"], b["source_variable"], b["target_core"], b["target_variable"]): b.get("sign")
                    for b in bridges}
    recip_consistent = recip_total = 0
    for (sc, sv, tc, tv), sg in bridge_pairs.items():
        rev = bridge_pairs.get((tc, tv, sc, sv))
        if rev is not None:
            recip_total += 1
            if rev == sg:
                recip_consistent += 1

    # null baseline: random rewire of cross edges, count cross-core 4-cycles
    import random
    rng = random.Random(42)
    nodes = list(G.nodes())
    null_cross_cycles = []
    for _ in range(5):
        H = nx.DiGraph()
        H.add_nodes_from(nodes)
        H.add_edges_from(intra)
        for _u, _v in cross:
            H.add_edge(rng.choice(nodes), rng.choice(nodes))
        try:
            hc = list(nx.simple_cycles(H, length_bound=4))
        except TypeError:
            hc = [c for c in nx.simple_cycles(H) if len(c) <= 4]
        null_cross_cycles.append(sum(1 for c in hc if len({parent.get(n, "?") for n in c}) >= 2))
    null_mean = float(np.mean(null_cross_cycles)) if null_cross_cycles else 0.0

    return {
        "N": merged5.N,
        "n_cores": len(order),
        "n_intra_edges": len(intra),
        "n_cross_edges": len(cross),
        "n_bridges": len(bridges),
        "cross_core_density": len(cross) / (merged5.N * (merged5.N - 1)) if merged5.N > 1 else 0,
        "covered_pairs": covered_pairs,
        "n_possible_pairs": n_possible_pairs,
        "pair_coverage": covered_pairs / n_possible_pairs if n_possible_pairs else 0,
        "pair_counts": {f"{a}->{b}": c for (a, b), c in sorted(pair_counts.items())},
        "n_weak_components": n_wcc,
        "n_cycles_le4": len(cycles),
        "n_cross_core_cycles_le4": len(cross_core_cycles),
        "null_cross_core_cycles_mean": null_mean,
        "cross_cycle_lift_vs_null": (len(cross_core_cycles) / null_mean) if null_mean else float("inf"),
        "roles_shifted_by_bridges": shifted,
        "max_bridge_out_degree": max_bridge_out,
        "max_bridge_in_degree": max_bridge_in,
        "bridge_sign_pos": n_pos,
        "bridge_sign_neg": n_neg,
        "reciprocal_pairs": recip_total,
        "reciprocal_sign_consistent": recip_consistent,
    }


_JUDGE_SYS = (
    "You are a senior geopolitical-economy analyst grading proposed causal links "
    "between variables of a world-affairs systems model. You reward mechanistically "
    "sound, directionally-correct links and penalize vague or spurious ones."
)


def judge_bridges(merged5, bridges: list, k: int = 24, model: str = "gpt-5.2",
                  seed: int = 7, force: bool = False,
                  cache_name: str = "t3_bridge_judgements.json") -> pd.DataFrame:
    """LLM-as-judge plausibility (1-5) for a random sample of cross-core bridges."""
    cache = OUT / cache_name
    if cache.exists() and not force:
        return pd.DataFrame(_read_json(cache))

    import random
    import vester_core as vc
    rng = random.Random(seed)
    sample = bridges if len(bridges) <= k else rng.sample(bridges, k)

    name = {v["id"]: v.get("name", v["id"]) for v in merged5.variables}
    desc = {v["id"]: v.get("description", "") for v in merged5.variables}
    local_to_ns = {(v["parent_core"], v["local_id"]): v["id"] for v in merged5.variables}

    def _fmt(b):
        s = local_to_ns.get((b["source_core"], b["source_variable"]))
        t = local_to_ns.get((b["target_core"], b["target_variable"]))
        return {
            "source": f"{b['source_core']}::{name.get(s, b['source_variable'])} ({desc.get(s,'')[:80]})",
            "target": f"{b['target_core']}::{name.get(t, b['target_variable'])} ({desc.get(t,'')[:80]})",
            "sign": b.get("sign", "?"),
            "mechanism": b.get("mechanism", ""),
        }

    items = [_fmt(b) for b in sample]
    listing = "\n".join(
        f"{i}. [{it['sign']}] {it['source']}  -->  {it['target']}\n     mechanism: {it['mechanism']}"
        for i, it in enumerate(items)
    )
    prompt = f"""Grade each proposed cross-domain causal link on plausibility.

For each numbered link rate:
  plausibility : 1 (spurious/wrong) .. 5 (clearly correct & material)
  sign_ok      : true if the +/- direction is correct
  verdict      : "sound" | "weak" | "spurious"
  note         : <= 12 words

Return strict JSON: {{ "grades": [ {{"i": <int>, "plausibility": <1-5>,
"sign_ok": <bool>, "verdict": "<...>", "note": "<...>"}}, ... ] }}

LINKS:
{listing}
"""
    client = get_client()
    raw = vc.llm_json(client, model, prompt, system=_JUDGE_SYS, temperature=0.1)
    grades = {int(g["i"]): g for g in raw.get("grades", []) if "i" in g}
    rows = []
    for i, (b, it) in enumerate(zip(sample, items)):
        g = grades.get(i, {})
        rows.append({
            "source": it["source"].split(" (")[0],
            "target": it["target"].split(" (")[0],
            "sign": it["sign"],
            "plausibility": g.get("plausibility"),
            "sign_ok": g.get("sign_ok"),
            "verdict": g.get("verdict"),
            "note": g.get("note"),
            "mechanism": it["mechanism"][:100],
        })
    df = pd.DataFrame(rows)
    _write_json(cache, df.to_dict(orient="records"))
    return df


# ==================================================== T4: SCENARIO TREES =====
def gather_top_catalysts(cores: dict, top_n: int = 5) -> pd.DataFrame:
    """Top-N catalysts per core by impact_score, with core provenance."""
    rows = []
    for cid, core in cores.items():
        cdf = core.catalysts_df
        if cdf is None or cdf.empty:
            continue
        top = cdf.sort_values("impact_score", ascending=False).head(top_n)
        for _, r in top.iterrows():
            rows.append({
                "core": cid,
                "id": r["id"],
                "title": r["title"],
                "type": r.get("type", ""),
                "probability": r.get("probability"),
                "impact_score": r.get("impact_score"),
                "expected_impact": r.get("expected_impact"),
                "rationale": r.get("rationale", ""),
                "timeline_label": r.get("timeline_label", ""),
            })
    return pd.DataFrame(rows)


def merged_context_text(merged5, max_bridges: int = 60) -> str:
    """Compact serialization of the merged 5-core graph for the scenario LLM."""
    lines = ["MERGED CORE-OF-CORES CONTEXT", ""]
    lines.append(f"Cores: {', '.join(merged5.system_description.get('merged_cores', []))}")
    lines.append("")
    lines.append("VARIABLES (core :: name — role):")
    for cid in merged5.system_description.get("merged_cores", []):
        vs = [v for v in merged5.variables if v["parent_core"] == cid]
        lines.append(f"  [{cid}]")
        for v in vs:
            r = merged5.roles.loc[v["id"], "role"] if v["id"] in merged5.roles.index else "?"
            lines.append(f"    - {v.get('local_id', v['id'])}: {v.get('name','')} ({r})")
    lines.append("")
    lines.append("KEY CROSS-CORE LINKS (source --sign--> target : mechanism):")
    cross = [(u, v, d) for u, v, d in merged5.graph.edges(data=True)
             if d.get("edge_kind") == "cross_causal"]
    for u, v, d in cross[:max_bridges]:
        lines.append(f"  {merged5.var_names.get(u,u)} --{d.get('sign','?')}--> "
                     f"{merged5.var_names.get(v,v)} : {str(d.get('mechanism',''))[:90]}")
    return "\n".join(lines)


_SCENARIO_SYS = (
    "You are a top macro/geopolitical scenario strategist and cross-asset "
    "investor. You reason in explicit causal chains, assign rough probabilities, "
    "and always terminate a chain with a concrete market/asset-class impact. You "
    "think for yourself: the provided systems graph is background context, not a "
    "constraint — draw the causal chain you actually believe."
)


def _scenario_prompt(catalyst: dict, others: list[str], context: str) -> str:
    others_block = "\n".join(f"  - {o}" for o in others)
    return f"""Build a branching SCENARIO TREE rooted in the catalyst below.

CATALYST (root of the tree):
  title: {catalyst['title']}
  type: {catalyst.get('type','')}
  base probability: {catalyst.get('probability')}
  rationale: {catalyst.get('rationale','')}

OTHER LIVE CATALYSTS (note where your chain would trigger or interact with any):
{others_block}

BACKGROUND SYSTEMS CONTEXT (do not be constrained by it):
{context}

Instructions:
- Root node = the catalyst. Branch into 2-4 first-order scenarios (how it plays out).
- Each scenario branches 1-2 more levels into consequences (aim for depth 3-4 total).
- Where a branch would set off or amplify one of the OTHER catalysts, record its
  title in "triggers".
- LEAF nodes (the final layer of every path) MUST carry "asset_impacts": impact on
  one or more asset classes (equities, rates/duration, credit, USD & other FX,
  oil & commodities, gold, crypto, or a named sector/region), each with a
  direction and rough magnitude.
- Give every node a rough conditional "probability" (0-1, given its parent).

Return strict JSON (a tree):
{{
  "root": {{
    "id": "root",
    "label": "<catalyst short label>",
    "kind": "catalyst",
    "probability": <0-1>,
    "mechanism": "<why/what>",
    "triggers": [],
    "children": [
      {{
        "id": "...", "label": "...", "kind": "scenario|consequence|market",
        "probability": <0-1>, "mechanism": "...", "triggers": ["<other catalyst>"],
        "children": [...],
        "asset_impacts": [
          {{"asset_class": "...", "direction": "up|down|widen|steepen|...",
            "magnitude": "small|moderate|large", "rationale": "<=14 words"}}
        ]
      }}
    ]
  }}
}}
Only leaf nodes need "asset_impacts". Keep labels short (<= 8 words).
"""


def build_scenario_tree(catalyst: dict, others: list[str], context: str,
                        model: str = "gpt-5.5", force: bool = False,
                        client=None) -> dict:
    """One scenario tree for one catalyst (cached per catalyst id)."""
    tdir = OUT / "t4_trees"
    tdir.mkdir(exist_ok=True)
    cache = tdir / f"{catalyst['id']}.json"
    if cache.exists() and not force:
        return _read_json(cache)
    import vester_core as vc
    client = client or get_client()
    raw = vc.llm_json(client, model, _scenario_prompt(catalyst, others, context),
                      system=_SCENARIO_SYS, temperature=0.4)
    tree = raw.get("root") or raw
    payload = {"catalyst": catalyst, "model": model, "tree": tree}
    _write_json(cache, payload)
    return payload


def build_all_scenario_trees(top_n: int = 5, model: str = "gpt-5.5",
                             force: bool = False, workers: int = 5) -> list:
    from concurrent.futures import ThreadPoolExecutor, as_completed
    cores = load_five_cores(T3_STAMP)            # same snapshot as the cached RowFill bridges
    merged = run_rowfill_merge(cores=cores)["merged5"]
    context = merged_context_text(merged)
    cat_df = gather_top_catalysts(cores, top_n=top_n)
    _write_json(OUT / "t4_catalysts.json", cat_df.to_dict(orient="records"))
    all_titles = cat_df["title"].tolist()
    client = get_client()

    def _one(row):
        cat = row.to_dict()
        others = [t for t in all_titles if t != cat["title"]]
        payload = build_scenario_tree(cat, others, context, model=model,
                                      force=force, client=client)
        return cat["id"], payload

    results = []
    rows = [r for _, r in cat_df.iterrows()]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_one, r): r["id"] for r in rows}
        for fut in as_completed(futs):
            try:
                cid, payload = fut.result()
                results.append(payload)
                print(f"[T4] done: {cid} ({len(results)}/{len(rows)})")
            except Exception as e:
                print(f"[T4] FAILED {futs[fut]}: {e}")
    return results


if __name__ == "__main__":
    import sys
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    load_env()
    if which in ("t1", "all"):
        print("=== T1: stability ===")
        data = build_topic_headlines()
        print(f"Hormuz headline set: {data['n']} headlines, window {data['window']}")
        cores = build_stability_runs()
        rep = stability_report(cores)
        print(f"var counts: {rep['var_counts']}")
        print(f"var-name Jaccard (mean off-diag): {rep['var_name_jaccard_mean']:.3f}")
        print(f"edge Jaccard   (mean off-diag): {rep['edge_jaccard_mean']:.3f}")
        print(f"universal variables ({rep['n_universal']}): {rep['universal_vars']}")
    if which in ("t2", "all"):
        print("=== T2: microfoundations ===")
        payload = extract_entities_triples()
        print(f"entities={payload['n_entities']}, triples={payload['n_triples']}")
    if which in ("t3", "all"):
        print("=== T3: merge-5 rowfill ===")
        res = run_rowfill_merge(tag="a")
        qb = graph_quality_battery(res["merged0"], res["merged5"], res["bridges"], res["cores"])
        for k, v in qb.items():
            print(f"  {k}: {v}")
    if which in ("t3b",):
        print("=== T3: second rowfill run (agreement) ===")
        run_rowfill_merge(tag="b")
    if which in ("judge",):
        print("=== T3: LLM-judge bridge plausibility ===")
        res = run_rowfill_merge(tag="a")
        jdf = judge_bridges(res["merged5"], res["bridges"], k=24, model="gpt-5.2")
        print(jdf[["source", "target", "plausibility", "verdict"]].to_string())
    if which in ("t4", "all"):
        print("=== T4: scenario trees ===")
        res = build_all_scenario_trees(top_n=5, model="gpt-5.5")
        print(f"built {len(res)} scenario trees")
    if which in ("t5",):
        print("=== T5: cross-model stability (gpt-5-mini vs claude-haiku-4-5) ===")
        build_claude_stability_runs(model="claude-haiku-4-5")
        rep = cross_model_report(force=True)
        print(f"within-GPT {rep['within_gpt']:.3f} | within-Claude {rep['within_claude']:.3f} "
              f"| cross {rep['cross_model']:.3f} | consensus {rep['n_cross_model_consensus']}")
    if which in ("t5b",):
        GM, CM = "gpt-5.2", "claude-sonnet-5"
        print(f"=== T5b: STRONGER models ({GM} vs {CM}) ===")
        build_provider_stability_runs(GM, "t5b_gpt_run{i}", backend="openai")
        build_provider_stability_runs(CM, "t5b_claude_run{i}", backend="claude")
        rep = cross_model_report(
            force=True, cache_name="t5b_cross_model.json",
            gpt_pattern="t5b_gpt_run{i}", claude_pattern="t5b_claude_run{i}",
            gpt_model=GM, claude_model=CM)
        print(f"within-GPT {rep['within_gpt']:.3f} | within-Claude {rep['within_claude']:.3f} "
              f"| cross {rep['cross_model']:.3f} | consensus {rep['n_cross_model_consensus']}")
