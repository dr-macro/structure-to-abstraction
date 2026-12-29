"""
Triples-NL — a deliberately LOWER-sophistication KG arm for the NL vs HQ comparison.

For each theme we extract the raw (subject, relation, object) triples from its headlines
-- the "everything graph" of core_of_cores_dynamics.ipynb
(dynamics_tests.extract_entities_triples / build_everything_graph) -- and merge the four
per-theme entity graphs into one reservoir. Nodes = named entities; edges = extracted
triples (verb-phrase relations). No Vester aggregation, no AS/PS roles, no causal-strength
modelling: cruder than NL (concept union of curated cores) or HQ (direct Vester generation).
Cross-theme bridges emerge naturally where an entity is shared across themes.

Stages (CLI):
  extract    per-theme entity/triple extraction (LLM gpt-4o-mini, cached in dynamics_out/)
  reservoir  merge -> out_triplesnl/triples_nl_reservoir.json (theme-tagged, intra/cross)
  viz        plot the reservoir coloured by theme
Schema mirrors out_v4/graph512_modular.json so the later sizes/topologies + battery reuse it.
"""
from __future__ import annotations


import json, re, sys
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import networkx as nx

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

import dynamics_tests as dt

OUT = HERE / "out_triplesnl"; OUT.mkdir(exist_ok=True)
FIG = OUT / "figs"; FIG.mkdir(exist_ok=True)
SETUP = json.loads((HERE / "out_resgen" / "setup.json").read_text(encoding="utf-8"))
THEMES = [t["id"] for t in SETUP["themes"]]
ABBR = {"hormuz_energy": "hz", "russia_ukraine_war": "ru",
        "us_china_rivalry": "uc", "currency_monetary": "cm"}
TCOLOR = {"hormuz_energy": "#d62728", "russia_ukraine_war": "#1f77b4",
          "us_china_rivalry": "#2ca02c", "currency_monetary": "#9467bd"}
MODEL = "gpt-5-mini"    # reasoning extractor: ~3.7x the distinct-entity yield of gpt-4o-mini
LOOKBACK = 15               # matched-corpus mode: SAME window & headline sets as the HQ build
MAX_PER_THEME = 1500       # cap gathered headlines per theme (only used for gathered modes)
CROSS_MIN = 2              # clean modularity: keep cross-theme bridges seen >= this many times
# keyword gather per theme (country-specific themes first so they aren't grabbed as energy/monetary)
KW = {
    "russia_ukraine_war": re.compile(
        r"(russia|ukrain|putin|zelensky|kyiv|moscow|kremlin|donbas|crimea|kharkiv|kherson|"
        r"\bnato\b|drone strike|grain deal|bakhmut|wagner|sievierodon|zaporizh)", re.I),
    "us_china_rivalry": re.compile(
        r"(china|chinese|beijing|taiwan|xi jinping|semiconductor|\bchip|export control|tariff|"
        r"huawei|tsmc|rare earth|south china sea|decoupl|\bpla\b|hong kong)", re.I),
    "hormuz_energy": re.compile(
        r"(oil|crude|tanker|refiner|opec|energy|hydrocarbon|\blng\b|\bgas\b|petroleum|fuel|brent|"
        r"barrel|pipeline|strait|hormuz|gulf|chokepoint|maritime|shipping)", re.I),
    "currency_monetary": re.compile(
        r"(central bank|interest rate|rate cut|rate hike|monetary polic|inflation|bond yield|"
        r"treasury yield|forex|foreign exchange|exchange rate|currenc|devaluation|federal reserve|"
        r"\bfed\b|\becb\b|bank of japan|\byen\b|\beuro\b|sterling|sovereign debt|quantitative easing|"
        r"dollar index|rate decision|yield curve|\bimf\b|depreciat|appreciat|\bfx\b|basis points)", re.I),
}
KW_PRIORITY = ["russia_ukraine_war", "us_china_rivalry", "hormuz_energy", "currency_monetary"]


def _key(e: str) -> str:
    """Normalize an entity surface form for cross-batch/theme matching."""
    k = re.sub(r"[^\w\s]", " ", str(e).lower())
    return re.sub(r"\s+", " ", k).strip()


# --------------------------------------------------------------------------- #
def stage_gather():
    """Widen the corpus window and keyword-gather per theme (each headline -> one theme)."""
    import os
    os.chdir(REPO)                                   # data/articles_*.csv is discovered from cwd
    import build_coc_pipeline as bcp
    articles, window = bcp.load_corpus(lookback_days=LOOKBACK)
    df = articles.drop_duplicates("_clean").sort_values("file_date")
    out = {t: [] for t in THEMES}
    for txt in df["_clean"]:
        s = str(txt)
        for t in KW_PRIORITY:
            if KW[t].search(s):
                out[t].append(s)
                break
    for t in THEMES:
        if len(out[t]) > MAX_PER_THEME:
            out[t] = out[t][-MAX_PER_THEME:]          # keep the most recent
    (OUT / "headlines.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"gathered (window {window[0]}..{window[1]}, lookback {LOOKBACK}d):", flush=True)
    for t in THEMES:
        print(f"  {t:22s} {len(out[t]):5d} headlines", flush=True)


def _theme_headlines():
    p = OUT / "headlines.json"
    if LOOKBACK != 15 and p.exists():
        return json.loads(p.read_text(encoding="utf-8"))         # gathered corpus (e.g. 180d)
    return {t: SETUP["issue_headlines"][t] for t in THEMES}      # 15d: HQ's exact source sets


def _cache_name(theme):
    return f"triplesnl_{theme}_lb{LOOKBACK}_{MODEL}.json"


def stage_extract():
    hl_by = _theme_headlines()

    def _one(theme):
        hl = [h for h in hl_by[theme] if str(h).strip()]
        pl = dt.extract_entities_triples(hl, model=MODEL, cache_name=_cache_name(theme))
        return theme, pl["n_entities"], pl["n_triples"], pl["n_headlines"]
    print(f"extract triples for {len(THEMES)} themes ({MODEL})...", flush=True)
    with ThreadPoolExecutor(max_workers=4) as ex:
        for theme, ne, nt, nh in ex.map(_one, THEMES):
            print(f"  {theme:22s} {nh:4d} headlines -> {ne:4d} entities, {nt:4d} triples", flush=True)


def _load_payloads():
    return {t: json.loads((dt.OUT / _cache_name(t)).read_text(encoding="utf-8")) for t in THEMES}


# --------------------------------------------------------------------------- #
def stage_reservoir():
    payloads = _load_payloads()
    theme_counts: dict = defaultdict(lambda: defaultdict(int))   # key -> theme -> count
    surface: dict = defaultdict(Counter)                         # key -> surface-form counter
    for t, pl in payloads.items():
        for e, c in pl["entity_counts"].items():
            k = _key(e)
            if k:
                theme_counts[k][t] += c
                surface[k][str(e).strip()] += c
    primary = {k: max(tc, key=tc.get) for k, tc in theme_counts.items()}

    edge_rel: dict = defaultdict(Counter)                        # (s_key,o_key) -> relation counter
    for t, pl in payloads.items():
        for tr in pl["triples"]:
            s, o = _key(tr.get("s", "")), _key(tr.get("o", ""))
            if s and o and s != o and s in primary and o in primary:
                edge_rel[(s, o)][str(tr.get("r", "")).strip() or "relates to"] += 1

    # clean modularity: keep every intra edge, but only cross-theme bridges seen >= CROSS_MIN
    kept = {}
    for (s, o), relc in edge_rel.items():
        strength = int(sum(relc.values()))
        is_cross = primary[s] != primary[o]
        if is_cross and strength < CROSS_MIN:
            continue
        kept[(s, o)] = (strength, relc.most_common(1)[0][0], is_cross)
    used = {x for so in kept for x in so}                        # entities still in >=1 kept edge
    ents = sorted(used, key=lambda k: (primary[k], -sum(theme_counts[k].values())))
    idx_by_theme: dict = defaultdict(int)
    nid = {}
    for k in ents:
        th = primary[k]; i = idx_by_theme[th]; idx_by_theme[th] += 1
        nid[k] = f"{ABBR[th]}__e{i:04d}"

    G = nx.DiGraph()
    edges = []
    for (s, o), (strength, rel, is_cross) in kept.items():
        u, v = nid[s], nid[o]
        edges.append({"u": u, "v": v, "strength": strength,
                      "relation": rel, "kind": "cross" if is_cross else "intra"})
        G.add_edge(u, v)
    deg = dict(G.degree())
    nodes = []
    for k in ents:
        th = primary[k]
        nodes.append({"id": nid[k], "theme": th, "name": surface[k].most_common(1)[0][0],
                      "count": int(sum(theme_counts[k].values())),
                      "degree": int(deg.get(nid[k], 0)),
                      "shared_themes": int(sum(1 for v in theme_counts[k].values() if v > 0))})

    n_cross = sum(1 for e in edges if e["kind"] == "cross")
    tc = Counter(n["theme"] for n in nodes)
    Gu = G.to_undirected()
    ncomp = nx.number_connected_components(Gu) if G.number_of_nodes() else 0
    payload = {"arm": "triples_nl", "themes": THEMES, "model": MODEL,
               "lookback_days": LOOKBACK, "cross_min": CROSS_MIN,
               "n_entities": len(nodes), "n_triples": len(edges),
               "n_intra": len(edges) - n_cross, "n_cross": n_cross,
               "n_components": ncomp, "nodes": nodes, "edges": edges}
    (OUT / "triples_nl_reservoir.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")

    print(f"\nRESERVOIR: {len(nodes)} entities, {len(edges)} triples "
          f"({len(edges) - n_cross} intra, {n_cross} cross), {ncomp} components", flush=True)
    for t in THEMES:
        print(f"   {t:22s} {tc[t]:4d} entities")
    shared = sum(1 for n in nodes if n["shared_themes"] > 1)
    print(f"   entities shared across >=2 themes: {shared}")
    hubs = sorted(nodes, key=lambda n: -n["degree"])[:12]
    print("   top hubs:", ", ".join(f"{n['name']}({n['degree']})" for n in hubs))
    return payload


# --------------------------------------------------------------------------- #
def stage_viz():
    g = json.loads((OUT / "triples_nl_reservoir.json").read_text(encoding="utf-8"))
    G = nx.DiGraph()
    for n in g["nodes"]:
        G.add_node(n["id"], **n)
    for e in g["edges"]:
        G.add_edge(e["u"], e["v"], **e)
    print(f"layout {G.number_of_nodes()} nodes / {G.number_of_edges()} edges (spring)...", flush=True)
    pos = nx.spring_layout(G, k=1.6 / np.sqrt(max(G.number_of_nodes(), 1)), seed=42, iterations=60)

    deg = dict(G.degree())
    fig, ax = plt.subplots(figsize=(22, 22))
    intra = [(u, v) for u, v, d in G.edges(data=True) if d.get("kind") == "intra"]
    cross = [(u, v) for u, v, d in G.edges(data=True) if d.get("kind") == "cross"]
    nx.draw_networkx_edges(G, pos, edgelist=intra, ax=ax, edge_color="#cccccc",
                           width=0.4, alpha=0.5, arrows=False)
    nx.draw_networkx_edges(G, pos, edgelist=cross, ax=ax, edge_color="#111111",
                           width=0.7, alpha=0.55, arrows=False)
    for th in THEMES:
        ns = [n for n in G.nodes if G.nodes[n]["theme"] == th]
        sizes = [12 + 22 * np.sqrt(deg.get(n, 0)) for n in ns]
        nx.draw_networkx_nodes(G, pos, nodelist=ns, node_size=sizes, node_color=TCOLOR[th],
                               edgecolors="white", linewidths=0.3, ax=ax, label=th.replace("_", " "))
    hubs = sorted(G.nodes, key=lambda n: -deg.get(n, 0))[:28]
    nx.draw_networkx_labels(G, pos, labels={n: G.nodes[n]["name"] for n in hubs},
                            font_size=8, ax=ax)
    ax.legend(scatterpoints=1, markerscale=1.5, fontsize=13, loc="upper left")
    ax.set_title(f"Triples-NL reservoir — {g['n_entities']} entities, {g['n_triples']} triples "
                 f"({g['n_intra']} intra + {g['n_cross']} cross), {g['n_components']} components\n"
                 f"raw (subject,relation,object) 'everything graph', 4 themes, entity nodes",
                 fontsize=15)
    ax.axis("off")
    fig.tight_layout()
    out = FIG / "triples_nl_reservoir.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"saved {out}", flush=True)


# --------------------------------------------------------------------------- #
def _theme_graph(payload):
    """The RAW per-core 'everything graph': entities + collapsed triples for one theme,
    before any cross-theme merge or thresholding. Returns (G, name, pos)."""
    surface: dict = defaultdict(Counter)
    for e, c in payload["entity_counts"].items():
        k = _key(e)
        if k:
            surface[k][str(e).strip()] += c
    keyset = set(surface)                            # canonical entities (as build_everything_graph)
    edge_rel: dict = defaultdict(Counter)
    for tr in payload["triples"]:
        s, o = _key(tr.get("s", "")), _key(tr.get("o", ""))
        if s and o and s != o and s in keyset and o in keyset:
            edge_rel[(s, o)][str(tr.get("r", "")).strip() or "relates to"] += 1
    G = nx.DiGraph()
    for (s, o), relc in edge_rel.items():
        G.add_edge(s, o, strength=int(sum(relc.values())))
    name = {n: (surface[n].most_common(1)[0][0] if surface.get(n) else n) for n in G.nodes}
    pos = (nx.spring_layout(G, k=1.9 / np.sqrt(max(G.number_of_nodes(), 1)), seed=42, iterations=60)
           if G.number_of_nodes() else {})
    return G, name, pos


def _draw_core(ax, G, name, pos, theme, label_top=22):
    deg = dict(G.degree())
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#cccccc", width=0.4, alpha=0.5, arrows=False)
    nx.draw_networkx_nodes(G, pos, node_size=[10 + 22 * np.sqrt(deg.get(n, 0)) for n in G.nodes],
                           node_color=TCOLOR[theme], edgecolors="white", linewidths=0.3, ax=ax)
    hubs = sorted(G.nodes, key=lambda n: -deg.get(n, 0))[:label_top]
    nx.draw_networkx_labels(G, pos, labels={n: name[n] for n in hubs}, font_size=9, ax=ax)
    ncomp = nx.number_connected_components(G.to_undirected()) if G.number_of_nodes() else 0
    ax.set_title(f"{theme.replace('_', ' ')} — {G.number_of_nodes()} entities, "
                 f"{G.number_of_edges()} triples, {ncomp} components", fontsize=17)
    ax.axis("off")


def stage_viz_cores():
    """Visualize each core's raw 'everything graph' separately: a 2x2 grid + 4 large singles."""
    payloads = _load_payloads()
    graphs = {}
    for t in THEMES:
        G, name, pos = _theme_graph(payloads[t])
        graphs[t] = (G, name, pos)
        print(f"  core {t:22s} {G.number_of_nodes():4d} entities / {G.number_of_edges():4d} triples", flush=True)
    fig, axes = plt.subplots(2, 2, figsize=(30, 30))
    for ax, t in zip(axes.ravel(), THEMES):
        _draw_core(ax, *graphs[t], t)
    fig.suptitle("Triples-NL — per-core 'everything graph' (raw entity/triple KG, before merge)",
                 fontsize=23, y=0.997)
    fig.tight_layout(rect=[0, 0, 1, 0.99])
    fig.savefig(FIG / "triples_nl_cores.png", dpi=120, bbox_inches="tight"); plt.close(fig)
    print(f"saved {FIG / 'triples_nl_cores.png'}", flush=True)
    for t in THEMES:
        f, ax = plt.subplots(figsize=(20, 20))
        _draw_core(ax, *graphs[t], t, label_top=30)
        f.savefig(FIG / f"triples_nl_core_{t}.png", dpi=120, bbox_inches="tight"); plt.close(f)
        print(f"saved {FIG / f'triples_nl_core_{t}.png'}", flush=True)


def main(argv):
    cmd = argv[0] if argv else "all"
    if cmd in ("gather", "all"):
        stage_gather()
    if cmd in ("extract", "all"):
        stage_extract()
    if cmd in ("reservoir", "all"):
        stage_reservoir()
    if cmd in ("viz", "all"):
        stage_viz()
    if cmd in ("cores", "all"):
        stage_viz_cores()
    if cmd not in ("gather", "extract", "reservoir", "viz", "cores", "all"):
        print("usage: triples_nl.py gather|extract|reservoir|viz|cores|all")


if __name__ == "__main__":
    main(sys.argv[1:])
