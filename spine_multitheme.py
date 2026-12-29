"""
spine_multitheme.py — build ONE big spine graph across the four NL/HQ/TNL themes.

Corpus = the exact 15-day `issue_headlines` for hormuz_energy, russia_ukraine_war,
us_china_rivalry, currency_monetary (experiments/out_resgen/setup.json), pooled to
unique headlines with THEME PROVENANCE (a headline may belong to >1 theme).

Extraction is run TOGETHER on the pooled list (the extract-together-vs-separate choice
barely changes the graph); all consolidation is done GLOBALLY over the union:
  extract   : N gpt-5-mini reps over the pooled headlines (corroboration source)
  classify  : category (causal/hier/other) + escalation sign per relation (cached)
  samas     : global alias merge over the pooled node set (embeddings + LLM verify, guarded)
  build     : pool causal triples -> alias-merge -> weighted signed pairs -> co-occurrence
              -> anchors -> SPINE TIER (n_sources>=2 OR weight>=2 OR anchor<->anchor+cooc),
              every node/edge tagged with its theme(s) and intra/cross classification
  viz       : spaced node-link graph of the spine, colored by theme

CLI:
  python spine_multitheme.py gather|extract|classify|samas|build|viz|all [--reps 3] [--force]
"""
from __future__ import annotations


import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import dynamics_tests as dt
import vester_core as vc
import everything_graph_categorize as ec
import everything_graph_layers as egl
from everything_graph_stability import _chat_json

SP = dt.OUT / "spine4theme"; SP.mkdir(exist_ok=True)
FIG = dt.OUT / "figures"
SETUP = ROOT / "experiments/out_resgen/setup.json"
THEMES = ["hormuz_energy", "russia_ukraine_war", "us_china_rivalry", "currency_monetary"]
TCOLOR = {"hormuz_energy": "#d62728", "russia_ukraine_war": "#1f77b4",
          "us_china_rivalry": "#2ca02c", "currency_monetary": "#9467bd", "cross": "#7f7f7f"}
EXTRACT_MODEL = "gpt-5-mini"
CLS_MODEL = "gpt-4o-mini"
BATCH, WORKERS = 20, 8
ALIAS_MAX_CLUSTER = 6
_norm = ec._norm
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


# ------------------------------------------------------------------ gather -----
def stage_gather():
    ih = json.loads(SETUP.read_text(encoding="utf-8"))["issue_headlines"]
    order, seen = [], {}
    themes_of = defaultdict(set)
    for th in THEMES:
        for h in ih[th]:
            hc = str(h).strip()
            if not hc:
                continue
            if hc not in seen:
                seen[hc] = len(order); order.append(hc)
            themes_of[hc].add(th)
    headlines = order
    idx_themes = [sorted(themes_of[h]) for h in headlines]
    payload = {"themes": THEMES, "lookback_days": 15, "n": len(headlines),
               "headlines": headlines, "idx_themes": idx_themes,
               "per_theme": {th: sum(1 for t in idx_themes if th in t) for th in THEMES},
               "multi_theme": sum(1 for t in idx_themes if len(t) > 1)}
    (SP / "headlines.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"pooled {len(headlines)} unique headlines "
          f"({sum(len(ih[t]) for t in THEMES)} before dedupe)")
    for th in THEMES:
        print(f"  {th:22s} {payload['per_theme'][th]:4d}")
    print(f"  multi-theme headlines: {payload['multi_theme']}")
    return payload


def _load_headlines():
    return json.loads((SP / "headlines.json").read_text(encoding="utf-8"))


# ----------------------------------------------------------------- extract -----
def _extract_rep(headlines, cache_name, force=False):
    cache = SP / cache_name
    if cache.exists() and not force:
        return json.loads(cache.read_text(encoding="utf-8"))
    client = dt.get_client()
    idx_batches = [(i, list(headlines[i:i + BATCH])) for i in range(0, len(headlines), BATCH)]

    def _one(args):
        start, batch = args
        try:
            raw = _chat_json(client, EXTRACT_MODEL, dt._triple_prompt(batch),
                             system=dt._TRIPLE_SYS, temperature=0.0)
        except Exception as e:
            print(f"[{cache_name}] batch @{start} failed: {e}", flush=True)
            return {"entities": [], "triples": []}
        ents = [str(x).strip() for x in (raw.get("entities") or []) if str(x).strip()]
        trs = []
        for t in (raw.get("triples") or []):
            s, r, o = (str(t.get("s", "")).strip(), str(t.get("r", "")).strip(),
                       str(t.get("o", "")).strip())
            if s and r and o:
                hl = t.get("headline")
                gi = start + hl if isinstance(hl, int) else None
                trs.append({"s": s, "r": r, "o": o, "headline_idx": gi})
        return {"entities": ents, "triples": trs}

    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        results = list(ex.map(_one, idx_batches))
    ent_counts, triples = {}, []
    for res in results:
        for e in res["entities"]:
            ent_counts[e] = ent_counts.get(e, 0) + 1
        triples.extend(res["triples"])
    payload = {"model": EXTRACT_MODEL, "n_headlines": len(headlines),
               "n_entities": len(ent_counts), "n_triples": len(triples),
               "entity_counts": ent_counts, "triples": triples}
    cache.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"[{cache_name}] {len(ent_counts)} entities, {len(triples)} triples", flush=True)
    return payload


def stage_extract(reps=3, force=False):
    data = _load_headlines()
    hl = data["headlines"]
    print(f"extract TOGETHER: {len(hl)} pooled headlines x {reps} reps ({EXTRACT_MODEL})")
    out = [None] * reps

    def _rep(k):
        out[k] = _extract_rep(hl, f"rep{k+1}.json", force=force)
    with ThreadPoolExecutor(max_workers=reps) as ex:
        list(ex.map(_rep, range(reps)))
    tot = Counter()
    for p in out:
        tot["ent"] += p["n_entities"]; tot["tri"] += p["n_triples"]
    print(f"done: {reps} reps, ~{tot['ent']//reps} ent / ~{tot['tri']//reps} triples per rep")
    return out


def _rep_paths(reps):
    return [SP / f"rep{k+1}.json" for k in range(reps)]


# ---------------------------------------------------------------- classify -----
def stage_classify(reps=3, force=False):
    rels = set()
    for p in _rep_paths(reps):
        pl = json.loads(p.read_text(encoding="utf-8"))
        ents = set(pl["entity_counts"])
        for t in pl["triples"]:
            if t["s"] in ents and t["o"] in ents:
                r = _norm(t["r"])
                if r:
                    rels.add(r)
    rels = sorted(rels)
    print(f"[classify] {len(rels)} unique relations")
    cats = ec.classify_relations(rels, model=CLS_MODEL, force=force,
                                 cache_name="spine4_relation_categories.json")
    causal = sorted(r for r in rels if cats.get(r) == "causal")
    signs = ec.classify_signs(causal, model=CLS_MODEL, force=force,
                              cache_name="spine4_relation_signs.json")
    print(f"[classify] categories {Counter(cats[r] for r in rels)} | "
          f"signs {Counter(signs.get(r,'?') for r in causal)}")
    return cats, signs


def _load_maps():
    cats = json.loads((ec.OUTDIR / "spine4_relation_categories.json").read_text(encoding="utf-8"))["mapping"]
    signs = json.loads((ec.OUTDIR / "spine4_relation_signs.json").read_text(encoding="utf-8"))["mapping"]
    return cats, signs


# ------------------------------------------------------------------- samas -----
def stage_samas(reps=3, force=False, cos_min=0.55, max_pairs=1200):
    cache = SP / "samas.json"
    nodes = set()
    for p in _rep_paths(reps):
        nodes |= set(json.loads(p.read_text(encoding="utf-8"))["entity_counts"])
    nodes = sorted(nodes)
    if cache.exists() and not force:
        data = json.loads(cache.read_text(encoding="utf-8"))
    else:
        client = dt.get_client()
        emb = np.vstack([vc.embed_texts(client, nodes[i:i + 2000])       # API caps input at 2048
                         for i in range(0, len(nodes), 2000)])
        sims = emb @ emb.T
        cand = []
        for i in range(len(nodes)):
            row = sims[i]
            for j in range(i + 1, len(nodes)):
                if row[j] >= cos_min:
                    cand.append((float(row[j]), i, j))
        cand.sort(reverse=True); cand = cand[:max_pairs]
        print(f"[samas] {len(nodes)} nodes -> {len(cand)} candidate pairs (cos>={cos_min})")
        verdicts = {}
        for b in range(0, len(cand), 50):
            chunk = cand[b:b + 50]
            lines = "\n".join(f"{k}. '{nodes[i]}'  vs  '{nodes[j]}'"
                              for k, (c, i, j) in enumerate(chunk))
            raw = _chat_json(client, CLS_MODEL,
                             "For each pair, answer same or different. Return strict JSON "
                             '{"labels": {"<index>": "same|different"}}.\n\nPAIRS:\n' + lines,
                             system=egl.SAMAS_SYS, temperature=0.0, seed=7)
            labels = raw.get("labels", raw)
            for k, (c, i, j) in enumerate(chunk):
                v = str(labels.get(str(k), labels.get(k, "different"))).strip().lower()
                verdicts[f"{i}|{j}"] = {"a": nodes[i], "b": nodes[j], "same": v == "same"}
            print(f"[samas] judged {min(b+50,len(cand))}/{len(cand)}", flush=True)
        data = {"pairs": verdicts}
        cache.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    # union-find with chaining guard
    parent = {n: n for n in nodes}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for pr in data["pairs"].values():
        if pr["same"]:
            ra, rb = find(_norm(pr["a"])) if _norm(pr["a"]) in parent else None, None
    # rebuild on normalized keys
    parent = {}
    def _f(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for pr in data["pairs"].values():
        if pr["same"]:
            a, b = _norm(pr["a"]), _norm(pr["b"])
            ra, rb = _f(a), _f(b)
            if ra != rb:
                parent[ra] = rb
    clusters = defaultdict(list)
    for k in list(parent):
        clusters[_f(k)].append(k)
    amap = {}
    n_guard = 0
    for rep, mem in clusters.items():
        if len(mem) > ALIAS_MAX_CLUSTER:
            n_guard += 1
            continue                                     # chaining guard: drop mega-clusters
        for m in mem:
            amap[m] = rep
    multi = sum(1 for m in clusters.values() if 1 < len(m) <= ALIAS_MAX_CLUSTER)
    (SP / "alias_map.json").write_text(json.dumps(amap, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    print(f"[samas] {multi} alias clusters applied ({n_guard} chained clusters guarded)")
    return amap


# ------------------------------------------------------------------- build -----
def _mention_index(headlines, canon_surfaces):
    pats = {}
    for rep, surfs in canon_surfaces.items():
        pieces = []
        for s in surfs:
            s2 = s.strip()
            if len(s2) < 2:
                continue
            pieces.append((re.escape(s2), not (s2.isupper() and len(s2) <= 5)))
        if pieces:
            pats[rep] = pieces
    mentions = defaultdict(list)
    for hi, h in enumerate(headlines):
        hl = h.lower()
        for rep, pieces in pats.items():
            for esc, ci in pieces:
                pat = (r"(?<!\w)" + esc.lower() + r"(?!\w)") if ci else (r"(?<!\w)" + esc + r"(?!\w)")
                if re.search(pat, hl if ci else h):
                    mentions[rep].append(hi); break
    return {k: sorted(v) for k, v in mentions.items()}


def stage_build(reps=3):
    data = _load_headlines()
    headlines, idx_themes = data["headlines"], data["idx_themes"]
    cats, signs = _load_maps()
    amap = json.loads((SP / "alias_map.json").read_text(encoding="utf-8"))

    def canon(x):
        n = _norm(x)
        return amap.get(n, n)

    surfaces = defaultdict(Counter)
    node_reps = defaultdict(set)
    node_themes = defaultdict(set)
    agg = defaultdict(lambda: {"w": 0, "sources": set(), "esc": 0, "deesc": 0, "amb": 0,
                               "rels": Counter(), "themes": set()})
    co_by_head = defaultdict(set)
    for k, p in enumerate(_rep_paths(reps)):
        pl = json.loads(p.read_text(encoding="utf-8"))
        ents = set(pl["entity_counts"])
        for e in ents:
            node_reps[canon(e)].add(k)
            surfaces[canon(e)][e] += 1
        for t in pl["triples"]:
            if t["s"] not in ents or t["o"] not in ents:
                continue
            hi = t["headline_idx"]
            th = idx_themes[hi] if isinstance(hi, int) and hi < len(idx_themes) else []
            a, b = canon(t["s"]), canon(t["o"])
            if isinstance(hi, int):
                co_by_head[hi].update([a, b])
            for nd in (a, b):
                node_themes[nd].update(th)
            if cats.get(_norm(t["r"])) != "causal" or a == b:
                continue
            e = agg[(a, b)]
            e["w"] += 1; e["sources"].add(k)
            sg = signs.get(_norm(t["r"]), "ambiguous")
            e["esc" if sg == "escalatory" else "deesc" if sg == "de_escalatory" else "amb"] += 1
            e["rels"][_norm(t["r"])] += 1
            e["themes"].update(th)

    # co-occurrence: surface mention index over pooled headlines
    canon_surfaces = {rep: set(cnt) for rep, cnt in surfaces.items()}
    mentions = _mention_index(headlines, canon_surfaces)
    by_head = defaultdict(set)
    for e, idxs in mentions.items():
        for hi in idxs:
            by_head[hi].add(e)
    cooc = Counter()
    for hi, es in by_head.items():
        for x, y in combinations(sorted(es), 2):
            cooc[frozenset((x, y))] += 1

    anchors = {n for n, r in node_reps.items() if len(r) >= 2}

    nodes_out, edges_out = [], []
    for (a, b), e in sorted(agg.items(), key=lambda kv: -kv[1]["w"]):
        net = e["esc"] - e["deesc"]
        sign = ("escalatory" if net > 0 else "de_escalatory" if net < 0
                else ("ambiguous" if e["esc"] == 0 else "contested"))
        c = cooc.get(frozenset((a, b)), 0)
        spine = (len(e["sources"]) >= 2 or e["w"] >= 2 or (a in anchors and b in anchors and c >= 1))
        ethemes = sorted(e["themes"])
        edges_out.append({
            "subject": a, "object": b, "weight": e["w"], "n_sources": len(e["sources"]),
            "sign": sign, "esc": e["esc"], "deesc": e["deesc"], "amb": e["amb"],
            "relations": " / ".join(r for r, _ in e["rels"].most_common(3)),
            "cooc": c, "tier": "spine" if spine else "periphery",
            "themes": "|".join(ethemes),
            "theme_class": "cross" if len(ethemes) > 1 else (ethemes[0] if ethemes else "none"),
        })
    part_nodes = {e[k] for e in edges_out if e["tier"] == "spine" for k in ("subject", "object")}
    for n in sorted(set(node_reps)):
        th = sorted(node_themes.get(n, []))
        nodes_out.append({
            "node": n, "display": surfaces[n].most_common(1)[0][0] if surfaces[n] else n,
            "support": len(node_reps[n]), "anchor": n in anchors,
            "themes": "|".join(th), "theme_class": "cross" if len(th) > 1 else (th[0] if th else "none"),
            "in_spine": n in part_nodes,
        })

    with (SP / "spine_nodes.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(nodes_out[0].keys())); w.writeheader(); w.writerows(nodes_out)
    with (SP / "spine_edges.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(edges_out[0].keys())); w.writeheader(); w.writerows(edges_out)

    spine_e = [e for e in edges_out if e["tier"] == "spine"]
    tc = Counter(e["theme_class"] for e in spine_e)
    meta = {
        "reps": reps, "n_headlines": len(headlines), "themes": THEMES,
        "n_pairs_all": len(edges_out), "n_spine": len(spine_e),
        "n_spine_nodes": len(part_nodes),
        "singleton_frac": float(np.mean([e["weight"] == 1 for e in spine_e])),
        "corroborated_frac": float(np.mean([e["n_sources"] >= 2 for e in spine_e])),
        "spine_theme_class": dict(tc),
        "cross_theme_spine_edges": tc.get("cross", 0),
        "sign_mix": dict(Counter(e["sign"] for e in spine_e)),
    }
    (SP / "spine.json").write_text(json.dumps({"meta": meta, "nodes": nodes_out, "edges": edges_out},
                                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[build] {len(edges_out)} pairs -> SPINE {len(spine_e)} edges / {len(part_nodes)} nodes")
    print(f"[build] spine singletons {meta['singleton_frac']:.0%} | corroborated "
          f"{meta['corroborated_frac']:.0%}")
    print(f"[build] spine edge themes: {dict(tc)}  (cross-theme bridges: {tc.get('cross',0)})")
    return meta, nodes_out, edges_out


# --------------------------------------------------------------------- viz -----
def stage_viz():
    data = json.loads((SP / "spine.json").read_text(encoding="utf-8"))
    nodes = {n["node"]: n for n in data["nodes"] if n["in_spine"]}
    edges = [e for e in data["edges"] if e["tier"] == "spine"]
    G = nx.DiGraph()
    for e in edges:
        G.add_edge(e["subject"], e["object"], w=e["weight"], net=e["esc"] - e["deesc"],
                   tclass=e["theme_class"])
    strength = dict(G.degree(weight="w"))
    H = nx.Graph()
    for u, v, d in G.edges(data=True):
        w = np.sqrt(d["w"])
        H.add_edge(u, v, weight=(H[u][v]["weight"] + w) if H.has_edge(u, v) else w)
    pos = nx.spring_layout(H, seed=7, k=2.9 / np.sqrt(max(G.number_of_nodes(), 1)),
                           iterations=350, weight="weight")

    fig, ax = plt.subplots(figsize=(30, 21))
    # cross-theme edges dark, intra-theme edges tinted by theme
    for e in sorted(edges, key=lambda e: e["weight"]):
        u, v = e["subject"], e["object"]
        if u not in pos or v not in pos:
            continue
        cross = e["theme_class"] == "cross"
        col = "#111111" if cross else TCOLOR.get(e["theme_class"], "#cccccc")
        ax.annotate("", xy=pos[v], xytext=pos[u],
                    arrowprops=dict(arrowstyle="-|>", color=col,
                                    alpha=0.75 if cross else 0.28,
                                    lw=(0.6 + 0.3 * np.sqrt(e["weight"])) * (1.6 if cross else 1.0),
                                    connectionstyle="arc3,rad=0.06",
                                    shrinkA=3, shrinkB=3))
    xs = np.array([pos[n][0] for n in G]); ys = np.array([pos[n][1] for n in G])
    ncol = [TCOLOR.get(nodes[n]["theme_class"], "#cccccc") for n in G]
    ssz = [30 + 26 * np.sqrt(strength.get(n, 1)) for n in G]
    ax.scatter(xs, ys, s=ssz, c=ncol, alpha=0.9, edgecolors="white", linewidths=0.7, zorder=3)
    top = sorted(G.nodes(), key=lambda n: -strength.get(n, 0))[:55]
    for n in top:
        ax.annotate(ec._wrap(nodes[n]["display"], 16), pos[n], textcoords="offset points",
                    xytext=(0, 5), ha="center", fontsize=8.4, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.7))
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=TCOLOR[t],
                      markersize=12, label=t) for t in THEMES]
    handles.append(Line2D([0], [0], color="#111111", lw=3, label="cross-theme bridge edge"))
    ax.legend(handles=handles, loc="upper left", fontsize=13, frameon=True)
    m = data["meta"]
    ax.set_title(f"Multi-theme SPINE graph — 4 themes, 15-day headlines (pooled, extracted together)\n"
                 f"{m['n_spine']} spine edges / {m['n_spine_nodes']} nodes · "
                 f"{m['cross_theme_spine_edges']} cross-theme bridges · corroborated "
                 f"{m['corroborated_frac']:.0%} · node color = theme (grey = multi-theme)",
                 fontsize=18, fontweight="bold")
    ax.axis("off"); ax.margins(0.03)
    out = FIG / "spine4theme_graph.png"
    fig.savefig(out, dpi=125, bbox_inches="tight"); plt.close(fig)
    print(f"[viz] {out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["gather", "extract", "classify", "samas", "build", "viz", "all"])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.stage in ("gather", "all"):
        stage_gather()
    if a.stage in ("extract", "all"):
        stage_extract(reps=a.reps, force=a.force)
    if a.stage in ("classify", "all"):
        stage_classify(reps=a.reps, force=a.force)
    if a.stage in ("samas", "all"):
        stage_samas(reps=a.reps, force=a.force)
    if a.stage in ("build", "all"):
        stage_build(reps=a.reps)
    if a.stage in ("viz", "all"):
        stage_viz()
