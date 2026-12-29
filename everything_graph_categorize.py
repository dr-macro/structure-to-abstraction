"""
everything_graph_categorize.py — label every edge of a gpt-5-mini "everything graph" by
relation TYPE and visualize the causal + hierarchical layers.

The everything graph (dynamics_tests.extract_entities_triples / build_everything_graph) is a
directed multigraph whose edges are (subject, relation, object) triples — so every edge is
already labeled with a relation verb phrase. Here we:

  1. classify each UNIQUE relation phrase into one of three types (LLM, gpt-4o-mini, temp=0
     so the labeling is reproducible):
        causal        — subject acts on / drives / produces a change in object (entailment)
        hierarchical  — part-of / is-a / member-of / located-in / contains / has-component
        other         — communicative / symmetric / associative (says, meets, denies, ...)
  2. map the labels back to every edge and split the graph into the three layers,
  3. visualize the CAUSAL and HIERARCHICAL subgraphs with edges labeled by their relation,
     plus a colored overview of the whole graph and interactive hover HTMLs.

Source graph: any gpt-5-mini payload; default the notebook's dynamics_out/t2_triples.json
(722 entities / ~988 edges). Outputs in dynamics_out/categorize/ and dynamics_out/figures/.

CLI:
  python everything_graph_categorize.py classify [--src dynamics_out/t2_triples.json] [--force]
  python everything_graph_categorize.py viz      [--src ...]
  python everything_graph_categorize.py all       [--src ...] [--force]
"""
from __future__ import annotations


import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import dynamics_tests as dt
from everything_graph_stability import _chat_json

OUTDIR = dt.OUT / "categorize"; OUTDIR.mkdir(exist_ok=True)
FIG = dt.OUT / "figures"; FIG.mkdir(exist_ok=True)
DEFAULT_SRC = "dynamics_out/t2_triples.json"
CLASSIFY_MODEL = "gpt-4o-mini"
CATS = ("causal", "hierarchical", "other")
CATCOLOR = {"causal": "#C0392B", "hierarchical": "#1F6FB2", "other": "#95A5A6"}
SIGNS = ("escalatory", "de_escalatory", "ambiguous")
SIGNCOLOR = {"escalatory": "#C0392B", "de_escalatory": "#1E8449", "ambiguous": "#B0B0B0"}
SIGNLABEL = {"escalatory": "escalatory ↑", "de_escalatory": "de-escalatory ↓", "ambiguous": "ambiguous ·"}


def _norm(r: str) -> str:
    r = re.sub(r"[^\w\s]", " ", str(r).lower())
    return re.sub(r"\s+", " ", r).strip()


# ------------------------------------------------------------------ classify ---
CLASSIFY_SYS = (
    "You label the RELATION of a (subject, relation, object) triple extracted from world-news "
    "headlines. Entities are countries, leaders, orgs, commodities, markets, weapons, places. "
    "Assign exactly ONE type to each relation phrase:\n"
    "  causal        : the subject acts on, drives, produces, influences or brings about a change "
    "in the object — a cause/effect or directed action. e.g. sanctions, threatens, strikes, "
    "attacks, kills, raises price of, lowers, boosts, disrupts, supports, funds, arms, deters, "
    "pressures, triggers, leads to, causes, undermines, targets, supplies, hits, weakens.\n"
    "  hierarchical  : a structural / taxonomic / part-whole relationship — part-of, member-of, "
    "is-a, type-of, belongs-to, located-in, based-in, contains, includes, capital-of, owns, "
    "subsidiary-of, parent-of, has (as a component or possession).\n"
    "  other         : neither of the above — communicative, symmetric or associative relations "
    "that assert no causation or hierarchy. e.g. says, reports, comments on, meets, negotiates "
    "with, talks with, allies with, trades with, discusses, accuses, denies, awaits, borders, "
    "compared to, coordinates with, competes with.\n"
    "When a relation could be read as an action with an effect, prefer 'causal'."
)


def _classify_prompt(indexed: list[tuple[int, str]]) -> str:
    lines = "\n".join(f"{i}. {r}" for i, r in indexed)
    return (
        "Classify each RELATION phrase below as causal, hierarchical, or other.\n"
        "Return strict JSON: {\"labels\": {\"<index>\": \"causal|hierarchical|other\", ...}} "
        "with one entry per index.\n\nRELATIONS:\n" + lines
    )


def classify_relations(rels, *, model=CLASSIFY_MODEL, batch_size=60, force=False,
                       cache_name="relation_categories.json") -> dict:
    """Classify unique normalized relations; disk-cached. Returns {relation_norm: category}."""
    cache = OUTDIR / cache_name
    if cache.exists() and not force:
        return json.loads(cache.read_text(encoding="utf-8"))["mapping"]

    client = dt.get_client()
    rels = sorted(set(rels))
    mapping: dict[str, str] = {}
    for b in range(0, len(rels), batch_size):
        chunk = rels[b:b + batch_size]
        indexed = list(enumerate(chunk))
        raw = _chat_json(client, model, _classify_prompt(indexed),
                         system=CLASSIFY_SYS, temperature=0.0, seed=7)
        labels = raw.get("labels", raw) if isinstance(raw, dict) else {}
        for i, r in indexed:
            cat = str(labels.get(str(i), labels.get(i, "other"))).strip().lower()
            mapping[r] = cat if cat in CATS else "other"
        print(f"[classify] {min(b + batch_size, len(rels))}/{len(rels)} relations", flush=True)

    counts = Counter(mapping.values())
    cache.write_text(json.dumps({"model": model, "n_relations": len(rels),
                                 "counts": dict(counts), "mapping": mapping},
                                ensure_ascii=False, indent=2), encoding="utf-8")
    return mapping


# ------------------------------------------------ sign: escalatory vs de-esc ---
SIGN_SYS = (
    "You refine CAUSAL relations from world-news triples by their DIRECTION of effect on "
    "tension / conflict / risk / market prices. Assign exactly ONE:\n"
    "  escalatory    : intensifies, increases, worsens, initiates hostility, or pushes conflict, "
    "tension, risk or prices UP. e.g. strikes, attacks, threatens, sanctions, raises price of, "
    "boosts, drives up, disrupts, escalates, kills, targets, seizes, blocks, launches, fuels, arms, "
    "warns of, considers attack on.\n"
    "  de_escalatory : eases, reduces, calms, resolves, protects, or pushes conflict, tension, risk "
    "or prices DOWN. e.g. pauses, halts, ceasefire with, pauses fighting with, lowers price of, "
    "leads to drop in price of, de-escalates, eases, lifts sanctions, withdraws from, reopens, "
    "releases, calms, agrees with, protects, seeks offramp for, holds off on.\n"
    "  ambiguous     : direction depends on context / not inherently up or down. e.g. affects, "
    "impacts, influences, changes, responds to, is linked to, leads to, reacts to, considers.\n"
    "Judge the relation phrase as used between world-news entities."
)


def _sign_prompt(indexed):
    lines = "\n".join(f"{i}. {r}" for i, r in indexed)
    return ("Classify each CAUSAL relation by direction: escalatory, de_escalatory, or ambiguous.\n"
            "Return strict JSON {\"labels\": {\"<index>\": \"escalatory|de_escalatory|ambiguous\"}} "
            "with one entry per index.\n\nRELATIONS:\n" + lines)


def classify_signs(rels, *, model=CLASSIFY_MODEL, batch_size=60, force=False,
                   cache_name="relation_signs.json") -> dict:
    """Sub-classify (already-causal) relation phrases by escalation direction. Cached."""
    cache = OUTDIR / cache_name
    if cache.exists() and not force:
        return json.loads(cache.read_text(encoding="utf-8"))["mapping"]
    client = dt.get_client()
    rels = sorted(set(rels))
    mapping = {}
    for b in range(0, len(rels), batch_size):
        chunk = rels[b:b + batch_size]
        indexed = list(enumerate(chunk))
        raw = _chat_json(client, model, _sign_prompt(indexed),
                         system=SIGN_SYS, temperature=0.0, seed=7)
        labels = raw.get("labels", raw) if isinstance(raw, dict) else {}
        for i, r in indexed:
            s = str(labels.get(str(i), labels.get(i, "ambiguous"))).strip().lower()
            mapping[r] = s if s in SIGNS else "ambiguous"
        print(f"[sign] {min(b + batch_size, len(rels))}/{len(rels)} causal relations", flush=True)
    cache.write_text(json.dumps({"model": model, "n_relations": len(rels),
                                 "counts": dict(Counter(mapping.values())), "mapping": mapping},
                                ensure_ascii=False, indent=2), encoding="utf-8")
    return mapping


# ------------------------------------------------------------- categorize ------
def categorize(src=DEFAULT_SRC, *, force=False):
    payload = json.loads((ROOT / src).read_text(encoding="utf-8")
                         if not Path(src).is_absolute() else Path(src).read_text(encoding="utf-8"))
    G, stats = dt.build_everything_graph(payload)
    ents = set(G.nodes())
    edges = [(t["s"], t["o"], t["r"]) for t in payload["triples"]
             if t["s"] in ents and t["o"] in ents]
    rels = [_norm(r) for _, _, r in edges]
    mapping = classify_relations(rels, force=force)
    cat_edges = [(s, o, r, mapping.get(_norm(r), "other")) for s, o, r in edges]

    # write per-edge CSV so EVERY edge is recorded with its label + category
    import csv
    with (OUTDIR / "edges_categorized.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["subject", "relation", "object", "category"])
        for s, o, r, c in cat_edges:
            w.writerow([s, r, o, c])

    by_cat = Counter(c for *_, c in cat_edges)
    print(f"source: {src}  |  {stats['n_entities']} entities, {len(cat_edges)} labeled edges")
    for c in CATS:
        print(f"  {c:12}: {by_cat[c]:4d} edges ({100*by_cat[c]/len(cat_edges):4.1f}%)")
    return payload, G, cat_edges, mapping, stats


# ---------------------------------------------------------------- graph utils --
def _cat_multigraph(cat_edges, cat):
    H = nx.MultiDiGraph()
    for s, o, r, c in cat_edges:
        if c == cat:
            H.add_edge(s, o, relation=r)
    return H


def _merge_norm(H):
    """Merge case/punctuation-variant nodes ('Oil'/'oil', duplicate 'Strait of Hormuz')
    onto one canonical surface form (the highest-degree variant). Drops merge self-loops."""
    groups = defaultdict(list)
    for n in H.nodes():
        groups[_norm(n)].append(n)
    deg = dict(H.degree())
    canon = {k: max(vs, key=lambda n: (deg.get(n, 0), len(n))) for k, vs in groups.items()}
    M = nx.MultiDiGraph()
    for u, v, d in H.edges(data=True):
        cu, cv = canon[_norm(u)], canon[_norm(v)]
        if cu != cv:
            M.add_edge(cu, cv, **d)          # keep all attrs (relation, sign, ...)
    return M


def _collapse(H):
    """MultiDiGraph -> DiGraph, joining parallel relations into one label."""
    D = nx.DiGraph()
    lab = defaultdict(list)
    for u, v, d in H.edges(data=True):
        lab[(u, v)].append(d["relation"])
    for (u, v), rs in lab.items():
        uniq = list(dict.fromkeys(rs))
        D.add_edge(u, v, relation=" / ".join(uniq), n=len(rs))
    return D


def _readable_core(D, target_edges=60):
    """Reduce a dense DiGraph to a legible, labelable backbone: largest component ->
    iterative 1-shell peel (toward the 2-core) -> top-degree node cap."""
    if D.number_of_edges() <= target_edges:
        return D, D.number_of_edges()
    full_e = D.number_of_edges()
    U = D.to_undirected()
    comps = sorted(nx.connected_components(U), key=len, reverse=True)
    D = D.subgraph(comps[0]).copy()
    while D.number_of_edges() > target_edges:
        deg = dict(D.degree())
        drop = [n for n, dd in deg.items() if dd <= 1]
        if not drop:
            break
        D = D.subgraph([n for n in D if n not in drop]).copy()
    if D.number_of_edges() > target_edges:
        order = [n for n, _ in sorted(D.degree(), key=lambda kv: kv[1], reverse=True)]
        best = None
        for k in range(4, len(order) + 1):
            sub = D.subgraph(order[:k])
            if sub.number_of_edges() <= target_edges:
                best = sub
            else:
                break
        if best is not None:
            D = best.copy()
    return D, full_e


def _wrap(txt, width=22):
    out, line = [], ""
    for w in str(txt).split():
        if len(line) + len(w) + 1 > width:
            out.append(line); line = w
        else:
            line = f"{line} {w}".strip()
    if line:
        out.append(line)
    return "\n".join(out[:3])


# ------------------------------------------------------------------- static viz -
def plot_labeled_subgraph(H, title, out_png, color, *, target_edges=60, seed=3,
                          total_raw=None, largest_cc=False, lab_wrap=15):
    H = _merge_norm(H)
    D = _collapse(H)
    if largest_cc and D.number_of_nodes():
        comp = max(nx.connected_components(D.to_undirected()), key=len)
        D = D.subgraph(comp).copy()
    D, _ = _readable_core(D, target_edges=target_edges)
    if D.number_of_nodes() == 0:
        print(f"[viz] {title}: empty"); return None
    shown_e = D.number_of_edges()
    n = D.number_of_nodes()

    if n <= 70 and nx.is_weakly_connected(D):
        pos = nx.kamada_kawai_layout(D)
    else:
        pos = nx.spring_layout(D, seed=seed, k=3.6 / np.sqrt(n), iterations=450)
    deg = dict(D.degree())
    sizes = [230 + 140 * deg[nn] for nn in D]
    fig, ax = plt.subplots(figsize=(20, 14))
    nx.draw_networkx_nodes(D, pos, node_size=sizes, node_color=color, alpha=0.92,
                           edgecolors="white", linewidths=1.2, ax=ax)
    nx.draw_networkx_edges(D, pos, ax=ax, edge_color="#666666", width=1.0, alpha=0.5,
                           arrows=True, arrowsize=12, arrowstyle="-|>",
                           connectionstyle="arc3,rad=0.09", node_size=sizes)
    lab = {nn: _wrap(nn, lab_wrap) for nn in D}
    nx.draw_networkx_labels(D, pos, labels=lab, font_size=7.6, font_weight="bold", ax=ax,
                            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.65))
    edge_labels = {(u, v): (d["relation"][:26] + ("…" if len(d["relation"]) > 26 else ""))
                   for u, v, d in D.edges(data=True)}
    nx.draw_networkx_edge_labels(D, pos, edge_labels=edge_labels, font_size=6.4,
                                 font_color=color, rotate=False, ax=ax, label_pos=0.5,
                                 bbox=dict(boxstyle="round,pad=0.12", fc="white",
                                           ec="none", alpha=0.80))
    kind = title.split()[0].lower()
    if largest_cc:
        sub = f"largest connected component — {shown_e} of {total_raw} {kind} edges"
    elif total_raw and shown_e < total_raw:
        sub = f"top {shown_e} of {total_raw} {kind} edges (highest-degree backbone)"
    else:
        sub = f"all {shown_e} edges"
    ax.set_title(f"{title}\n{sub} — every edge labeled with its relation",
                 fontsize=16, fontweight="bold")
    ax.margins(0.06); ax.axis("off")
    fig.savefig(out_png, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"[viz] {out_png}  ({n} nodes, {shown_e} edges)")
    return out_png


def plot_overview(cat_edges, out_png, *, seed=5, max_edges=None):
    """Whole everything graph, edges colored by category; hubs labeled; no edge text."""
    H = nx.MultiDiGraph()
    for s, o, r, c in cat_edges:
        H.add_edge(s, o, category=c)
    groups = defaultdict(list)
    for nn in H.nodes():
        groups[_norm(nn)].append(nn)
    hdeg = dict(H.degree())
    canon = {k: max(vs, key=lambda n: (hdeg.get(n, 0), len(n))) for k, vs in groups.items()}
    D = nx.DiGraph()
    catmap = {}
    for u, v, d in H.edges(data=True):
        cu, cv = canon[_norm(u)], canon[_norm(v)]
        if cu == cv:
            continue
        catmap.setdefault((cu, cv), d["category"])   # first-seen category for the pair
        D.add_edge(cu, cv)
    pos = nx.spring_layout(D, seed=seed, k=2.4 / np.sqrt(D.number_of_nodes()), iterations=150)
    deg = dict(D.degree())
    fig, ax = plt.subplots(figsize=(17, 13))
    nx.draw_networkx_nodes(D, pos, node_size=[10 + 26 * deg[n] for n in D],
                           node_color="#2c3e50", alpha=0.85, linewidths=0, ax=ax)
    for c in CATS:
        es = [(u, v) for (u, v), cc in catmap.items() if cc == c]
        nx.draw_networkx_edges(D, pos, edgelist=es, ax=ax, edge_color=CATCOLOR[c],
                               width=0.9, alpha=0.6, arrows=False)
    top = [n for n, _ in sorted(deg.items(), key=lambda kv: kv[1], reverse=True)[:28]]
    nx.draw_networkx_labels(D, pos, labels={n: n for n in top}, font_size=8,
                            font_weight="bold", ax=ax)
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color=CATCOLOR[c], lw=3,
                      label=f"{c}  ({sum(1 for _,_,_,cc in cat_edges if cc==c)} edges)")
               for c in CATS]
    ax.legend(handles=handles, fontsize=11, loc="upper left", frameon=True)
    ax.set_title("The gpt-5-mini 'everything graph' — every edge colored by relation type\n"
                 f"{D.number_of_nodes()} entities, {len(cat_edges)} labeled edges",
                 fontsize=15, fontweight="bold")
    ax.axis("off")
    fig.savefig(out_png, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"[viz] {out_png}")
    return out_png


def plot_breakdown(cat_edges, mapping, out_png):
    e_counts = Counter(c for *_, c in cat_edges)
    r_counts = Counter(mapping.values())
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, counts, ttl, tot in [
        (a1, e_counts, "Edges by relation type", len(cat_edges)),
        (a2, r_counts, "Unique relation phrases by type", len(mapping))]:
        cs = [counts.get(c, 0) for c in CATS]
        bars = ax.bar(CATS, cs, color=[CATCOLOR[c] for c in CATS])
        for b, v in zip(bars, cs):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v}\n{100*v/tot:.0f}%",
                    ha="center", va="bottom", fontsize=10)
        ax.set_title(ttl, fontsize=12, fontweight="bold"); ax.margins(y=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Edge categorization of the everything graph", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png, dpi=140, bbox_inches="tight"); plt.close(fig)
    print(f"[viz] {out_png}")
    return out_png


# ----------------------------------------------------------- interactive html --
def plotly_subgraph(H, title, out_html, color, seed=3):
    try:
        import plotly.graph_objects as go
    except Exception:
        print("[html] plotly not available; skipping"); return None
    D = _collapse(_merge_norm(H))
    if D.number_of_nodes() == 0:
        return None
    pos = nx.spring_layout(D, seed=seed, k=2.0 / np.sqrt(D.number_of_nodes()), iterations=200)
    ex, ey, mx, my, mt = [], [], [], [], []
    for u, v, d in D.edges(data=True):
        x0, y0 = pos[u]; x1, y1 = pos[v]
        ex += [x0, x1, None]; ey += [y0, y1, None]
        mx.append((x0 + x1) / 2); my.append((y0 + y1) / 2)
        mt.append(f"{u} —[{d['relation']}]→ {v}")
    deg = dict(D.degree())
    nx_, ny_, nt, ns = [], [], [], []
    for n in D:
        x, y = pos[n]; nx_.append(x); ny_.append(y)
        nt.append(f"{n} (deg {deg[n]})"); ns.append(8 + 3 * deg[n])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines",
                             line=dict(color="rgba(120,120,120,0.4)", width=1), hoverinfo="none"))
    fig.add_trace(go.Scatter(x=mx, y=my, mode="markers", marker=dict(size=6, color=color, opacity=0.0),
                             hovertext=mt, hoverinfo="text", name="relations"))
    fig.add_trace(go.Scatter(x=nx_, y=ny_, mode="markers", marker=dict(size=ns, color=color,
                             line=dict(color="white", width=1)), hovertext=nt, hoverinfo="text",
                             name="entities"))
    fig.update_layout(title=title, showlegend=False, template="plotly_white",
                      xaxis=dict(visible=False), yaxis=dict(visible=False),
                      margin=dict(l=10, r=10, t=44, b=10))
    fig.write_html(str(out_html), include_plotlyjs="cdn")
    print(f"[html] {out_html}")
    return out_html


# ------------------------------------------------------- signed causal graph ---
def _signed_merged_edges(signed_edges):
    """Fold case/punct-variant nodes, keep (relation, sign) on every edge."""
    H = nx.MultiDiGraph()
    for s, o, r, sg in signed_edges:
        H.add_edge(s, o, relation=r, sign=sg)
    H = _merge_norm(H)
    return [(u, v, d.get("relation", ""), d.get("sign", "ambiguous"))
            for u, v, d in H.edges(data=True)]


def _collapse_signed(H):
    D = nx.DiGraph()
    rel, sgn = defaultdict(list), defaultdict(list)
    for u, v, d in H.edges(data=True):
        rel[(u, v)].append(d.get("relation", "")); sgn[(u, v)].append(d.get("sign", "ambiguous"))
    for uv in rel:
        c = Counter(sgn[uv]).most_common()
        s = c[0][0]
        if len(c) > 1 and c[0][1] == c[1][1] and {c[0][0], c[1][0]} == {"escalatory", "de_escalatory"}:
            s = "ambiguous"
        D.add_edge(*uv, relation=" / ".join(dict.fromkeys(rel[uv])), sign=s)
    return D


def plot_signed_causal(signed_edges, out_png, *, target_edges=52, seed=3, full=False,
                       figsize=None, dpi=150, label_min_degree=1, edge_labels=True):
    H = nx.MultiDiGraph()
    for s, o, r, sg in signed_edges:
        H.add_edge(s, o, relation=r, sign=sg)
    H = _merge_norm(H)
    D = _collapse_signed(H)
    if not full:
        D, _ = _readable_core(D, target_edges=target_edges)
    n = D.number_of_nodes()
    if n == 0:
        print("[viz] signed causal: empty"); return None
    ring = set()
    if full:
        # spread the connected core with kamada-kawai; ring the isolated pairs around it
        comps = sorted(nx.connected_components(D.to_undirected()), key=len, reverse=True)
        giant = D.subgraph(comps[0])
        cpos = nx.kamada_kawai_layout(giant)
        maxr = max((float(np.hypot(x, y)) for x, y in cpos.values()), default=1.0) or 1.0
        pos = {nn: (x / maxr, y / maxr) for nn, (x, y) in cpos.items()}
        small = comps[1:]
        for i, comp in enumerate(small):
            ang = 2 * np.pi * i / max(len(small), 1)
            cx, cy = 1.34 * np.cos(ang), 1.34 * np.sin(ang)
            sp = nx.spring_layout(D.subgraph(comp), seed=1)
            for nn, (x, y) in sp.items():
                pos[nn] = (cx + 0.055 * x, cy + 0.055 * y); ring.add(nn)
    elif n <= 70 and nx.is_weakly_connected(D):
        pos = nx.kamada_kawai_layout(D)
    else:
        pos = nx.spring_layout(D, seed=seed, k=3.6 / np.sqrt(n), iterations=450)
    deg = dict(D.degree())
    sizes = [(60 + 70 * deg[nn]) if full else (230 + 140 * deg[nn]) for nn in D]
    fig, ax = plt.subplots(figsize=figsize or (20, 14))
    nx.draw_networkx_nodes(D, pos, node_size=sizes, node_color="#34495E", alpha=0.9,
                           edgecolors="white", linewidths=0.5 if full else 1.2, ax=ax)
    for sg in SIGNS:
        es = [(u, v) for u, v, d in D.edges(data=True) if d["sign"] == sg]
        nx.draw_networkx_edges(D, pos, edgelist=es, ax=ax, edge_color=SIGNCOLOR[sg],
                               width=(1.1 if full else 1.7) if sg != "ambiguous" else (0.7 if full else 1.0),
                               alpha=(0.72 if sg != "ambiguous" else 0.35), arrows=True,
                               arrowsize=(8 if full else 13), arrowstyle="-|>",
                               connectionstyle="arc3,rad=0.08", node_size=sizes)
    labnodes = {nn: _wrap(nn, 14 if full else 15) for nn in D
                if deg[nn] >= label_min_degree or nn in ring}
    nx.draw_networkx_labels(D, pos, labels=labnodes, font_size=6.0 if full else 7.8,
                            font_weight="bold", ax=ax,
                            bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none",
                                      alpha=0.55 if full else 0.65))
    if edge_labels:
        el = {(u, v): (d["relation"][:24] + ("…" if len(d["relation"]) > 24 else ""))
              for u, v, d in D.edges(data=True)}
        for sg in SIGNS:                               # color each label by its edge sign
            e2 = {(u, v): t for (u, v), t in el.items() if D[u][v]["sign"] == sg}
            nx.draw_networkx_edge_labels(D, pos, edge_labels=e2, font_size=6.3,
                                         font_color=SIGNCOLOR[sg] if sg != "ambiguous" else "#777",
                                         rotate=False, ax=ax, label_pos=0.5,
                                         bbox=dict(boxstyle="round,pad=0.10", fc="white",
                                                   ec="none", alpha=0.82))
    from matplotlib.lines import Line2D
    counts = Counter(sg for *_, sg in signed_edges)
    handles = [Line2D([0], [0], color=SIGNCOLOR[s], lw=3,
                      label=f"{SIGNLABEL[s]}  ({counts[s]} edges)") for s in SIGNS]
    ax.legend(handles=handles, fontsize=13 if full else 11, loc="upper left", frameon=True)
    if full:
        ttl = (f"Full signed causal graph — all {len(signed_edges)} causal edges\n"
               f"{n} entities · {D.number_of_edges()} directed pairs (case-variant nodes merged) · "
               f"edge color = escalation direction")
    else:
        ttl = ("Signed causal graph — escalatory vs de-escalatory relations\n"
               f"{D.number_of_edges()}-edge backbone of the 571 causal edges — every edge labeled")
    ax.set_title(ttl, fontsize=18 if full else 16, fontweight="bold")
    ax.margins(0.04); ax.axis("off")
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight"); plt.close(fig)
    print(f"[viz] {out_png}  ({n} nodes, {D.number_of_edges()} edges)")
    return out_png


def plot_sign_breakdown(signed_edges, signs_map, out_png):
    e_counts = Counter(sg for *_, sg in signed_edges)
    r_counts = Counter(signs_map.values())
    tot_e, tot_r = len(signed_edges), len(signs_map)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, counts, ttl, tot in [(a1, e_counts, "Causal edges by direction", tot_e),
                                 (a2, r_counts, "Unique causal relations by direction", tot_r)]:
        cs = [counts.get(s, 0) for s in SIGNS]
        bars = ax.bar([SIGNLABEL[s] for s in SIGNS], cs, color=[SIGNCOLOR[s] for s in SIGNS])
        for b, v in zip(bars, cs):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v}\n{100*v/tot:.0f}%",
                    ha="center", va="bottom", fontsize=10)
        ax.set_title(ttl, fontsize=12, fontweight="bold"); ax.margins(y=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Refining the causal layer: escalatory vs de-escalatory", fontsize=14, fontweight="bold")
    fig.tight_layout(); fig.savefig(out_png, dpi=140, bbox_inches="tight"); plt.close(fig)
    print(f"[viz] {out_png}")
    return out_png


def plot_net_pressure(signed_edges, out_png, topn=9):
    """Per entity: incoming escalatory minus de-escalatory edges = net pressure received."""
    merged = _signed_merged_edges(signed_edges)
    esc_in, de_in = Counter(), Counter()
    for _, v, _, sg in merged:
        if sg == "escalatory":
            esc_in[v] += 1
        elif sg == "de_escalatory":
            de_in[v] += 1
    nodes = set(esc_in) | set(de_in)
    score = {v: esc_in[v] - de_in[v] for v in nodes}
    ranked = sorted(score.items(), key=lambda kv: kv[1])
    picked = ranked[:topn] + ranked[-topn:]
    seen, rows = set(), []
    for v, sc in picked:
        if v in seen:
            continue
        seen.add(v); rows.append((v, sc))
    rows.sort(key=lambda kv: kv[1])
    labels = [f"{v}  (+{esc_in[v]}/−{de_in[v]})" for v, _ in rows]
    vals = [sc for _, sc in rows]
    colors = [SIGNCOLOR["escalatory"] if s > 0 else SIGNCOLOR["de_escalatory"] if s < 0 else "#999"
              for s in vals]
    fig, ax = plt.subplots(figsize=(11, max(4.5, 0.42 * len(rows) + 1.2)))
    ax.barh(range(len(rows)), vals, color=colors)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(labels, fontsize=9)
    ax.axvline(0, color="k", lw=0.8)
    for i, v in enumerate(vals):
        ax.text(v + (0.1 if v >= 0 else -0.1), i, f"{v:+d}", va="center",
                ha="left" if v >= 0 else "right", fontsize=9, fontweight="bold")
    ax.set_xlabel("net escalatory pressure received  (escalatory − de-escalatory incoming edges)")
    ax.set_title("Who the news graph pushes on — net escalatory vs de-escalatory pressure per entity",
                 fontsize=13, fontweight="bold")
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out_png, dpi=140, bbox_inches="tight"); plt.close(fig)
    print(f"[viz] {out_png}")
    return out_png


def sign(src=DEFAULT_SRC, *, force=False):
    payload, G, cat_edges, mapping, stats = categorize(src)
    causal = [(s, o, r) for s, o, r, c in cat_edges if c == "causal"]
    causal_rels = [_norm(r) for _, _, r in causal]
    signs_map = classify_signs(causal_rels, force=force)
    signed_edges = [(s, o, r, signs_map.get(_norm(r), "ambiguous")) for s, o, r in causal]

    import csv
    with (OUTDIR / "causal_edges_signed.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["subject", "relation", "object", "direction"])
        for s, o, r, sg in signed_edges:
            w.writerow([s, r, o, sg])

    by = Counter(sg for *_, sg in signed_edges)
    print("\ncausal edges refined by direction:")
    for s in SIGNS:
        print(f"  {SIGNLABEL[s]:16}: {by[s]:4d} edges ({100*by[s]/len(signed_edges):4.1f}%)")

    figs = [plot_sign_breakdown(signed_edges, signs_map, FIG / "everything_graph_causal_signs.png"),
            plot_signed_causal(signed_edges, FIG / "everything_graph_causal_signed.png",
                               target_edges=52, seed=3),
            plot_signed_causal(signed_edges, FIG / "everything_graph_causal_signed_FULL.png",
                               full=True, figsize=(42, 32), dpi=150, label_min_degree=3,
                               edge_labels=False, seed=6),
            plot_net_pressure(signed_edges, FIG / "everything_graph_net_pressure.png")]
    plotly_subgraph(_signed_causal_multigraph(signed_edges),
                    "Signed causal graph — hover an edge for its relation",
                    OUTDIR / "causal_signed_interactive.html", SIGNCOLOR["escalatory"])
    print("\nfigures:")
    for f in figs:
        if f:
            print(f"  {f}")
    return figs


def _signed_causal_multigraph(signed_edges):
    H = nx.MultiDiGraph()
    for s, o, r, sg in signed_edges:
        H.add_edge(s, o, relation=r)
    return H


# ----------------------------------------------------------------------- driver -
def viz(src=DEFAULT_SRC):
    payload, G, cat_edges, mapping, stats = categorize(src)
    figs = []
    figs.append(plot_breakdown(cat_edges, mapping, FIG / "everything_graph_categories.png"))
    figs.append(plot_overview(cat_edges, FIG / "everything_graph_overview_bycat.png"))
    from collections import Counter as _C
    raw = _C(c for *_, c in cat_edges)
    Hc = _cat_multigraph(cat_edges, "causal")
    Hh = _cat_multigraph(cat_edges, "hierarchical")
    figs.append(plot_labeled_subgraph(Hc, "Causal (entailment) graph",
                                      FIG / "everything_graph_causal.png",
                                      CATCOLOR["causal"], target_edges=48, seed=3,
                                      total_raw=raw["causal"]))
    figs.append(plot_labeled_subgraph(Hh, "Hierarchical graph",
                                      FIG / "everything_graph_hierarchical.png",
                                      CATCOLOR["hierarchical"], target_edges=42, seed=4,
                                      total_raw=raw["hierarchical"], largest_cc=True, lab_wrap=12))
    plotly_subgraph(Hc, "Causal (entailment) graph — hover an edge for its relation",
                    OUTDIR / "causal_interactive.html", CATCOLOR["causal"])
    plotly_subgraph(Hh, "Hierarchical graph — hover an edge for its relation",
                    OUTDIR / "hierarchical_interactive.html", CATCOLOR["hierarchical"])
    print("\nfigures:")
    for f in figs:
        if f:
            print(f"  {f}")
    return figs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("classify", "viz", "sign", "all"):
        s = sub.add_parser(name); s.add_argument("--src", default=DEFAULT_SRC)
        if name != "viz":
            s.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.cmd == "classify":
        payload = json.loads((ROOT / a.src).read_text(encoding="utf-8"))
        G, _ = dt.build_everything_graph(payload); ents = set(G.nodes())
        rels = [_norm(t["r"]) for t in payload["triples"] if t["s"] in ents and t["o"] in ents]
        m = classify_relations(rels, force=a.force)
        print("counts:", Counter(m.values()))
    elif a.cmd == "sign":
        sign(a.src, force=a.force)
    elif a.cmd == "all":
        categorize(a.src, force=a.force); viz(a.src); sign(a.src, force=a.force)
    else:
        viz(a.src)
