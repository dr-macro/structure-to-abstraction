"""
Stage 1 of the N=512 build: assemble four connected 128-concept theme reservoirs.

Each theme pools the Vester variables from all its source cores, embeds the
variable titles, agglomerative-clusters to 128 concepts, and unions the source
cores' *directed* causal edges onto those concepts -> one CoreOntology sub-core
per theme (connected; a light centroid-similarity stitch closes any stragglers).

Themes: hormuz_energy, russia_ukraine, us_china_tech, currency_monetary
(Taiwan swapped out for currency/monetary: too few Taiwan cores to reach 128.)

Output: out_v4/reservoir/<theme>_core_512.json  (loadable via CoreOntology.load)
        out_v4/reservoir/manifest.json
        out_v4/figs/reservoir_<theme>.png
"""
from __future__ import annotations


import glob, os, re, json, sys
from pathlib import Path
import numpy as np, pandas as pd, networkx as nx
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

import vester_core as vc
from openai import OpenAI

OUT = HERE / "out_v4"
RES = OUT / "reservoir"
RES.mkdir(parents=True, exist_ok=True)
(OUT / "figs").mkdir(parents=True, exist_ok=True)
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
K = 128  # concepts per theme


# ---- theme assignment (priority-ordered substring matcher) -------------------
def theme_of(cid: str):
    c = cid.lower()
    if any(k in c for k in ["currency", "monetary", "_fx", "fx_", "financial_tension", "financial_stress"]):
        return "currency_monetary"
    if any(k in c for k in ["russia", "ukraine", "rus_ukr", "nato", "kyiv", "moscow", "donbas", "baltic"]):
        return "russia_ukraine"
    if any(k in c for k in ["us_china", "china", "tech_trade", "export_control", "tariff",
                             "trade_prot", "trade_war", "semiconduct", "chip"]):
        return "us_china_tech"
    if any(k in c for k in ["hormuz", "iran", "opec", "maritime", "chokepoi", "strait_of",
                            "oil", "energy", "gulf"]):
        return "hormuz_energy"
    return None


THEMES = ["hormuz_energy", "russia_ukraine", "us_china_tech", "currency_monetary"]


def latest_cores():
    byid = {}
    for f in glob.glob(str(ROOT / "kg" / "*_core_*.json")):
        m = re.match(r"(.+)_core_(\d{4}-\d{2}-\d{2})\.json", os.path.basename(f))
        if m and (m.group(1) not in byid or m.group(2) > byid[m.group(1)][1]):
            byid[m.group(1)] = (f, m.group(2))
    return byid


def build_theme_core(theme: str, cids: list[str], byid: dict):
    """Pool -> embed -> cluster to K concepts -> union directed edges -> CoreOntology."""
    members = []          # (src_cid, local_id, name)
    core_objs = {}
    for cid in cids:
        core = vc.CoreOntology.load(byid[cid][0]); core_objs[cid] = core
        for v in core.variables:
            members.append((cid, v["id"], v.get("name") or v["id"]))
    names = [m[2] for m in members]
    emb = np.array([d.embedding for d in
                    client.embeddings.create(model="text-embedding-3-small", input=names).data])
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
    k = min(K, len(members))
    lab = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average").fit_predict(emb)
    cent = np.array([emb[lab == c].mean(0) for c in range(k)])
    cent = cent / (np.linalg.norm(cent, axis=1, keepdims=True) + 1e-9)
    # representative name = member closest to its cluster centroid
    rep = {}
    for c in range(k):
        idx = np.where(lab == c)[0]
        rep[c] = names[idx[np.argmax(emb[idx] @ cent[c])]]
    mem_cluster = {(members[i][0], members[i][1]): int(lab[i]) for i in range(len(members))}
    span = {c: len(set(members[i][0] for i in np.where(lab == c)[0])) for c in range(k)}

    # union directed causal edges onto concepts (max strength)
    M = np.zeros((k, k))
    for cid in cids:
        core = core_objs[cid]; Mc = np.asarray(core.M, float); vids = core.var_ids
        for i in range(len(vids)):
            for j in range(len(vids)):
                s = Mc[i, j]
                if i == j or s <= 0:
                    continue
                a = mem_cluster[(cid, vids[i])]; b = mem_cluster[(cid, vids[j])]
                if a != b:
                    M[a, b] = max(M[a, b], s)
    # order concepts by systemic prominence P=AS*PS (descending) so top-k prefixes are top-P
    AS0, PS0 = M.sum(1), M.sum(0)
    order = np.argsort(-(AS0 * PS0))
    M = M[np.ix_(order, order)]
    ids = [f"c{p:03d}" for p in range(k)]
    nm = [rep[int(order[p])] for p in range(k)]
    span = {p: span[int(order[p])] for p in range(k)}

    # guarantee one weakly-connected component (semantic stitch on undirected view)
    Gu = nx.Graph()
    Gu.add_nodes_from(range(k))
    Gu.add_edges_from([(a, b) for a in range(k) for b in range(k) if a != b and M[a, b] >= 2])
    cent_o = cent[order]
    sim = cent_o @ cent_o.T
    np.fill_diagonal(sim, -1)
    stitches = 0
    while nx.number_connected_components(Gu) > 1:
        comps = sorted(nx.connected_components(Gu), key=len, reverse=True)
        giant = comps[0]; outs = [n for c in comps[1:] for n in c]
        best = max(((o, max(giant, key=lambda g: sim[o, g])) for o in outs),
                   key=lambda ab: sim[ab[0], ab[1]])
        o, g = best
        M[o, g] = max(M[o, g], 2); M[g, o] = max(M[g, o], 2)  # symmetric weak bridge
        Gu.add_edge(o, g); stitches += 1

    var_names = {ids[i]: nm[i] for i in range(k)}
    variables = [{"id": ids[i], "name": nm[i], "concept_span": span[i]} for i in range(k)]
    AS, PS, med_AS, med_PS, roles = vc._roles(M, ids, var_names)
    G = nx.DiGraph()
    for i in range(k):
        G.add_node(ids[i], name=nm[i], kind="variable", AS=int(AS[i]), PS=int(PS[i]))
    for a in range(k):
        for b in range(k):
            if a != b and M[a, b] >= 2:
                G.add_edge(ids[a], ids[b], strength=int(M[a, b]), sign="?", edge_kind="intra_causal")
    core = vc.CoreOntology(
        label=theme, as_of=None, model="align_union",
        system_description={"narrative_title": theme, "n_members": len(members),
                            "n_source_cores": len(cids), "stitches": stitches},
        variables=variables, var_ids=ids, var_names=var_names,
        crit_matrix=pd.DataFrame(index=ids), M=M,
        impact_df=pd.DataFrame(M, index=ids, columns=ids),
        AS=AS, PS=PS, med_AS=med_AS, med_PS=med_PS, roles=roles, graph=G,
        catalysts=[], catalysts_df=pd.DataFrame())
    return core, {"members": len(members), "concepts": k, "edges": int((M >= 2).sum()),
                  "components": nx.number_connected_components(G.to_undirected()),
                  "stitches": stitches, "span_gt1": int(sum(1 for c in span if span[c] > 1))}


def main():
    byid = latest_cores()
    assign = {}
    for cid in byid:
        t = theme_of(cid)
        if t:
            assign.setdefault(t, []).append(cid)
    manifest = {}
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    for ax, theme in zip(axes.ravel(), THEMES):
        cids = sorted(assign.get(theme, []))
        print(f"\n=== {theme}: {len(cids)} source cores ===")
        print("   " + ", ".join(cids))
        core, stats = build_theme_core(theme, cids, byid)
        path = RES / f"{theme}_core_512.json"
        path.write_text(json.dumps(core.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        manifest[theme] = {"cores": cids, "path": path.name, **stats}
        print(f"   -> {stats}")
        # viz
        Gd = core.graph; Gu = Gd.to_undirected()
        pos = nx.spring_layout(Gu, k=.4, iterations=120, seed=3)
        deg = dict(Gu.degree())
        sp = {v["id"]: v["concept_span"] for v in core.variables}
        nx.draw_networkx_edges(Gu, pos, ax=ax, edge_color="#c8c8c8", width=.5, alpha=.4)
        sc = ax.scatter([pos[n][0] for n in Gu], [pos[n][1] for n in Gu],
                        c=[sp[n] for n in Gu], cmap="YlOrRd", vmin=1,
                        s=[40 + 22 * deg[n] for n in Gu], edgecolors="black", linewidths=.3, zorder=3)
        for n in sorted(Gu, key=lambda x: -deg[x])[:10]:
            ax.text(pos[n][0], pos[n][1] + .02, core.var_names[n][:20], fontsize=6, ha="center")
        ax.set_title(f"{theme}: {stats['concepts']} concepts, {stats['edges']} edges, "
                     f"{stats['components']} comp ({stats['stitches']} stitched)", fontsize=11)
        ax.axis("off")
    (RES / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    fig.suptitle("N=512 build — four align-and-union theme reservoirs (colour = #source cores a concept spans)", y=1.0, fontsize=14)
    fig.tight_layout(); fig.savefig(OUT / "figs/reservoirs_512.png", dpi=130, bbox_inches="tight")
    print("\nsaved reservoir cores + reservoirs_512.png")


if __name__ == "__main__":
    main()
