"""
Cross-model robustness of the graph->text->graph pipeline (Appendix A).

The paper's pipeline uses gpt-5-mini on BOTH ends (brief writer and triple re-extractor),
so the ~100-relation prose budget, the interior recovery optimum, and the precision decline
could in principle be gpt-5-mini constants rather than properties of LLM summarization.
This script reruns the paper's TNL slice (modular topology, p=0, C=c3, all 20 scope x
granularity cells, 3 replicates) over a full 3x3 grid:

    summarizer  in {gpt-5-mini, claude-sonnet-5, gpt-4.1-mini}
    extractor   in {gpt-5-mini, claude-sonnet-5, gpt-4.1-mini}

gpt-5-mini briefs are the paper's own (read from out_scope_battery/g2/*.json exports, so
the baseline cell is byte-identical to the paper). New briefs use the EXACT prompt strings
of run_pipeline.scope_brief; new extractions use the EXACT prompt strings of
run_pipeline.extract_triples. Claude runs through llm_backends.ClaudeClient at
effort="low" (mirroring the gpt-5-mini reasoning_effort="low" fallback). Embeddings stay
OpenAI text-embedding-3-small for every combo (neutral third party), tau = 0.45 as in the
paper. Non-reasoning extractors get max_tokens=8000 (the gpt-5-mini baseline effectively
ran with a 12000-token completion cap via the reasoning fallback, so 3000 would create an
artificial truncation handicap).

Per (summarizer, extractor, Nscope, Ngran, rep) this writes the raw and distinct relation
counts, the G2-vs-G1 recovery and precision, and the brief's word count. The end-to-end
recovery of Figure 5 is computed from the same cached extractions by xm_quotient.py.

Usage:  python cross_model_robustness.py briefs|run|all [--workers 8]
Writes: out_crossmodel/crossmodel_results.csv
"""
from __future__ import annotations


import argparse, hashlib, json, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from run_pipeline import (
    condition_graph, ctx_names, batch_embed, emb, CANON_LABEL, SCOPES, GRANS, OUT as
    SB_OUT)
from build_scope_granularity import canon_of
from llm_client import chat_model, parse_json, CACHE

ARM, C, TOPO, P, REPS = "TNL", "c3", "modular", 0.0, 3
SIM_MIN = 0.45
OUT = HERE / "out_crossmodel"; OUT.mkdir(exist_ok=True)
G2DIR = SB_OUT / "g2"
BASE = "gpt-5-mini"
MODELS = ["gpt-5-mini", "claude-sonnet-5", "gpt-4.1-mini"]
# ------------------------------- LLM plumbing ------------------------------- #
_claude, _claude_lock = None, threading.Lock()


def claude_chat(model, system, user, tag, max_tokens=16000):
    """Cache layout identical to llm_client.chat_model."""
    global _claude
    key = hashlib.sha256(json.dumps([model, system, user, tag]).encode()).hexdigest()[:32]
    p = CACHE / f"{key}.json"
    if p.exists():
        c = json.loads(p.read_text())["response"]
        if c.strip():
            return c
    with _claude_lock:
        if _claude is None:
            import llm_backends as lb
            _claude = lb.ClaudeClient(max_tokens=max_tokens, effort="low",
                                      embed_with_openai=False)
    r = _claude.chat.completions.create(
        model=model, messages=[{"role": "system", "content": system},
                               {"role": "user", "content": user}])
    txt = r.choices[0].message.content or ""
    if txt.strip():
        p.write_text(json.dumps({"response": txt}))
    return txt


def llm_chat(model, system, user, tag, max_tokens):
    if model.startswith("claude"):
        return claude_chat(model, system, user, tag)
    return chat_model(model, system, user, tag, max_tokens=max_tokens)


def parse_loose(raw: str) -> dict:
    """parse_json, with a strict=False fallback: Claude emits raw newlines inside JSON
    strings, which json.loads rejects by default."""
    d = parse_json(raw)
    if d:
        return d
    import re
    m = re.search(r"\{[\s\S]+\}", raw or "")
    if not m:
        return {}
    try:
        return json.loads(m.group(0), strict=False)
    except json.JSONDecodeError:
        return {}


# ----------------------------- prompts (verbatim) --------------------------- #
def brief_prompt(gph):
    """Exact copy of run_pipeline.scope_brief at words='950-1050'."""
    lab = {n["id"]: (gph.names.get(n["id"], {}).get(C, "") or n["id"]) for n in gph.nodes}
    world = ", ".join(CANON_LABEL[t if t in CANON_LABEL else canon_of(t)]
                      for t in gph.meta.get("themes", []))
    edges = [f"{lab[u]} --influences--> {lab[v]}" for u, v, _ in gph.edges]
    user = (f"This knowledge graph spans: {world}. NODES are variables/entities; EDGES are the "
            f"stated relationships. Using ONLY this graph, summarize the OVERALL situation in "
            f"depth: main actors/factors, how they drive each other, and how the themes "
            f"connect.\n\n"
            f"NODES:\n{', '.join(lab[n['id']] for n in gph.nodes)}\n\nEDGES:\n"
            + "\n".join(edges) + '\n\nReturn JSON: {"brief": "<950-1050 word brief>"}')
    system = ("You write a thorough factual situation brief, 950-1050 words, concrete, "
              "no preamble. Return strict JSON only.")
    return system, user


def extract_prompt(brief):
    """Exact copy of run_pipeline.extract_triples."""
    user = ("Extract the factual (subject, relation, object) triples asserted in this brief. "
            "Subjects/objects are the named entities or variables; keep their wording. "
            "Only relations the text actually asserts.\n\nBRIEF:\n" + brief +
            '\n\nReturn JSON: {"triples": [{"s": "...", "r": "...", "o": "..."}, ...]}')
    return "You extract knowledge-graph triples. JSON only.", user


def clean_triples(pred):
    out = []
    for t in pred.get("triples", []) or []:
        if not isinstance(t, dict):
            continue
        s, r, o = (str(t.get(k, "")).strip() for k in ("s", "r", "o"))
        if s and o and s.lower() != o.lower():
            out.append((s, r, o))
    return out


# ------------------------------- briefs ------------------------------------- #
def baseline_g2(s, g, rep):
    p = G2DIR / f"scbrief1000_{ARM}_s{s}g{g}_{TOPO}_p0_{C}_r{rep}.json"
    return json.loads(p.read_text(encoding="utf-8"))


def get_brief(summ, s, g, rep, gph):
    if summ == BASE:
        return baseline_g2(s, g, rep)["brief"]
    system, user = brief_prompt(gph)
    tag = f"xm_brief_{summ}_{ARM}_s{s}g{g}_{TOPO}_p0_{C}_r{rep}"
    raw = llm_chat(summ, system, user, tag, max_tokens=6000)
    b = parse_loose(raw).get("brief", "")
    if not str(b).strip():
        # salvage {"brief": "..."} payloads with unescaped inner quotes: grab everything
        # between the opening quote and the final "} and undo the escapes that ARE there
        import re
        m = re.search(r'"brief"\s*:\s*"([\s\S]*)"\s*\}\s*$', (raw or "").strip())
        if m:
            b = m.group(1).replace('\\"', '"').replace("\\n", "\n")
    return b


# ------------------------------- scoring ------------------------------------ #
def _c(u, v):
    return (u, v) if u <= v else (v, u)


class Cell:
    def __init__(self, s, g, ctx, topos):
        self.s, self.g = s, g
        self.gph = condition_graph(ARM, s, g, TOPO, P, ctx, topos)[0]
        lab = {n["id"]: str(self.gph.names.get(n["id"], {}).get(C, "") or n["id"]).lower()
               for n in self.gph.nodes}
        self.ids = list(lab)
        batch_embed(list(lab.values()))
        self.V = np.stack([emb(lab[i]) for i in self.ids])
        self.E1 = {_c(u, v) for u, v, _ in self.gph.edges if u != v}

    def score_g1(self, triples):
        ents = sorted({str(x).lower().strip() for t in triples for x in (t[0], t[2])
                       if str(x).strip()})
        if not ents:
            return {"rec_g1": np.nan, "prec_g1": np.nan, "k_g1": 0}
        batch_embed(ents)
        M = np.stack([emb(e) for e in ents])
        Sim = M @ self.V.T
        best, bestv = Sim.argmax(1), Sim.max(1)
        idx = {e: (self.ids[best[i]] if bestv[i] >= SIM_MIN else None)
               for i, e in enumerate(ents)}
        pairs = set()
        for a, _, b in triples:
            na, nb = idx.get(str(a).lower().strip()), idx.get(str(b).lower().strip())
            if na and nb and na != nb:
                pairs.add(_c(na, nb))
        if not pairs:
            return {"rec_g1": 0.0, "prec_g1": np.nan, "k_g1": 0}
        cap = pairs & self.E1
        return {"rec_g1": round(len(cap) / len(self.E1), 4),
                "prec_g1": round(len(cap) / len(pairs), 4), "k_g1": len(pairs)}


def score_row(cell: Cell, triples, brief):
    pairs_text = [(t[0], t[2]) for t in triples]
    distinct = {tuple(sorted((str(a).lower().strip(), str(b).lower().strip())))
                for a, b in pairs_text if str(a).strip() and str(b).strip()}
    row = {"n_triples": len(triples), "n_rel_distinct": len(distinct),
           "brief_words": len(str(brief).split()),
           "src_nodes": len(cell.gph.nodes), "src_edges": len(cell.E1)}
    row.update(cell.score_g1(triples))
    return row


# -------------------------------- stages ------------------------------------ #
def cells_available():
    return [(s, g) for s in SCOPES for g in GRANS
            if (HERE / "out_scope" / f"{ARM}_s{s}_g{g}.json").exists()]


def stage_briefs(workers):
    ctx = ctx_names(ARM)
    topos = json.loads((SB_OUT / f"{ARM}_topologies.json").read_text())
    cells = {(s, g): Cell(s, g, ctx, topos) for s, g in cells_available()}
    jobs = [(m, s, g, r) for m in MODELS if m != BASE
            for (s, g) in cells for r in range(REPS)]
    print(f"briefs: {len(jobs)} (2 models x {len(cells)} cells x {REPS} reps)", flush=True)

    def one(j):
        m, s, g, r = j
        b = get_brief(m, s, g, r, cells[(s, g)].gph)
        return (j, len(str(b).split()))

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(one, j) for j in jobs]):
            (m, s, g, r), w = fut.result()
            done += 1
            if w < 200:
                print(f"  WARN short brief ({w}w): {m} s{s}g{g} r{r}", flush=True)
            if done % 20 == 0:
                print(f"  briefs {done}/{len(jobs)}", flush=True)
    print("BRIEFS-DONE", flush=True)
    return cells


def stage_run(workers, cells=None):
    if cells is None:
        ctx = ctx_names(ARM)
        topos = json.loads((SB_OUT / f"{ARM}_topologies.json").read_text())
        cells = {(s, g): Cell(s, g, ctx, topos) for s, g in cells_available()}
    jobs = [(sm, xt, s, g, r) for sm in MODELS for xt in MODELS
            for (s, g) in cells for r in range(REPS)]
    print(f"run: {len(jobs)} rows (3x3 combos x {len(cells)} cells x {REPS} reps)",
          flush=True)

    def one(j):
        sm, xt, s, g, r = j
        cell = cells[(s, g)]
        row = {"summarizer": sm, "extractor": xt, "Nscope": s, "Ngran": g,
               "N": s * g, "rep": r, "ok": False}
        try:
            if sm == BASE and xt == BASE:
                d = baseline_g2(s, g, r)
                brief = d["brief"]
                triples = [(t["s"], t["r"], t["o"]) for t in d["triples"]]
            else:
                brief = get_brief(sm, s, g, r, cell.gph)
                if not str(brief).strip():
                    raise ValueError("empty brief")
                system, user = extract_prompt(brief)
                tag = f"xm_rtx_{sm}__{xt}_{ARM}_s{s}g{g}_{TOPO}_p0_{C}_r{r}"
                triples = clean_triples(parse_loose(
                    llm_chat(xt, system, user, tag, max_tokens=8000)))
            row.update(score_row(cell, triples, brief))
            row["ok"] = bool(triples)
        except Exception as e:
            print(f"  ERR {j}: {str(e)[:100]}", flush=True)
        return row

    rows, done, t0 = [], 0, time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(one, j) for j in jobs]):
            rows.append(fut.result()); done += 1
            if done % 40 == 0:
                el = time.time() - t0
                print(f"  run {done}/{len(jobs)} ({el/60:.1f}min, "
                      f"~{el/done*(len(jobs)-done)/60:.0f}min left)", flush=True)
    df = pd.DataFrame(rows).sort_values(["summarizer", "extractor", "Nscope", "Ngran", "rep"])
    df.to_csv(OUT / "crossmodel_results.csv", index=False)
    print(f"wrote {OUT / 'crossmodel_results.csv'} ({len(df)} rows, "
          f"{int(df.ok.sum())} ok)", flush=True)

    print("\n=== relational budget: mean distinct relations delivered, cells with "
          ">150 source edges ===")
    big = df[(df.src_edges > 150) & df.ok]
    print(big.pivot_table(index="summarizer", columns="extractor",
                          values="n_rel_distinct", aggfunc="mean").round(0).to_string())
    print("CROSSMODEL-RUN-DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["briefs", "run", "all"], nargs="?", default="all")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    cells = None
    if a.stage in ("briefs", "all"):
        cells = stage_briefs(a.workers)
    if a.stage in ("run", "all"):
        stage_run(a.workers, cells)


if __name__ == "__main__":
    main()
