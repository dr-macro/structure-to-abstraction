"""
everything_graph_stability.py — how deterministic is the T2 "everything graph"?

The "everything graph" (dynamics_tests.extract_entities_triples -> build_everything_graph,
Test 2 of core_of_cores_dynamics.ipynb) extracts every named entity and every
(subject, relation, object) triple from a FIXED set of ~500 Hormuz headlines with an LLM,
then builds a directed multigraph over entities. build_everything_graph is fully
deterministic; the ONLY source of run-to-run variation is the LLM extraction.

Note: vester_core.llm_json does NOT forward `temperature` to the API, and gpt-5-mini is a
reasoning model — so `temperature=0.0` in the extractor is a no-op and each rerun is an
INDEPENDENT sample. This script regenerates the graph N times on the identical headlines,
same model, and measures agreement:

  * graph-size stability      (entities, triples, avg degree, components per run)
  * entity-set agreement      (raw + normalized pairwise Jaccard, 3-way core, persistence)
  * edge / triple agreement   (directed entity-pair edges, undirected, full (s,r,o))
  * hub stability             (top-K degree overlap, Spearman rank corr of degrees)
  * consensus graph           (elements present in >=2 / ==all runs)

CLI:
  python everything_graph_stability.py run    [--reps 3] [--model gpt-5-mini] [--force]
  python everything_graph_stability.py report [--reps 3]           # metrics + figures only
"""
from __future__ import annotations


import re
import sys
from pathlib import Path

try:                                     # Windows consoles default to cp1252; keep ρ etc. printable
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import vester_core as vc


# --------------------------------------------------------------- extraction ----
def _chat_json(client, model, prompt, *, system=None, temperature=None, seed=None):
    """Like vester_core.llm_json but ACTUALLY forwards temperature/seed to the API.
    Reasoning models (gpt-5*) reject temperature != 1 with a 400 — we drop it and retry
    (so seed still applies). Same JSON fence/repair parse as vc.llm_json."""
    import json as _json
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    kw = {}
    if temperature is not None:
        kw["temperature"] = temperature
    if seed is not None:
        kw["seed"] = seed

    def _go():
        try:
            return client.chat.completions.create(
                model=model, messages=msgs,
                response_format={"type": "json_object"}, **kw)
        except Exception as e:
            if "temperature" in kw and "temperature" in str(e):   # reasoning model: unsupported
                kw.pop("temperature")
                return client.chat.completions.create(
                    model=model, messages=msgs,
                    response_format={"type": "json_object"}, **kw)
            raise

    resp = vc._call_with_retry(_go, label=f"chat ({model})")
    raw = (resp.choices[0].message.content or "").strip()
    m = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", raw)
    if m:
        raw = m.group(1)
    try:
        return _json.loads(raw)
    except _json.JSONDecodeError:
        m = re.search(r"\{[\s\S]+\}", raw)
        cand = m.group(0) if m else raw
        try:
            return _json.loads(cand)
        except _json.JSONDecodeError:
            from json_repair import repair_json
            return repair_json(cand, return_objects=True)
