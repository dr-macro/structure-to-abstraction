"""
C0-C3 context compression for the HQ (direct-generation) reservoirs, per N.

Unlike the NL build (one nested 512 graph), the HQ graphs are INDEPENDENT per N, so
we compress each N separately. Keyed by theme::cidx where cidx = P=AS*PS rank within
theme (same rule the battery uses to pick/rank nodes). Provenance [tag]s stripped.
Curator gpt-4o-mini rewrites each node name to exactly 1/2/3 words.

Output: out_resgen/context_hq_N{N}.json = { "<theme>::<cidx>": {name,c1,c2,c3,theme}, ... }
"""
from __future__ import annotations


import json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

from dotenv import load_dotenv

load_dotenv(REPO / ".env")

import vester_core as vc

OUT = HERE / "out_resgen"
RES = OUT / "reservoir"
CTX = HERE / "ctx_cache"; CTX.mkdir(exist_ok=True)
SIZES = [16, 32, 64, 128, 256]
MODEL = "gpt-4o-mini"
WORDS = [1, 2, 3]
SYS = ("You compress node titles in a FIXED knowledge graph. The structure and the "
       "meaning of every node are fixed: do not merge, split, drop, or reinterpret any "
       "node. Rewrite each title to an exact word count while preserving its specific "
       "meaning and keeping it distinct from the others.")


def strip_tag(name: str) -> str:
    return re.sub(r"^\s*\[[^\]]*\]\s*", "", str(name)).strip()


def rank_by_theme(nodes):
    """theme -> [node dicts] sorted by P=AS*PS desc (id tiebreak). cidx = position."""
    by = {}
    for nd in nodes:
        by.setdefault(nd["theme"], []).append(nd)
    for th in by:
        by[th].sort(key=lambda nd: (-(int(nd["AS"]) * int(nd["PS"])), nd["id"]))
    return by


def prompt(names: dict[str, str], k: int) -> str:
    block = "\n".join(f"{cid}: {t}" for cid, t in names.items())
    return f"""Rewrite EACH node's title as a label of EXACTLY {k} word{'s' if k>1 else ''} that
preserves its specific meaning, stays distinct from every other label here, and uses
the most information-bearing word(s).

NODES (id: full title):
{block}

Return strict JSON: {{"labels": {{"<id>": "<exactly {k} word label>", ...}}}} — every id present."""


def fix_wc(label: str, k: int) -> str:
    w = re.sub(r"[^\w\s-]", "", str(label)).split()
    return " ".join(w[:k]) if w else "node"


def main():
    for N in SIZES:
        g = json.loads((RES / f"graph_N{N}.json").read_text())
        by = rank_by_theme(g["nodes"])
        result = {}
        for theme, nds in by.items():
            names = {f"c{i:03d}": strip_tag(nd["name"]) for i, nd in enumerate(nds)}
            per = {cid: {"name": names[cid], "theme": theme} for cid in names}
            for k in WORDS:
                cache = CTX / f"hq_N{N}_{theme}_c{k}.json"
                if cache.exists():
                    labels = json.loads(cache.read_text())
                else:
                    print(f"  N={N} {theme} C{k}: compressing {len(names)} titles...", flush=True)
                    resp = vc.llm_json(vc._make_client(), MODEL, prompt(names, k), system=SYS, temperature=0.1)
                    raw = resp.get("labels", resp) or {}
                    labels = {cid: fix_wc(raw.get(cid, names[cid]), k) for cid in names}
                    cache.write_text(json.dumps(labels), encoding="utf-8")
                for cid in names:
                    per[cid][f"c{k}"] = labels[cid]
            for i, cid in enumerate(names):
                result[f"{theme}::{i}"] = per[cid]
        (OUT / f"context_hq_N{N}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(f"saved context_hq_N{N}.json ({len(result)} nodes)", flush=True)
        k0 = f"{g['nodes'][0]['theme']}::0"
        r = result[k0]
        print(f"   e.g. [{r['theme']}] {r['name'][:44]!r}  C1:{r['c1']!r} C2:{r['c2']!r} C3:{r['c3']!r}")


if __name__ == "__main__":
    main()
