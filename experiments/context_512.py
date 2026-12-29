"""
C0-C3 context compression for the 512-concept graph.

Keyed by (theme, concept-index) so it is independent of the modular merge's node
namespacing and can run in parallel with the RowFill build. Curator gpt-4o-mini
rewrites each concept title to an exact word count (1/2/3), preserving meaning and
keeping labels distinct within a theme. C0 = no label (structure only).

Output: out_v4/context_512.json  = { "<theme>::<cidx>": {name,c1,c2,c3}, ... }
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

OUT = HERE / "out_v4"
RES = OUT / "reservoir"
CTX = HERE / "ctx_cache"; CTX.mkdir(exist_ok=True)
THEMES = ["hormuz_energy", "russia_ukraine", "us_china_tech", "currency_monetary"]
MODEL = "gpt-4o-mini"
WORDS = [1, 2, 3]
SYS = ("You compress node titles in a FIXED knowledge graph. The structure and the "
       "meaning of every node are fixed: do not merge, split, drop, or reinterpret any "
       "node. Rewrite each title to an exact word count while preserving its specific "
       "meaning and keeping it distinct from the others.")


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
    result = {}
    for theme in THEMES:
        core = json.loads((RES / f"{theme}_core_512.json").read_text())
        names = {f"c{i:03d}": core["var_names"][vid] for i, vid in enumerate(core["var_ids"])}
        per = {cid: {"name": names[cid], "theme": theme} for cid in names}
        for k in WORDS:
            cache = CTX / f"c512_{theme}_c{k}.json"
            if cache.exists():
                labels = json.loads(cache.read_text())
            else:
                print(f"  {theme} C{k}: compressing {len(names)} titles...", flush=True)
                resp = vc.llm_json(vc._make_client(), MODEL, prompt(names, k), system=SYS, temperature=0.1)
                raw = resp.get("labels", resp) or {}
                labels = {cid: fix_wc(raw.get(cid, names[cid]), k) for cid in names}
                cache.write_text(json.dumps(labels), encoding="utf-8")
            for cid in names:
                per[cid][f"c{k}"] = labels[cid]
        for i, cid in enumerate(names):
            result[f"{theme}::{i}"] = per[cid]
    (OUT / "context_512.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"\nsaved context_512.json ({len(result)} concepts)")
    for key in ["hormuz_energy::0", "russia_ukraine::0", "us_china_tech::0", "currency_monetary::0"]:
        r = result[key]
        print(f"  [{r['theme']:18s}] {r['name'][:44]}\n      C1:{r['c1']!r}  C2:{r['c2']!r}  C3:{r['c3']!r}")


if __name__ == "__main__":
    main()
