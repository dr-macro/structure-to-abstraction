"""
Context ladder for triples-NL. Unlike NL/HQ (LLM-compressed concept titles), a triples-NL
node IS a named entity, so the ladder is deterministic: C1/C2/C3 = first 1/2/3 words of the
entity name (C0 = id only, handled by the battery). Keyed theme::cidx, mirroring context_512.
"""

import json, re
from pathlib import Path

OUT = Path(__file__).resolve().parent / "out_triplesnl"
g = json.loads((OUT / "triples_nl_modular.json").read_text(encoding="utf-8"))
ctx = {}
for n in g["nodes"]:
    name = re.sub(r"\s+", " ", str(n["name"]).strip())
    w = name.split()
    ctx[f'{n["theme"]}::{n["cidx"]}'] = {
        "name": name, "theme": n["theme"],
        "c1": (" ".join(w[:1]) or name).lower(),
        "c2": (" ".join(w[:2]) or name).lower(),
        "c3": (" ".join(w[:3]) or name).lower(),   # entity names rarely exceed 3 words
    }
(OUT / "context_triplesnl.json").write_text(json.dumps(ctx, indent=1), encoding="utf-8")
print(f"wrote context_triplesnl.json ({len(ctx)} nodes)")
ex = [k for k in ctx if k.endswith("::0")]
for k in ex:
    print(f"   {k} -> C1:{ctx[k]['c1']!r} C3:{ctx[k]['c3']!r}")
