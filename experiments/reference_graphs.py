"""
The two reference graphs G0 that every candidate graph is scored against.

  spine  entity level: 977 nodes / 1,095 undirected edges, corroborated over 1,097
         headlines and 3 independent extractions (built by ../spine_multitheme.py)
  nl512  concept level: the 512-node Vester reservoir, 4,554 undirected edges
         (built by build_512_*.py)

TNL is scored against `spine`; NL (ACG) and HQ (DCG) against `nl512`.
"""
from __future__ import annotations


import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from run_pipeline import batch_embed, emb

SPINE = ROOT / "dynamics_out" / "spine4theme" / "spine.json"


def _c(u, v):
    return (u, v) if u <= v else (v, u)


class Spine:
    def __init__(self, tier="spine"):
        d = json.loads(SPINE.read_text(encoding="utf-8"))
        nodes = {n["node"]: n for n in d["nodes"]}
        self.edges = [e for e in d["edges"] if e.get("tier") == tier]
        used = {e["subject"] for e in self.edges} | {e["object"] for e in self.edges}
        self.ids = sorted(used)
        self.display = {i: str(nodes[i].get("display", i)) for i in self.ids}
        self.theme = {i: str(nodes[i].get("theme_class", "none")) for i in self.ids}
        self.eset = {_c(e["subject"], e["object"]) for e in self.edges}
        labs = [self.display[i].lower() for i in self.ids]
        batch_embed(labs)
        self.V = np.stack([emb(l) for l in labs])
        print(f"spine[{tier}]: {len(self.ids)} nodes, {len(self.eset)} edges", flush=True)


class NL512:
    def __init__(self):
        g = json.loads((HERE / "out_v4" / "graph512_modular.json").read_text(encoding="utf-8"))
        nb = {n["id"]: n for n in g["nodes"]}
        self.ids = sorted(nb)
        self.display = {i: str(nb[i].get("name", i)) for i in self.ids}
        self.eset = {_c(e["u"], e["v"]) for e in g["edges"]
                     if e["u"] != e["v"] and e["u"] in nb and e["v"] in nb}
        labs = [self.display[i].lower() for i in self.ids]
        batch_embed(labs)
        self.V = np.stack([emb(l) for l in labs])
        print(f"nl512: {len(self.ids)} nodes, {len(self.eset)} edges", flush=True)


TARGETS = {"spine": Spine, "nl512": NL512}
