"""The in-memory graph every experiment script passes around.
"""
from __future__ import annotations


from dataclasses import dataclass, field


# --------------------------------------------------------------------------- #
@dataclass
class Graph:
    nodes: list           # [{"id": str, "theme": str}]
    edges: list           # [(u, v, w)]
    names: dict           # id -> {"c1": str, "c2": str, "c3": str}
    meta: dict = field(default_factory=dict)

    def copy(self) -> "Graph":
        return Graph(nodes=[dict(n) for n in self.nodes],
                     edges=list(self.edges),
                     names={k: dict(v) for k, v in self.names.items()},
                     meta=dict(self.meta))

    def degree(self) -> dict:
        d = {n["id"]: 0 for n in self.nodes}
        for u, v, _ in self.edges:
            if u in d: d[u] += 1
            if v in d: d[v] += 1
        return d

    def theme_of(self) -> dict:
        return {n["id"]: n["theme"] for n in self.nodes}
