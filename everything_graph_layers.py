"""
everything_graph_layers.py — the OTHER graph layers extractable from the everything graph,
each grounding a different facet of a future bottom-up Vester core:

  hier      hierarchical (mereological subtype)  -> variable membership / aggregation
  samas     equivalence / same-as                -> node canonicalization before aggregation
  cooc      co-occurrence (undirected, headline) -> subsystem blocks + UNMODELED couplings
  temporal  temporal precedence (headline dates) -> lag-based directed influence
  bipartite actor -> asset                       -> variable typing + the asset-impact layer

Source: the canonical gpt-5-mini everything graph (dynamics_out/t2_triples.json) + its edge
categories (relation_categories.json) and causal signs (relation_signs.json). LLM stages
(hier subtype, same-as verdicts, node typing) run gpt-4o-mini temp=0 seed=7 and are cached
under dynamics_out/layers/ — everything re-runs offline after the first pass.

CLI:
  python everything_graph_layers.py hier|samas|cooc|temporal|bipartite|all [--force]
"""
from __future__ import annotations


import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
# ============================================================== B. SAME-AS =====
SAMAS_SYS = (
    "You judge whether two short entity names from world-news triples refer to the SAME "
    "real-world referent, for merging nodes in a knowledge graph.\n"
    "SAME: spelling/case variants, abbreviations & acronyms (US = United States), "
    "aliases (Tehran-as-government = Iran's government NO — see below; but 'Persian Gulf'="
    "'the Gulf' yes), a commodity and its benchmark grade (oil = Brent crude).\n"
    "DIFFERENT: part vs whole (IRGC vs Iran), leader vs country (Trump vs United States), "
    "capital-as-city vs country (Tehran vs Iran), an entity vs its PRICE or derived metric "
    "(oil vs oil prices), a specific event vs a class of events (Houthi attack on Mocha vs "
    "Houthi attacks), plural class vs instance, two related-but-distinct organizations.\n"
    "When in doubt answer different."
)
