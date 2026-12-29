"""Export the numbers behind the paper's figures and Table 1 to figdata/*.csv.

  peaks_{TNL,NL,HQ}.csv         Figures 1b, 4   end-to-end recovery by graph size
  coverage_G{1,2}_TNL.csv       Figure 2a, 2b   coverage before / after the round trip
  bands_TNL.csv                 Figure 2c       the decomposition of Eq. (2)
  budget_by_edges.csv           Figure 3a       relations recovered vs source edges
  brief_length_by_size.csv      Figure 3b, 3c   the four brief lengths
  judge_classes.csv             Table 1

Three-word labels (c3), modular wiring, 1000-word briefs, 3 replicates averaged.
"""

from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figdata"
OUT.mkdir(parents=True, exist_ok=True)
ARMS = [("TNL", "spine"), ("NL", "nl512"), ("HQ", "nl512")]
LBL = {1: "1 theme", 2: "2 themes", 3: "3 themes", 4: "4 themes"}
NIDX = [4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]
written = []


def w(df, name, figs, note):
    df.to_csv(OUT / name, index=False)
    written.append((name, figs, note, len(df)))


def load(target, stage):
    d = pd.read_csv(HERE / "out_spine" / f"quotient_coverage_{target}_{stage}.csv")
    d = d[(d.C == "c3") & (d.topology == "modular")].copy()
    d["N"] = d.Nscope * d.Ngran
    return d


def wide(d, val):
    p = d.pivot_table(index="N", columns="Nscope", values=val).reindex(NIDX)
    p.columns = [LBL[c] for c in p.columns]
    return p.reset_index().rename(columns={"N": "graph_size_nodes"})


sv = pd.read_csv(HERE / "out_spine" / "g2_vs_g1.csv")
sv = sv[(sv.C == "c3") & (sv.topology == "modular")].copy()
sv["N"] = sv.Nscope * sv.Ngran
# ---- Fig 1b / 4 : the peaks ----------------------------------------------------
for arm, target in ARMS:
    d = load(target, "g2"); d = d[d.arm == arm]
    refe = int(d.ref_edges.iloc[0])
    w(wide(d, "cov_abs"), f"peaks_{arm}.csv", "Fig 1b, 4a" if arm == "TNL" else "Fig 4",
      f"G2->G0 corpus recovered end to end, as a share of the {refe} edges of "
      f"{'the entity corpus graph' if target == 'spine' else 'NL-512'}")
# ---- Fig 2 : coverage before and after the round trip, and the decomposition ----
a = load("spine", "g1"); a = a[a.arm == "TNL"]
b = load("spine", "g2"); b = b[b.arm == "TNL"]
w(wide(a, "cov_abs"), "coverage_G1_TNL.csv", "Fig 2a, 2b",
  "G1->G0 share of the 1,095 corpus edges covered by the source graph")
w(wide(b, "cov_abs"), "coverage_G2_TNL.csv", "Fig 2b",
  "G2->G0 share of the 1,095 corpus edges still covered after the round trip")
g = sv[sv.arm == "TNL"].groupby("N")[["ref_edges", "k", "rec_glob"]].mean().reindex(NIDX)
cap = np.minimum(1.0, g.k / g.ref_edges)
w(pd.DataFrame({"graph_size_nodes": g.index,
                "G1_edges": g.ref_edges.round(1),
                "relations_alleged_by_G2": g.k.round(1),
                "recovered": g.rec_glob.round(4),
                "lost_wrong_relations": (1 - g.rec_glob - (1 - cap)).round(4),
                "lost_too_few_alleged": (1 - cap).round(4)}),
  "bands_TNL.csv", "Fig 2c",
  "G2->G1 decomposition of G1's edges; the three share columns sum to 1")
# ---- Fig 3a : the relational budget against graph edges ---------------------
gen = (sv[["arm", "Nscope", "Ngran", "N", "ref_edges", "k", "rec_glob", "prec_glob"]]
       .rename(columns={"N": "graph_size_nodes", "ref_edges": "G1_edges",
                        "k": "relations_alleged_by_G2",
                        "rec_glob": "share_of_G1_recovered",
                        "prec_glob": "precision_of_G2_claims"}))
w(gen.sort_values(["arm", "G1_edges"]).round(4), "budget_by_edges.csv", "Fig 3a",
  "long format, one row per cell; x = G1_edges, one series per arm")
# ---- Fig 3b, 3c : the four brief lengths ---------------------------------------
bl = pd.concat([pd.read_csv(HERE / "out_scope_battery" / f"length_sweep_{a_}.csv")
                for a_ in ("TNL", "NL")])
grp = bl.groupby(["arm", "Nscope", "Ngran", "length"])
cur = grp.agg(graph_edges=("n_edges", "mean"),
              brief_words_mean=("brief_words", "mean"),
              k_mean=("k", "mean"), k_sd=("k", "std"),
              precision_mean=("precision", "mean"), precision_sd=("precision", "std"),
              n_reps=("k", "size")).reset_index()
cur = cur.rename(columns={"length": "brief_length_words",
                          "Nscope": "themes", "Ngran": "nodes_per_theme"})
w(cur.round(3), "brief_length_curves.csv", "Fig 3b, 3c",
  "4 brief lengths x 2 theme counts x 5 granularities x 2 arms; mean and SD over 3 reps")
# ---- Fig 3b, 3c : the same, collapsed to one size axis and averaged over arms ------
bl2 = bl.copy()
bl2["N"] = bl2.Nscope * bl2.Ngran
# average per (brief length, graph size) over arms and over the scope/granularity split;
# the SD is across those constituent cells, not across replicates
cells = (bl2.groupby(["length", "N", "arm", "Nscope"])
         .agg(k=("k", "mean"), prec=("precision", "mean"),
              edges=("n_edges", "mean")).reset_index())
coll = (cells.groupby(["length", "N"])
        .agg(k_mean=("k", "mean"), k_sd=("k", "std"),
             precision_mean=("prec", "mean"), precision_sd=("prec", "std"),
             n_cells=("k", "size"),
             edges_mean=("edges", "mean"), edges_min=("edges", "min"),
             edges_max=("edges", "max")).reset_index()
        .rename(columns={"length": "brief_length_words", "N": "graph_size_nodes"}))
w(coll.round(3), "brief_length_by_size.csv", "Fig 3b, 3c",
  "relations alleged and precision vs graph size, averaged over both arms and over the "
  "scope x granularity split; the SDs are the spread across those cells")
# ---- Table 1 : the LLM judge, unmatched relations by size regime --------
jl = pd.read_csv(HERE / "out_spine" / "judge_labels.csv")
jl = jl[jl.llm_label.notna()]
ORD = ["direct", "path-supported", "abstractive", "unsupported"]
jt = (jl.groupby("regime").llm_label.value_counts(normalize=True).unstack(fill_value=0)
      .reindex(["small", "medium", "large"])[ORD].round(3).reset_index()
      .rename(columns={"regime": "size_regime"}))
jt.insert(1, "n_relations", jl.groupby("regime").size()
          .reindex(["small", "medium", "large"]).values)
w(jt, "judge_classes.csv", "Table 1",
  "LLM judge, unmatched relations (not a literal G1 edge) by size regime; the four class "
  "columns sum to 1")
idx = pd.DataFrame(written, columns=["file", "figures", "contents", "rows"])
idx.to_csv(OUT / "_index.csv", index=False)
print(f"wrote {len(written)} files + _index.csv to {OUT}\n")
print(idx.to_string(index=False))
