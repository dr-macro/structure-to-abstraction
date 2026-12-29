# From Structure Explicitation to Abstraction in LLM Processing of Knowledge Graphs

Code for the paper by Max Marian (University of Tübingen) and Subati Abulikemu (University of Cambridge), NeurIPS 2026 workshop LP4FM.

The pipeline goes from graph to text and back. From a corpus of 1,097 news headlines we build a large reference graph **G0** and source graphs **G1** of varying size. An LLM summarises each G1 in a brief, and a second graph **G2** is extracted from that brief alone. We then measure how many relations survive.

## Quick start

The result tables are included, so these figures and tables rebuild without an API key:

```bash
pip install -r requirements.txt
cd experiments
python export_figdata.py              # figdata/*.csv, including Table 1
python make_fig3.py                   # figures/fig3
python peaks_fig.py                   # figures/fig4
python xm_extractors_paperstyle.py    # figures/fig5
python make_fig6.py                   # figures/fig6
```

The figure scripts ask for Arial and fall back to matplotlib's default font without it.

## Graph Linkage Explorer

**[Open the Graph Linkage Explorer](https://dr-macro.github.io/structure-to-abstraction/dashboard/graph_linkage_explorer.html)**, an interactive view of the TNL graphs. You can also download `dashboard/graph_linkage_explorer.html` and open it in a browser. It puts any two of G0, G1 and G2 side by side, shows which labels match and which edges are recovered, and lets you change the graph size, brief length, matching threshold and extractor. It works offline.

It is built by `build_data.py`, `build_data_lengths.py` and `pack_single_file.py` in the same folder. Graphs are drawn with [cytoscape.js](https://js.cytoscape.org) 3.28.1 (MIT licence), included in `dashboard/vendor/`.

## Names used in the code

| Code | Paper | Source graph | Reference G0 |
|---|---|---|---|
| `TNL` | TNL | entity graphs | `spine`: 977 nodes, 1,095 edges |
| `NL` | ACG | concept graphs, built by union | `nl512`: 512 nodes, 4,554 edges |
| `HQ` | DCG | concept graphs, generated directly | `nl512` |

`Nscope` is the number of themes (1 to 4) and `Ngran` the number of nodes per theme (4 to 64). `c3` means three-word node labels. All results in the paper use `c3` labels and `modular` topology.

## Where each result comes from

| Result | Scripts in `experiments/` | Data |
|---|---|---|
| Fig. 1b, 4 | `quotient_grid.py`, `peaks_fig.py` (Fig. 4) | `figdata/peaks_*.csv` |
| Fig. 2 | `quotient_grid.py`, `g2_vs_g1.py` | `figdata/coverage_*.csv`, `bands_TNL.csv` |
| Fig. 3 | `g2_vs_g1.py`, `length_sweep.py`, `make_fig3.py` | `figdata/budget_by_edges.csv`, `brief_length_by_size.csv` |
| Table 1 | `judge_table1.py` | `figdata/judge_classes.csv` |
| Fig. 5 | `cross_model_robustness.py`, `xm_quotient.py`, `xm_extractors_paperstyle.py` | `experiments/out_crossmodel/xm_quotient.csv` |
| Fig. 6 | `extractor_control.py`, `extractor_control_length.py`, `make_fig6.py` | `figdata/extractor_control_*.csv` |
| Tables 2–4, Fig. 7–9 | `regime_pairs.py` | `figdata/regime_representatives.csv` |

The numbers behind Figures 1b and 2 are included, but not the scripts that drew their final artwork. `figdata/_index.csv` describes most of the tables.

## How recovery is computed

Labels are embedded with `text-embedding-3-small` and matched at cosine ≥ 0.45.

- **End-to-end recovery and corpus coverage** (`cov_abs`; Fig. 1b, 2a, 2b, 4, 5, 6): each reference node is assigned to its nearest candidate label. A reference edge counts as recovered when its two ends land on different candidate nodes that the candidate graph links.
- **Transmission from G1 to G2** (`rec_glob`, `prec_glob`, `k`; Fig. 2c, 3): each G2 label is assigned to its nearest G1 node, and the resulting node pairs are compared with G1's edges.

The dashboard can switch between the two directions.

## Running the whole pipeline

Copy `env.template` to `.env` and add your keys. The stages, in order:

1. **Reference graph for TNL:** `spine_multitheme.py`
2. **Source graphs:**
   - TNL: `triples_nl.py`, `build_triplesnl_topologies.py`, `context_triplesnl.py`
   - ACG: `build_512_cores.py`, `build_512_modular.py`, `context_512.py`. The 512-node graph is also the concept-level G0.
   - DCG: `reservoir_gen.py`, `swap_to_currency.py`, `swap_to_hormuz_energy.py`, `context_hq.py`
   - All three: `build_scope_granularity.py`
3. **Briefs and re-extraction:** `run_pipeline.py all --arm TNL` (then `NL`, `HQ`)
4. **Scoring:** `quotient_grid.py {spine|nl512} {g1|g2}`, `g2_vs_g1.py`, `length_sweep.py --arm {TNL|NL}`, `judge_table1.py`
5. **Controls:** `cross_model_robustness.py`, `xm_quotient.py`, `extractor_control.py all`, `extractor_control_length.py`

What a full rerun needs that is not in this repository:

- **The headlines.** The scripts read daily files `data/articles_YYYY-MM-DD.csv`. The corpus itself is not redistributed here.
- **The concept cores** that ACG starts from, `kg/*_core_*.json`. They are generated from headlines with `vester_core.build_core_ontology`.
- **The model cache.** The main experiments used `gpt-5-mini`, which OpenAI has since retired, so new model calls cannot reproduce the exact briefs and graphs.
- **`kgcollapse`**, only for the hierarchical, hub and random topologies. The paper does not use them, and without the package the scripts build the modular graphs alone.
