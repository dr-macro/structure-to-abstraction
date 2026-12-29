"""
Full core-of-cores v2 pipeline (headless port of core_of_cores_v2.ipynb Parts 2–4).

  Part 2 — BERTopic clustering → geo topic filter → issue extraction → geo core
  Part 3 — Route issues to topics → build sub-cores with catalysts
  Part 4 — Modular graph merge, roles, PNG exports, GEXF/GraphML/JSON

Designed for daily GitHub Actions via run_daily_pipeline.py.

Usage:
  python build_coc_pipeline.py
  python build_coc_pipeline.py --stamp 2026-07-30 --skip-part4
"""
from __future__ import annotations


from datetime import date, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
import build_news_kg as kg
import vester_core as vc

KG_DIR = Path("kg")
# --- knobs (mirror notebook defaults) ---
BROAD_LOOKBACK_DAYS = 3
MIN_TITLE_LEN = 25
NR_TOPICS = 40
TOP_N_TOPICS = 40
SAMPLES_PER_TOPIC = 3
GEO_CORE_N = 5
MAX_GEO_HEADLINES_FOR_LLM = 600
TOPICS_PER_ISSUE_MAX = 4
GEO_SYS_MSG = (
    "You are a senior geopolitical strategist trained in Frederic Vester's "
    "Sensitivity Model. Across a corpus of world-news headlines you identify the "
    "salient ISSUES that structure the current global order: ongoing conflicts and "
    "event-streams, shifting balances of power, and points of contact or friction "
    "between major powers. You treat each issue as an ongoing process, not a "
    "one-off event or a named entity."
)
GEO_STEP1 = """You are given world news headlines from <<WINDOW_FROM>> to <<WINDOW_TO>>.

Step 1 - System Description (the global geopolitical order).
1. Describe the current global geopolitical order as a single open system in flux.
2. State its scope, the larger super-system it sits in, and 2-4 adjacent subsystems.

Return strict JSON:
{
  "narrative_title": "<short title, < 80 chars>",
  "narrative_summary": "<2-4 sentences on the dominant dynamics>",
  "scope": "<what is inside the system boundary>",
  "super_system": "<the larger system this is embedded in>",
  "adjacent_subsystems": ["<name>", "..."],
  "evidence_headlines": ["<3-6 verbatim or near-verbatim headlines>"]
}

HEADLINES:
<<HEADLINES>>
"""


def load_corpus(*, lookback_days: int = BROAD_LOOKBACK_DAYS) -> tuple[pd.DataFrame, tuple[date, date]]:
    items = kg._discover_article_files()
    if not items:
        raise FileNotFoundError("No data/articles_YYYY-MM-DD.csv files found.")
    latest = items[-1][0]
    cutoff = latest - timedelta(days=lookback_days - 1)
    recent_items = [(d, p) for d, p in items if d >= cutoff]

    frames = []
    for d, p in recent_items:
        df = pd.read_csv(p)
        df["file_date"] = d
        frames.append(df)
    articles = pd.concat(frames, ignore_index=True)
    articles["doc"] = (
        articles["title"].fillna("") + " " + articles.get("content", pd.Series("")).fillna("")
    ).str.strip()
    articles = articles[articles["doc"].str.len() > 0].drop_duplicates(subset=["title"])
    articles["_clean"] = articles["title"].map(kg._clean_title)
    articles = articles[articles["_clean"].str.len() >= MIN_TITLE_LEN].reset_index(drop=True)

    window = (recent_items[0][0].date(), recent_items[-1][0].date())
    print(
        f"Loaded {len(articles):,} headlines from {len(recent_items)} days "
        f"({window[0]} to {window[1]})"
    )
    return articles, window


def fit_bertopic(articles: pd.DataFrame):
    from bertopic import BERTopic

    docs = articles["doc"].astype(str).tolist()
    print(f"BERTopic: fitting on {len(docs):,} documents → {NR_TOPICS} topics …")
    topic_model = BERTopic(verbose=False)
    topic_model.fit_transform(docs)
    topic_model.reduce_topics(docs, nr_topics=NR_TOPICS)
    articles["topic"] = topic_model.topics_

    topic_info = topic_model.get_topic_info()
    topic_catalog = topic_info[topic_info.Topic != -1].copy()
    topic_catalog["sample"] = topic_catalog["Representative_Docs"].apply(
        lambda d: (d[0][:90] + "...") if d else ""
    )
    n_topics = len(topic_catalog)
    n_outliers = int(topic_info.loc[topic_info.Topic == -1, "Count"].sum())
    print(f"BERTopic: {n_topics} topics (+ {n_outliers:,} outliers in topic -1)")
    return topic_model, topic_catalog


def filter_geo_topics(
    articles: pd.DataFrame,
    topic_catalog: pd.DataFrame,
    *,
    client,
) -> tuple[list[int], pd.DataFrame, list[str]]:
    top_topics = topic_catalog.nlargest(TOP_N_TOPICS, "Count")
    lines = []
    for r in top_topics.itertuples():
        reps = r.Representative_Docs if isinstance(r.Representative_Docs, list) else []
        samples = [str(h)[:120] for h in reps[:SAMPLES_PER_TOPIC]]
        kw = ", ".join(list(r.Representation)[:8])
        sample_txt = " | ".join(samples) if samples else r.sample
        lines.append(f"- topic {r.Topic} (n={r.Count}): {kw}\n  samples: {sample_txt}")

    geo_filter_prompt = f"""You are screening BERTopic news clusters for GEOPOLITICAL relevance.

Mark a topic relevant if it is relevant to geopolitics and the global economy.

Mark NOT relevant: single-stock/insider trades, earnings calls, sports, celebrity,
local crime, pure tech product reviews.

Return strict JSON:
{{ "relevant_topics": [<topic_id int>, ...], "notes": {{ "<topic_id>": "<short reason>" }} }}

TOPICS:
{chr(10).join(lines)}
"""
    geo_filter = vc.llm_json(
        client,
        vc.DEFAULT_MODEL,
        geo_filter_prompt,
        system="You classify news topic clusters for geopolitical relevance.",
        temperature=0.1,
    )
    valid_ids = set(top_topics["Topic"].astype(int))
    geo_topic_ids = sorted(
        {
            int(t)
            for t in geo_filter.get("relevant_topics", [])
            if str(t).lstrip("-").isdigit() and int(t) in valid_ids
        }
    )
    geo_articles = (
        articles[articles["topic"].isin(geo_topic_ids)]
        .drop_duplicates(subset=["_clean"])
        .sort_values("file_date")
    )
    geo_headlines = geo_articles["_clean"].tolist()
    print(f"Geopolitical topics: {len(geo_topic_ids)} / {TOP_N_TOPICS}; "
          f"{len(geo_headlines):,} headlines")
    return geo_topic_ids, geo_articles, geo_headlines


def extract_geo_issues(
    geo_headlines: list[str],
    window_days: tuple[date, date],
    *,
    client,
    geo_core_n: int = GEO_CORE_N,
) -> list[dict]:
    hl_block = geo_headlines
    if len(hl_block) > MAX_GEO_HEADLINES_FOR_LLM:
        print(f"Capping geo headlines for issue extraction: {len(hl_block)} → {MAX_GEO_HEADLINES_FOR_LLM}")
        hl_block = hl_block[-MAX_GEO_HEADLINES_FOR_LLM:]

    freeform_prompt = f"""You are given world-news headlines from {window_days[0]} to {window_days[1]}.

List the {geo_core_n} most salient ISSUES that currently structure the global
geopolitical order. Think in terms of ongoing situations and event-streams,
shifting balances of power, and points of contact or friction between major
powers - not one-off events and not named entities. Aim for broad coverage:
major wars, trade/tech rivalries, nuclear standoffs, energy chokepoints,
alliance realignments, sanctions regimes, and regional flashpoints. Each issue
must be distinct and at the same level of aggregation (no synonyms, no nesting).

No nesting: there shouldn't be more than 1 variable per issue (e.g. only one iran-us conflict related variable)
No variable may contain a named mechanism, geography or consequence that is also represented by another variable.

For each issue return:
  id           snake_case, <= 24 chars, globally unique
  name         human-readable display name
  description  1 sentence: which powers are involved and what is shifting
  kind         one of: conflict, rivalry, alliance, negotiation, power_shift, flashpoint

Return strict JSON: {{ "issues": [ {{"id": ..., "name": ..., "description": ..., "kind": ...}} ] }}

HEADLINES:
{chr(10).join(hl_block)}
"""
    resp = vc.llm_json(client, vc.DEFAULT_MODEL, freeform_prompt, system=GEO_SYS_MSG, temperature=0.3)
    geo_issues = resp.get("issues") or resp.get("variables") or []
    for v in geo_issues:
        v["ontology_type"] = "process"
    print(f"Extracted {len(geo_issues)} salient geopolitical issues")
    for v in geo_issues:
        print(f"  [{v.get('id')}] {v.get('name')}")
    return geo_issues


def build_geo_core(
    geo_headlines: list[str],
    geo_issues: list[dict],
    window_days: tuple[date, date],
    *,
    client,
    stamp: str,
) -> vc.CoreOntology:
    seed_issues = [dict(v) for v in geo_issues if (v.get("id") or v.get("name"))]
    geo_prompts = vc.PromptSet(sys_msg=GEO_SYS_MSG, step1=GEO_STEP1, core_n=len(seed_issues))
    print(f"Building geo core ({len(seed_issues)} issues, {len(geo_headlines):,} headlines) …")
    geo_core = vc.build_core_ontology(
        geo_headlines,
        prompts=geo_prompts,
        seed_variables=seed_issues,
        run_retention=False,
        with_catalysts=False,
        core_n=len(seed_issues),
        edge_threshold=2,
        label="geo",
        window_label=(str(window_days[0]), str(window_days[1])),
        client=client,
    )
    path = geo_core.save(KG_DIR, stamp=stamp)
    print(f"Geo core saved: {path.name} ({geo_core.N} issues)")
    return geo_core


def route_issues_to_topics(
    geo_core: vc.CoreOntology,
    topic_catalog: pd.DataFrame,
    articles: pd.DataFrame,
    *,
    client,
) -> dict[str, list[int]]:
    issue_variables = list(geo_core.variables)
    cat_lines = []
    for r in topic_catalog.sort_values("Count", ascending=False).itertuples():
        rep = ", ".join(list(r.Representation)[:6])
        cat_lines.append(f"- topic {r.Topic} (n={r.Count}): {rep} | e.g. {r.sample}")
    issue_block = "\n".join(
        f"- {v['id']}: {v['name']} - {v.get('description', '')}" for v in issue_variables
    )
    route_prompt = f"""Assign BERTopic clusters to geopolitical issues.

For EACH issue below, list the topic ids (from the catalog) whose headlines belong to it.
Choose up to {TOPICS_PER_ISSUE_MAX} of the most relevant topics per issue; a topic
should serve at most one issue; skip topics that fit no issue.

Return strict JSON: {{ "mapping": {{ "<issue_id>": [<topic_id>, ...], ... }} }}

ISSUES:
{issue_block}

TOPICS:
{chr(10).join(cat_lines)}
"""
    route = vc.llm_json(client, vc.DEFAULT_MODEL, route_prompt, system=GEO_SYS_MSG, temperature=0.1)
    valid_topics = {int(t) for t in topic_catalog["Topic"]}
    issue_to_topics: dict[str, list[int]] = {}
    for v in issue_variables:
        ids = route.get("mapping", {}).get(v["id"], []) or []
        ids = [int(t) for t in ids if str(t).lstrip("-").isdigit() and int(t) in valid_topics]
        issue_to_topics[v["id"]] = ids[:TOPICS_PER_ISSUE_MAX]

    unmapped = [iid for iid, ts in issue_to_topics.items() if not ts]
    if unmapped:
        topic_ids = [int(t) for t in topic_catalog["Topic"]]
        topic_texts = [
            f"{r.Name}: {', '.join(list(r.Representation)[:8])}"
            for r in topic_catalog.itertuples()
        ]
        tvec = vc.embed_texts(client, topic_texts)
        for iid in unmapped:
            v = next(x for x in issue_variables if x["id"] == iid)
            ivec = vc.embed_texts(client, [f"{v['name']}: {v.get('description', '')}"])[0]
            sims = tvec @ ivec
            issue_to_topics[iid] = [topic_ids[j] for j in np.argsort(-sims)[:2]]

    for iid, ts in issue_to_topics.items():
        n = int(articles["topic"].isin(ts).sum())
        print(f"  {iid:24s} -> topics {ts}  ({n} headlines)")
    return issue_to_topics
