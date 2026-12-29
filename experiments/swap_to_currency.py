"""
Replace the HQ 4th theme (global_ai_power_shift) with currency_monetary so the HQ arm
matches the NL experiment's themes exactly (hormuz, russia_ukraine, us_china, currency).

Currency news is abundant in the 15-day window (~379 headlines) but never won a top-5
BERTopic issue slot, so we keyword-gather it here, generate the currency core at the
per-core sizes {4,8,16} (for reservoirs 16/32/64), swap it into setup.json, and rebuild
those reservoirs. The other three themes' cores are reused untouched.
"""
from __future__ import annotations


import json, re, shutil, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import reservoir_gen as R
import build_coc_pipeline as bcp

DROP = "global_ai_power_shift"
NEW = {"id": "currency_monetary",
       "name": "Global monetary and currency policy",
       "description": "Central-bank policy, interest rates, inflation, sovereign yields, currencies and FX."}
CORE_SIZES = [4, 8, 16]
RES_SIZES = [16, 32, 64]
KW = re.compile(
    r"(central bank|interest rate|rate cut|rate hike|monetary polic|inflation|bond yield|"
    r"treasury yield|forex|foreign exchange|exchange rate|currenc|devaluation|federal reserve|"
    r"\bfed\b|\becb\b|bank of japan|\byen\b|\beuro\b|sterling|\bpeso\b|capital control|"
    r"sovereign debt|quantitative easing|dollar index|rate decision|yield curve|\bimf\b|"
    r"depreciat|appreciat|\bfx\b|hard landing|soft landing|basis points|\bbps\b)", re.I)


def main():
    setup_p = R.OUT / "setup.json"
    setup = json.loads(setup_p.read_text())
    lookback = setup.get("lookback_days", 15)

    # 1. gather currency headlines from the same window
    articles, window = bcp.load_corpus(lookback_days=lookback)
    mask = articles["_clean"].apply(lambda t: bool(KW.search(str(t))))
    sel = articles[mask].drop_duplicates("_clean").sort_values("file_date")
    hits = sel["_clean"].tolist()
    if len(hits) > R.MAX_ISSUE_HEADLINES:
        hits = hits[-R.MAX_ISSUE_HEADLINES:]
    print(f"currency headlines gathered: {len(hits)} (window {window[0]}..{window[1]})", flush=True)

    # 2. swap into setup.json (back up first)
    shutil.copy(setup_p, R.OUT / "setup_pre_currency.json")
    setup["issue_headlines"][NEW["id"]] = hits
    setup["themes"] = [t for t in setup["themes"] if t["id"] != DROP]
    setup["themes"].append({**NEW, "n_headlines": len(hits)})
    setup_p.write_text(json.dumps(setup, indent=2))
    print("themes now:", [t["id"] for t in setup["themes"]], flush=True)

    # 3. generate cores (currency is new; the other three are cache hits) + re-plot grids
    R.stage_cores(CORE_SIZES)

    # 4. clear the stale (global_ai) reservoir caches for these sizes, then rebuild
    for N in RES_SIZES:
        shutil.rmtree(R.RES_DIR / f"rowfill_N{N}", ignore_errors=True)
        (R.RES_DIR / f"graph_N{N}.json").unlink(missing_ok=True)
        (R.FIG_DIR / f"reservoir_N{N}.png").unlink(missing_ok=True)
    R.stage_reservoir(RES_SIZES)
    print("SWAP-COMPLETE", flush=True)


if __name__ == "__main__":
    main()
