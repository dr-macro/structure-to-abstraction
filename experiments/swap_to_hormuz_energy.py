"""
Re-frame the HQ Hormuz theme from 'iran_hormuz_standoff' (military) to 'hormuz_energy'
(energy/oil-shipping), so it matches the NL theme in BOTH label and framing and stops
colliding with the Russia-Ukraine war theme.

The Hormuz headline set is dual (202 energy / 134 military). We (a) filter to the energy
headlines and (b) SEED an explicit energy system description (gen_core theme['system']
override, skipping the free Step-1 that had leaned 'standoff'). Then regenerate the core
at 4/8/16, swap it into setup.json, and rebuild reservoirs 16/32/64. Other 3 cores reused.
"""
from __future__ import annotations


import json, re, shutil, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import reservoir_gen as R

OLD = "iran_hormuz_standoff"
NEW_ID = "hormuz_energy"
CORE_SIZES = [4, 8, 16]
RES_SIZES = [16, 32, 64]
ENERGY = re.compile(r"(oil|crude|tanker|refiner|opec|energy|hydrocarbon|\blng\b|gas|petroleum|"
                    r"fuel|brent|barrel|pipeline|shipping|freight|cargo|export|strait|hormuz|"
                    r"gulf|chokepoint|maritime)", re.I)
ENERGY_SYSTEM = {
    "narrative_title": "Strait of Hormuz energy and oil-shipping system",
    "narrative_summary": (
        "The movement of crude oil, refined products and LNG through the Strait of Hormuz "
        "and the Persian Gulf: tanker traffic and availability, shipping insurance and "
        "rerouting, refinery and export throughput, chokepoint transit capacity, and the "
        "resulting energy prices and supply disruptions. Geopolitical tension enters only "
        "insofar as it changes energy flows, freight and prices."),
    "scope": "Oil, gas and energy shipping through the Strait of Hormuz and the Persian Gulf",
    "super_system": "global energy markets and maritime oil trade",
    "adjacent_subsystems": ["global crude oil price", "maritime shipping and insurance",
                            "Gulf refining and exports"],
}
NEW = {"id": NEW_ID, "name": "Strait of Hormuz energy and oil shipping",
       "description": "Crude/LNG transit, tanker traffic, refining, energy prices and supply "
                      "disruption through the Strait of Hormuz.",
       "system": ENERGY_SYSTEM}


def main():
    setup_p = R.OUT / "setup.json"
    setup = json.loads(setup_p.read_text())

    src = setup["issue_headlines"].get(OLD, [])
    energy = [h for h in src if ENERGY.search(str(h))]
    print(f"Hormuz headlines: {len(src)} total -> {len(energy)} energy-framed kept", flush=True)

    shutil.copy(setup_p, R.OUT / "setup_pre_hormuz_energy.json")
    setup["issue_headlines"][NEW_ID] = energy
    setup["themes"] = [t for t in setup["themes"] if t["id"] != OLD]
    # hormuz first (position 0) to keep theme order [hormuz, russia_ukraine, us_china, currency]
    setup["themes"].insert(0, {**NEW, "n_headlines": len(energy)})
    setup_p.write_text(json.dumps(setup, indent=2))
    print("themes now:", [t["id"] for t in setup["themes"]], flush=True)

    R.stage_cores(CORE_SIZES)
    for N in RES_SIZES:
        shutil.rmtree(R.RES_DIR / f"rowfill_N{N}", ignore_errors=True)
        (R.RES_DIR / f"graph_N{N}.json").unlink(missing_ok=True)
        (R.FIG_DIR / f"reservoir_N{N}.png").unlink(missing_ok=True)
    R.stage_reservoir(RES_SIZES)
    print("HORMUZ-ENERGY-SWAP-COMPLETE", flush=True)


if __name__ == "__main__":
    main()
