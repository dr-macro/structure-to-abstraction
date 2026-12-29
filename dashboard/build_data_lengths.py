"""
Dashboard data for the other brief lengths (130 / 600 / 2000 words), from the stored length sweep.

Same rep structure as build_data.py writes for the default 1000-word briefs, so the
page can swap them in: brief, single-pass G2 (g2s), chunked 3-pass G2 (g2u) and the label matches.
The sweep exists for 1 and 4 themes only. Cache reads only (a missing entry is skipped).

Usage: python build_data_lengths.py [--out <dir>]  (after build_data.py)
        writes <dir>/data/L{len}_s?g?.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent / "experiments"
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(EXP)); sys.path.insert(0, str(EXP.parent))
import build_data as B                                                 # noqa: E402
import extractor_control as M                                          # noqa: E402
import extractor_control_length as ML                                  # noqa: E402
import reference_graphs as RG                                          # noqa: E402
from run_pipeline import condition_graph, ctx_names, OUT as SB         # noqa: E402

LENGTHS = ["130", "600", "2000"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(HERE))
    out = Path(ap.parse_args().out) / "data"
    sp = RG.Spine(); ids = list(sp.ids)
    lab0 = [str(sp.display[i]) for i in ids]; th0 = [B.theme_ix(sp.theme.get(i, "none")) for i in ids]
    V0 = B.embed(lab0)
    cats = json.loads((M.ec.OUTDIR / "spine4_relation_categories.json").read_text(encoding="utf-8"))["mapping"]
    cats = {**json.loads((M.ec.OUTDIR / "matched_length_relation_categories.json").read_text(encoding="utf-8"))["mapping"], **cats}
    ctx = ctx_names("TNL"); topos = json.loads((SB / "TNL_topologies.json").read_text())
    avail = []
    for s in ML.SCOPES:
        for g in ML.GRANS:
            cell = json.loads((out / f"s{s}g{g}.json").read_text(encoding="utf-8"))
            V1 = B.embed(cell["g1"]["labels"])
            _, dist = condition_graph("TNL", s, g, "modular", 0.0, ctx, topos)
            for L in LENGTHS:
                reps = []
                for r in ML.REPS:
                    got = ML.brief_and_baseline(dist, s, g, L, r)
                    if not got:
                        continue
                    brief, base_tr = got; key = f"TNL|L{L}|s{s}g{g}r{r}"
                    labs, ix, es = [], {}, {}
                    for t in base_tr:
                        a, b = ((t.get("s", ""), t.get("o", "")) if isinstance(t, dict) else (t[0], t[2]))
                        rl = t.get("r", "") if isinstance(t, dict) else t[1]
                        a, b = str(a).lower().strip(), str(b).lower().strip()
                        if not a or not b or a == b:
                            continue
                        for x in (a, b):
                            if x not in ix:
                                ix[x] = len(labs); labs.append(x)
                        es.setdefault(tuple(sorted((ix[a], ix[b]))), []).append(str(rl))
                    Vs = B.embed(labs)
                    ths = [th0[j] if v >= 45 else 4 for j, v in B.best(Vs, V0)]
                    gs = B.graph(labs, [[a, b, "; ".join(dict.fromkeys(rs))[:80]] for (a, b), rs in sorted(es.items())], ths)
                    x = M.extract_text(brief, key, 8, 3)
                    built = M.build_edges(x["reps"], M.sentences(brief), key, cats)
                    labu, ixu, eu = [], {}, {}
                    for e in built["edges"]:
                        a, b = e["s"], e["o"]
                        if a == b:
                            continue
                        for y in (a, b):
                            if y not in ixu:
                                ixu[y] = len(labu); labu.append(y)
                        c = eu.setdefault(tuple(sorted((ixu[a], ixu[b]))), [0, 0])
                        c[0] = max(c[0], int(e["tier"] == "spine")); c[1] += int(e["weight"])
                    Vu = B.embed(labu)
                    thu = [th0[j] if v >= 45 else 4 for j, v in B.best(Vu, V0)]
                    gu = B.graph(labu, [[a, b, c[0], c[1]] for (a, b), c in sorted(eu.items())], thu)
                    reps.append({"rep": r, "brief": brief, "g2s": gs, "g2u": gu,
                                 "m_g0_g2s": B.pair(V0, Vs), "m_g0_g2u": B.pair(V0, Vu),
                                 "m_g1_g2s": B.pair(V1, Vs), "m_g1_g2u": B.pair(V1, Vu),
                                 "m_g2s_g2u": B.pair(Vs, Vu)})
                if reps:
                    (out / f"L{L}_s{s}g{g}.json").write_text(
                        json.dumps({"s": s, "g": g, "len": int(L), "reps": reps}, ensure_ascii=False, separators=(",", ":")),
                        encoding="utf-8")
                    avail.append({"len": int(L), "s": s, "g": g, "reps": [x["rep"] for x in reps]})
                print(f"L{L} s{s}g{g}: {len(reps)} briefs", flush=True)
    (out / "lengths.json").write_text(json.dumps(avail), encoding="utf-8")


if __name__ == "__main__":
    main()
