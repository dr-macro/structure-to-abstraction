"""End-to-end recovery of the cross-model graphs (Figure 5), with the metric of Figure 2b:
every G0 node -> nearest G2 entity string (cosine >= 0.45); a G0 edge is recovered when G2
links the two blocks its endpoints fall in; cov_abs = recovered / |E_G0|.

Reads briefs and extractions from the LLM cache only (no API calls); rows whose extraction
was never cached are skipped. The gpt-5-mini/gpt-5-mini baseline must reproduce
figdata/peaks_TNL.csv, and the script checks that it does.

Usage:  python xm_quotient.py      (after cross_model_robustness.py and export_figdata.py)
Writes: out_crossmodel/xm_quotient.csv, xm_quotient_peaks.csv
"""
from __future__ import annotations


import hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_pipeline import ctx_names, batch_embed, emb
from llm_client import CACHE
import reference_graphs as RG
import cross_model_robustness as XM

TAU = 0.45
OUT = HERE / "out_crossmodel"
REF = RG.Spine("spine")
V = REF.V
NREF, NE = len(REF.ids), len(REF.eset)
pos = {n: i for i, n in enumerate(REF.ids)}
EDG = np.array([[pos[u], pos[v]] for (u, v) in REF.eset])
EU, EV = EDG[:, 0], EDG[:, 1]
_EC = {}


def E(t):
    if t not in _EC:
        _EC[t] = emb(t)
    return _EC[t]


def quotient_cov(triples):
    """cov_abs exactly as in quotient_grid.py: labels/edges from raw triple strings."""
    lab = {}
    for s, _, o in triples:
        for v in (str(s).lower().strip(), str(o).lower().strip()):
            if v:
                lab[v] = v
    if not lab:
        return None
    ids = sorted(lab); ix = {n: i for i, n in enumerate(ids)}
    batch_embed(ids)
    M = np.stack([E(t) for t in ids]); Nc = len(ids)
    S = V @ M.T
    best, bestv = S.argmax(1), S.max(1)
    block = np.where(bestv >= TAU, best, -1)
    cc = set()
    for s, _, o in triples:
        u, v = str(s).lower().strip(), str(o).lower().strip()
        if u in ix and v in ix and ix[u] != ix[v]:
            a, b = ix[u], ix[v]
            cc.add(min(a, b) * Nc + max(a, b))
    codes = np.array(sorted(cc), dtype=np.int64) if cc else np.array([], dtype=np.int64)
    bu, bv = block[EU], block[EV]
    oos = (bu < 0) | (bv < 0)
    same = (~oos) & (bu == bv)
    live = (~oos) & (~same)
    lo = np.minimum(bu[live], bv[live]); hi = np.maximum(bu[live], bv[live])
    cov = int(np.isin(lo.astype(np.int64) * Nc + hi, codes).sum())
    return {"cov_abs": cov / NE, "covered": cov,
            "absorbed": int(same.sum()), "oos": int(oos.sum()), "n_cand": Nc}


def cached(model, system, user, tag):
    key = hashlib.sha256(json.dumps([model, system, user, tag]).encode()).hexdigest()[:32]
    p = CACHE / f"{key}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())["response"]


def main():
    ctx = ctx_names(XM.ARM)
    topos = json.loads((XM.SB_OUT / f"{XM.ARM}_topologies.json").read_text())
    cells = {(s, g): XM.Cell(s, g, ctx, topos) for s, g in XM.cells_available()}
    rows, skipped = [], 0
    for sm in XM.MODELS:
        for xt in XM.MODELS:
            for (s, g), cell in cells.items():
                for r in range(XM.REPS):
                    if sm == XM.BASE and xt == XM.BASE:
                        d = XM.baseline_g2(s, g, r)
                        triples = [(t["s"], t.get("r", ""), t["o"])
                                   for t in d["triples"] if isinstance(t, dict)]
                    else:
                        try:
                            brief = XM.get_brief(sm, s, g, r, cell.gph)
                        except Exception:
                            skipped += 1; continue
                        if not str(brief).strip():
                            skipped += 1; continue
                        system, user = XM.extract_prompt(brief)
                        tag = (f"xm_rtx_{sm}__{xt}_{XM.ARM}_s{s}g{g}_{XM.TOPO}"
                               f"_p0_{XM.C}_r{r}")
                        raw = cached(xt, system, user, tag)
                        if raw is None:
                            skipped += 1; continue
                        triples = XM.clean_triples(XM.parse_loose(raw))
                    q = quotient_cov(triples) if triples else None
                    if q is None:
                        skipped += 1; continue
                    rows.append({"summarizer": sm, "extractor": xt, "Nscope": s,
                                 "Ngran": g, "N": s * g, "rep": r, **q})
        print(f"{sm}: done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "xm_quotient.csv", index=False)
    print(f"wrote {OUT / 'xm_quotient.csv'} ({len(df)} rows, {skipped} skipped)")

    # ---- validation: baseline must reproduce peaks_TNL.csv ----
    base = df[(df.summarizer == XM.BASE) & (df.extractor == XM.BASE)]
    mine = base.groupby(["Nscope", "N"]).cov_abs.mean().round(5).reset_index()
    ref = pd.read_csv(HERE.parent / "figdata" / "peaks_TNL.csv")
    LBL = {1: "1 theme", 2: "2 themes", 3: "3 themes", 4: "4 themes"}
    ok = bad = 0
    for _, row in mine.iterrows():
        want = ref.loc[ref.graph_size_nodes == row.N, LBL[row.Nscope]]
        if len(want) and not np.isnan(want.iloc[0]):
            if abs(want.iloc[0] - row.cov_abs) < 5e-5:
                ok += 1
            else:
                bad += 1
                print(f"  MISMATCH s={row.Nscope} N={row.N}: "
                      f"paper {want.iloc[0]} vs recomputed {row.cov_abs}")
    print(f"validation vs peaks_TNL.csv: {ok} match, {bad} mismatch")

    # ---- peak table under the paper metric ----
    print("\n=== cov_abs (paper metric), 4-theme curve ===")
    four = df[df.Nscope == 4]
    piv = four.pivot_table(index=["summarizer", "extractor"], columns="N",
                           values="cov_abs", aggfunc="mean")
    print(piv.round(4).to_string())
    print("\npeak at N ="); print(piv.idxmax(axis=1).to_string())
    pk = []
    for (sm, xt), grp in df.groupby(["summarizer", "extractor"]):
        for sc, sub in grp.groupby("Nscope"):
            cur = sub.groupby("N").cov_abs.mean()
            pk.append({"summarizer": sm, "extractor": xt, "Nscope": sc,
                       "peak_N": int(cur.idxmax()), "peak": round(cur.max(), 5)})
    pd.DataFrame(pk).to_csv(OUT / "xm_quotient_peaks.csv", index=False)
    print("\n=== peak N by scope ===")
    print(pd.DataFrame(pk).pivot_table(index=["summarizer", "extractor"],
                                       columns="Nscope", values="peak_N").to_string())


if __name__ == "__main__":
    main()
