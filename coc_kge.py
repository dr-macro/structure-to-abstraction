"""
KGE / GNN / LLM helpers for two-core merge link & node prediction.

Used by Part 5e+ in ``core_of_cores_v2.ipynb`` to propose missing cross-core
bridges (and, via LLM, optional new bridging variables or a per-row fill of
the merged impact matrix).

Classical KGE (RotatE, ComplEx, CompGCN) scores links among *known* entities.
Novel node invention is handled by the LLM path.
"""
from __future__ import annotations


from typing import Optional, Sequence
import numpy as np
import pandas as pd


def llm_row_fill_prompt(
    title: str,
    source: dict,
    targets: Sequence[dict],
    *,
    known_intra: Optional[Sequence[tuple[str, int]]] = None,
) -> str:
    """Prompt: score DIRECT effects of one source variable on a list of targets."""
    src_id = source.get("id", "")
    src_name = source.get("name", src_id)
    src_desc = source.get("description", "") or ""
    src_core = source.get("parent_core", "")

    tgt_blk = "\n".join(
        f"- {t.get('id')}: {t.get('name', t.get('id'))}"
        + (f" — {t.get('description', '')}" if t.get("description") else "")
        + (f"  [core={t.get('parent_core')}]" if t.get("parent_core") else "")
        for t in targets
    )
    intra_blk = "\n".join(
        f"- {src_id} -> {tid}: strength {s}" for tid, s in (known_intra or []) if s
    ) or "(none listed)"

    return f"""You are filling ONE ROW of a Vester cross-impact matrix for a merged
two-core geopolitical system.

SYSTEM: {title}

SOURCE (this row): {src_id}: {src_name}
  description: {src_desc}
  parent core: {src_core}

Score the DIRECT effect of SOURCE on each TARGET below.
  0 = no direct effect, 1 = weak, 2 = medium, 3 = strong
Self-impact is not asked. Be conservative: only direct effects, not causal chains
or "might eventually" links. Most scores should be 0.

Also give a sign when strength > 0:
  "+" = amplifying (increase in source raises the target)
  "-" = dampening (increase in source lowers the target)
  "?" = ambiguous / context-dependent

Known intra-core effects of SOURCE (context only — do not repeat these ids):
{intra_blk}

TARGETS (score every id):
{tgt_blk}

Return strict JSON. Include EVERY target id. Missing keys are treated as 0.
{{
  "row_id": "{src_id}",
  "impacts": {{
    "<target_id>": {{"strength": 0, "sign": "?", "mechanism": ""}},
    ...
  }}
}}
Mechanism: <= 15 words, only when strength >= 1; else empty string.
"""


def parse_row_impacts(
    raw: dict,
    *,
    source_id: str,
    valid_targets: set[str],
    aliases: Optional[dict[str, str]] = None,
) -> dict[str, dict]:
    """Validate one-row LLM JSON → target_id → {strength, sign, mechanism}."""
    aliases = aliases or {}
    impacts_raw = (raw or {}).get("impacts") or (raw or {}).get("row") or {}
    # also accept {"matrix": {source_id: {...}}}
    if not impacts_raw and isinstance((raw or {}).get("matrix"), dict):
        matrix = raw["matrix"]
        impacts_raw = matrix.get(source_id) or matrix.get(next(iter(matrix), ""), {}) or {}
    # list form: [{target_id, strength, ...}, ...]
    if isinstance(impacts_raw, list):
        tmp = {}
        for item in impacts_raw:
            if not isinstance(item, dict):
                continue
            tid = str(item.get("target_id") or item.get("id") or item.get("variable_id") or "")
            if tid:
                tmp[tid] = item
        impacts_raw = tmp

    out: dict[str, dict] = {}
    if not isinstance(impacts_raw, dict):
        return out
    for tid, val in impacts_raw.items():
        key = aliases.get(str(tid), str(tid))
        if key not in valid_targets:
            # try local-id / suffix match
            for cand in valid_targets:
                if cand == tid or cand.endswith("__" + str(tid)) or str(tid).endswith("__" + cand):
                    key = cand
                    break
            else:
                continue
        if isinstance(val, dict):
            try:
                strength = int(val.get("strength", val.get("score", 0)) or 0)
            except (TypeError, ValueError):
                strength = 0
            sign = str(val.get("sign", "?") or "?")
            mech = str(val.get("mechanism", "") or "")
        else:
            try:
                strength = int(val)
            except (TypeError, ValueError):
                strength = 0
            sign, mech = "?", ""
        strength = int(np.clip(strength, 0, 3))
        if sign not in ("+", "-", "?"):
            sign = "?"
        out[key] = {"strength": strength, "sign": sign, "mechanism": mech}
    return out


def fill_merged_matrix_per_row(
    core,
    client,
    *,
    model: Optional[str] = None,
    system: Optional[str] = None,
    cross_core_only: bool = True,
    min_strength: int = 1,
    max_rows: Optional[int] = None,
    temperature: float = 0.1,
    verbose: bool = True,
) -> tuple[np.ndarray, list[dict], pd.DataFrame]:
    """Fill the merged impact matrix with one LLM call per source row.

    Intra-core blocks are left unchanged. By default only **cross-core**
    (off-block) columns are queried — this is the bridging experiment.

    Returns ``(M_filled, bridges, row_log_df)``.
    """
    import vester_core as vc

    model = model or getattr(vc, "DEFAULT_MODEL", "gpt-5-mini")
    try:
        from tqdm.auto import tqdm
    except ImportError:
        def tqdm(x, **_k):  # type: ignore[misc]
            return x

    var_ids = list(core.var_ids)
    idx = {vid: i for i, vid in enumerate(var_ids)}
    parent = {v["id"]: v.get("parent_core") or "" for v in core.variables}
    local_id = {
        v["id"]: v.get("local_id") or v["id"].split("__", 1)[-1]
        for v in core.variables
    }
    aliases = {}
    for v in core.variables:
        aliases[v["id"]] = v["id"]
        loc = v.get("local_id") or ""
        if loc:
            aliases[loc] = v["id"]

    M = np.array(core.M, dtype=float, copy=True)
    title = getattr(core, "narrative_title", None) or core.system_description.get(
        "narrative_title", core.label
    )

    sources = list(core.variables)
    if max_rows is not None:
        sources = sources[: int(max_rows)]

    bridges: list[dict] = []
    log_rows: list[dict] = []
    iterator = tqdm(sources, desc="row-fill", total=len(sources)) if verbose else sources

    for src in iterator:
        sid = src["id"]
        i = idx[sid]
        src_core = parent.get(sid, "")
        targets = []
        for t in core.variables:
            tid = t["id"]
            if tid == sid:
                continue
            if cross_core_only and parent.get(tid, "") == src_core:
                continue
            targets.append(t)
        if not targets:
            continue

        known_intra = []
        for t in core.variables:
            tid = t["id"]
            if tid == sid or parent.get(tid, "") != src_core:
                continue
            s = int(M[i, idx[tid]])
            if s:
                known_intra.append((tid, s))

        prompt = llm_row_fill_prompt(
            title, src, targets, known_intra=known_intra,
        )
        try:
            raw = vc.llm_json(
                client, model, prompt, system=system, temperature=temperature,
            )
        except Exception as e:
            if verbose:
                print(f"  row {sid}: LLM failed ({e})")
            log_rows.append({
                "source": sid, "n_targets": len(targets),
                "n_nonzero": 0, "error": str(e),
            })
            continue

        parsed = parse_row_impacts(
            raw, source_id=sid,
            valid_targets={t["id"] for t in targets},
            aliases=aliases,
        )
        n_nz = 0
        for t in targets:
            tid = t["id"]
            rec = parsed.get(tid) or {"strength": 0, "sign": "?", "mechanism": ""}
            strength = int(rec["strength"])
            j = idx[tid]
            M[i, j] = strength
            if strength >= min_strength:
                n_nz += 1
                if parent.get(tid, "") == src_core:
                    continue  # intra-core fill is recorded in M only
                conf = {1: 0.45, 2: 0.70, 3: 0.90}.get(strength, 0.5)
                bridges.append({
                    "source_core": src_core,
                    "target_core": parent.get(tid, ""),
                    "source_variable": local_id[sid],
                    "target_variable": local_id[tid],
                    "sign": rec.get("sign", "?"),
                    "strength": strength,
                    "confidence": conf,
                    "mechanism": rec.get("mechanism") or f"[RowFill] {sid} -> {tid} ({strength})",
                    "horizon": "rowfill",
                    "source_method": "RowFill",
                })
        if verbose:
            print(f"  {sid}: {n_nz}/{len(targets)} nonzero (strength>={min_strength})")
        log_rows.append({
            "source": sid, "n_targets": len(targets),
            "n_nonzero": n_nz, "error": "",
        })

    M = np.clip(M, 0, 3)
    log_df = pd.DataFrame(log_rows)
    return M, bridges, log_df
