"""debt_recon.py — cache-side helpers for the debt-leverage rework.

Selection logic itself lives in bdc_xbrl.select_total_debt (the single source of truth, used by
both live extraction and the cache patch). This module only:
  * build_candidates_from_cache(rec) — reconstruct the SAME candidate structure select_total_debt
    expects, from cached raw facts (no network).
  * interest_context(rec) — the reporting-period interest value + whether it looks YTD, so the
    caller can gate the reject filter (directive: don't reject debt on an unreliable interest).
  * v2_check(debt, rec) — one-sided V2 for SBIC filers, two-sided otherwise.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "extraction"))
from bdc_xbrl import (  # noqa: E402,F401  (re-exported for callers)
    select_total_debt, debt_implied, SBIC_CIKS,
    AGGREGATE_DEBT_CONCEPTS, DEBT_GROUPS_FOR_SUM, DEBT_INSTRUMENT_CONCEPTS,
)

V2_PASS_REL = 0.10
V2_SBIC_TOL = 0.05


def _rollup(vals: list[float]) -> float:
    """One member == sum of the others -> that member alone (rollup subtotal); else sum all."""
    if len(vals) == 1:
        return vals[0]
    total = sum(vals)
    if len(vals) >= 3:
        mx = max(vals)
        if vals.count(mx) == 1:
            rest = total - mx
            if rest > 0 and abs(mx - rest) / rest < 0.01:
                return mx
    return total


def build_candidates_from_cache(rec: dict) -> list[dict]:
    """Reconstruct debt candidates from cached facts. Mirrors bdc_xbrl._debt_candidates_from_facts
    (aggregate totals; grouped component sum via DEBT_GROUPS_FOR_SUM; per-instrument axis rollup).
    Axis values are left RAW — select_total_debt applies scale-normalization."""
    facts = rec["facts"]
    rd = rec["reporting_date"]

    def undim(concept):
        vs = [f for f in facts if f["concept"] == concept
              and not f["is_dimensioned"] and f["instant"] == rd
              and f["numeric_value"] is not None]
        return vs[0]["numeric_value"] if vs else None

    cands: list[dict] = []
    for i, concept in enumerate(AGGREGATE_DEBT_CONCEPTS):
        v = undim(concept)
        if v is not None:
            cands.append({"kind": "total", "priority": i, "label": concept.split(":")[-1],
                          "value": float(v), "note": concept.split(":")[-1]})
    group_totals, parts = {}, []
    for gname, concepts in DEBT_GROUPS_FOR_SUM.items():
        best_v, best_c = None, None
        for concept in concepts:
            v = undim(concept)
            if v is not None and (best_v is None or v > best_v):
                best_v, best_c = v, concept.split(":")[-1]
        if best_v is not None:
            group_totals[gname] = best_v
            parts.append(f"{gname}:{best_c}={best_v:,.0f}")
    if group_totals:
        cands.append({"kind": "component_sum", "priority": 99, "label": "components",
                      "value": float(sum(group_totals.values())),
                      "note": "grouped[" + " + ".join(parts) + "]"})
    for concept in DEBT_INSTRUMENT_CONCEPTS:
        seen, vals = set(), []
        for f in facts:
            if (f["concept"] == concept and f["ndim"] == 1 and f["debt_axis_member"]
                    and f["instant"] == rd and f["numeric_value"] is not None
                    and f["debt_axis_member"] not in seen):
                seen.add(f["debt_axis_member"])
                vals.append(f["numeric_value"])
        if vals:
            cands.append({"kind": "axis", "priority": 98, "label": concept.split(":")[-1],
                          "value": float(_rollup(vals)), "note": concept.split(":")[-1]})
            break
    return cands


def interest_context(rec: dict) -> dict:
    """Reporting-period interest for this filing + whether it looks YTD.
    target_months = 12 for a 10-K else 3. is_ytd is True when NO cached interest duration fact
    ends at the reporting date with ~target months (i.e. only a longer, year-to-date span exists),
    so the caller should NOT reject a debt value on this interest (flag both instead)."""
    target = 12 if rec["form_type"] == "10-K" else 3
    rd = rec["reporting_date"]
    facts = rec.get("interest_facts", []) or []
    at_date = [f for f in facts if f.get("period_end") == rd and f.get("months") is not None]
    matched = [f for f in at_date if target - 1 <= f["months"] <= target + 1]
    value = rec["inputs"].get("interest_expense")
    is_ytd = bool(at_date) and not matched
    return {"target_months": target, "value": value, "is_ytd": is_ytd}


def v2_check(debt, rec: dict) -> str:
    inp = rec["inputs"]
    implied = debt_implied(inp.get("total_assets"), inp.get("total_liabilities"),
                           inp.get("asset_coverage_ratio"))
    if implied is None:
        return "no_coverage_or_insufficient"
    if debt is None:
        return "no_debt"
    if str(rec["cik"]).zfill(10) in SBIC_CIKS:
        return "PASS(sbic>=implied)" if debt >= implied * (1 - V2_SBIC_TOL) else "FLAG(sbic<implied)"
    rel = abs(debt - implied) / implied if implied else None
    return "PASS" if (rel is not None and rel <= V2_PASS_REL) else "FAIL"
