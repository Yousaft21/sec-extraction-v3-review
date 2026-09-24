"""patch_debt_from_cache.py — apply the canonical bdc_xbrl.select_total_debt to the debt cache and
patch total_debt (+ recompute leverage_ratio / net_debt / asset_coverage_pct, and a net-assets
sign-fix) into data/extracted/*.json — WITHOUT re-running the ~3h XBRL extraction.

Pipeline per filing (all inputs from cache; selection is the same function live extraction uses):
  1. build_candidates_from_cache -> select_total_debt(..., prior_debt, interest_reliable)
     - prior_debt: previous chronological filing's newly-selected debt (average-debt reject).
     - interest_reliable: interest is not YTD (per-row proxy for V6) -> else don't reject on it.
  2. patch total_debt Fact (value/source/confidence/raw_text) in the JSON.
  3. recompute derived leverage_ratio, net_debt, asset_coverage_pct from the patched debt.
  4. net-assets sign-fix: if net assets is negative but |net assets| ~= (TA - TL) > 0, flip sign.

Run:  uv run python src/validation/patch_debt_from_cache.py [--dry-run]
Writes data/dataset/debt_patch_report.csv and (unless --dry-run) patches the JSONs in place.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "extraction"))
sys.path.insert(0, str(PROJECT_ROOT / "src" / "validation"))
from bdc_xbrl import select_total_debt, SBIC_CIKS  # noqa: E402
import debt_recon as dr  # noqa: E402

CACHE = PROJECT_ROOT / "data" / "cache" / "debt"
EXTRACTED = PROJECT_ROOT / "data" / "extracted"
REPORT = PROJECT_ROOT / "data" / "dataset" / "debt_patch_report.csv"


def _select(rec, prior_debt):
    inp = rec["inputs"]
    ic = dr.interest_context(rec)
    cands = dr.build_candidates_from_cache(rec)
    fact = select_total_debt(
        cands,
        total_assets=inp.get("total_assets"),
        total_liabilities=inp.get("total_liabilities"),
        coverage=inp.get("asset_coverage_ratio"),
        interest_expense=ic["value"],
        target_months=ic["target_months"],
        is_sbic=str(rec["cik"]).zfill(10) in SBIC_CIKS,
        prior_debt=prior_debt,
        interest_reliable=not ic["is_ytd"],
    )
    return fact, ic


def select_all(recs: dict) -> dict:
    """Two-pass selection so the reject filter can use AVERAGE debt (prior quarter-end + current).
    Pass 1: prior_debt=None. Pass 2: prior_debt = pass-1 debt of the previous chronological filing
    for that CIK."""
    by_cik: dict[str, list] = {}
    for key, rec in recs.items():
        by_cik.setdefault(key[0], []).append(key)
    for cik in by_cik:
        by_cik[cik].sort(key=lambda k: k[2])  # by reporting_date

    pass1 = {k: _select(recs[k], None)[0].value for k in recs}
    out = {}
    for cik, keys in by_cik.items():
        prev_debt = None
        for k in keys:
            fact, ic = _select(recs[k], prev_debt)
            out[k] = {"fact": fact, "ic": ic}
            if fact.value is not None:
                prev_debt = fact.value  # carry forward as next filing's prior quarter-end
    return out


def _ratio(a, b):
    return (a / b) if (a is not None and b not in (None, 0)) else None


def patch_json(fn: Path, fact, dry=False) -> dict:
    d = json.loads(fn.read_text(encoding="utf-8"))
    bs = d.get("balance_sheet") or {}
    der = d.get("derived") or {}
    td = bs.get("total_debt") or {}
    old = td.get("value")

    ta = (bs.get("total_assets") or {}).get("value")
    tl = (bs.get("total_liabilities") or {}).get("value")
    na_node = bs.get("total_net_assets") or {}
    tna = na_node.get("value")
    cash = (bs.get("cash_and_equivalents") or {}).get("value")

    # net-assets sign-fix from TA/TL identity (no XBRL): flip a negative NA that matches +(TA-TL).
    na_fixed = False
    if (tna is not None and ta is not None and tl is not None and tna < 0
            and (ta - tl) > 0 and abs(abs(tna) - (ta - tl)) / (ta - tl) < 0.02):
        tna = abs(tna)
        na_node["value"] = tna
        na_node["raw_text"] = (na_node.get("raw_text") or "") + " (sign-fixed vs TA-TL, patch)"
        na_fixed = True

    new = fact.value
    # V7 (mirror live extraction): debt == 0 while interest expense > 0 is impossible — the debt
    # total was MISSED under a concept we don't map, not genuinely zero. Null it with a flag.
    ie = ((d.get("fees") or {}).get("interest_expense") or {}).get("value")
    if new == 0 and ie is not None and ie > 0:
        new = None
        fact_raw = "debt=0 with interest>0 -> MISSING (concept-map gap)"
    else:
        fact_raw = fact.raw_text
    td["value"] = new
    td["source"] = getattr(fact.source, "value", fact.source) if fact.source else "xbrl"
    td["confidence"] = None if new is None else fact.confidence
    td["raw_text"] = fact_raw
    bs["total_debt"] = td

    # recompute derived from patched debt
    def mk(v):
        return {"value": v, "source": "computed", "confidence": 0.95, "raw_text": None} \
            if v is not None else {"value": None, "source": None, "confidence": None,
                                   "raw_text": None}
    der["leverage_ratio"] = mk(_ratio(new, tna))
    der["net_debt"] = mk((new - cash) if (new is not None and cash is not None) else None)
    der["asset_coverage_pct"] = mk(((ta - (tl - new)) / new)
                                   if (None not in (ta, tl, new) and new) else None)
    d["balance_sheet"] = bs
    d["derived"] = der
    if not dry:
        fn.write_text(json.dumps(d, indent=2), encoding="utf-8")
    return {"old": old, "new": new, "na_fixed": na_fixed}


def main(dry=False):
    recs = {}
    for fn in CACHE.glob("*.json"):
        r = json.loads(fn.read_text(encoding="utf-8"))
        recs[(str(r["cik"]).zfill(10), r["form_type"], r["reporting_date"])] = r
    print(f"cache filings: {len(recs)}")
    selected = select_all(recs)

    rows = []
    patched = missing_json = 0
    for k, sel in selected.items():
        cik, form, rd = k
        fn = EXTRACTED / f"{cik}_{form}_{rd}.json"
        if not fn.exists():
            missing_json += 1
            continue
        res = patch_json(fn, sel["fact"], dry=dry)
        patched += 1
        rows.append(dict(cik=cik, form=form, date=rd,
                         fund_name=recs[k]["inputs"].get("fund_name"),
                         old_debt=res["old"], new_debt=res["new"],
                         na_sign_fixed=res["na_fixed"],
                         is_ytd_interest=sel["ic"]["is_ytd"],
                         v2=dr.v2_check(sel["fact"].value, recs[k]),
                         note=sel["fact"].raw_text))
    df = pd.DataFrame(rows)
    df.to_csv(REPORT, index=False)
    changed = df[(df["old_debt"].notna() != df["new_debt"].notna()) |
                 ((df["old_debt"].notna() & df["new_debt"].notna()) &
                  ((df["old_debt"] - df["new_debt"]).abs() > 1))]
    print(f"patched: {patched} | missing JSON: {missing_json} | changed total_debt: {len(changed)}"
          f" | NA sign-fixed: {int(df['na_sign_fixed'].sum())}"
          f"{'  (DRY RUN)' if dry else ''}")
    print(f"report: {REPORT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    main(dry=args.dry_run)
