"""build_debt_cache.py — Cache raw debt-candidate XBRL facts for offline reconciliation work.

Motivation: iterating on the total_debt SELECTION logic (which candidate to pick) should NOT
require re-fetching XBRL for the whole corpus (~3h). This builds a per-filing cache holding
    (a) the raw debt-candidate facts (concept, numeric_value, decimals, unit_ref, dimensions,
        instant date) that the extracted JSONs do NOT store, and
    (b) the validator inputs (total_assets, total_liabilities, net_assets, asset_coverage_ratio,
        interest_expense, total_expenses, amortization, period_months) — pulled from the existing
        extracted JSONs, since those are unaffected by the debt-selection bug.
so selection + validators can then run from the cache alone (see run_debt_recon.py).

Usage:
    uv run python src/validation/build_debt_cache.py            # subset from data/cache_subset.json
    uv run python src/validation/build_debt_cache.py --all      # every extracted filing
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
from edgar import set_identity, configure_http, Company

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "extraction"))
from bdc_xbrl import (  # noqa: E402
    FactSet, AGGREGATE_DEBT_CONCEPTS, DEBT_SUM_CONCEPTS, DEBT_INSTRUMENT_CONCEPTS,
    DEBT_INSTRUMENT_AXIS, EXPENSE_CONCEPTS,
)

INTEREST_CONCEPTS = list(EXPENSE_CONCEPTS["interest_expense"])

EDGAR_IDENTITY = "brianpmoriarty@gmail.com"
EXTRACTED = PROJECT_ROOT / "data" / "extracted"
CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "debt"
SUBSET = PROJECT_ROOT / "data" / "cache_subset.json"

RELEVANT_CONCEPTS = set(AGGREGATE_DEBT_CONCEPTS) | set(DEBT_SUM_CONCEPTS) | set(DEBT_INSTRUMENT_CONCEPTS)


def _gv(sec, k):
    x = (sec or {}).get(k) or {}
    return x.get("value") if isinstance(x, dict) else None


def validator_inputs_from_json(cik: str, form: str, date: str) -> dict | None:
    """Read the (debt-independent) validator inputs straight out of the extracted JSON."""
    fn = EXTRACTED / f"{cik}_{form}_{date}.json"
    if not fn.exists():
        return None
    d = json.loads(fn.read_text(encoding="utf-8"))
    bs, fe, inc, dl = (d.get("balance_sheet"), d.get("fees"),
                       d.get("income_statement"), d.get("distributions_leverage"))
    return dict(
        fund_name=d.get("fund_name"),
        period_months=d.get("period_months"),
        total_assets=_gv(bs, "total_assets"),
        total_liabilities=_gv(bs, "total_liabilities"),
        total_net_assets=_gv(bs, "total_net_assets"),
        asset_coverage_ratio=_gv(dl, "asset_coverage_ratio"),
        interest_expense=_gv(fe, "interest_expense"),
        total_expenses=_gv(inc, "total_expenses"),
        amortization=_gv(fe, "amortization_of_financing_costs"),
        prev_total_debt=_gv(bs, "total_debt"),
        prev_debt_raw=((bs or {}).get("total_debt") or {}).get("raw_text"),
    )


def debt_facts(facts: FactSet) -> list[dict]:
    """Every INSTANT fact for a debt-relevant concept, with the attributes selection needs."""
    df = facts.df
    dim_cols = facts._dim_cols
    rows = df[(df["concept"].isin(RELEVANT_CONCEPTS)) & (df["period_type"] == "instant")].copy()
    out = []
    for _, r in rows.iterrows():
        nv = r.get("numeric_value")
        if pd.isna(nv):
            continue
        ndim = int(sum(pd.notna(r[c]) for c in dim_cols))
        debt_member = r.get(DEBT_INSTRUMENT_AXIS) if DEBT_INSTRUMENT_AXIS in df.columns else None
        out.append(dict(
            concept=r["concept"],
            label=(str(r.get("label")) if pd.notna(r.get("label")) else None),
            numeric_value=float(nv),
            decimals=(None if pd.isna(r.get("decimals")) else str(r.get("decimals"))),
            unit_ref=(None if pd.isna(r.get("unit_ref")) else str(r.get("unit_ref"))),
            is_dimensioned=bool(r.get("is_dimensioned")),
            instant=FactSet._iso(r.get("period_instant")),
            ndim=ndim,
            debt_axis_member=(None if debt_member is None or pd.isna(debt_member) else str(debt_member)),
        ))
    return out


def interest_facts(facts: FactSet) -> list[dict]:
    """Every undimensioned DURATION fact for an interest-expense concept, with its period so the
    runner can compute months, detect YTD (span > ~1 quarter in a 10-Q), and run V6."""
    df = facts.df
    rows = df[(df["concept"].isin(INTEREST_CONCEPTS)) & (df["period_type"] == "duration")
              & (df["is_dimensioned"] == False)].copy()  # noqa: E712
    out = []
    for _, r in rows.iterrows():
        nv = r.get("numeric_value")
        if pd.isna(nv):
            continue
        ps, pe = FactSet._iso(r.get("period_start")), FactSet._iso(r.get("period_end"))
        months = None
        if ps and pe:
            try:
                months = round((pd.Timestamp(pe) - pd.Timestamp(ps)).days / 30.4)
            except Exception:
                months = None
        out.append(dict(concept=r["concept"], numeric_value=float(nv),
                        period_start=ps, period_end=pe, months=months,
                        label=(str(r.get("label")) if pd.notna(r.get("label")) else None)))
    return out


def build(keys: list[dict]) -> None:
    set_identity(EDGAR_IDENTITY)
    configure_http(use_system_certs=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    by_cik: dict[str, list[dict]] = {}
    for k in keys:
        by_cik.setdefault(str(k["cik"]).zfill(10), []).append(k)

    stats = {"written": 0, "skipped_exists": 0, "no_json": 0, "no_filing": 0, "errors": 0}
    for cik, ks in by_cik.items():
        wanted = {(k["form_type"], k["reporting_date"]) for k in ks}
        try:
            company = Company(int(cik))
        except Exception as ex:
            print(f"  {cik}: company load failed: {ex!r}")
            stats["errors"] += len(ks)
            continue
        # index filings per form by reporting date
        for form in sorted({f for f, _ in wanted}):
            try:
                filings = company.get_filings(form=form, amendments=False)
            except Exception:
                continue
            want_dates = {d for f, d in wanted if f == form}
            # Use the filings LIST dataframe (reportDate + positional access) so we never pay a
            # per-filing period_of_report network fetch just to find the wanted dates — that made
            # the corpus build ~4x slower (thousands of homepage lookups). filings[i] aligns with
            # row i of to_pandas() (verified), so no extra network to get the filing object.
            try:
                fdf = filings.to_pandas()
                col = next((c for c in ("reportDate", "report_date", "reportdate")
                            if c in list(fdf.columns)), None)
                report_dates = [str(v)[:10] for v in fdf[col].tolist()] if col else None
            except Exception:
                report_dates = None
            if not report_dates:
                continue
            for i, rd in enumerate(report_dates):
                if not want_dates:
                    break
                if rd not in want_dates:
                    continue
                want_dates.discard(rd)
                filing = filings[i]
                out_fn = CACHE_DIR / f"{cik}_{form}_{rd}.json"
                if out_fn.exists():   # resume: already cached
                    stats["skipped_exists"] += 1
                    continue
                inputs = validator_inputs_from_json(cik, form, rd)
                if inputs is None:
                    stats["no_json"] += 1
                    continue
                for attempt in range(3):
                    try:
                        xbrl = filing.xbrl()
                        fdf = xbrl.facts.query().with_dimensions().to_dataframe()
                        facts = FactSet(fdf, rd)
                        rec = dict(cik=cik, form_type=form, reporting_date=rd,
                                   inputs=inputs, facts=debt_facts(facts),
                                   interest_facts=interest_facts(facts))
                        out_fn.write_text(json.dumps(rec, indent=1), encoding="utf-8")
                        stats["written"] += 1
                        print(f"  cached {inputs['fund_name'][:28]:28s} {form} {rd} "
                              f"({len(rec['facts'])} facts)")
                        break
                    except Exception as ex:
                        if attempt < 2:
                            time.sleep(2 * (attempt + 1))
                            continue
                        print(f"  {cik} {form} {rd}: {ex!r}")
                        stats["errors"] += 1
                time.sleep(0.3)
            if want_dates:
                stats["no_filing"] += len(want_dates)

    print("\nCACHE BUILD SUMMARY")
    for k, v in stats.items():
        print(f"  {k:16s} {v}")
    print(f"  cache dir: {CACHE_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="cache every extracted filing")
    args = ap.parse_args()
    if args.all:
        keys = [{"cik": p.name.split("_")[0], "form_type": p.name.split("_")[1],
                 "reporting_date": p.name.split("_")[2].removesuffix(".json")}
                for p in sorted(EXTRACTED.glob("*.json")) if not p.name.startswith("_")]
    else:
        keys = json.loads(SUBSET.read_text())
    print(f"Building debt cache for {len(keys)} filings...")
    build(keys)
