"""
pik_periods.py — every tagged PIK income fact with the EXACT period it covers.

Deliberately does NOT derive, allocate, or re-base anything. BDCs report on
incompatible schedules (Opportunistic Credit files 6 months ended 30 Sep then 12
months ended 31 Mar; Carlyle files 6 months ended 30 Jun then 12 months ended
31 Dec; Jefferies tags both 3- and 6-month columns), so forcing those onto a common
calendar-quarter grid is what produces the mislabelled figures seen in vendor data.

Why the period is trustworthy here: XBRL carries period_start / period_end on the
fact itself. There is no column header to interpret and no "in thousands" footnote
to apply - XBRL numeric values are already in units.

payment_in_kind_percent is computed ONLY against a total_investment_income fact
covering the IDENTICAL window; otherwise it is left blank. A ratio taken from a
6-month numerator over a 3-month denominator is worse than no ratio.

Reads:   data/fund_universe.csv, EDGAR XBRL (live)
Writes:  data/dataset/pik_by_period.csv

Run:  uv run python src/analysis/pik_periods.py
      uv run python src/analysis/pik_periods.py --max-funds 3   # smoke test
"""

from __future__ import annotations

import argparse
import csv
import datetime
import sys
import time
from pathlib import Path

import pandas as pd
from edgar import set_identity, configure_http, Company

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "extraction"))
sys.path.insert(0, str(PROJECT_ROOT / "src" / "schema"))
from bdc_xbrl import INCOME_CONCEPTS  # noqa: E402  (concept lists stay single-sourced)

EDGAR_IDENTITY = "brianpmoriarty@gmail.com"
UNIVERSE_FILE = PROJECT_ROOT / "data" / "fund_universe.csv"
OUT_DIR = PROJECT_ROOT / "data" / "dataset"
OUT_FILE = OUT_DIR / "pik_by_period.csv"

FORMS = ["10-K", "10-Q"]
SINCE_YEAR = 2016
API_PAUSE_SECONDS = 0.3

# The line on the face of the statement of operations ("Payment-in-kind interest
# income"). The other two are carried alongside because BDC PIK tagging is
# inconsistent - some filers book PIK as dividends, some fold both into one line.
PIK_INTEREST = "us-gaap:InterestIncomeOperatingPaidInKind"
PIK_DIVIDEND = "us-gaap:DividendIncomeOperatingPaidInKind"
PIK_COMBINED = "us-gaap:InterestAndDividendIncomeOperatingPaidInKind"
TII_CONCEPTS = INCOME_CONCEPTS["total_investment_income"]

COLUMNS = [
    "cik", "name", "period_start", "period_end",
    "payment_in_kind_amount", "payment_in_kind_percent", "total_investment_income_amount",
    # Provenance so any row traces back to the face of a filing.
    "period_months", "pik_dividend_amount", "pik_combined_amount",
    "source_form", "source_period_end", "accession_no", "n_sources",
    # A later filing's comparative column sometimes restates the same window. The
    # as-filed figure is kept as the primary; the restatement is carried, not discarded.
    "values_disagree", "restated_amount", "restated_source_period_end",
]


def _iso(v) -> str:
    return str(v)[:10] if v is not None else ""


def _months(start: str, end: str) -> int | None:
    try:
        a = datetime.date.fromisoformat(start)
        b = datetime.date.fromisoformat(end)
        return round((b - a).days / 30.44)
    except Exception:
        return None


def bdc_funds() -> list[dict]:
    """BDC funds with a CIK - same selection as run_extraction.bdc_funds()."""
    df = pd.read_csv(UNIVERSE_FILE, dtype={"cik": str})
    df["cik"] = df["cik"].fillna("").str.strip()
    mask = (df["vehicle_type"].isin(["Unlisted BDC", "Listed BDC", "Deregistered BDC"])
            | df["category"].eq("bdc")) & df["cik"].ne("")
    return (df[mask][["cik", "fund_name"]].drop_duplicates("cik")
            .sort_values("fund_name").to_dict("records"))


def duration_values(facts: pd.DataFrame, concepts: list[str]) -> dict:
    """{(period_start, period_end): value} for undimensioned duration facts."""
    rows = facts[
        facts["concept"].isin(concepts)
        & (facts["is_dimensioned"] == False)  # noqa: E712
        & (facts["period_type"] == "duration")
        & facts["numeric_value"].notna()
    ]
    out = {}
    for r in rows.itertuples(index=False):
        key = (_iso(r.period_start), _iso(r.period_end))
        if key[0] and key[1]:
            out.setdefault(key, float(r.numeric_value))
    return out


def facts_for(filing) -> pd.DataFrame | None:
    for attempt in range(3):
        try:
            xbrl = filing.xbrl()
            if xbrl is None:
                return None
            return xbrl.facts.query().with_dimensions().to_dataframe()
        except Exception as exc:
            text = str(exc).lower()
            transient = any(w in text for w in
                            ("timeout", "connect", "temporarily", "reset", "getaddrinfo"))
            if attempt == 2 or not transient:
                return None
            time.sleep(2 ** attempt)
    return None


def collect(max_funds=None, since_year=SINCE_YEAR) -> tuple[list[dict], list[str]]:
    funds = bdc_funds()
    if max_funds:
        funds = funds[:max_funds]
    print(f"BDC funds to scan: {len(funds)} | since {since_year} | forms {FORMS}\n")

    # Keyed on the period, not the filing: the same window reappears as a
    # comparative column in later filings.
    by_period: dict[tuple, dict] = {}
    failed: list[str] = []

    for i, fund in enumerate(funds, 1):
        cik, name = fund["cik"], fund["fund_name"]
        try:
            company = Company(int(cik))
            filings = company.get_filings(form=FORMS, amendments=False)
        except Exception as exc:
            failed.append(f"{cik} {name}: get_filings failed - {exc}")
            # flush: stdout is block-buffered when piped, which makes a long run look hung.
            print(f"  [{i}/{len(funds)}] {name[:42]:<42} FUND FAILED: {exc}", flush=True)
            continue

        n_rows = 0
        for filing in filings:
            try:
                if int(str(filing.filing_date)[:4]) < since_year:
                    continue
            except Exception:
                continue
            facts = facts_for(filing)
            time.sleep(API_PAUSE_SECONDS)
            if facts is None or facts.empty:
                continue

            pik = duration_values(facts, [PIK_INTEREST])
            if not pik:
                continue
            div = duration_values(facts, [PIK_DIVIDEND])
            comb = duration_values(facts, [PIK_COMBINED])
            tii = duration_values(facts, TII_CONCEPTS)
            rep = _iso(filing.period_of_report)

            for (start, end), amount in pik.items():
                total = tii.get((start, end))
                key = (cik, start, end)
                row = {
                    "cik": cik, "name": name,
                    "period_start": start, "period_end": end,
                    "payment_in_kind_amount": amount,
                    "payment_in_kind_percent": (amount / total) if total else None,
                    "total_investment_income_amount": total,
                    "period_months": _months(start, end),
                    "pik_dividend_amount": div.get((start, end)),
                    "pik_combined_amount": comb.get((start, end)),
                    "source_form": filing.form,
                    "source_period_end": rep,
                    "accession_no": str(filing.accession_no),
                    "n_sources": 1,
                    "values_disagree": False,
                    "restated_amount": None,
                    "restated_source_period_end": None,
                }
                prior = by_period.get(key)
                if prior is None:
                    by_period[key] = row
                    n_rows += 1
                    continue

                prior["n_sources"] += 1
                # Prefer the as-filed original (the filing whose own period IS this
                # window) as the primary; anything later is a restatement.
                incoming_is_asfiled = rep == end
                prior_is_asfiled = prior["source_period_end"] == prior["period_end"]
                if incoming_is_asfiled and not prior_is_asfiled:
                    row["n_sources"] = prior["n_sources"]
                    row["restated_amount"] = prior["payment_in_kind_amount"]
                    row["restated_source_period_end"] = prior["source_period_end"]
                    row["values_disagree"] = abs(prior["payment_in_kind_amount"] - amount) > 1.0
                    by_period[key] = row
                elif abs(prior["payment_in_kind_amount"] - amount) > 1.0:
                    prior["values_disagree"] = True
                    # Keep the most recently reported restatement.
                    if (prior["restated_source_period_end"] or "") < rep:
                        prior["restated_amount"] = amount
                        prior["restated_source_period_end"] = rep
        print(f"  [{i}/{len(funds)}] {name[:42]:<42} periods={n_rows}", flush=True)

    return list(by_period.values()), failed


def run(max_funds=None, since_year=SINCE_YEAR) -> None:
    set_identity(EDGAR_IDENTITY)
    configure_http(use_system_certs=True)  # OS cert store -> works behind corporate SSL

    rows, failed = collect(max_funds, since_year)
    rows.sort(key=lambda r: (r["name"], r["period_end"], r["period_start"]))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with OUT_FILE.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)

    df = pd.DataFrame(rows)
    print("\n" + "=" * 50)
    print("RUN SUMMARY")
    print(f"  rows (fund-periods)   {len(rows)}")
    if len(df):
        print(f"  funds with any PIK    {df['cik'].nunique()}")
        print(f"  percent computable    {int(df['payment_in_kind_percent'].notna().sum())}"
              f"  (blank = no matching total_investment_income for that window)")
        print(f"  restated (disagree)   {int(df['values_disagree'].sum())}")
        print("  period lengths tagged by filers:")
        for m, n in df["period_months"].value_counts().sort_index().items():
            print(f"    {int(m):>2} months  {n}")
    # A partial run must be loud: a failed get_filings() drops a whole fund silently.
    print(f"  FUNDS THAT FAILED     {len(failed)}")
    for f in failed:
        print(f"    {f}")
    print(f"\nWrote {OUT_FILE}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-funds", type=int, default=None)
    ap.add_argument("--since-year", type=int, default=SINCE_YEAR)
    args = ap.parse_args()
    run(max_funds=args.max_funds, since_year=args.since_year)
