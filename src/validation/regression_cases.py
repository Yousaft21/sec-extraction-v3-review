"""Regression tests: extract specific filings and print the three fields, to confirm the
bdc_xbrl.py fixes behave on the hand-verified cases before a full re-extraction."""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path("src/extraction").resolve()))
warnings.filterwarnings("ignore")

from edgar import set_identity, configure_http, Company
import bdc_xbrl as B

set_identity("brianpmoriarty@gmail.com")
configure_http(use_system_certs=True)

# (cik, form, reporting_date, note, expected)
CASES = [
    ("1911066", "10-Q", "2023-09-30", "Nuveen Churchill PCAP debt: expect ~120.75M (principal, not 240.9M double-count)"),
    ("1370755", "10-Q", "2026-06-30", "BlackRock TCP IE: expect ~14.996M (3mo total, not 28.56M YTD)"),
    ("1280784", "10-Q", "2023-09-30", "Hercules IE: expect 18.952M (total InterestExpense, not 16.428M debt-only)"),
    ("1747172", "10-Q", "2024-06-30", "Kayne Anderson debt: expect ~613.5M (was 75M undercount)"),
    ("17313",   "10-Q", "2023-12-31", "Capital Southwest debt: expect ~677.8M (pipeline was RIGHT; must NOT jump to 872.8M)"),
    ("1572694", "10-Q", "2023-03-31", "Goldman IE: expect ~27.264M (custom concept discovery, not 7.8M axis)"),
]

for cik, form, rd, note in CASES:
    try:
        company = Company(int(cik))
        filing = None
        for f in company.get_filings(form=form):
            if rd in str(f.period_of_report):
                filing = f; break
        if filing is None:
            print(f"[{cik} {form} {rd}] FILING NOT FOUND\n  {note}\n"); continue
        e = B.extract_filing(company, filing, str(int(cik)).zfill(10), form)
        B.compute_derived(e)
        bs, fe, dv = e.balance_sheet, e.fees, e.derived
        print(f"[{company.name} {form} {rd}]")
        print(f"  {note}")
        def s(fact):
            v = fact.value
            return (f"{v:,.0f}" if v is not None else "NULL") + f" (conf={fact.confidence})"
        print(f"  total_debt       = {s(bs.total_debt)}")
        print(f"    raw: {bs.total_debt.raw_text}")
        print(f"  total_net_assets = {s(bs.total_net_assets)}")
        print(f"  interest_expense = {s(fe.interest_expense)}")
        print(f"    raw: {fe.interest_expense.raw_text}")
        print(f"  leverage_ratio   = {dv.leverage_ratio.value} (conf={dv.leverage_ratio.confidence})")
        print()
    except Exception as ex:
        print(f"[{cik} {form} {rd}] ERROR: {ex!r}\n")
