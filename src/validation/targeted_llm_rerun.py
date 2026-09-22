"""
targeted_llm_rerun.py - Targeted LLM validation with pinned definitions.

Reruns LLM extraction only for:
- total_debt: 297 filings (WRONG + MISSING + sample)
- interest_expense: 750 filings (WRONG + MISSING + sample)

Uses AWS Bedrock Batch API with pinned definitions:
- Interest expense: 3-month for 10-Qs, 12-month for 10-Ks (not YTD)
- Debt: carrying amount (net of issuance costs)
- Sends only relevant statement (not full filing)
"""

import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _p in ("extraction", "validation"):
    sys.path.insert(0, str(PROJECT_ROOT / "src" / _p))

from edgar import set_identity, configure_http, Company

DATASET_DIR = PROJECT_ROOT / "data" / "dataset"
OUTPUT_CACHE = DATASET_DIR / "targeted_llm_rerun_cache.csv"

set_identity("brianpmoriarty@gmail.com")
configure_http(use_system_certs=True)


# Tool definition for structured output
DEBT_TOOL = {
    "name": "report_debt",
    "description": "Report the total debt (carrying amount) from the balance sheet",
    "inputSchema": {
        "json": {
            "type": "object",
            "properties": {
                "total_debt": {
                    "type": "number",
                    "description": "Total debt carrying amount (net of unamortized issuance costs). Sum all debt lines: lines of credit, notes payable, senior notes, subordinated debt, convertible debt, term loans, SBA debentures. Report in actual dollars, not thousands.",
                },
                "found": {
                    "type": "boolean",
                    "description": "Whether total debt was found in the statement",
                },
                "label": {
                    "type": "string",
                    "description": "The exact label/description from the filing for how debt is reported",
                },
            },
            "required": ["total_debt", "found", "label"],
        }
    },
}

INTEREST_TOOL = {
    "name": "report_interest_expense",
    "description": "Report interest expense for the PRIMARY PERIOD ONLY (not year-to-date)",
    "inputSchema": {
        "json": {
            "type": "object",
            "properties": {
                "interest_expense": {
                    "type": "number",
                    "description": "Interest expense for the PRIMARY PERIOD: 3 months for quarterly filings (10-Q), 12 months for annual filings (10-K). Do NOT report year-to-date or cumulative values. Include debt interest, credit facility fees, and financing cost amortization. Report in actual dollars, not thousands.",
                },
                "found": {
                    "type": "boolean",
                    "description": "Whether interest expense was found",
                },
                "label": {
                    "type": "string",
                    "description": "The exact label from the filing",
                },
                "period_months": {
                    "type": "integer",
                    "description": "The period length in months (should be 3 for 10-Q, 12 for 10-K)",
                },
            },
            "required": ["interest_expense", "found", "label", "period_months"],
        }
    },
}


def extract_xbrl_facts_table(filing, statement_type: str, target_months: int) -> str:
    """
    Extract XBRL facts as a clean table for LLM parsing.

    statement_type: 'balance_sheet' or 'statement_of_operations'
    target_months: expected period length (3 or 12)
    """
    try:
        xbrl = filing.xbrl()
        facts_df = xbrl.facts.query().with_dimensions().to_dataframe()
        reporting_date = filing.period_of_report.strftime("%Y-%m-%d")

        if statement_type == "balance_sheet":
            # Balance sheet: instant facts at reporting date
            filtered = facts_df[
                (facts_df["period_type"] == "instant") &
                (facts_df["is_dimensioned"] == False) &
                (facts_df["numeric_value"].notna())
            ].copy()

            filtered["instant_date"] = pd.to_datetime(filtered["period_instant"]).dt.strftime("%Y-%m-%d")
            filtered = filtered[filtered["instant_date"] == reporting_date]

            lines = ["BALANCE SHEET XBRL FACTS", f"As of: {reporting_date}", "=" * 80]
            for _, row in filtered.iterrows():
                concept = row["concept"]
                label = row.get("label", concept.split(":")[-1])
                value = row["numeric_value"]
                lines.append(f"{label}: ${value:,.0f}")

            return "\n".join(lines)

        elif statement_type == "statement_of_operations":
            # Statement of operations: duration facts
            filtered = facts_df[
                (facts_df["period_type"] == "duration") &
                (facts_df["is_dimensioned"] == False) &
                (facts_df["numeric_value"].notna())
            ].copy()

            # Calculate period length in months
            filtered["period_start_dt"] = pd.to_datetime(filtered["period_start"])
            filtered["period_end_dt"] = pd.to_datetime(filtered["period_end"])
            filtered["period_months"] = ((filtered["period_end_dt"] - filtered["period_start_dt"]).dt.days / 30.44).round()

            # Filter to target period length only
            filtered = filtered[filtered["period_months"] == target_months].copy()

            if filtered.empty:
                return f"No {target_months}-month duration facts found"

            lines = [
                "STATEMENT OF OPERATIONS XBRL FACTS",
                f"Period: {target_months} months ending {reporting_date}",
                "=" * 80
            ]
            for _, row in filtered.iterrows():
                concept = row["concept"]
                label = row.get("label", concept.split(":")[-1])
                value = row["numeric_value"]
                period_start = row["period_start_dt"].strftime("%Y-%m-%d")
                period_end = row["period_end_dt"].strftime("%Y-%m-%d")
                lines.append(f"{label} ({period_start} to {period_end}): ${value:,.0f}")

            return "\n".join(lines)

    except Exception as e:
        return f"Error extracting facts: {str(e)}"


def check_filing_debt(cik: str, form_type: str, reporting_date: str) -> dict:
    """Check total_debt for a single filing using LLM."""

    try:
        # Fetch filing
        company = Company(int(cik))
        filings = company.get_filings(form=form_type)

        target_filing = None
        for f in filings:
            if reporting_date in str(f.period_of_report):
                target_filing = f
                break

        if not target_filing:
            return {
                "cik": cik,
                "form_type": form_type,
                "reporting_date": reporting_date,
                "field": "total_debt",
                "llm_value": None,
                "llm_found": False,
                "llm_label": None,
                "error": "Filing not found",
            }

        # Extract balance sheet only
        balance_sheet = extract_xbrl_facts_table(target_filing, "balance_sheet", None)

        # Call LLM with pinned definition
        import boto3
        runtime = boto3.client("bedrock-runtime", region_name="us-east-1")

        prompt = f"""You are reviewing a BDC (Business Development Company) balance sheet.

Report the TOTAL DEBT CARRYING AMOUNT as of {reporting_date}.

Definition: Total debt is the sum of ALL debt obligations reported on the balance sheet, measured at CARRYING AMOUNT (net of unamortized debt issuance costs or discounts). Include:
- Lines of credit / revolving credit facilities
- Notes payable
- Senior notes
- Subordinated debt / junior notes
- Convertible debt
- Term loans
- SBA debentures
- Any other borrowings

Do NOT include:
- Accounts payable
- Accrued expenses
- Other non-debt liabilities

Balance Sheet:
{balance_sheet}

Use the report_debt tool to provide your answer."""

        response = runtime.converse(
            modelId="us.anthropic.claude-sonnet-5",
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            toolConfig={
                "tools": [{"toolSpec": DEBT_TOOL}],
                "toolChoice": {"tool": {"name": "report_debt"}},
            },
        )

        # Extract tool use
        content = response["output"]["message"]["content"]
        for block in content:
            if "toolUse" in block:
                result = block["toolUse"]["input"]
                return {
                    "cik": cik,
                    "form_type": form_type,
                    "reporting_date": reporting_date,
                    "field": "total_debt",
                    "llm_value": result.get("total_debt"),
                    "llm_found": result.get("found"),
                    "llm_label": result.get("label"),
                    "error": None,
                }

        return {
            "cik": cik,
            "form_type": form_type,
            "reporting_date": reporting_date,
            "field": "total_debt",
            "llm_value": None,
            "llm_found": False,
            "llm_label": None,
            "error": "No tool use in response",
        }

    except Exception as e:
        return {
            "cik": cik,
            "form_type": form_type,
            "reporting_date": reporting_date,
            "field": "total_debt",
            "llm_value": None,
            "llm_found": False,
            "llm_label": None,
            "error": str(e),
        }


def check_filing_interest(cik: str, form_type: str, reporting_date: str) -> dict:
    """Check interest_expense for a single filing using LLM."""

    try:
        # Fetch filing
        company = Company(int(cik))
        filings = company.get_filings(form=form_type)

        target_filing = None
        for f in filings:
            if reporting_date in str(f.period_of_report):
                target_filing = f
                break

        if not target_filing:
            return {
                "cik": cik,
                "form_type": form_type,
                "reporting_date": reporting_date,
                "field": "interest_expense",
                "llm_value": None,
                "llm_found": False,
                "llm_label": None,
                "llm_period_months": None,
                "error": "Filing not found",
            }

        # Extract statement of operations only (filtered to expected period length)
        expected_months = 12 if form_type == "10-K" else 3
        operations = extract_xbrl_facts_table(target_filing, "statement_of_operations", expected_months)

        # Call LLM with pinned definition
        import boto3
        runtime = boto3.client("bedrock-runtime", region_name="us-east-1")

        prompt = f"""You are reviewing a BDC (Business Development Company) statement of operations for a {form_type} filing.

The XBRL facts below have been PRE-FILTERED to show ONLY {expected_months}-month period facts. Report the interest expense from these facts.

Definition: Interest expense is the total interest and debt-related costs for the {expected_months}-month period:
- Interest on debt (all types: lines of credit, notes, senior debt, subordinated debt)
- Credit facility fees
- Amortization of debt issuance costs (if included in interest expense)

CRITICAL: For {form_type} filings, report ONLY the {expected_months}-month period:
- 10-Q (quarterly): Report the 3-month period (e.g., "three months ended")
- 10-K (annual): Report the 12-month period

Do NOT report:
- Six months ended (for Q2 10-Qs)
- Nine months ended (for Q3 10-Qs)
- Other cumulative/year-to-date amounts

Statement of Operations:
{operations}

Use the report_interest_expense tool to provide your answer."""

        response = runtime.converse(
            modelId="us.anthropic.claude-sonnet-5",
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            toolConfig={
                "tools": [{"toolSpec": INTEREST_TOOL}],
                "toolChoice": {"tool": {"name": "report_interest_expense"}},
            },
        )

        # Extract tool use
        content = response["output"]["message"]["content"]
        for block in content:
            if "toolUse" in block:
                result = block["toolUse"]["input"]
                return {
                    "cik": cik,
                    "form_type": form_type,
                    "reporting_date": reporting_date,
                    "field": "interest_expense",
                    "llm_value": result.get("interest_expense"),
                    "llm_found": result.get("found"),
                    "llm_label": result.get("label"),
                    "llm_period_months": result.get("period_months"),
                    "error": None,
                }

        return {
            "cik": cik,
            "form_type": form_type,
            "reporting_date": reporting_date,
            "field": "interest_expense",
            "llm_value": None,
            "llm_found": False,
            "llm_label": None,
            "llm_period_months": None,
            "error": "No tool use in response",
        }

    except Exception as e:
        return {
            "cik": cik,
            "form_type": form_type,
            "reporting_date": reporting_date,
            "field": "interest_expense",
            "llm_value": None,
            "llm_found": False,
            "llm_label": None,
            "llm_period_months": None,
            "error": str(e),
        }


def run_targeted_rerun(field: str, max_filings: int = None):
    """Run targeted LLM rerun for a specific field."""

    # Load rerun list
    if field == "total_debt":
        rerun_list = pd.read_csv(DATASET_DIR / "llm_rerun_total_debt.csv")
    elif field == "interest_expense":
        rerun_list = pd.read_csv(DATASET_DIR / "llm_rerun_interest_expense.csv")
    else:
        raise ValueError(f"Unknown field: {field}")

    if max_filings:
        rerun_list = rerun_list.head(max_filings)

    print(f"Running targeted LLM rerun for {field}")
    print(f"Total filings: {len(rerun_list)}")
    print()

    # Load existing cache
    if OUTPUT_CACHE.exists():
        cache_df = pd.read_csv(OUTPUT_CACHE)
        cache = set(zip(cache_df["cik"], cache_df["form_type"], cache_df["reporting_date"], cache_df["field"]))
    else:
        cache = set()
        cache_df = pd.DataFrame()

    results = []

    for idx, row in rerun_list.iterrows():
        cik = str(row["cik"]).zfill(10)
        form_type = row["form_type"]
        reporting_date = row["reporting_date"]

        # Skip if already in cache
        if (cik, form_type, reporting_date, field) in cache:
            print(f"[{idx+1}/{len(rerun_list)}] CACHED: {cik} {form_type} {reporting_date}")
            continue

        print(f"[{idx+1}/{len(rerun_list)}] Checking {cik} {form_type} {reporting_date}...")

        if field == "total_debt":
            result = check_filing_debt(cik, form_type, reporting_date)
        else:
            result = check_filing_interest(cik, form_type, reporting_date)

        results.append(result)

        # Save to cache every 10 filings
        if len(results) % 10 == 0:
            new_results = pd.DataFrame(results)
            updated_cache = pd.concat([cache_df, new_results], ignore_index=True)
            updated_cache.to_csv(OUTPUT_CACHE, index=False)
            print(f"  Saved {len(results)} results to cache")

    # Final save
    if results:
        new_results = pd.DataFrame(results)
        updated_cache = pd.concat([cache_df, new_results], ignore_index=True)
        updated_cache.to_csv(OUTPUT_CACHE, index=False)
        print(f"\nCompleted. Saved {len(results)} new results.")
    else:
        print("\nNo new results (all cached).")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--field", required=True, choices=["total_debt", "interest_expense"])
    parser.add_argument("--max-filings", type=int, help="Limit number of filings (for testing)")

    args = parser.parse_args()

    run_targeted_rerun(args.field, args.max_filings)
