"""
targeted_llm_rerun_v2.py - Targeted LLM validation with pinned definitions (FIXED).

Uses the working Bedrock format from validate_debt_leverage.py.
"""

import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import boto3
from botocore.config import Config

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _p in ("extraction", "validation"):
    sys.path.insert(0, str(PROJECT_ROOT / "src" / _p))

from edgar import set_identity, configure_http, Company

DATASET_DIR = PROJECT_ROOT / "data" / "dataset"
OUTPUT_CACHE = DATASET_DIR / "targeted_llm_rerun_cache.csv"

set_identity("brianpmoriarty@gmail.com")
configure_http(use_system_certs=True)

MODEL_ID = "us.anthropic.claude-sonnet-5"


def _bedrock_client():
    config = Config(connect_timeout=20, read_timeout=120, retries={"max_attempts": 3, "mode": "standard"})
    return boto3.client("bedrock-runtime", region_name="us-east-1", config=config)


def _debt_tool_spec():
    """Tool spec for total_debt extraction with pinned definition."""
    return {
        "toolSpec": {
            "name": "report_debt",
            "description": "Report total debt carrying amount from the balance sheet",
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "found": {"type": "boolean"},
                        "value": {"type": ["number", "null"]},
                        "label": {"type": ["string", "null"]},
                    },
                    "required": ["found", "value", "label"],
                }
            },
        }
    }


def _interest_tool_spec():
    """Tool spec for interest_expense extraction with pinned definition."""
    return {
        "toolSpec": {
            "name": "report_interest",
            "description": "Report interest expense for the specified period length",
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "found": {"type": "boolean"},
                        "value": {"type": ["number", "null"]},
                        "label": {"type": ["string", "null"]},
                        "period_months": {"type": ["integer", "null"]},
                    },
                    "required": ["found", "value", "label", "period_months"],
                }
            },
        }
    }


def build_balance_sheet_dump(facts_df, reporting_date: str) -> str:
    """Build clean balance sheet fact list for debt extraction."""
    # Filter to instant facts at reporting date, undimensioned, non-null
    instant_facts = facts_df[
        (facts_df["period_type"] == "instant") &
        (facts_df["is_dimensioned"] == False) &
        (facts_df["numeric_value"].notna())
    ].copy()

    instant_facts["instant_date"] = pd.to_datetime(instant_facts["period_instant"]).dt.strftime("%Y-%m-%d")
    instant_facts = instant_facts[instant_facts["instant_date"] == reporting_date]

    # Format as: label | concept | value
    lines = []
    for _, r in instant_facts.iterrows():
        label = r.get("label") or r["concept"].split(":")[-1]
        concept = r["concept"]
        value = r["numeric_value"]
        lines.append(f"{label} | {concept} | {value:,.0f}")

    return "\n".join(lines)


def build_operations_dump(facts_df, reporting_date: str, target_months: int) -> str:
    """Build clean statement of operations fact list for interest extraction."""
    # Filter to duration facts, undimensioned, non-null
    duration_facts = facts_df[
        (facts_df["period_type"] == "duration") &
        (facts_df["is_dimensioned"] == False) &
        (facts_df["numeric_value"].notna())
    ].copy()

    # Calculate period length
    duration_facts["period_start_dt"] = pd.to_datetime(duration_facts["period_start"])
    duration_facts["period_end_dt"] = pd.to_datetime(duration_facts["period_end"])
    duration_facts["period_months"] = ((duration_facts["period_end_dt"] - duration_facts["period_start_dt"]).dt.days / 30.44).round()

    # Filter to target period length
    duration_facts = duration_facts[duration_facts["period_months"] == target_months].copy()

    # Format as: label | concept | value | period
    lines = []
    for _, r in duration_facts.iterrows():
        label = r.get("label") or r["concept"].split(":")[-1]
        concept = r["concept"]
        value = r["numeric_value"]
        period_start = r["period_start_dt"].strftime("%Y-%m-%d")
        period_end = r["period_end_dt"].strftime("%Y-%m-%d")
        lines.append(f"{label} | {concept} | {value:,.0f} | {period_start} to {period_end}")

    return "\n".join(lines) if lines else f"No {target_months}-month duration facts found"


def check_filing_debt(client, cik: str, form_type: str, reporting_date: str) -> dict:
    """Check total_debt for a single filing."""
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

        # Extract balance sheet facts
        xbrl = target_filing.xbrl()
        facts_df = xbrl.facts.query().with_dimensions().to_dataframe()
        balance_sheet = build_balance_sheet_dump(facts_df, reporting_date)

        # Call LLM
        prompt = f"""Filing: {company.name} ({cik}) {form_type} as of {reporting_date}

Below are the XBRL balance sheet facts (label | concept | value).

TASK: Report TOTAL DEBT CARRYING AMOUNT.

DEFINITION: Total debt is the sum of ALL debt obligations on the balance sheet, measured at CARRYING AMOUNT (net of unamortized debt issuance costs). Include:
- Lines of credit / revolving credit facilities
- Notes payable / senior notes / subordinated notes
- Convertible debt
- Term loans
- SBA debentures
- Any other borrowings

If multiple debt lines exist, sum them. If no debt is present, set found=false. Report in actual dollars (not thousands).

XBRL Facts:
{balance_sheet}"""

        resp = client.converse(
            modelId=MODEL_ID,
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            toolConfig={"tools": [_debt_tool_spec()], "toolChoice": {"tool": {"name": "report_debt"}}},
            inferenceConfig={"maxTokens": 4096},
        )

        # Extract result
        for block in resp["output"]["message"]["content"]:
            if "toolUse" in block:
                result = block["toolUse"]["input"]
                return {
                    "cik": cik,
                    "form_type": form_type,
                    "reporting_date": reporting_date,
                    "field": "total_debt",
                    "llm_value": result.get("value"),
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


def check_filing_interest(client, cik: str, form_type: str, reporting_date: str) -> dict:
    """Check interest_expense for a single filing."""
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

        # Extract statement of operations facts for expected period
        expected_months = 12 if form_type == "10-K" else 3
        xbrl = target_filing.xbrl()
        facts_df = xbrl.facts.query().with_dimensions().to_dataframe()
        operations = build_operations_dump(facts_df, reporting_date, expected_months)

        # Call LLM
        prompt = f"""Filing: {company.name} ({cik}) {form_type} ending {reporting_date}

Below are the XBRL statement of operations facts PRE-FILTERED to {expected_months}-month periods only (label | concept | value | period).

TASK: Report INTEREST EXPENSE for the {expected_months}-MONTH PERIOD.

DEFINITION: Interest expense including:
- Interest on all debt (lines of credit, notes, senior/subordinated debt)
- Credit facility fees
- Amortization of debt issuance costs (if included in interest line)

CRITICAL: The facts below are already filtered to {expected_months}-month periods. Do NOT report year-to-date or cumulative values - ONLY the {expected_months}-month amount. Report in actual dollars (not thousands).

XBRL Facts:
{operations}"""

        resp = client.converse(
            modelId=MODEL_ID,
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            toolConfig={"tools": [_interest_tool_spec()], "toolChoice": {"tool": {"name": "report_interest"}}},
            inferenceConfig={"maxTokens": 4096},
        )

        # Extract result
        for block in resp["output"]["message"]["content"]:
            if "toolUse" in block:
                result = block["toolUse"]["input"]
                return {
                    "cik": cik,
                    "form_type": form_type,
                    "reporting_date": reporting_date,
                    "field": "interest_expense",
                    "llm_value": result.get("value"),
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

    client = _bedrock_client()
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
            result = check_filing_debt(client, cik, form_type, reporting_date)
        else:
            result = check_filing_interest(client, cik, form_type, reporting_date)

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
