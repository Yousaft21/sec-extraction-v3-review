"""
deterministic_checks.py - Free validation checks using accounting identities and metadata.

No LLM needed - validates against mathematical relationships and filing structure.
"""

import json
import sys
from pathlib import Path
from typing import Optional

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "extraction"))

EXTRACTED_DIR = PROJECT_ROOT / "data" / "extracted"
OUTPUT_DIR = PROJECT_ROOT / "data" / "dataset"


def check_net_assets_identity(filing_data: dict) -> dict:
    """Check: total_net_assets should equal total_assets - total_liabilities."""
    bs = filing_data.get("balance_sheet", {})

    assets = bs.get("total_assets", {}).get("value")
    liabilities = bs.get("total_liabilities", {}).get("value")
    net_assets = bs.get("total_net_assets", {}).get("value")

    result = {
        "field": "total_net_assets",
        "check": "assets_minus_liabilities",
        "status": "PASS",
        "assets": assets,
        "liabilities": liabilities,
        "net_assets": net_assets,
        "derived": None,
        "diff": None,
        "diff_pct": None,
        "note": None,
    }

    if assets is None or liabilities is None:
        result["status"] = "SKIP"
        result["note"] = "Missing assets or liabilities"
        return result

    derived = assets - liabilities
    result["derived"] = derived

    if net_assets is None:
        result["status"] = "FLAG"
        result["note"] = f"Net assets is NULL but can derive {derived:,.0f}"
        return result

    diff = abs(net_assets - derived)
    diff_pct = 100.0 * diff / abs(derived) if derived != 0 else 0
    result["diff"] = diff
    result["diff_pct"] = diff_pct

    # Tolerance: 0.1% or $1,000 (whichever is larger)
    tolerance = max(abs(derived) * 0.001, 1000)

    if diff > tolerance:
        result["status"] = "FLAG"
        result["note"] = f"Off by {diff:,.0f} ({diff_pct:.2f}%)"

    return result


def check_leverage_vs_coverage(filing_data: dict) -> dict:
    """Check: leverage_ratio ~ 1 / (asset_coverage_ratio - 1)."""
    derived = filing_data.get("derived", {})
    dist_lev = filing_data.get("distributions_leverage", {})

    leverage = derived.get("leverage_ratio", {}).get("value")
    coverage = dist_lev.get("asset_coverage_ratio", {}).get("value")

    result = {
        "field": "leverage_ratio",
        "check": "vs_coverage_ratio",
        "status": "PASS",
        "leverage": leverage,
        "coverage": coverage,
        "coverage_normalized": None,
        "leverage_from_coverage": None,
        "diff": None,
        "note": None,
    }

    if leverage is None or coverage is None:
        result["status"] = "SKIP"
        result["note"] = "Missing leverage or coverage"
        return result

    # Normalize coverage: 1.85 vs 185
    if coverage > 10:
        coverage_norm = coverage / 100.0
        result["coverage_normalized"] = coverage_norm
    else:
        coverage_norm = coverage

    # leverage = 1 / (coverage - 1)
    # e.g., 185% coverage = 1.85, leverage = 1 / 0.85 = 1.176
    if coverage_norm <= 1.0:
        result["status"] = "FLAG"
        result["note"] = f"Coverage {coverage_norm:.2f} <= 1.0 (implies negative equity)"
        return result

    leverage_from_cov = 1.0 / (coverage_norm - 1.0)
    result["leverage_from_coverage"] = leverage_from_cov

    diff_pct = 100.0 * abs(leverage - leverage_from_cov) / leverage_from_cov
    result["diff"] = diff_pct

    # Tolerance: 5% difference (coverage and leverage may use slightly different bases)
    if diff_pct > 5.0:
        result["status"] = "FLAG"
        result["note"] = f"Leverage {leverage:.3f} vs expected {leverage_from_cov:.3f} from coverage ({diff_pct:.1f}% off)"

    # Flag leverage > 2.0 (150% coverage limit), except SBIC funds with exemptive relief
    if leverage > 2.0:
        result["note"] = (result["note"] or "") + f" | Leverage {leverage:.2f} > 2.0 (may be SBIC)"

    return result


def check_interest_expense_period(filing_data: dict, form_type: str) -> dict:
    """Check: interest_expense period length should be 3 months (10-Q) or 12 months (10-K)."""
    fees = filing_data.get("fees", {})
    ie = fees.get("interest_expense", {})

    value = ie.get("value")
    raw_text = ie.get("raw_text", "")

    result = {
        "field": "interest_expense",
        "check": "period_length",
        "status": "PASS",
        "form_type": form_type,
        "expected_months": 12 if form_type == "10-K" else 3,
        "actual_months": None,
        "value": value,
        "raw_text": raw_text,
        "note": None,
    }

    if value is None:
        result["status"] = "SKIP"
        result["note"] = "Interest expense is NULL"
        return result

    # Try to extract period length from raw_text
    # Look for patterns like "3 months", "six months", "9-month", etc.
    import re

    text_lower = raw_text.lower()

    # Numeric months
    match = re.search(r'(\d+)[- ]?month', text_lower)
    if match:
        result["actual_months"] = int(match.group(1))
    # Word months
    elif "three" in text_lower or "3" in text_lower:
        result["actual_months"] = 3
    elif "six" in text_lower or "6" in text_lower:
        result["actual_months"] = 6
    elif "nine" in text_lower or "9" in text_lower:
        result["actual_months"] = 9
    elif "twelve" in text_lower or "12" in text_lower or "annual" in text_lower:
        result["actual_months"] = 12

    # If we extracted a period, check it
    if result["actual_months"] is not None:
        expected = result["expected_months"]
        actual = result["actual_months"]

        if actual != expected:
            result["status"] = "FLAG"
            result["note"] = f"{form_type} should be {expected} months but found {actual} months in raw_text"
    else:
        # Couldn't extract period from raw_text
        result["note"] = "Could not extract period length from raw_text"

    return result


def run_all_checks():
    """Run all deterministic checks on all extracted filings."""

    print("Running deterministic validation checks...")
    print()

    extracted_files = list(EXTRACTED_DIR.glob("*.json"))
    total = len(extracted_files)

    net_assets_results = []
    leverage_results = []
    interest_results = []

    for idx, filepath in enumerate(extracted_files, 1):
        if idx % 100 == 0:
            print(f"  Processed {idx}/{total}...")

        # Parse filename: CIK_FORM_DATE.json
        filename = filepath.stem
        parts = filename.split("_")
        if len(parts) != 3:
            continue

        cik, form_type, date = parts

        with open(filepath, encoding='utf-8') as f:
            data = json.load(f)

        # Check 1: Net assets identity
        na_check = check_net_assets_identity(data)
        na_check["cik"] = cik
        na_check["form_type"] = form_type
        na_check["reporting_date"] = date
        net_assets_results.append(na_check)

        # Check 2: Leverage vs coverage
        lev_check = check_leverage_vs_coverage(data)
        lev_check["cik"] = cik
        lev_check["form_type"] = form_type
        lev_check["reporting_date"] = date
        leverage_results.append(lev_check)

        # Check 3: Interest expense period
        ie_check = check_interest_expense_period(data, form_type)
        ie_check["cik"] = cik
        ie_check["reporting_date"] = date
        interest_results.append(ie_check)

    print(f"  Completed {total} filings")
    print()

    # Save results
    na_df = pd.DataFrame(net_assets_results)
    lev_df = pd.DataFrame(leverage_results)
    ie_df = pd.DataFrame(interest_results)

    na_df.to_csv(OUTPUT_DIR / "check_net_assets_identity.csv", index=False)
    lev_df.to_csv(OUTPUT_DIR / "check_leverage_vs_coverage.csv", index=False)
    ie_df.to_csv(OUTPUT_DIR / "check_interest_period.csv", index=False)

    # Print summaries
    print("=" * 80)
    print("CHECK 1: NET ASSETS = ASSETS - LIABILITIES")
    print("=" * 80)
    print(na_df["status"].value_counts().to_string())
    flagged = na_df[na_df["status"] == "FLAG"]
    print(f"\nFlagged: {len(flagged)} filings")
    if len(flagged) > 0:
        print("\nTop 10 by error magnitude:")
        flagged_sorted = flagged.sort_values("diff", ascending=False).head(10)
        print(flagged_sorted[["cik", "reporting_date", "net_assets", "derived", "diff", "diff_pct"]].to_string(index=False))

    print()
    print("=" * 80)
    print("CHECK 2: LEVERAGE ~ 1 / (COVERAGE - 1)")
    print("=" * 80)
    print(lev_df["status"].value_counts().to_string())
    flagged = lev_df[lev_df["status"] == "FLAG"]
    print(f"\nFlagged: {len(flagged)} filings")
    if len(flagged) > 0:
        print("\nSample flagged cases:")
        print(flagged[["cik", "reporting_date", "leverage", "coverage", "note"]].head(10).to_string(index=False))

    print()
    print("=" * 80)
    print("CHECK 3: INTEREST EXPENSE PERIOD LENGTH")
    print("=" * 80)
    print(ie_df["status"].value_counts().to_string())
    flagged = ie_df[ie_df["status"] == "FLAG"]
    print(f"\nFlagged: {len(flagged)} filings")
    if len(flagged) > 0:
        print("\nSample flagged cases:")
        print(flagged[["cik", "form_type", "reporting_date", "expected_months", "actual_months", "note"]].head(10).to_string(index=False))

    print()
    print(f"Results saved to:")
    print(f"  - {OUTPUT_DIR / 'check_net_assets_identity.csv'}")
    print(f"  - {OUTPUT_DIR / 'check_leverage_vs_coverage.csv'}")
    print(f"  - {OUTPUT_DIR / 'check_interest_period.csv'}")


if __name__ == "__main__":
    run_all_checks()
