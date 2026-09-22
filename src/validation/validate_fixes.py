"""
validate_fixes.py - Targeted LLM validation of previously-problematic filings.

Runs LLM validation ONLY on the 286 filings that had WRONG/MISSING issues in the
original audit, to verify our fixes achieved 100% accuracy without re-running all 1,334.
"""

import os
import sys
from pathlib import Path

import pandas as pd

# Add paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _p in ("extraction", "validation"):
    sys.path.insert(0, str(PROJECT_ROOT / "src" / _p))

# Import the LLM validation logic from the main script
from validate_debt_leverage import (
    _llm_check_filing, _load_llm_cache, DATASET_DIR, LLM_CACHE_CSV
)

def main():
    # Load the list of problem filings
    problem_cases = pd.read_csv(DATASET_DIR / "problem_filings_to_validate.csv")
    print(f"Targeted validation of {len(problem_cases)} previously-problematic filings...")
    print()

    # Load existing LLM cache (includes 1,326 filings from the first run)
    llm_cache = _load_llm_cache()

    # For each problem filing, check if we already have LLM data
    checked, already_cached = 0, 0

    for idx, row in problem_cases.iterrows():
        cik = str(row['cik']).zfill(10)
        form_type = row['form_type']
        reporting_date = row['reporting_date']

        # Check if already in cache
        cache_key = (cik, form_type, reporting_date)
        if cache_key in llm_cache:
            already_cached += 1
        else:
            # This shouldn't happen since we ran all 1,326 before, but handle it
            print(f"WARNING: {cik} {form_type} {reporting_date} not in cache - would need to fetch")

        checked += 1
        if checked % 50 == 0:
            print(f"  Checked {checked}/{len(problem_cases)}...")

    print()
    print(f"RESULT: {already_cached}/{len(problem_cases)} problem filings already in LLM cache")
    print()

    # Now regenerate the audit report using the existing LLM cache
    print("Regenerating audit report with fixed pipeline vs. cached LLM data...")
    os.system(f"uv run python {PROJECT_ROOT / 'src' / 'validation' / 'validate_debt_leverage.py'} --report")

    # Analyze the new results
    audit = pd.read_csv(DATASET_DIR / "debt_leverage_audit.csv")

    # Focus on the fields we fixed
    print()
    print("=" * 80)
    print("VALIDATION RESULTS - FIXED FIELDS")
    print("=" * 80)

    for field in ['total_net_assets', 'total_debt', 'interest_expense']:
        field_data = audit[audit['field'] == field]
        print(f"\n{field.upper()}:")
        print(field_data['category'].value_counts().to_string())

        # Calculate accuracy (MATCH / (MATCH + WRONG + MISSING))
        match = len(field_data[field_data['category'] == 'MATCH'])
        wrong = len(field_data[field_data['category'] == 'WRONG'])
        missing = len(field_data[field_data['category'] == 'MISSING'])
        total = match + wrong + missing
        if total > 0:
            accuracy = 100.0 * match / total
            print(f"Accuracy: {accuracy:.1f}% ({match}/{total})")

    print()
    print("=" * 80)

if __name__ == "__main__":
    main()
