"""
generate_rescored_audit.py - Generate new audit report with re-scored LLM reference.

Compares pipeline values against the targeted LLM rerun results (with pinned definitions).
"""

import pandas as pd
from pathlib import Path

DATASET_DIR = Path("data/dataset")

# Load data
base = pd.read_csv(DATASET_DIR / "debt_leverage_base.csv")
targeted_llm = pd.read_csv(DATASET_DIR / "targeted_llm_rerun_cache.csv")

print("Generating re-scored audit report...")
print()

# Separate by field
ie_llm = targeted_llm[targeted_llm["field"] == "interest_expense"]
debt_llm = targeted_llm[targeted_llm["field"] == "total_debt"]

print(f"Interest expense LLM data: {len(ie_llm)} filings")
print(f"Total debt LLM data: {len(debt_llm)} filings")
print()


def classify_row(pipe_val, llm_val, llm_found) -> str:
    """Classify a pipeline vs LLM comparison."""
    if pd.isna(pipe_val) and (llm_found is False or pd.isna(llm_val)):
        return "AGREE_NULL"
    if pd.isna(pipe_val) and llm_found and pd.notna(llm_val):
        return "MISSING"
    if pd.notna(pipe_val) and (llm_found is False or pd.isna(llm_val)):
        return "LLM_NOT_FOUND"
    if pd.isna(pipe_val) or pd.isna(llm_val) or llm_val == 0:
        return "REVIEW"

    ratio = pipe_val / llm_val

    # Check for unit errors (1000x, 100x, 10x scale)
    for scale in (1000.0, 100.0, 10.0):
        if abs(ratio - scale) / scale < 0.05 or abs(ratio - 1 / scale) * scale < 0.05:
            return "UNIT"

    # Match within 1%
    if abs(ratio - 1.0) < 0.01:
        return "MATCH"

    return "WRONG"


# Merge interest_expense
ie_merged = base.merge(
    ie_llm[["cik", "form_type", "reporting_date", "llm_value", "llm_found", "llm_label", "llm_period_months"]],
    on=["cik", "form_type", "reporting_date"],
    how="left"
)

ie_rows = []
for _, r in ie_merged.iterrows():
    category = classify_row(r["interest_expense_value"], r.get("llm_value"), r.get("llm_found"))
    ie_rows.append({
        "cik": r["cik"],
        "fund_name": r["fund_name"],
        "form_type": r["form_type"],
        "reporting_date": r["reporting_date"],
        "field": "interest_expense",
        "category": category,
        "pipeline_value": r["interest_expense_value"],
        "llm_value": r.get("llm_value"),
        "llm_label": r.get("llm_label"),
        "llm_period_months": r.get("llm_period_months"),
    })

# Merge total_debt
debt_merged = base.merge(
    debt_llm[["cik", "form_type", "reporting_date", "llm_value", "llm_found", "llm_label"]],
    on=["cik", "form_type", "reporting_date"],
    how="left"
)

debt_rows = []
for _, r in debt_merged.iterrows():
    category = classify_row(r["total_debt_value"], r.get("llm_value"), r.get("llm_found"))
    debt_rows.append({
        "cik": r["cik"],
        "fund_name": r["fund_name"],
        "form_type": r["form_type"],
        "reporting_date": r["reporting_date"],
        "field": "total_debt",
        "category": category,
        "pipeline_value": r["total_debt_value"],
        "llm_value": r.get("llm_value"),
        "llm_label": r.get("llm_label"),
    })

# Combine
all_rows = ie_rows + debt_rows
audit_df = pd.DataFrame(all_rows)

# Save
output_file = DATASET_DIR / "targeted_audit_rescored.csv"
audit_df.to_csv(output_file, index=False)

print(f"Saved: {output_file}")
print()

# Print summary
print("=" * 80)
print("RE-SCORED AUDIT SUMMARY")
print("=" * 80)
print()

for field in ["interest_expense", "total_debt"]:
    field_data = audit_df[audit_df["field"] == field]
    print(f"{field.upper()}:")
    print(field_data["category"].value_counts().to_string())

    # Calculate accuracy
    match = len(field_data[field_data["category"] == "MATCH"])
    agree_null = len(field_data[field_data["category"] == "AGREE_NULL"])
    non_null = len(field_data) - agree_null

    if non_null > 0:
        accuracy = 100.0 * match / non_null
        print(f"Accuracy (non-null): {accuracy:.1f}% ({match}/{non_null})")
    print()

print("=" * 80)
print("COMPARISON WITH OLD AUDIT")
print("=" * 80)

# Load old audit for comparison
old_audit = pd.read_csv(DATASET_DIR / "debt_leverage_audit.csv")

for field in ["interest_expense", "total_debt"]:
    old_field = old_audit[old_audit["field"] == field]
    new_field = audit_df[audit_df["field"] == field]

    old_wrong = len(old_field[old_field["category"] == "WRONG"])
    new_wrong = len(new_field[new_field["category"] == "WRONG"])

    old_missing = len(old_field[old_field["category"] == "MISSING"])
    new_missing = len(new_field[new_field["category"] == "MISSING"])

    print(f"{field}:")
    print(f"  WRONG: {old_wrong} -> {new_wrong} ({new_wrong - old_wrong:+d})")
    print(f"  MISSING: {old_missing} -> {new_missing} ({new_missing - old_missing:+d})")
    print()
