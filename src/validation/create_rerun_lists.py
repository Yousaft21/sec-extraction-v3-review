"""Create targeted LLM rerun lists per the validation instructions."""

import pandas as pd
from pathlib import Path

DATASET_DIR = Path("data/dataset")

audit = pd.read_csv(DATASET_DIR / "debt_leverage_audit.csv")
na_check = pd.read_csv(DATASET_DIR / "check_net_assets_identity.csv")
lev_check = pd.read_csv(DATASET_DIR / "check_leverage_vs_coverage.csv")
ie_check = pd.read_csv(DATASET_DIR / "check_interest_period.csv")

print("TARGETED LLM RERUN LIST")
print("=" * 80)
print()

# TOTAL_DEBT rerun list
print("1. TOTAL_DEBT")
print("-" * 80)
debt = audit[audit["field"] == "total_debt"]

debt_wrong = debt[debt["category"] == "WRONG"]
debt_missing = debt[debt["category"] == "MISSING"]

print(f"Current WRONG: {len(debt_wrong)}")
print(f"Current MISSING: {len(debt_missing)}")

# Random sample of clean agreements
debt_match = debt[debt["category"] == "MATCH"]
debt_sample = debt_match.sample(min(50, len(debt_match)), random_state=42)

print(f"Random sample of MATCH: {len(debt_sample)}")
print(f"Total debt LLM rerun: {len(debt_wrong) + len(debt_missing) + len(debt_sample)}")
print()

# TOTAL_NET_ASSETS
print("2. TOTAL_NET_ASSETS")
print("-" * 80)
print("SKIP LLM rerun per instructions - use assets-liabilities identity as referee")
print()

tna = audit[audit["field"] == "total_net_assets"]
tna_match = tna[tna["category"] == "MATCH"].copy()

tna_match = tna_match.merge(
    na_check[["cik", "reporting_date", "status"]],
    on=["cik", "reporting_date"],
    how="left"
)

tna_match_flagged = tna_match[tna_match["status"] == "FLAG"]
print(f"MATCH agreements that fail identity check: {len(tna_match_flagged)}")
print("These need hand-checking (both pipeline and LLM may be wrong)")
print()

# INTEREST_EXPENSE rerun list
print("3. INTEREST_EXPENSE")
print("-" * 80)
ie = audit[audit["field"] == "interest_expense"]

ie_wrong = ie[ie["category"] == "WRONG"]
ie_missing = ie[ie["category"] == "MISSING"]

print(f"Current WRONG: {len(ie_wrong)}")
print(f"Current MISSING: {len(ie_missing)}")

ie_match = ie[ie["category"] == "MATCH"].copy()
ie_match = ie_match.merge(
    ie_check[["cik", "reporting_date", "status"]],
    on=["cik", "reporting_date"],
    how="left"
)
ie_match_flagged = ie_match[ie_match["status"] == "FLAG"]

print(f"MATCH agreements that fail period check: {len(ie_match_flagged)}")

ie_match_clean = ie_match[ie_match["status"] == "PASS"]
ie_sample = ie_match_clean.sample(min(50, len(ie_match_clean)), random_state=42)

print(f"Random sample of clean MATCH: {len(ie_sample)}")
print(f"Total interest_expense LLM rerun: {len(ie_wrong) + len(ie_missing) + len(ie_match_flagged) + len(ie_sample)}")
print()

# LEVERAGE_RATIO
print("4. LEVERAGE_RATIO")
print("-" * 80)
print("Derived field - verify calculation uses min(input confidences)")

lev_flagged = lev_check[lev_check["status"] == "FLAG"]
print(f"Filings where leverage disagrees with coverage: {len(lev_flagged)}")
print("These need investigation but no LLM rerun (leverage is derived)")
print()

# Save rerun lists
print("=" * 80)
print("SAVING RERUN LISTS")
print("=" * 80)

debt_rerun = pd.concat([
    debt_wrong[["cik", "form_type", "reporting_date"]],
    debt_missing[["cik", "form_type", "reporting_date"]],
    debt_sample[["cik", "form_type", "reporting_date"]],
])
debt_rerun["reason"] = ["WRONG"] * len(debt_wrong) + ["MISSING"] * len(debt_missing) + ["SAMPLE"] * len(debt_sample)
debt_rerun.to_csv(DATASET_DIR / "llm_rerun_total_debt.csv", index=False)
print(f"Saved: llm_rerun_total_debt.csv ({len(debt_rerun)} filings)")

ie_rerun = pd.concat([
    ie_wrong[["cik", "form_type", "reporting_date"]],
    ie_missing[["cik", "form_type", "reporting_date"]],
    ie_match_flagged[["cik", "form_type", "reporting_date"]],
    ie_sample[["cik", "form_type", "reporting_date"]],
])
ie_rerun["reason"] = (["WRONG"] * len(ie_wrong) + ["MISSING"] * len(ie_missing) +
                     ["MATCH_FLAGGED"] * len(ie_match_flagged) + ["SAMPLE"] * len(ie_sample))
ie_rerun.to_csv(DATASET_DIR / "llm_rerun_interest_expense.csv", index=False)
print(f"Saved: llm_rerun_interest_expense.csv ({len(ie_rerun)} filings)")

print()
print("TOTAL LLM CALLS NEEDED:")
print(f"  total_debt: {len(debt_rerun)}")
print(f"  interest_expense: {len(ie_rerun)}")
print(f"  TOTAL: {len(debt_rerun) + len(ie_rerun)} filings")
print(f"  Estimated cost: ${(len(debt_rerun) + len(ie_rerun)) * 0.013:.2f}")
