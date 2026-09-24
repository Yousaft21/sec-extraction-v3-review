"""
validators.py — Deterministic, no-LLM validators run on EVERY row of the dataset.

A value (pipeline or LLM) is only accepted if it passes these. A failing value gets
its confidence lowered and a flag; it is never silently published.

V1  debt <= total_liabilities
V2  debt vs reported asset coverage: implied_debt = net_assets / (coverage - 1)
    - normalize coverage (185 -> 1.85)
    - exclude SBIC filers with SBA relief
    - exclude coverage == regulatory minimum (1.5/150/2.0/200): extraction captured the
      requirement, not the actual ratio (flag for re-extraction)
V3  annualized interest_expense / debt in [2%, 15%]   (exclude debt == 0/null)
V4  interest_expense <= total_expenses; amortization <= interest_expense (when IE incl. amort)
V5  net-assets identity: total_assets - total_liabilities - preferred - NCI ~= total_net_assets
V6  period check: per fund-year, Q1+Q2+Q3 < 10-K value for flow fields
V7  debt == 0 with interest_expense > 0  ->  MISSING, not zero

Run:  uv run python src/validation/validators.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXTRACTED_DIR = PROJECT_ROOT / "data" / "extracted"
DATASET_DIR = PROJECT_ROOT / "data" / "dataset"
OUT_CSV = DATASET_DIR / "validator_results.csv"

# The current statutory BDC asset-coverage minimum is 150% (1.5). A coverage tagged at
# exactly 1.5 almost always means the extraction grabbed the *requirement* line, not the
# fund's actual ratio. 2.0 (the pre-2019 minimum) is left out: many funds genuinely sit
# near 2.0, so flagging it produces false positives (Ares, Morgan Stanley, etc.).
REG_MINIMUMS = {1.5}  # after normalization; 150 -> 1.5
TOL = 0.02  # 2% relative tolerance for identity-type checks

# Funds with SBA/SBIC exemptive relief — asset coverage excludes SBA debentures, so coverage-
# implied debt legitimately understates balance-sheet debt. Single source of truth lives in
# bdc_xbrl (the selector uses it too); imported here so V2 and selection never drift apart.
sys.path.insert(0, str(PROJECT_ROOT / "src" / "extraction"))
from bdc_xbrl import SBIC_CIKS  # noqa: E402


def _norm_coverage(cov: float | None) -> float | None:
    if cov is None or pd.isna(cov):
        return None
    return cov / 100.0 if cov > 10 else cov


def build_input(extracted_dir: Path = EXTRACTED_DIR) -> pd.DataFrame:
    """Flatten every extracted filing into the columns the validators need."""
    rows = []
    for f in sorted(extracted_dir.glob("*.json")):
        d = json.load(open(f, encoding="utf-8"))
        bs = d.get("balance_sheet", {}) or {}
        fe = d.get("fees", {}) or {}
        inc = d.get("income_statement", {}) or {}
        dl = d.get("distributions_leverage", {}) or {}

        def gv(sec, k):
            x = sec.get(k) or {}
            return x.get("value") if isinstance(x, dict) else None

        rows.append(dict(
            cik=str(d.get("cik")).zfill(10),
            fund_name=d.get("fund_name"),
            form_type=d.get("form_type"),
            reporting_date=d.get("reporting_date"),
            fiscal_period=d.get("fiscal_period"),
            period_months=d.get("period_months"),
            total_assets=gv(bs, "total_assets"),
            total_liabilities=gv(bs, "total_liabilities"),
            total_net_assets=gv(bs, "total_net_assets"),
            total_debt=gv(bs, "total_debt"),
            interest_expense=gv(fe, "interest_expense"),
            amortization=gv(fe, "amortization_of_financing_costs"),
            total_expenses=gv(inc, "total_expenses"),
            reported_coverage=gv(dl, "asset_coverage_ratio"),
            weighted_avg_rate=gv(dl, "weighted_avg_interest_rate"),
        ))
    return pd.DataFrame(rows)


def v1_debt_le_liabilities(df: pd.DataFrame) -> pd.Series:
    """debt must not exceed total liabilities."""
    mask = df["total_debt"].notna() & df["total_liabilities"].notna()
    fail = mask & (df["total_debt"] > df["total_liabilities"])
    return fail


def v2_debt_vs_coverage(df: pd.DataFrame) -> pd.DataFrame:
    """debt vs reported asset coverage. Returns detail frame (only where coverage present)."""
    out = df.copy()
    out["cov_norm"] = out["reported_coverage"].map(_norm_coverage)
    out["is_reg_min"] = out["cov_norm"].apply(
        lambda c: c is not None and any(abs(c - m) < 0.001 for m in REG_MINIMUMS)
    )
    out["is_sbic"] = out["cik"].isin(SBIC_CIKS)

    def implied(r):
        # implied debt = (total_assets - total_liabilities) / (coverage - 1), i.e. total EQUITY
        # over (cov-1). Uses TA-TL, NOT common net assets, so preferred/NCI funds (Prospect) are
        # not understated. Matches bdc_xbrl.debt_implied (the selector's tie-break).
        c = r["cov_norm"]
        ta, tl = r["total_assets"], r["total_liabilities"]
        if c is None or c <= 1.0 or pd.isna(ta) or pd.isna(tl):
            return None
        return (ta - tl) / (c - 1.0)

    out["implied_debt"] = out.apply(implied, axis=1)

    def status(r):
        if r["cov_norm"] is None or pd.isna(r["cov_norm"]):
            return "no_coverage"
        if r["is_reg_min"]:
            return "reg_min_captured"  # extraction grabbed the requirement, not actual
        if (r["implied_debt"] is None or pd.isna(r["implied_debt"])
                or r["total_debt"] is None or pd.isna(r["total_debt"])):
            return "insufficient"
        # SBIC filers: ONE-SIDED. Asset coverage excludes SBA debentures, so balance-sheet debt
        # legitimately EXCEEDS implied — pass when debt >= implied (5% tol), flag only if below.
        if r["is_sbic"]:
            return "sbic_pass" if r["total_debt"] >= r["implied_debt"] * 0.95 else "sbic_below_implied"
        rel = abs(r["total_debt"] - r["implied_debt"]) / r["implied_debt"] if r["implied_debt"] else None
        if rel is None:
            return "insufficient"
        return "PASS" if rel <= 0.10 else "FAIL"

    out["v2_status"] = out.apply(status, axis=1)
    return out[["cik", "fund_name", "form_type", "reporting_date", "cov_norm",
                "is_reg_min", "is_sbic", "total_debt", "implied_debt", "v2_status"]]


def v3_interest_debt_ratio(df: pd.DataFrame) -> pd.Series:
    """annualized IE / debt in [2%, 15%]. Excludes debt==0/null."""
    mask = (df["interest_expense"].notna() & df["total_debt"].notna()
            & (df["total_debt"] > 0) & df["period_months"].notna())
    ann = df["interest_expense"] * (12.0 / df["period_months"].where(df["period_months"] > 0, 3))
    ratio = ann / df["total_debt"]
    fail = mask & ((ratio < 0.02) | (ratio > 0.15))
    return fail


def v4_expense_bounds(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """IE <= total_expenses; amortization <= IE."""
    m1 = df["interest_expense"].notna() & df["total_expenses"].notna()
    fail_ie = m1 & (df["interest_expense"] > df["total_expenses"])
    m2 = df["amortization"].notna() & df["interest_expense"].notna()
    fail_amort = m2 & (df["amortization"] > df["interest_expense"])
    return fail_ie, fail_amort


def v5_net_assets_identity(df: pd.DataFrame) -> pd.Series:
    """TA - TL ~= net assets (preferred/NCI not yet stored -> gap is the diagnostic)."""
    mask = (df["total_assets"].notna() & df["total_liabilities"].notna()
            & df["total_net_assets"].notna())
    derived = df["total_assets"] - df["total_liabilities"]
    rel = (df["total_net_assets"] - derived).abs() / derived.abs().where(derived != 0, 1)
    fail = mask & (rel > TOL)
    return fail


def v6_period_check(df: pd.DataFrame) -> pd.DataFrame:
    """Per fund fiscal-year: Q1+Q2+Q3 (10-Q flows) should be < 10-K value.
    Flow field checked: interest_expense. Returns violations."""
    viol = []
    # Group by CIK; use reporting_date year buckets aligned to fiscal year is complex,
    # so approximate: for each CIK, find 10-K rows and the three preceding 10-Qs.
    for cik, g in df.groupby("cik"):
        ks = g[g["form_type"] == "10-K"].dropna(subset=["interest_expense"])
        qs = g[g["form_type"] == "10-Q"].dropna(subset=["interest_expense"])
        for _, k in ks.iterrows():
            ky = pd.to_datetime(k["reporting_date"]).year
            # 10-Qs in the same calendar year ending on/before the 10-K date
            same = qs[pd.to_datetime(qs["reporting_date"]).dt.year == ky]
            if len(same) >= 3:
                q_sum = same["interest_expense"].sum()
                if q_sum >= k["interest_expense"] * (1 + TOL):
                    viol.append(dict(cik=cik, fund_name=k["fund_name"], fy=ky,
                                     q_sum=q_sum, annual=k["interest_expense"]))
    return pd.DataFrame(viol)


def v7_debt_zero_with_interest(df: pd.DataFrame) -> pd.Series:
    """debt == 0 but interest_expense > 0 -> should be MISSING not zero."""
    mask = (df["total_debt"].notna() & (df["total_debt"] == 0)
            & df["interest_expense"].notna() & (df["interest_expense"] > 0))
    return mask


def run(df: pd.DataFrame | None = None, label: str = "current") -> dict:
    if df is None:
        df = build_input()
    n = len(df)

    v1 = v1_debt_le_liabilities(df)
    v2 = v2_debt_vs_coverage(df)
    v3 = v3_interest_debt_ratio(df)
    v4_ie, v4_amort = v4_expense_bounds(df)
    v5 = v5_net_assets_identity(df)
    v6 = v6_period_check(df)
    v7 = v7_debt_zero_with_interest(df)

    counts = {
        "rows": n,
        "V1_debt_gt_liabilities": int(v1.sum()),
        "V2_reg_min_captured": int((v2["v2_status"] == "reg_min_captured").sum()),
        "V2_fail_coverage": int((v2["v2_status"] == "FAIL").sum()),
        "V2_sbic_pass(debt>=implied)": int((v2["v2_status"] == "sbic_pass").sum()),
        "V2_sbic_below_implied": int((v2["v2_status"] == "sbic_below_implied").sum()),
        "V3_ratio_out_of_band": int(v3.sum()),
        "V4_ie_gt_expenses": int(v4_ie.sum()),
        "V4_amort_gt_ie": int(v4_amort.sum()),
        "V5_netassets_identity_fail": int(v5.sum()),
        "V6_period_sum_violations": int(len(v6)),
        "V7_debt0_with_interest": int(v7.sum()),
    }

    # attach flags to df for saving
    df = df.copy()
    df["V1_fail"] = v1
    df["V3_fail"] = v3
    df["V4_ie_fail"] = v4_ie
    df["V4_amort_fail"] = v4_amort
    df["V5_fail"] = v5
    df["V7_missing"] = v7
    df = df.merge(v2[["cik", "form_type", "reporting_date", "v2_status"]],
                  on=["cik", "form_type", "reporting_date"], how="left")
    df.to_csv(OUT_CSV, index=False)
    v2.to_csv(DATASET_DIR / "validator_v2_detail.csv", index=False)
    v6.to_csv(DATASET_DIR / "validator_v6_detail.csv", index=False)

    print(f"=== VALIDATOR RESULTS ({label}) — {n} rows ===")
    for k, val in counts.items():
        if k != "rows":
            print(f"  {k:32s}: {val}")
    print(f"\nSaved: {OUT_CSV}")
    return counts


if __name__ == "__main__":
    run()
