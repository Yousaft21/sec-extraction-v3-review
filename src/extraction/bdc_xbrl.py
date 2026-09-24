"""
bdc_xbrl.py — Extract BDC 10-K / 10-Q financial data from XBRL into the
FilingExtraction schema. This is the pilot extraction front-end (XBRL-first).

APPROACH (see docs/DATA_DICTIONARY.md and the locked plan):
  - We map each schema field to one or more candidate us-gaap CONCEPT names and pull
    the value from the filing's XBRL facts. Concept-based mapping is robust across
    filers (unlike matching the rendered row labels, which vary).
  - XBRL `numeric_value` is already in ACTUAL dollars (no thousands scaling needed).
  - For each field we try candidate concepts in order and take the first match; if none
    match, the field is left null (an empty Fact) for the later LLM-fallback pass.
  - A coverage report prints which fields were found vs. missing, so we can refine the
    concept map filing by filing.

THIS VERSION (increment 1): metadata + balance sheet + share-class detection.
Income statement, per-class NAV, statement of changes, fair value, and the allocator
fields come in later increments.

Run a quick test:  uv run python src/extraction/bdc_xbrl.py
"""

from __future__ import annotations

import datetime
import sys
import warnings
from pathlib import Path

import pandas as pd
from edgar import set_identity, configure_http, Company

# Import the schema. The project runs scripts directly (no installed package), so we add
# the schema folder to the path and import from it.
SCHEMA_DIR = Path(__file__).resolve().parents[1] / "schema"
sys.path.insert(0, str(SCHEMA_DIR))
from models import (  # noqa: E402
    BalanceSheet, CashFlowStatement, DistributionsLeverage, Fact, FairValueHierarchy,
    FeesExpenseSupport, FilingExtraction, FinancialHighlights, IncomeStatement, PortfolioSummary,
    ShareClassNAV, StatementOfChanges, Source, TaxBasis,
)

warnings.filterwarnings("ignore")
EDGAR_IDENTITY = "brianpmoriarty@gmail.com"


# ── Concept map ───────────────────────────────────────────────────────────────
# schema field -> ordered list of candidate us-gaap concepts (first match wins).
# Where a line is commonly company-specific, we list the standard options and accept
# that some filers will miss here (refined as we test more funds).

BALANCE_SHEET_CONCEPTS: dict[str, list[str]] = {
    "total_assets": ["us-gaap:Assets"],
    "total_liabilities": ["us-gaap:Liabilities"],
    # Net assets = stockholders'/members' equity for an investment company. Order matters:
    #   - StockholdersEquity FIRST — corp-structured BDCs (equals AssetsNet when both tagged).
    #   - StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest — funds with
    #     minority interests (e.g. AB Private Lending Fund).
    #   - MembersCapital / MembersEquity — LLC/partnership funds (e.g. Terra Income Fund 6 LLC)
    #     that don't tag StockholdersEquity at all.
    #   - PartnersCapitalIncludingPortionAttributableToNoncontrollingInterest — partnership structure
    #   - AssetsNet LAST — fallback only. Multiple filers (Hercules, Oxford Square, First Eagle)
    #     mis-sign this as negative, so sign correction is applied when this concept is used.
    "total_net_assets": ["us-gaap:StockholdersEquity",
                         "us-gaap:StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
                         "us-gaap:MembersCapital",
                         "us-gaap:MembersEquity",
                         "us-gaap:PartnersCapitalIncludingPortionAttributableToNoncontrollingInterest",
                         "us-gaap:AssetsNet"],
    "investments_at_fair_value": [
        "us-gaap:InvestmentOwnedAtFairValue",
        "us-gaap:InvestmentsFairValueDisclosure",
        "us-gaap:AvailableForSaleSecuritiesDebtSecurities",
    ],
    "cash_and_equivalents": ["us-gaap:CashAndCashEquivalentsAtCarryingValue"],
    "total_debt": [
        "us-gaap:DebtLongtermAndShorttermCombinedAmount",  # True combined total (preferred)
        "us-gaap:LongTermDebt",  # Balance-sheet-level long-term debt
        "us-gaap:Debt",  # Generic debt total (used by some filers as top-level aggregate)
        "us-gaap:Borrowings",
        "us-gaap:DebtAndCapitalLeaseObligations",
        # NOTE: DebtInstrumentCarryingAmount is an INSTRUMENT-LEVEL concept (dimensioned by
        # DebtInstrumentAxis). It belongs in DEBT_INSTRUMENT_CONCEPTS for per-instrument
        # extraction, NOT here. If it appears undimensioned, it's likely an incomplete tag.
    ],
    # Balance-sheet detail (§2, Theme 4) — undimensioned instant facts, same extraction as above.
    "interest_receivable": ["us-gaap:InterestReceivable"],
    "receivable_for_investments": ["us-gaap:ReceivableInvestmentSale"],
    "other_assets": ["us-gaap:OtherAssets"],
    "payable_for_investments": ["us-gaap:PayableInvestmentPurchase"],
    "interest_payable": ["us-gaap:InterestPayableCurrentAndNoncurrent"],
    "management_fee_payable": ["us-gaap:ManagementFeePayable",
                              "us-gaap:ManagementAndIncentiveFeesPayable"],
    "distribution_payable": ["us-gaap:DistributionPayable",
                            "us-gaap:DividendsPayableCurrentAndNoncurrent"],
    "additional_paid_in_capital": ["us-gaap:AdditionalPaidInCapital",
                                   "us-gaap:AdditionalPaidInCapitalCommonStock"],
    "accumulated_deficit": ["us-gaap:RetainedEarningsAccumulatedDeficit"],
    "liabilities_and_equity": ["us-gaap:LiabilitiesAndStockholdersEquity",
                              "us-gaap:LiabilitiesAndPartnersCapital"],
}

# AGGREGATE debt concepts: a filer may tag its WHOLE borrowings total under one of these, so
# they must NEVER be summed with specific components (that double-counts — Investcorp tags total
# borrowings 136.9M under both LongTermDebt and NotesPayable, while separately tagging the
# 71.9M revolver LineOfCredit and 65M NotesPayableCurrent; summing NotesPayable + LineOfCredit
# gave a bogus 207.4M > 144.1M total liabilities). Each is only ever a STANDALONE total candidate.
AGGREGATE_DEBT_CONCEPTS = [
    "us-gaap:DebtLongtermAndShorttermCombinedAmount",  # true combined total (highest priority)
    "us-gaap:LongTermDebt",
    "us-gaap:Debt",
    "us-gaap:Borrowings",
    "us-gaap:DebtAndCapitalLeaseObligations",
    "us-gaap:NotesPayable",  # some filers use this as the top-level borrowings total, net
]

# Debt COMPONENTS grouped by instrument SLOT. Within a group the concepts are alternative
# taggings of the SAME instrument (take the MAX to dedupe); across groups they are distinct
# instruments (SUM). Only specific instrument concepts belong here — aggregate/total concepts
# (above) are excluded so a component sum can never fold a total into itself. This replaces the
# old flat sum, which double-counted when a filer tagged one facility under two concepts
# (Nuveen Churchill: SecuredDebt 120.2M AND LineOfCredit 120.75M are the same revolver — max
# gives 120.75M, not their 240.9M sum).
DEBT_GROUPS = {
    # Secured revolving credit facility — SecuredDebt and LineOfCredit routinely occupy this
    # same slot (confirmed on Nuveen Churchill), so they must be MAX'd, never summed.
    "revolver": [
        "us-gaap:LineOfCredit",
        "us-gaap:LinesOfCreditCurrent",
        "us-gaap:LongTermLineOfCredit",
        "us-gaap:SecuredDebt",
        "us-gaap:SecuredLongTermDebt",
    ],
    # Notes / unsecured / subordinated issuances. NotesPayable is DELIBERATELY absent — it is an
    # aggregate (see AGGREGATE_DEBT_CONCEPTS); NotesPayableCurrent is the specific-issuance form.
    "notes": [
        "us-gaap:NotesPayableCurrent",
        "us-gaap:SeniorNotes",
        "us-gaap:UnsecuredDebt",
        "us-gaap:ConvertibleNotesPayable",
        "us-gaap:SubordinatedDebt",
        "us-gaap:JuniorSubordinatedNotes",
        "us-gaap:SecuredDebtOther",
    ],
    "other": [
        "us-gaap:OtherLongTermDebt",
    ],
}
# Flat list retained for any callers that still want the raw component universe.
DEBT_SUM_CONCEPTS = [c for group in DEBT_GROUPS.values() for c in group]

# Groups used to construct the "sum of specific components" debt candidate. Same as DEBT_GROUPS
# but with us-gaap:NotesPayable prepended to the notes slot. DEBT_GROUPS excludes it because some
# filers use NotesPayable as their grand-total borrowings line — but that made the component sum
# miss the notes entirely when a filer reports NotesPayable (notes) alongside a distinct
# LineOfCredit (revolver): Gladstone Capital has NotesPayable 192.7M + LineOfCredit 213.2M = 405.9M
# true debt. Because the slot takes MAX-within-group, a filer where NotesPayable IS the aggregate
# of present note concepts still dedupes to NotesPayable (no double count); NotesPayable also stays
# an aggregate TOTAL candidate, so a fund where it is the true grand total selects it as a total
# (its component sum equals it, not larger).
DEBT_GROUPS_FOR_SUM = {g: list(cs) for g, cs in DEBT_GROUPS.items()}
DEBT_GROUPS_FOR_SUM["notes"] = ["us-gaap:NotesPayable"] + DEBT_GROUPS_FOR_SUM["notes"]

# Funds with SBA/SBIC exemptive relief — asset coverage excludes SBA debentures, so coverage-
# implied debt understates balance-sheet debt. Used for the one-sided V2 (debt must be >= implied)
# and to skip the V2 tie-break in selection. Single source of truth (validators imports this).
SBIC_CIKS = {
    "0001377936", "0000017313", "0001143513", "0001085869", "0001326003",
    "0001379785", "0001487918", "0001655050", "0001508171", "0001490349",
    "0000814083", "0001396440",
}

# Some filers (e.g. Oxford Square's baby bonds) tag debt/interest PER INSTRUMENT on this axis
# with no undimensioned fund-level total at all. Reassessment (diagnostic pass, this session):
# 195/190 total_debt/interest_expense nulls investigated by re-scanning each null filing's full
# XBRL fact table; concepts already in our maps (DebtInstrumentCarryingAmount,
# InterestExpenseDebt, etc.) showed up repeatedly but DIMENSIONED, not undimensioned. Restricted
# to filings where this is the ONLY populated axis (no cross-tab with LongtermDebtType/
# CreditFacility/subsidiary axes) — Carlyle Secured Lending cross-tabs across FOUR axes
# simultaneously and blindly summing there overstates its own combined total by ~20%, so those
# stay null rather than risk a wrong number.
DEBT_INSTRUMENT_AXIS = "dim_us-gaap_DebtInstrumentAxis"
DEBT_INSTRUMENT_CONCEPTS = ["us-gaap:DebtInstrumentCarryingAmount", "us-gaap:DebtInstrumentFaceAmount"]

# Per-share-class fields (Data Dictionary §3). These come as facts dimensioned by the
# share-class axis below. First candidate concept that yields classes wins.
SHARE_CLASS_AXIS = "dim_us-gaap_StatementClassOfStockAxis"
# Some filers (e.g. Blackstone) report income components split by investment affiliation
# (unaffiliated / affiliated-noncontrolled / affiliated-controlled) instead of one total.
AFFILIATION_AXIS = "dim_us-gaap_InvestmentIssuerAffiliationAxis"
# Fair-value hierarchy (Data Dictionary §6). Investment fair value is tagged by level on
# this axis (cross-tabbed with asset-type / valuation-technique). First concept wins.
FV_HIERARCHY_AXIS = "dim_us-gaap_FairValueByFairValueHierarchyLevelAxis"
FV_CONCEPTS = ["us-gaap:InvestmentOwnedAtFairValue", "us-gaap:InvestmentsFairValueDisclosure"]

# Schedule of investments — holding-level facts on the investment-identifier axis (§9).
# Member label is "Issuer Name | Affiliation". Reassessment 2026-06-08 confirmed these are
# the robustly-tagged us-gaap concepts; per-filer-inconsistent ones (rate, commitment) are
# handled gracefully (the derived metric stays null when coverage is thin).
INVESTMENT_AXIS = "dim_us-gaap_InvestmentIdentifierAxis"
HOLDING_CONCEPTS = {
    "us-gaap:InvestmentOwnedAtFairValue": "fair_value",
    "us-gaap:InvestmentOwnedAtCost": "cost",
    "us-gaap:InvestmentOwnedBalancePrincipalAmount": "principal",
    "us-gaap:InvestmentInterestRate": "rate",                    # all-in rate (often untagged)
    "us-gaap:InvestmentBasisSpreadVariableRate": "spread",       # spread over base (robust)
    "us-gaap:InvestmentInterestRatePaidInKind": "pik_rate",
    "us-gaap:InvestmentInterestRateFloor": "floor",
    "us-gaap:InvestmentOwnedBalanceShares": "shares",
    "us-gaap:InvestmentCompanyFinancialCommitmentToInvesteeFutureAmount": "commitment",
    "us-gaap:InvestmentOwnedPercentOfNetAssets": "pct_na",
}
# Additive holding fields (summed across a member's same-date facts); the rest are rate-like
# attributes where we keep the first non-null value.
_HOLDING_ADDITIVE = {"fair_value", "cost", "principal", "commitment", "shares"}
# STRING-valued holding attributes (date / enumerated reference rate). numeric_value is null for
# these — read the fact `value`. Tagged by ~half the filers (bimodal: rich or absent; e.g. AB 100%,
# Apollo 94%, Blackstone/Golub 0%). Captured for ISSUE-LEVEL matching in the cross-BDC holdings
# comparison (see docs/HOLDINGS_COMPARISON_PLAN.md); not used by the §9 summary metrics. First
# non-null per member; reference_rate is normalized from the FASB enum URI to SOFR/LIBOR/PRIME/etc.
HOLDING_STR_CONCEPTS = {
    "us-gaap:InvestmentMaturityDate": "maturity",
    "us-gaap:InvestmentVariableInterestRateTypeExtensibleEnumeration": "reference_rate",
    "us-gaap:InvestmentAcquisitionDate": "acquisition_date",
}


def _parse_reference_rate(uri: str) -> str:
    """Normalize a FASB extensible-enumeration reference-rate URI to a short label.
    e.g. 'http://fasb.org/us-gaap/2025#SecuredOvernightFinancingRateSofrMember' -> 'SOFR'."""
    tok = uri.split("#")[-1].replace("Member", "")
    low = tok.lower()
    for needle, label in (("sofr", "SOFR"), ("euribor", "EURIBOR"), ("libor", "LIBOR"),
                          ("prime", "PRIME"), ("base", "BASE")):
        if needle in low:
            return label
    return tok or uri
# Trust the FV-weighted all-in yield only if the rate concept covers >= this share of FV
# (Apollo/First Eagle barely tag InvestmentInterestRate -> their yield stays null, by design).
HOLDING_YIELD_COVERAGE_MIN = 0.60
# Schedule-of-investments reconciliation (Layer 2 gate). The summed holding fair values
# should ~equal the balance-sheet investments total. A few filers tag SUBTOTAL/aggregation
# rows (by-industry, by-type, grand totals — e.g. Kennedy Lewis pre-2025) on the holding
# axis, so the leaves over-sum by multiples. When the (post-Layer-1) sum exceeds the balance
# sheet by this factor, the SOI is structurally contaminated -> we SUPPRESS the derived §9
# metrics (leave them null) rather than publish corrupted numbers. 1.25 sits well above the
# observed legit-noise band (most filings reconcile within 1.05-1.2x; the broken ones are >=2x).
HOLDINGS_RECON_GATE = 1.25
# Layer-2 UNDER-coverage gate: if the leaf holdings sum to LESS than this fraction of the
# balance-sheet investments total, the SOI axis was only partially tagged — the §9 metrics
# (top_10_concentration, FV-weighted means, num_holdings) are computed on a fraction of the
# book and are misleading (e.g. top_10 → ~100% when only a few names are tagged). Suppress
# them rather than publish unrepresentative numbers. Most filings reconcile at ~1.0-1.2x, so
# a sum under 0.70x means real under-tagging, not noise. 0.70 suppresses the confirmed worst
# case (Goldman Sachs BDC 10-Q 2023-06-30: tagged holdings = 4% of balance-sheet investments,
# yet top_10_concentration was published as 1.00) while leaving borderline ~0.8x filings alone.
HOLDINGS_COVERAGE_MIN = 0.70
# Layer-1 scale-reconciliation tolerance: dropping a minority decimals-scale group only counts
# as "the fix" if the remaining leaves land within this fraction of the balance-sheet total.
HOLDINGS_SCALE_TOL = 0.05
# hierarchy member suffix -> FairValueHierarchy field
FV_LEVEL_FIELDS = {
    "FairValueInputsLevel1Member": "fv_level_1",
    "FairValueInputsLevel2Member": "fv_level_2",
    "FairValueInputsLevel3Member": "fv_level_3",
    "FairValueMeasuredAtNetAssetValuePerShareMember": "fv_nav_practical_expedient",
}
PER_CLASS_CONCEPTS: dict[str, list[str]] = {
    # Same ordering rationale as total_net_assets (StockholdersEquity first so First Eagle's
    # mis-signed per-class AssetsNet doesn't drive a negative computed NAV).
    "class_net_assets": ["us-gaap:StockholdersEquity", "us-gaap:MembersCapital",
                         "us-gaap:MembersEquity", "us-gaap:AssetsNet"],
    "class_shares_outstanding": [
        "us-gaap:SharesOutstanding",
        "us-gaap:CommonStockSharesOutstanding",
        "dei:EntityCommonStockSharesOutstanding",
    ],
    "class_nav_per_share": ["us-gaap:NetAssetValuePerShare"],
}

# Income statement (Data Dictionary §4) — DURATION facts. Components (interest / PIK /
# dividend / other) sum to total_investment_income (C7).
INCOME_CONCEPTS: dict[str, list[str]] = {
    "interest_income": ["us-gaap:InterestIncomeOperatingPaidInCash",
                        "us-gaap:InvestmentIncomeInterest", "us-gaap:InterestIncomeOperating"],
    "pik_interest_income": ["us-gaap:InterestIncomeOperatingPaidInKind"],
    # PIK dividends + the combined interest-and-dividend PIK line. Captured so C7 can
    # bound a filer's total PIK income (some break PIK out here, some fold it into the
    # interest line). Additive: these feed the C7 PIK band only, not C5/derived.
    "pik_dividend_income": ["us-gaap:DividendIncomeOperatingPaidInKind"],
    "pik_income_combined": ["us-gaap:InterestAndDividendIncomeOperatingPaidInKind"],
    "dividend_income": ["us-gaap:DividendIncomeOperating", "us-gaap:InvestmentIncomeDividend"],
    "other_investment_income": ["us-gaap:OtherIncome", "us-gaap:OtherInvestmentIncomeOperating"],
    "total_investment_income": ["us-gaap:GrossInvestmentIncomeOperating",
                                "us-gaap:InvestmentIncomeOperating", "us-gaap:InvestmentIncomeNet"],
    # Dictionary defines total_expenses NET of fee waivers (NII is computed off the net
    # figure). Candidate order = net concepts first; the GROSS line
    # (InvestmentIncomeInvestmentExpense) is the LAST resort so a filer that tags both
    # gross + net (e.g. AB Private Lending) picks the net one and C5 reconciles.
    "total_expenses": ["us-gaap:OperatingExpenses", "us-gaap:InvestmentCompanyExpensesNet",
                       "us-gaap:InvestmentCompanyExpenseAfterReductionOfFeeWaiverAndReimbursement",
                       "us-gaap:InvestmentIncomeInvestmentExpense"],
    # Income/excise tax — subtracted to reconcile NII (C5). Prefer the GAAP total-tax
    # line; fall back to the investment-company-specific excise-tax concept, then the
    # combined excise/sales-tax line some filers use (e.g. Crescent). NOTE: this is
    # refined after the extract loop for filers that split tax into Current + Deferred
    # (e.g. Oaktree) — see the income_tax refinement below.
    "income_tax_expense": ["us-gaap:IncomeTaxExpenseBenefit",
                           "us-gaap:InvestmentCompanyExciseTaxExpense",
                           "us-gaap:ExciseAndSalesTaxes"],
    "net_investment_income": ["us-gaap:NetInvestmentIncome"],
    # Authoritative subtotals used as C5 cross-check anchors (Data Dictionary §4).
    "income_before_tax": [
        "us-gaap:IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"],
    "nii_after_expense_and_tax": ["us-gaap:InvestmentIncomeOperatingAfterExpenseAndTax"],
    "net_realized_gain_loss": [
        "us-gaap:RealizedGainLossInvestmentDerivativeAndForeignCurrencyTransactionPriceChangeOperatingAfterTax",
        "us-gaap:GainLossOnInvestments", "us-gaap:RealizedInvestmentGainsLosses"],
    "net_change_unrealized": [
        "us-gaap:UnrealizedGainLossInvestmentDerivativeAndForeignCurrencyTransactionPriceChangeOperatingAfterTax",
        "us-gaap:UnrealizedGainLossOnInvestments"],
    "net_increase_in_net_assets_ops": ["us-gaap:NetIncomeLoss", "us-gaap:ProfitLoss"],
}

# Fees (Data Dictionary §11) — DURATION facts.
FEE_CONCEPTS: dict[str, list[str]] = {
    "management_fee": ["us-gaap:ManagementFeeExpense", "us-gaap:InvestmentCompanyManagementFeeExpense"],
    "incentive_fee": ["us-gaap:IncentiveFeeExpense"],
}

# Expense breakdown (§11, Theme 5) — DURATION facts that decompose total_expenses. These are
# GROSS lines (their sum can exceed NET total_expenses when waivers apply -> C10 bounds each
# component, not the sum). Interest expense is tagged under many concepts -> prefer the total.
EXPENSE_CONCEPTS: dict[str, list[str]] = {
    # Prefer the TOTAL interest & debt-financing line over the debt-only sub-line. Verified on
    # two filings: Hercules Q3-23 tags both InterestExpense (18.95M total) and InterestExpenseDebt
    # (16.43M debt-only); BlackRock TCP tags InterestAndDebtExpense (total, has a 3mo fact) and
    # InterestExpenseDebt (only 6mo -> caused a YTD leak). The debt-only concepts are therefore
    # LAST. InterestExpenseDebtExcludingAmortization is last of all (understates by amortization).
    "interest_expense": ["us-gaap:InterestAndDebtExpense",
                         "us-gaap:InterestExpense",
                         "us-gaap:InterestAndOtherDebtRelatedCosts",     # SLR Investment Corp
                         "us-gaap:InterestAndCreditFacilityExpenses",    # Carlyle Secured Lending
                         "us-gaap:InterestExpenseOperating",
                         "us-gaap:InterestExpenseBorrowings",
                         "us-gaap:InterestExpenseDebt",                  # debt-only sub-line
                         "us-gaap:InterestExpenseDebtExcludingAmortization"],
    "administrative_fees": ["us-gaap:AdministrativeFeesExpense"],
    "professional_fees": ["us-gaap:ProfessionalFees"],
    "other_g_and_a": ["us-gaap:OtherGeneralAndAdministrativeExpense",
                      "us-gaap:GeneralAndAdministrativeExpense"],
    "director_trustee_fees": ["us-gaap:TrusteeFees", "us-gaap:NoninterestExpenseDirectorsFees"],
    "amortization_of_financing_costs": ["us-gaap:AmortizationOfFinancingCosts",
                                        "us-gaap:AmortizationOfFinancingCostsAndDiscounts"],
}

# Portfolio scalars (Data Dictionary §9) — INSTANT facts.
PORTFOLIO_SCALAR_CONCEPTS: dict[str, list[str]] = {
    "investments_at_cost": ["us-gaap:InvestmentOwnedAtCost", "us-gaap:InvestmentOwnedAtCostNet"],
}

# Tax basis (§13, Theme 6) — INSTANT facts (mostly 10-K). The portfolio's tax position +
# accumulated distributable earnings by tax character.
TAX_BASIS_CONCEPTS: dict[str, list[str]] = {
    "tax_cost_of_investments": ["us-gaap:TaxBasisOfInvestmentsCostForIncomeTaxPurposes"],
    "tax_unrealized_appreciation": ["us-gaap:TaxBasisOfInvestmentsGrossUnrealizedAppreciation"],
    "tax_unrealized_depreciation": ["us-gaap:TaxBasisOfInvestmentsGrossUnrealizedDepreciation"],
    "tax_unrealized_net": ["us-gaap:TaxBasisOfInvestmentsUnrealizedAppreciationDepreciationNet"],
    "undistributed_ordinary_income": [
        "us-gaap:InvestmentCompanyDistributableEarningsLossAccumulatedOrdinaryIncomeLoss"],
    "undistributed_lt_capital_gains": [
        "us-gaap:InvestmentCompanyDistributableEarningsLossAccumulatedLongTermCapitalGainLoss"],
}
# Return of capital ($ tax character of distributions, §8) — DURATION. Feeds return_of_capital_pct.
ROC_CONCEPTS = ["us-gaap:InvestmentCompanyTaxReturnOfCapitalDistribution"]

# Financial highlights (§7). Often per-class and fuller in 10-K; expense/NII ratios may be
# absent in 10-Q (LLM-fallback / 10-K territory).
HIGHLIGHTS_CONCEPTS: dict[str, list[str]] = {
    "expense_ratio": ["us-gaap:InvestmentCompanyExpenseRatio"],
    "net_investment_income_ratio": ["us-gaap:InvestmentCompanyRatioOfNetInvestmentIncomeLossToAverageNetAssets1"],
    "total_return": ["us-gaap:InvestmentCompanyTotalReturn"],
    "portfolio_turnover": ["us-gaap:InvestmentCompanyPortfolioTurnover"],
}

# Distributions & leverage (§8).
DIST_LEVERAGE_CONCEPTS: dict[str, list[str]] = {
    "asset_coverage_ratio": ["us-gaap:InvestmentCompanySeniorSecurityIndebtednessAssetCoverageRatio"],
    "weighted_avg_interest_rate": ["us-gaap:LongTermDebtWeightedAverageInterestRateOverTime",
                                   "us-gaap:DebtWeightedAverageInterestRate"],
}

# Liquidity (§12) — undrawn revolver/credit-facility capacity comes from
# us-gaap:LineOfCreditFacilityRemainingBorrowingCapacity via FactSet.undrawn_capacity(), which
# handles the undimensioned total (Apollo/Blackstone/HPS) and the cross-tabbed per-facility case
# (AB/BlackRock/John Hancock/PGIM/Prospect). See that method for the methodology and C8 for the gate.

# Statement of cash flows (§5b) — DURATION facts, undimensioned, for the primary period. For an
# investment company, buying/selling investments is an OPERATING activity (no separate investing
# section usually), so net_cash_investing is often absent. net_change_in_cash is the bottom-line
# change INCLUDING the FX effect; effect_of_fx is captured so C9 foots exactly (op+inv+fin+fx).
CASH_FLOW_CONCEPTS: dict[str, list[str]] = {
    "net_cash_operating": ["us-gaap:NetCashProvidedByUsedInOperatingActivities"],
    "net_cash_investing": ["us-gaap:NetCashProvidedByUsedInInvestingActivities"],
    "net_cash_financing": ["us-gaap:NetCashProvidedByUsedInFinancingActivities"],
    "effect_of_fx": [
        "us-gaap:EffectOfExchangeRateOnCashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
        "us-gaap:EffectOfExchangeRateOnCashAndCashEquivalents"],
    "net_change_in_cash": [
        "us-gaap:CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalentsPeriodIncreaseDecreaseIncludingExchangeRateEffect",
        "us-gaap:CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalentsPeriodIncreaseDecreaseExcludingExchangeRateEffect",
        "us-gaap:CashAndCashEquivalentsPeriodIncreaseDecrease"],
    "interest_paid": ["us-gaap:InterestPaidNet", "us-gaap:InterestPaid"],
    "investment_purchases": ["us-gaap:PaymentsForPurchaseOfInvestmentOperatingActivity",
                             "us-gaap:PaymentsToAcquireInvestments"],
    "investment_sales": ["us-gaap:ProceedsFromDispositionOfInvestmentOperatingActivity",
                         "us-gaap:ProceedsFromSaleMaturityAndCollectionsOfInvestments"],
}

# Statement of changes (§5) — only the distributions total for now (enables coverage).
CHANGES_CONCEPTS: dict[str, list[str]] = {
    "distributions_declared": ["us-gaap:InvestmentCompanyDividendDistribution",
                               "us-gaap:DistributionsMade"],
    # Capital share transactions (DURATION), best-effort. The net-asset roll-forward has many
    # filer-specific components (DRIP reinvestment, offering costs, early-repurchase deductions),
    # so C6 is SOFT (flag-and-keep): it passes for filers whose components net out within
    # tolerance, and the captured line items stay useful data regardless of whether C6 closes.
    "capital_raised": ["us-gaap:ProceedsFromIssuanceOfCommonStock",
                       "us-gaap:StockIssuedDuringPeriodValueNewIssues"],
    "repurchases": ["us-gaap:StockRepurchasedDuringPeriodValue",
                    "us-gaap:PaymentsForRepurchaseOfCommonStock",
                    "us-gaap:StockRepurchasedAndRetiredDuringPeriodValue"],
}

# Capital share activity (§5, detail) — DURATION facts, tagged PER SHARE CLASS (no undimensioned
# total for most filers) -> extracted via duration_class_scalar (undimensioned, else sum over the
# share-class axis). The DRIP value also feeds the C6 roll-forward retry.
SHARE_ACTIVITY_CONCEPTS: dict[str, list[str]] = {
    "shares_issued_new": ["us-gaap:StockIssuedDuringPeriodSharesNewIssues"],
    "proceeds_new_issues": ["us-gaap:StockIssuedDuringPeriodValueNewIssues"],
    "shares_issued_drip": ["us-gaap:StockIssuedDuringPeriodSharesDividendReinvestmentPlan"],
    "value_drip": ["us-gaap:StockIssuedDuringPeriodValueDividendReinvestmentPlan"],
    "shares_repurchased": ["us-gaap:StockRepurchasedDuringPeriodShares",
                           "us-gaap:StockRepurchasedAndRetiredDuringPeriodShares"],
}


# ── Fact access ─────────────────────────────────────────────────────────────────

class FactSet:
    """Thin wrapper over a filing's XBRL facts as a single DataFrame, with helpers
    to pull a scalar value by concept for the current reporting period."""

    def __init__(self, facts_df: pd.DataFrame, reporting_date: str):
        self.df = facts_df
        self.reporting_date = reporting_date  # 'YYYY-MM-DD'

    @staticmethod
    def _iso(v) -> str:
        return str(v)[:10] if v is not None else ""

    def scalar(self, concepts: list[str]) -> Fact:
        """First non-dimensioned fact (current instant period) among candidate concepts."""
        for concept in concepts:
            rows = self.df[
                (self.df["concept"] == concept)
                & (self.df["is_dimensioned"] == False)  # noqa: E712
                & (self.df["period_type"] == "instant")  # instant facts only (see scalar_any)
            ]
            if rows.empty:
                continue
            # Require the instant to match the reporting date. A fact tagged at a stale
            # instant (prior period end) is not this filing's value; accepting it silently
            # (old behaviour) let wrong-date balances through at full confidence.
            rows = rows.copy()
            rows["_inst"] = rows["period_instant"].map(self._iso)
            cur = rows[(rows["_inst"] == self.reporting_date) & rows["numeric_value"].notna()]
            if not cur.empty:
                return Fact(value=float(cur.iloc[0]["numeric_value"]), source=Source.XBRL,
                            confidence=0.98, raw_text=str(cur.iloc[0].get("label", "")) or None)
            # Fallback: latest available instant, but flag the date mismatch and cut confidence
            # so validators can catch it rather than the value being trusted at 0.98.
            avail = rows[rows["numeric_value"].notna()].sort_values("_inst")
            if not avail.empty:
                r = avail.iloc[-1]
                return Fact(value=float(r["numeric_value"]), source=Source.XBRL, confidence=0.70,
                            raw_text=f"{r.get('label','') or concept.split(':')[-1]} "
                                     f"[instant {r['_inst']} != reporting {self.reporting_date}]")
        return Fact()  # not found -> empty, value stays None

    def scalar_with_concept(self, concepts: list[str]) -> tuple[Fact, str | None]:
        """Like scalar() but also returns which candidate concept produced the value.
        Needed for total_net_assets, where the sign-correction rule depends on whether the
        matched concept was us-gaap:AssetsNet (the one filers mis-sign)."""
        for concept in concepts:
            f = self.scalar([concept])
            if f.value is not None:
                return f, concept
        return Fact(), None

    def instant_scalar_at(self, concepts: list[str], date_iso: str) -> Fact:
        """First non-dimensioned instant value among candidates whose instant == date_iso.
        Used for the statement-of-changes BEGINNING balance (equity at the prior period end,
        i.e. the day before period_start)."""
        for concept in concepts:
            rows = self.df[
                (self.df["concept"] == concept)
                & (self.df["is_dimensioned"] == False)  # noqa: E712
                & (self.df["period_type"] == "instant")
            ]
            if rows.empty:
                continue
            rows = rows.copy()
            rows["_inst"] = rows["period_instant"].map(self._iso)
            cur = rows[(rows["_inst"] == date_iso) & rows["numeric_value"].notna()]
            if not cur.empty:
                r = cur.iloc[0]
                return Fact(value=float(r["numeric_value"]), source=Source.XBRL, confidence=0.95,
                            raw_text=str(r.get("label", "")) or None)
        return Fact()

    def sum_scalar(self, concepts: list[str]) -> Fact:
        """Sum current-period non-dimensioned values across concepts (e.g. some filers
        report cash as separate Cash + CashEquivalents lines instead of one combined)."""
        total, found, parts, stale = 0.0, False, [], False
        for concept in concepts:
            rows = self.df[
                (self.df["concept"] == concept)
                & (self.df["is_dimensioned"] == False)  # noqa: E712
                & (self.df["period_type"] == "instant")
            ].copy()
            if rows.empty:
                continue
            rows["_inst"] = rows["period_instant"].map(self._iso)
            # Only sum components tagged at the reporting date — mixing a current value with a
            # prior-period value across concepts produces a meaningless total.
            cur = rows[(rows["_inst"] == self.reporting_date) & rows["numeric_value"].notna()]
            if not cur.empty:
                total += float(cur.iloc[0]["numeric_value"])
                found = True
                parts.append(concept.split(":")[-1])
            else:
                avail = rows[rows["numeric_value"].notna()].sort_values("_inst")
                if not avail.empty:
                    total += float(avail.iloc[-1]["numeric_value"])
                    found = True
                    stale = True
                    parts.append(concept.split(":")[-1] + "*")
        if found:
            conf = 0.70 if stale else 0.95
            note = " + ".join(parts) + (" [* stale instant]" if stale else "")
            return Fact(value=total, source=Source.XBRL, confidence=conf, raw_text=note)
        return Fact()

    def grouped_debt_sum(self, groups: dict[str, list[str]]) -> Fact:
        """Total debt from grouped components: MAX within each instrument group (dedupes a
        facility tagged under two concepts), SUM across groups (distinct instruments). Only
        reporting-date instant facts are used. Returns empty Fact if no component is present."""
        group_totals = {}
        parts = []
        for gname, concepts in groups.items():
            best_val, best_concept = None, None
            for concept in concepts:
                f = self.scalar([concept])
                if f.value is not None and (best_val is None or f.value > best_val):
                    best_val, best_concept = f.value, concept.split(":")[-1]
            if best_val is not None:
                group_totals[gname] = best_val
                parts.append(f"{gname}:{best_concept}={best_val:,.0f}")
        if not group_totals:
            return Fact()
        total = sum(group_totals.values())
        return Fact(value=total, source=Source.XBRL, confidence=0.88,
                    raw_text="grouped[" + " + ".join(parts) + "] (principal/carrying)")

    def _rollup_aware_value(self, vals: list[float], label: str) -> tuple[float, float, str]:
        """Given per-instrument values for ONE axis member set, return (value, confidence,
        raw_text). If one member's value equals the sum of the OTHERS, it's a rollup/subtotal
        sitting alongside its own components (Oxford Square: 'UnsecuredNotes' == its 3 rate
        tranches summed) — use that member alone, not the sum of everything. Otherwise sum all
        members as the best estimate, at lower confidence (no rollup hierarchy to confirm it)."""
        if len(vals) == 1:
            return vals[0], 0.95, f"{label} (single debt instrument)"
        total = sum(vals)
        # Rollup detection: one member equals the sum of the others (a subtotal tagged
        # alongside its own components). Require >= 3 values AND a UNIQUE maximum — otherwise
        # two equal facilities like [100, 100] wrongly collapse to 100 (each "equals the rest").
        if len(vals) >= 3:
            mx = max(vals)
            if vals.count(mx) == 1:
                rest = total - mx
                if rest > 0 and abs(mx - rest) / rest < 0.01:
                    return mx, 0.90, (f"{label} (rollup member of {len(vals)}, "
                                      f"matches sum of components)")
        return total, 0.85, f"{label} (sum of {len(vals)} debt instruments, no rollup detected)"

    def axis_scalar(self, concepts: list[str]) -> Fact:
        """Instant fact reported PER DEBT INSTRUMENT (dimensioned by DEBT_INSTRUMENT_AXIS)
        rather than one undimensioned total. Restricted to rows where that axis is the ONLY
        populated dimension — see DEBT_INSTRUMENT_CONCEPTS docstring for why cross-tabbed
        filers are deliberately left null instead of guessed."""
        if DEBT_INSTRUMENT_AXIS not in self.df.columns:
            return Fact()
        dim_cols = self._dim_cols
        for concept in concepts:
            rows = self.df[(self.df["concept"] == concept)
                           & (self.df["period_type"] == "instant")
                           & self.df[DEBT_INSTRUMENT_AXIS].notna()].copy()
            if rows.empty:
                continue
            rows["_n"] = rows[dim_cols].notna().sum(axis=1)
            rows["_inst"] = rows["period_instant"].map(self._iso)
            rows = rows[(rows["_n"] == 1) & (rows["_inst"] == self.reporting_date)
                        & rows["numeric_value"].notna()]
            if rows.empty:
                continue
            rows = rows.drop_duplicates(subset=[DEBT_INSTRUMENT_AXIS])
            vals = rows["numeric_value"].astype(float).tolist()
            val, conf, note = self._rollup_aware_value(vals, concept.split(":")[-1])
            return Fact(value=val, source=Source.XBRL, confidence=conf, raw_text=note)
        return Fact()

    def axis_duration_scalar(self, concepts: list[str], target_months: int) -> Fact:
        """Duration equivalent of axis_scalar (e.g. InterestExpenseDebt tagged per debt
        instrument rather than as one fund-level total). Same single-axis-only restriction."""
        if DEBT_INSTRUMENT_AXIS not in self.df.columns:
            return Fact()
        dim_cols = self._dim_cols
        for concept in concepts:
            rows = self.df[(self.df["concept"] == concept)
                           & (self.df["period_type"] == "duration")
                           & self.df[DEBT_INSTRUMENT_AXIS].notna()].copy()
            if rows.empty:
                continue
            rows["_n"] = rows[dim_cols].notna().sum(axis=1)
            rows["_ps"] = rows["period_start"].map(self._iso)
            rows["_pe"] = rows["period_end"].map(self._iso)
            rows = rows[(rows["_n"] == 1) & (rows["_pe"] == self.reporting_date)
                        & rows["numeric_value"].notna()].copy()
            if rows.empty:
                continue
            rows["_m"] = rows.apply(lambda r: self._months(r["_ps"], r["_pe"]), axis=1)
            rows = rows[rows["_m"].notna()].copy()
            if rows.empty:
                continue
            rows["_md"] = (rows["_m"] - target_months).abs()
            rows = rows[rows["_md"] <= 1]                          # reject YTD/off-period windows
            if rows.empty:
                continue
            rows = rows[rows["_md"] == rows["_md"].min()]
            rows = rows.drop_duplicates(subset=[DEBT_INSTRUMENT_AXIS])
            vals = rows["numeric_value"].astype(float).tolist()
            val, conf, note = self._rollup_aware_value(vals, concept.split(":")[-1])
            # Per-instrument axis summing is a last resort — it missed Goldman's true total
            # (7.8M axis-sum vs 27.3M undimensioned line). Cap confidence so validators/LLM
            # concept-mapping can override it.
            conf = min(conf, 0.60)
            return Fact(value=val, source=Source.XBRL, confidence=conf,
                        raw_text=f"{note} [axis fallback, low confidence]")
        return Fact()

    def discover_interest_expense(self, target_months: int) -> Fact:
        """Deterministic custom-concept discovery for interest expense — run BEFORE the
        per-instrument axis fallback. Filers like Goldman Sachs tag the total on a company
        extension concept (gsbd:InterestAndOtherDebtExpenses = 27.3M) that isn't in our map;
        the axis fallback returned only 7.8M for that filing. We scan undimensioned duration
        facts at the reporting date whose concept name looks like a TOTAL interest/debt line,
        and take the largest (the total, not a sub-component)."""
        rows = self.df[
            (self.df["is_dimensioned"] == False)  # noqa: E712
            & (self.df["period_type"] == "duration")
            & self.df["numeric_value"].notna()
        ].copy()
        if rows.empty:
            return Fact()
        rows["_ps"] = rows["period_start"].map(self._iso)
        rows["_pe"] = rows["period_end"].map(self._iso)
        rows = rows[rows["_pe"] == self.reporting_date]
        if rows.empty:
            return Fact()
        rows["_m"] = rows.apply(lambda r: self._months(r["_ps"], r["_pe"]), axis=1)
        rows = rows[rows["_m"].notna()]
        rows = rows[(rows["_m"] - target_months).abs() <= 1]  # correct period only
        if rows.empty:
            return Fact()
        # Total interest & debt financing lines: name has "Interest" AND a debt/financing word,
        # or is an "InterestAndDebt/CreditFacility" style total. Exclude income/receivable/paid/
        # payable/ratio/rate concepts, and the pure debt-only sub-line.
        local = rows["concept"].str.split(":").str[-1]
        want = local.str.contains(r"Interest", case=False) & local.str.contains(
            r"(?:AndDebt|AndOtherDebt|CreditFacilit|Borrowing|DebtExpense|FinancingExpense|Expense)",
            case=False)
        drop = local.str.contains(
            r"Income|Receivable|Paid|Payable|Ratio|Rate|Realized|Reinvest|Dividend|"
            r"IncreaseDecrease|NetInvestment|Excise|Tax", case=False)
        cand = rows[want & ~drop].copy()
        if cand.empty:
            return Fact()
        # Take the largest correct-period value (the fund-level total, not a sub-line).
        cand = cand.sort_values("numeric_value", ascending=False)
        top = cand.iloc[0]
        return Fact(value=float(top["numeric_value"]), source=Source.XBRL, confidence=0.72,
                    raw_text=f"{top['concept']} [custom-concept discovery, {top['_m']:.0f}mo]")

    def undrawn_capacity(self) -> Fact:
        """Undrawn revolver / credit-facility capacity (§12) =
        us-gaap:LineOfCreditFacilityRemainingBorrowingCapacity at the reporting date.

        Prefer the UNDIMENSIONED total — a clean fund-level figure for filers that tag it
        (Apollo/Blackstone/HPS). Otherwise the figure is only tagged per-facility, and those rows
        are CROSS-TABBED: the same total appears under a coarse axis-signature AND a finer
        breakdown (e.g. AB, John Hancock: the (CreditFacility,) sum equals the
        (CreditFacility, LineOfCreditFacility) sum). Summing ALL rows double-counts. So we group
        facts by their exact axis-signature and take the LARGEST single group's sum of distinct
        members: cross-tab groups are equal (→ that is the total), and a filer that splits debt
        across genuinely-distinct instrument types (e.g. BlackRock: revolving facilities vs note
        tranches vs promissory) yields the dominant revolving line — the most relevant, and
        conservative (never over-counts), liquidity figure. We deliberately do NOT derive undrawn
        from MaximumBorrowingCapacity − drawn: the maximum-capacity facts double-count across the
        CreditFacility + LegalEntity axes and not all filers tag facility-level drawn. C8 bounds
        the result for plausibility."""
        concept = "us-gaap:LineOfCreditFacilityRemainingBorrowingCapacity"
        rows = self.df[(self.df["concept"] == concept)
                       & (self.df["period_type"] == "instant")
                       & self.df["numeric_value"].notna()].copy()
        if rows.empty:
            return Fact()
        rows["_inst"] = rows["period_instant"].map(self._iso)
        rows = rows[rows["_inst"] == self.reporting_date]
        if rows.empty:
            return Fact()
        undim = rows[rows["is_dimensioned"] == False]  # noqa: E712
        if not undim.empty:
            return Fact(value=float(undim.iloc[0]["numeric_value"]), source=Source.XBRL,
                        confidence=0.97, raw_text="remaining capacity (undimensioned total)")
        # Only per-facility rows -> group by axis-signature; take the largest group's distinct sum.
        dim_cols = self._dim_cols
        rows["_sig"] = rows.apply(
            lambda r: tuple(sorted(c for c in dim_cols if pd.notna(r[c]))), axis=1)
        best = None
        for sig, grp in rows.groupby("_sig"):
            grp = grp.drop_duplicates(subset=list(sig)) if sig else grp
            total = float(grp["numeric_value"].sum())
            if best is None or total > best:
                best = total
        if best is None:
            return Fact()
        return Fact(value=best, source=Source.XBRL, confidence=0.90,
                    raw_text=f"remaining capacity (largest of {rows['_sig'].nunique()} axis groups)")

    @staticmethod
    def _months(ps: str, pe: str) -> int | None:
        import datetime
        try:
            a = datetime.date.fromisoformat(ps)
            b = datetime.date.fromisoformat(pe)
            return round((b - a).days / 30.44)
        except Exception:
            return None

    def _duration_best(self, concept: str, target_months: int):
        """Best non-dimensioned duration row for `concept`: ends on the reporting date
        and whose length is closest to target_months (3 for 10-Q, 12 for 10-K).
        This is how we pick the primary quarter and ignore 10-Q year-to-date rows."""
        rows = self.df[
            (self.df["concept"] == concept)
            & (self.df["is_dimensioned"] == False)  # noqa: E712
            & (self.df["period_type"] == "duration")
        ].copy()
        if rows.empty:
            return None
        rows["_ps"] = rows["period_start"].map(self._iso)
        rows["_pe"] = rows["period_end"].map(self._iso)
        rows = rows[(rows["_pe"] == self.reporting_date) & rows["numeric_value"].notna()]
        if rows.empty:
            return None
        rows["_m"] = rows.apply(lambda r: self._months(r["_ps"], r["_pe"]), axis=1)
        rows = rows[rows["_m"].notna()].copy()
        if rows.empty:
            return None
        rows["_md"] = (rows["_m"] - target_months).abs()
        # Reject any window more than 1 month off target. Without this, a concept that only
        # tags a YTD window (e.g. BlackRock TCP's InterestExpenseDebt at 6mo, no 3mo) would
        # leak the YTD value; instead we return None so duration_scalar falls through to the
        # next concept (which may carry a true 3-month fact) or ultimately null.
        rows = rows[rows["_md"] <= 1]
        if rows.empty:
            return None
        return rows.sort_values("_md").iloc[0]

    def _duration_affiliation_sum(self, concept: str, target_months: int) -> float | None:
        """Sum a duration concept across investment-affiliation members for the primary
        period. Used when a filer splits income components by affiliation rather than
        reporting one undimensioned total (e.g. Blackstone)."""
        if AFFILIATION_AXIS not in self.df.columns:
            return None
        rows = self.df[
            (self.df["concept"] == concept)
            & (self.df["period_type"] == "duration")
            & self.df[AFFILIATION_AXIS].notna()
        ].copy()
        if rows.empty:
            return None
        dim_cols = self._dim_cols
        rows["_n"] = rows[dim_cols].notna().sum(axis=1)            # affiliation is the only axis
        rows["_ps"] = rows["period_start"].map(self._iso)
        rows["_pe"] = rows["period_end"].map(self._iso)
        rows = rows[(rows["_n"] == 1) & (rows["_pe"] == self.reporting_date)
                    & rows["numeric_value"].notna()].copy()
        if rows.empty:
            return None
        rows["_m"] = rows.apply(lambda r: self._months(r["_ps"], r["_pe"]), axis=1)
        rows = rows[rows["_m"].notna()].copy()
        if rows.empty:
            return None
        rows["_md"] = (rows["_m"] - target_months).abs()
        rows = rows[rows["_md"] <= 1]                              # reject YTD/off-period windows
        if rows.empty:
            return None
        rows = rows[rows["_md"] == rows["_md"].min()]              # the primary-period window
        rows = rows.drop_duplicates(subset=[AFFILIATION_AXIS])    # one row per affiliation member
        return float(rows["numeric_value"].sum())

    def duration_scalar(self, concepts: list[str], target_months: int) -> Fact:
        """First candidate concept with a value for the primary period. For each concept
        we try the undimensioned total first, then fall back to summing across the
        investment-affiliation axis."""
        for concept in concepts:
            best = self._duration_best(concept, target_months)
            if best is not None:
                return Fact(value=float(best["numeric_value"]), source=Source.XBRL,
                            confidence=0.97, raw_text=str(best.get("label", "")) or None)
            summed = self._duration_affiliation_sum(concept, target_months)
            if summed is not None:
                return Fact(value=summed, source=Source.XBRL, confidence=0.95,
                            raw_text=f"{concept.split(':')[-1]} (sum over affiliation)")
        return Fact()

    def _duration_class_sum(self, concept: str, target_months: int) -> float | None:
        """Sum a duration concept across StatementClassOfStock members for the primary period.
        Capital share activity (shares/value issued, repurchased) is tagged PER SHARE CLASS with
        no undimensioned total for most filers (e.g. Apollo). Mirrors _duration_affiliation_sum:
        only single-axis (class-only) rows are summed, deduped per class, so cross-tabbed rows
        can't double-count."""
        if SHARE_CLASS_AXIS not in self.df.columns:
            return None
        rows = self.df[
            (self.df["concept"] == concept)
            & (self.df["period_type"] == "duration")
            & self.df[SHARE_CLASS_AXIS].notna()
        ].copy()
        if rows.empty:
            return None
        dim_cols = self._dim_cols
        rows["_n"] = rows[dim_cols].notna().sum(axis=1)            # share class is the only axis
        rows["_ps"] = rows["period_start"].map(self._iso)
        rows["_pe"] = rows["period_end"].map(self._iso)
        rows = rows[(rows["_n"] == 1) & (rows["_pe"] == self.reporting_date)
                    & rows["numeric_value"].notna()].copy()
        if rows.empty:
            return None
        rows["_m"] = rows.apply(lambda r: self._months(r["_ps"], r["_pe"]), axis=1)
        rows = rows[rows["_m"].notna()].copy()
        if rows.empty:
            return None
        rows["_md"] = (rows["_m"] - target_months).abs()
        rows = rows[rows["_md"] <= 1]                              # reject YTD/off-period windows
        if rows.empty:
            return None
        rows = rows[rows["_md"] == rows["_md"].min()]              # the primary-period window
        rows = rows.drop_duplicates(subset=[SHARE_CLASS_AXIS])    # one row per share class
        return float(rows["numeric_value"].sum())

    def duration_class_scalar(self, concepts: list[str], target_months: int) -> Fact:
        """Duration value preferring the undimensioned total, else summed across share classes
        (capital share activity — see _duration_class_sum)."""
        for concept in concepts:
            best = self._duration_best(concept, target_months)
            if best is not None:
                return Fact(value=float(best["numeric_value"]), source=Source.XBRL,
                            confidence=0.96, raw_text=str(best.get("label", "")) or None)
            summed = self._duration_class_sum(concept, target_months)
            if summed is not None:
                return Fact(value=summed, source=Source.XBRL, confidence=0.93,
                            raw_text=f"{concept.split(':')[-1]} (sum over share classes)")
        return Fact()

    def scalar_any(self, concepts: list[str], target_months: int) -> Fact:
        """Ratio/value fields that may be tagged as either instant or duration
        (e.g. asset coverage = instant; weighted-avg interest rate = duration)."""
        f = self.scalar(concepts)
        return f if f.value is not None else self.duration_scalar(concepts, target_months)

    def duration_period_start(self, concepts: list[str], target_months: int) -> str | None:
        for concept in concepts:
            best = self._duration_best(concept, target_months)
            if best is not None:
                return best["_ps"]
        return None

    @staticmethod
    def _normalize_class(member) -> str | None:
        """'bcred:CommonClassIMember' / 'us-gaap:ClassSMember' -> 'I' / 'S'."""
        s = str(member).split(":")[-1]
        for tok in ("CommonClass", "Class", "CommonStock", "Common",
                    "Shares", "Share", "Member", "Stock"):
            s = s.replace(tok, "")
        s = s.strip()
        # Drop combined members like 'SDAndI' ("Class S, D and I") — not a real class.
        if not s or "and" in s.lower():
            return None
        return s

    @property
    def _dim_cols(self) -> list[str]:
        return [c for c in self.df.columns if c.startswith("dim_")]

    def per_class(self, concepts: list[str]) -> dict[str, Fact]:
        """{class_label: Fact} from facts dimensioned ONLY by the share-class axis,
        for the current period. Single-axis filter avoids cross-tabs (e.g. class x
        consolidation). First candidate concept that yields classes wins."""
        result: dict[str, Fact] = {}
        if SHARE_CLASS_AXIS not in self.df.columns:
            return result
        dim_cols = self._dim_cols
        for concept in concepts:
            rows = self.df[
                (self.df["concept"] == concept) & self.df[SHARE_CLASS_AXIS].notna()
            ].copy()
            if rows.empty:
                continue
            rows["_ndim"] = rows[dim_cols].notna().sum(axis=1)   # only class-dimensioned
            rows["_inst"] = rows["period_instant"].map(self._iso)
            rows = rows[(rows["_ndim"] == 1) & (rows["_inst"] == self.reporting_date)]
            for _, r in rows.iterrows():
                cls = self._normalize_class(r[SHARE_CLASS_AXIS])
                if cls and cls not in result and pd.notna(r["numeric_value"]):
                    result[cls] = Fact(value=float(r["numeric_value"]),
                                       source=Source.XBRL, confidence=0.97,
                                       raw_text=str(r.get("label", "")) or None)
            if result:
                return result
        return result

    def share_classes(self) -> list[str]:
        """Clean share-class list from the share-class axis members only."""
        if SHARE_CLASS_AXIS not in self.df.columns:
            return []
        classes: list[str] = []
        for m in self.df[SHARE_CLASS_AXIS].dropna().unique():
            c = self._normalize_class(m)
            if c and c not in classes:
                classes.append(c)
        return sorted(classes)

    def _nav_practical_expedient(self) -> Fact:
        """The 'measured at NAV' (practical-expedient) bucket, which sits OUTSIDE the L1/L2/L3
        hierarchy (money-market / alternative investments). Filers tag it under varied concepts:
        on the hierarchy NAV member (e.g. us-gaap:AlternativeInvestment) or as a standalone
        '...MeasuredAtNetAssetValue' line. Reporting-date instant value (first match wins)."""
        inst = self.df[(self.df["period_type"] == "instant")
                       & self.df["numeric_value"].notna()].copy()
        if inst.empty:
            return Fact()
        inst["_inst"] = inst["period_instant"].map(self._iso)
        inst = inst[inst["_inst"] == self.reporting_date]
        if inst.empty:
            return Fact()
        inst["_ndim"] = inst[self._dim_cols].notna().sum(axis=1)
        # (a) AlternativeInvestment / InvestmentOwnedAtFairValue on the hierarchy NAV member
        if FV_HIERARCHY_AXIS in inst.columns:
            nav = inst[inst[FV_HIERARCHY_AXIS].astype(str).str.contains("NetAssetValue", na=False)
                       & (inst["_ndim"] == 1)
                       & inst["concept"].isin(["us-gaap:AlternativeInvestment",
                                               "us-gaap:InvestmentOwnedAtFairValue"])]
            if not nav.empty:
                r = nav.iloc[0]
                return Fact(value=float(r["numeric_value"]), source=Source.XBRL, confidence=0.90,
                            raw_text=f"{str(r['concept']).split(':')[-1]} (NAV member)")
        # (b) standalone undimensioned '...MeasuredAtNetAssetValue' concept (incl. custom ck:)
        und = inst[(inst["_ndim"] == 0)
                   & inst["concept"].astype(str).str.contains("MeasuredAtNetAssetValue", na=False)]
        if not und.empty:
            r = und.iloc[0]
            return Fact(value=float(r["numeric_value"]), source=Source.XBRL, confidence=0.85,
                        raw_text=str(r["concept"]).split(":")[-1])
        return Fact()

    def fv_hierarchy(self, total: float | None) -> dict[str, Fact]:
        """{fv_level_1/2/3, fv_nav_practical_expedient: Fact} from the fair-value hierarchy
        axis at the reporting date. Per level, PREFER the per-level TOTAL row (hierarchy axis
        is the only dimension — reliable, reconciles to the undimensioned total); else FALL
        BACK to summing the asset-type breakdown (hierarchy + exactly one other dim). The
        breakdown is often cross-tabbed (asset-type x valuation-technique), so a naive sum can
        double-count — we therefore TRUST the fallback only if the levels reconcile to `total`
        (the undimensioned investments-at-fair-value); otherwise we discard and leave §6 for
        the LLM/HTML fallback rather than store double-counted values."""
        if FV_HIERARCHY_AXIS not in self.df.columns:
            return {}
        dim_cols = self._dim_cols
        for concept in FV_CONCEPTS:
            rows = self.df[
                (self.df["concept"] == concept)
                & (self.df["period_type"] == "instant")
                & self.df[FV_HIERARCHY_AXIS].notna()
                & self.df["numeric_value"].notna()
            ].copy()
            if rows.empty:
                continue
            rows["_inst"] = rows["period_instant"].map(self._iso)
            rows = rows[rows["_inst"] == self.reporting_date]
            if rows.empty:
                continue
            rows["_ndim"] = rows[dim_cols].notna().sum(axis=1)
            out: dict[str, Fact] = {}
            used_sum = False
            for member, field in FV_LEVEL_FIELDS.items():
                lr = rows[rows[FV_HIERARCHY_AXIS].astype(str).str.endswith(member)]
                if lr.empty:
                    continue
                level_total = lr[lr["_ndim"] == 1]                 # only the hierarchy axis
                if not level_total.empty:
                    val = float(level_total["numeric_value"].iloc[0])
                else:
                    breakdown = lr[lr["_ndim"] == 2]                # hierarchy + one other axis
                    if breakdown.empty:
                        continue
                    val = float(breakdown["numeric_value"].sum())
                    used_sum = True
                out[field] = Fact(value=val, source=Source.XBRL, confidence=0.95,
                                  raw_text=f"{concept.split(':')[-1]} {member}")
            if not out:
                continue
            # NAV-practical-expedient (money-market / alternative investments measured at NAV)
            # sits OUTSIDE the L1/L2/L3 hierarchy and is often tagged under a DIFFERENT concept
            # (us-gaap:AlternativeInvestment) or a custom '...MeasuredAtNetAssetValue' line. If our
            # buckets undershoot the total, plug that gap -- but ONLY keep it if the result then
            # reconciles, so a filing that already balances can never be broken.
            if total is not None and "fv_nav_practical_expedient" not in out:
                s = sum(f.value for f in out.values())
                tol = max(abs(total) * 0.001, 1000.0)   # match the C4 validation tolerance
                if s < total - tol:
                    navpe = self._nav_practical_expedient()
                    if navpe.value is not None and abs(s + navpe.value - total) <= tol:
                        out["fv_nav_practical_expedient"] = navpe
            # Self-check the asset-type-sum fallback: if levels don't reconcile to the known
            # total, the breakdown was cross-tabbed (double-counted) -> discard it.
            if used_sum and total is not None:
                s = sum(f.value for f in out.values())
                if abs(s - total) > max(abs(total) * 0.005, 1000.0):
                    return {}
            return out
        return {}

    def holdings(self, reconcile_to: float | None = None) -> list[dict]:
        """Schedule-of-investments rows for the CURRENT period (§9). One dict per holding
        (investment-identifier member) with the robustly-tagged us-gaap fields. The SOI in a
        10-K/10-Q carries BOTH current and prior year, so we filter to facts dated at the
        reporting date (else we'd double-count / mix years). Additive fields are summed across
        a member's same-date facts; rate-like fields take the first non-null. Returns [] when
        the axis isn't tagged (older / LLC filers) — those holdings are HTML/LLM territory.

        `reconcile_to` (the balance-sheet investments-at-fair-value total) enables Layer-1
        scale recovery: a few filers double-tag a handful of holdings at a 1000x-inflated scale
        (decimals=-3 phantom twins, e.g. Prospect) alongside the correct decimals=0 leaves. When
        the holdings span multiple decimals scales and the full sum is wildly off, we drop the
        minority scale-group IF that makes the remaining leaves reconcile — see _reconcile_scale."""
        if INVESTMENT_AXIS not in self.df.columns:
            return []
        # Keep numeric holding facts AND the string-valued ones (maturity/reference_rate/acquisition
        # _date), whose numeric_value is null — those are read from the `value` column.
        held = self.df[self.df[INVESTMENT_AXIS].notna()
                       & (self.df["numeric_value"].notna()
                          | self.df["concept"].isin(HOLDING_STR_CONCEPTS))].copy()
        if held.empty:
            return []
        held["_inst"] = held["period_instant"].map(self._iso)
        held = held[held["_inst"] == self.reporting_date]
        if held.empty:
            return []
        rows: dict[str, dict] = {}
        member_scale: dict[str, str] = {}  # member -> decimals of its fair_value fact (Layer 1)
        for _, r in held.iterrows():
            concept = r["concept"]
            num_field = HOLDING_CONCEPTS.get(concept)
            str_field = HOLDING_STR_CONCEPTS.get(concept)
            if num_field is None and str_field is None:
                continue
            member = str(r[INVESTMENT_AXIS])
            h = rows.get(member)
            if h is None:
                issuer, _, affil = member.partition(" | ")
                h = {"issuer": issuer.strip(), "affiliation": (affil.strip() or None)}
                rows[member] = h
            if num_field is not None:
                if pd.isna(r["numeric_value"]):
                    continue
                val = float(r["numeric_value"])
                if num_field in _HOLDING_ADDITIVE:
                    h[num_field] = h.get(num_field, 0.0) + val
                elif num_field not in h:
                    h[num_field] = val
                if num_field == "fair_value" and member not in member_scale:
                    member_scale[member] = str(r.get("decimals"))
            elif str_field not in h:                       # first non-null string value per member
                raw = r.get("value")
                if raw is not None and str(raw).strip():
                    h[str_field] = (_parse_reference_rate(str(raw))
                                    if str_field == "reference_rate" else str(raw).strip())
        return _reconcile_scale(rows, member_scale, reconcile_to)


def _reconcile_scale(rows: dict[str, dict], member_scale: dict[str, str],
                     target: float | None) -> list[dict]:
    """Layer 1: recover Prospect-style scale errors. A clean SOI reports every holding at one
    `decimals` scale; a few filers double-tag a handful of holdings at a 1000x-inflated scale
    (decimals=-3 phantom twins) so the leaf sum balloons. When (a) we have a balance-sheet
    investments total to reconcile against, (b) the full holdings sum is materially off it,
    (c) the holdings span >1 decimals scale, and (d) dropping the MINORITY scale-group (fewer
    rows) makes the remainder reconcile within HOLDINGS_SCALE_TOL — drop that group. Only fires
    when it demonstrably fixes the sum, so clean single-scale filers are untouched. Filings that
    don't fit this shape (e.g. Kennedy Lewis subtotal contamination) fall through unchanged and
    are caught by the Layer-2 gate in apply_holdings_summary."""
    members = list(rows.keys())
    if not target or target <= 0 or not members:
        return list(rows.values())

    def fv_sum(ms) -> float:
        return sum((rows[m].get("fair_value") or 0.0) for m in ms)

    total = fv_sum(members)
    if total <= 0 or abs(total / target - 1.0) <= HOLDINGS_SCALE_TOL:
        return list(rows.values())  # already reconciles (or no FV) — keep all
    scales = {member_scale.get(m) for m in members if rows[m].get("fair_value") is not None}
    if len(scales) < 2:
        return list(rows.values())  # single scale -> not a scale-dup problem
    for d in scales:
        keep = [m for m in members if member_scale.get(m) != d]
        drop = [m for m in members if member_scale.get(m) == d]
        if not keep or len(drop) >= len(keep):       # only ever drop a minority group
            continue
        if abs(fv_sum(keep) / target - 1.0) <= HOLDINGS_SCALE_TOL:
            keepset = set(keep)
            return [rows[m] for m in members if m in keepset]
    return list(rows.values())  # no clean scale fix -> leave for the Layer-2 gate


def _annualized_interest(interest_expense, target_months):
    if interest_expense is None or not target_months:
        return interest_expense
    return interest_expense * (12.0 / target_months)


def debt_implied(total_assets, total_liabilities, coverage):
    """Coverage-implied debt = (total_assets - total_liabilities) / (coverage - 1). Uses total
    EQUITY (TA - TL), NOT common net assets — otherwise preferred-stock / NCI funds (Prospect,
    whose common NA is ~69% of TA-TL) get an understated implied and are mis-selected."""
    if coverage is None or total_assets is None or total_liabilities is None:
        return None
    cov = coverage / 100.0 if coverage > 10 else coverage
    if cov <= 1.0:
        return None
    return (total_assets - total_liabilities) / (cov - 1.0)


def _scale_normalize_debt(value, total_liabilities, ann_interest):
    """Rescale a per-instrument debt value reported in thousands/millions (magnitude >2 orders
    below the balance sheet) up to full dollars. Oxford Square tags DebtInstrumentCarryingAmount
    as 123.0 (decimals=1) meaning $123M against $126M liabilities. Returns (value, note_suffix)."""
    if value is None or value <= 0 or not total_liabilities or total_liabilities <= 0:
        return value, ""
    if value >= total_liabilities / 100.0:
        return value, ""
    for factor, unit in ((1e6, "millions"), (1e3, "thousands")):
        scaled = value * factor
        if total_liabilities / 100.0 < scaled <= total_liabilities * 1.005:
            if ann_interest is None or (0.02 <= ann_interest / scaled <= 0.15):
                return scaled, f" [scaled x{int(factor):,}: reported in {unit}]"
    return value, ""


def _debt_candidates_from_facts(facts) -> list[dict]:
    """Build the debt-candidate set from a FactSet. kind: 'total' (tagged aggregate/BS total),
    'component_sum' (grouped specific components incl. NotesPayable-as-notes), 'axis' (per-
    instrument last resort). Same structure the debt cache builds, so both feed select_total_debt."""
    cands: list[dict] = []
    for i, concept in enumerate(AGGREGATE_DEBT_CONCEPTS):
        f = facts.scalar([concept])
        if f.value is not None:
            cands.append({"kind": "total", "priority": i, "label": concept.split(":")[-1],
                          "value": float(f.value), "note": f.raw_text or concept.split(":")[-1]})
    grouped = facts.grouped_debt_sum(DEBT_GROUPS_FOR_SUM)
    if grouped.value is not None:
        cands.append({"kind": "component_sum", "priority": 99, "label": "components",
                      "value": float(grouped.value), "note": grouped.raw_text})
    axis = facts.axis_scalar(DEBT_INSTRUMENT_CONCEPTS)
    if axis.value is not None:
        cands.append({"kind": "axis", "priority": 98, "label": axis.raw_text or "axis",
                      "value": float(axis.value), "note": axis.raw_text or "per-instrument axis"})
    return cands


def select_total_debt(candidates, *, total_assets=None, total_liabilities=None,
                      coverage=None, interest_expense=None, target_months=3,
                      is_sbic=False, prior_debt=None, interest_reliable=True) -> Fact:
    """Select total_debt from a pre-built candidate list (debt-leverage rework v2). Rules:
      * V1: drop candidates exceeding total_liabilities (a double-count).
      * Scale-normalize per-instrument axis values reported in thousands/millions.
      * (#4) reject a candidate whose annualized interest / AVERAGE debt > 15% (debt implausibly
        small vs its interest cost) — but ONLY when interest is reliable (passes V6, not YTD);
        else keep it and let the flag stand. Average debt = (prior_debt + value)/2 when a prior
        quarter-end is supplied, else period-end.
      * Prefer a V1-passing balance-sheet TOTAL; use the component SUM only when it EXCEEDS the
        chosen total (the total was partial — Gladstone). Never a component over a complete total.
        Coverage-implied debt (V2) is a TIE-BREAK among clean totals only, never the primary
        selector (the old primary-coverage-selector undercounted Prospect and the SBIC funds).
    """
    V1_TOL = 1.005
    ann = _annualized_interest(interest_expense, target_months)
    implied = debt_implied(total_assets, total_liabilities, coverage)

    cands = [dict(c) for c in candidates]
    if not cands:
        return Fact()
    for c in cands:  # scale-normalize per-instrument axis facts
        if c["kind"] == "axis":
            nv, suffix = _scale_normalize_debt(c["value"], total_liabilities, ann)
            if suffix:
                c["value"], c["note"] = nv, c["note"] + suffix

    if total_liabilities is not None:
        surv = [c for c in cands if c["value"] <= total_liabilities * V1_TOL]
    else:
        surv = list(cands)
    dropped_v1 = [c for c in cands if c not in surv]

    def avg_debt(v):
        return (prior_debt + v) / 2.0 if prior_debt is not None else v

    def reject(c):
        if not interest_reliable or ann is None or c["value"] <= 0:
            return False
        return (ann / avg_debt(c["value"])) > 0.15
    rejected = [c for c in surv if reject(c)]
    surv = [c for c in surv if not reject(c)]

    if not surv:
        why = []
        if dropped_v1 and total_liabilities is not None:
            hi = max(dropped_v1, key=lambda c: c["value"])
            why.append(f"{hi['label']} {hi['value']:,.0f} > liab {total_liabilities:,.0f} (V1)")
        if rejected:
            why.append(f"{len(rejected)} rejected: ann-int/avg-debt>15%")
        return Fact(value=None, source=Source.XBRL, confidence=None,
                    raw_text=("MISSING — " + "; ".join(why)) if why else "MISSING")

    def passes_v3(v):
        return ann is not None and v > 0 and 0.02 <= ann / v <= 0.15

    totals = sorted([c for c in surv if c["kind"] == "total"], key=lambda c: c["priority"])
    comp = next((c for c in surv if c["kind"] == "component_sum"), None)
    axis = next((c for c in surv if c["kind"] == "axis"), None)

    if totals:
        v3_totals = [c for c in totals if passes_v3(c["value"])]
        if v3_totals and implied is not None and not is_sbic and len(v3_totals) > 1:
            best, tag, conf = (min(v3_totals, key=lambda c: abs(c["value"] - implied)),
                               "balance-sheet total [V2 tie-break]", 0.90)
        elif v3_totals:
            best, tag, conf = v3_totals[0], "balance-sheet total, passes V1+V3", 0.95
        else:
            best, tag, conf = totals[0], "balance-sheet total, V1 only (V3 out of band)", 0.72
        if comp is not None and comp["value"] > best["value"] * 1.01:
            return Fact(value=comp["value"], source=Source.XBRL, confidence=0.85,
                        raw_text=f"{comp['note']} [component sum > total {best['label']} "
                                 f"{best['value']:,.0f}; total partial]")
        return Fact(value=best["value"], source=Source.XBRL, confidence=conf,
                    raw_text=f"{best['note']} [{tag}]")
    if comp is not None:
        return Fact(value=comp["value"], source=Source.XBRL, confidence=0.85,
                    raw_text=f"{comp['note']} [component sum, no V1-passing total]")
    if axis is not None:
        return Fact(value=axis["value"], source=Source.XBRL, confidence=0.70,
                    raw_text=f"{axis['note']} [per-instrument axis]")
    return Fact()


# ── Extractor ─────────────────────────────────────────────────────────────────

def extract_bdc(cik: int | str, form: str = "10-Q") -> FilingExtraction:
    """Extract the latest `form` filing for a BDC `cik` into a FilingExtraction."""
    company = Company(int(cik))
    filing = company.get_filings(form=form).latest()
    return extract_filing(company, filing, str(int(cik)).zfill(10), form)


def extract_filing(company, filing, cik: str, form: str) -> FilingExtraction:
    """Extract a specific filing object into a FilingExtraction (used by the runner)."""
    xbrl = filing.xbrl()

    reporting_date = FactSet._iso(filing.period_of_report)
    facts_df = xbrl.facts.query().with_dimensions().to_dataframe()
    facts = FactSet(facts_df, reporting_date)

    # Balance sheet (Data Dictionary §2)
    bs = BalanceSheet()
    for field, concepts in BALANCE_SHEET_CONCEPTS.items():
        if field == "total_net_assets":
            continue  # handled separately below (needs matched-concept for sign rule)
        setattr(bs, field, facts.scalar(concepts))

    # Net assets, with matched-concept tracking for the sign rule.
    na_fact, na_concept = facts.scalar_with_concept(BALANCE_SHEET_CONCEPTS["total_net_assets"])
    bs.total_net_assets = na_fact
    # CONDITIONAL sign correction: ONLY when the matched concept is us-gaap:AssetsNet AND the
    # assets-liabilities identity says equity is positive. The old blanket abs() flipped
    # genuinely-negative net assets to positive in 7 rows (Bain/First Eagle seed periods,
    # Firsthand wind-down), corrupting real data. AssetsNet is the only concept filers mis-sign.
    if (na_concept == "us-gaap:AssetsNet" and na_fact.value is not None and na_fact.value < 0
            and bs.total_assets.value is not None and bs.total_liabilities.value is not None
            and (bs.total_assets.value - bs.total_liabilities.value) > 0):
        na_fact.value = abs(na_fact.value)
        na_fact.confidence = min(na_fact.confidence or 0.98, 0.90)
        na_fact.raw_text = f"{na_fact.raw_text} (AssetsNet sign-corrected vs TA-TL)"

    # Cash fallback: some filers (e.g. HPS) report Cash + CashEquivalents separately
    # rather than one combined concept — sum them if the combined line was missing.
    if bs.cash_and_equivalents.value is None:
        bs.cash_and_equivalents = facts.sum_scalar(
            ["us-gaap:Cash", "us-gaap:CashEquivalentsAtCarryingValue"]
        )
    # ---- Total debt: SELECTION IS DEFERRED to after interest expense (§11) and reported asset
    # coverage (§8) are extracted, because the candidate gate uses them (V3 = interest/debt band;
    # V2 = coverage-implied debt). See the select_total_debt() call further below. bs.total_debt
    # currently holds the raw first-match from the BALANCE_SHEET_CONCEPTS loop; it is overwritten
    # there. The old "take the larger of primary vs grouped" is removed — it folded a
    # double-counted component sum over a correct tagged total (Investcorp 207M vs 137M).

    # Income statement (§4) + fees (§11) — duration facts for the primary period
    target_months = 12 if form == "10-K" else 3
    inc = IncomeStatement()
    for field, concepts in INCOME_CONCEPTS.items():
        setattr(inc, field, facts.duration_scalar(concepts, target_months))
    # Income-tax refinement: some filers (e.g. Oaktree) tag a tiny/partial
    # IncomeTaxExpenseBenefit while the real tax that bridges pre-tax income to NII is
    # split into Current + Deferred components. When that split exists and is larger,
    # it is the truer total — use it. (AB, which tags only the combined excise line,
    # has no Current/Deferred split, so it is left untouched.)
    ct = facts.duration_scalar(["us-gaap:CurrentIncomeTaxExpenseBenefit"], target_months).value
    dt = facts.duration_scalar(["us-gaap:DeferredIncomeTaxExpenseBenefit"], target_months).value
    if ct is not None or dt is not None:
        split_tax = (ct or 0.0) + (dt or 0.0)
        cur = inc.income_tax_expense.value
        if cur is None or abs(split_tax) > abs(cur):
            inc.income_tax_expense = Fact(value=split_tax, source=Source.XBRL,
                                          confidence=0.95,
                                          raw_text="Current + Deferred income tax")
    fees = FeesExpenseSupport()
    for field, concepts in FEE_CONCEPTS.items():
        setattr(fees, field, facts.duration_scalar(concepts, target_months))
    # Expense breakdown (§11, Theme 5) — duration facts decomposing total_expenses.
    for field, concepts in EXPENSE_CONCEPTS.items():
        setattr(fees, field, facts.duration_scalar(concepts, target_months))
    # Custom-concept discovery BEFORE the axis fallback: catches company-extension total lines
    # (e.g. gsbd:InterestAndOtherDebtExpenses) the standard concept map misses. The axis
    # fallback is a weaker last resort (it returned only 7.8M vs a 27.3M total for Goldman).
    if fees.interest_expense.value is None:
        fees.interest_expense = facts.discover_interest_expense(target_months)
    # Per-instrument fallback: same DEBT_INSTRUMENT_AXIS gap as total_debt above, applied to
    # interest expense tagged per debt instrument rather than as one fund-level total.
    if fees.interest_expense.value is None:
        fees.interest_expense = facts.axis_duration_scalar(
            EXPENSE_CONCEPTS["interest_expense"], target_months)

    # (V7 debt==0-with-interest check moved below, after total_debt SELECTION.)
    # Statement of cash flows (§5b) — duration facts for the primary period.
    cash_flow = CashFlowStatement()
    for field, concepts in CASH_FLOW_CONCEPTS.items():
        setattr(cash_flow, field, facts.duration_scalar(concepts, target_months))
    period_start = facts.duration_period_start(
        INCOME_CONCEPTS["total_investment_income"] + ["us-gaap:NetInvestmentIncome"],
        target_months,
    )

    # Portfolio scalars (§9)
    portfolio = PortfolioSummary()
    for field, concepts in PORTFOLIO_SCALAR_CONCEPTS.items():
        setattr(portfolio, field, facts.scalar(concepts))

    # Tax basis (§13, Theme 6) — instant facts (mostly 10-K).
    tax_basis = TaxBasis()
    for field, concepts in TAX_BASIS_CONCEPTS.items():
        setattr(tax_basis, field, facts.scalar(concepts))

    # Financial highlights (§7) + distributions & leverage (§8) + distributions (§5).
    # These ratios may be tagged instant or duration -> scalar_any.
    highlights = FinancialHighlights()
    for field, concepts in HIGHLIGHTS_CONCEPTS.items():
        setattr(highlights, field, facts.scalar_any(concepts, target_months))
    dist_lev = DistributionsLeverage()
    for field, concepts in DIST_LEVERAGE_CONCEPTS.items():
        setattr(dist_lev, field, facts.scalar_any(concepts, target_months))
    # V2 reg-min guard: a reported asset-coverage tagged at exactly 150% (1.5) is almost always
    # the statutory REQUIREMENT captured off the covenant disclosure, not the fund's actual
    # ratio (29 rows: Kayne, Bain, First Eagle, BlackRock Capital). Null it so downstream uses
    # the pipeline's computed asset_coverage_pct instead of a bogus 1.5.
    _cov = dist_lev.asset_coverage_ratio.value
    if _cov is not None:
        _cov_norm = _cov / 100.0 if _cov > 10 else _cov
        if abs(_cov_norm - 1.5) < 0.001:
            dist_lev.asset_coverage_ratio = Fact(
                value=None, source=Source.XBRL, confidence=None,
                raw_text=f"reported coverage {_cov} == 150% statutory minimum (requirement, "
                         f"not actual) -> suppressed")

    # ---- Total debt SELECTION (deferred from §2 so V2/V3 gates have their inputs). Replaces the
    # old "take the larger of primary vs grouped". See select_total_debt() for the candidate gate.
    bs.total_debt = select_total_debt(
        _debt_candidates_from_facts(facts),
        total_assets=bs.total_assets.value,
        total_liabilities=bs.total_liabilities.value,
        coverage=dist_lev.asset_coverage_ratio.value,
        interest_expense=fees.interest_expense.value,
        target_months=target_months,
        is_sbic=str(cik).zfill(10) in SBIC_CIKS,
    )  # prior_debt / interest_reliable (V6+YTD gate) are applied in the cache-patch pass, not live
    # V1 guard: after gating, a value should never exceed total liabilities — but if V1 was
    # un-testable (liabilities null) a survivor slipped through untested. Flag it, don't trust it.
    if (bs.total_debt.value is not None and bs.total_liabilities.value is not None
            and bs.total_debt.value > bs.total_liabilities.value):
        bs.total_debt.confidence = min(bs.total_debt.confidence or 0.9, 0.50)
        bs.total_debt.raw_text = f"{bs.total_debt.raw_text} [V1 FAIL: exceeds total liabilities]"
    # V7: debt == 0 while interest expense > 0 is impossible — the debt total was MISSED (tagged
    # under a concept we don't map), not genuinely zero. Null it with a flag so it reads MISSING.
    if (bs.total_debt.value == 0 and fees.interest_expense.value is not None
            and fees.interest_expense.value > 0):
        bs.total_debt = Fact(value=None, source=Source.XBRL, confidence=None,
                             raw_text="debt=0 with interest>0 -> MISSING (concept-map gap)")

    # Return of capital ($ tax character of distributions, §8) — duration; feeds return_of_capital_pct.
    dist_lev.return_of_capital_distribution = facts.duration_scalar(ROC_CONCEPTS, target_months)
    changes = StatementOfChanges()
    for field, concepts in CHANGES_CONCEPTS.items():
        setattr(changes, field, facts.scalar_any(concepts, target_months))
    # Capital share activity (§5 detail) — per-share-class duration facts, summed across classes.
    for field, concepts in SHARE_ACTIVITY_CONCEPTS.items():
        setattr(changes, field, facts.duration_class_scalar(concepts, target_months))
    # Net-asset balances for the C6 roll-forward (soft / flag-and-keep). Ending = current net
    # assets; beginning = equity at the instant before period_start (the prior period end).
    # Captured for the spreadsheet regardless of whether the roll-forward identity reconciles.
    changes.ending_net_assets = bs.total_net_assets
    if period_start:
        beg_date = (datetime.date.fromisoformat(period_start)
                    - datetime.timedelta(days=1)).isoformat()
        changes.beginning_net_assets = facts.instant_scalar_at(
            BALANCE_SHEET_CONCEPTS["total_net_assets"], beg_date)

    # Per-share-class NAV (Data Dictionary §3)
    classes = facts.share_classes()
    per_class = {field: facts.per_class(concepts)
                 for field, concepts in PER_CLASS_CONCEPTS.items()}
    share_classes_nav = [
        ShareClassNAV(
            class_label=cls,
            class_net_assets=per_class["class_net_assets"].get(cls, Fact()),
            class_shares_outstanding=per_class["class_shares_outstanding"].get(cls, Fact()),
            class_nav_per_share=per_class["class_nav_per_share"].get(cls, Fact()),
        )
        for cls in classes
    ]
    # Single-class fallback. Listed BDCs (and some single-class unlisted funds) carry ONE common
    # class that is NOT tagged on the StatementClassOfStockAxis, so per_class() finds nothing and
    # share_classes_nav comes out empty. Synthesize a single "common" class from the UNDIMENSIONED
    # NAV-per-share + shares-outstanding + total net assets so the per-class NAV (and C2/C3)
    # populate. Fires ONLY when the axis yielded no classes (multi-class funds are untouched -> 0
    # regressions) AND there is a real per-share signal (NAV or shares tagged) -- so LLCs with no
    # per-share NAV (e.g. Terra) stay empty as before. class_net_assets = total net assets, so C3
    # is satisfied by construction and C2 genuinely checks reported NAV vs total/shares.
    if not share_classes_nav:
        nav_ps = facts.scalar(PER_CLASS_CONCEPTS["class_nav_per_share"])
        shares = facts.scalar(PER_CLASS_CONCEPTS["class_shares_outstanding"])
        # Require a real per-share signal: a tagged NAV/share, or a POSITIVE share count. LLCs
        # (e.g. Terra) have member units, not shares, and tag shares=0 -> no synthesis, stay empty.
        if nav_ps.value is not None or (shares.value and shares.value > 0):
            share_classes_nav = [ShareClassNAV(
                class_label="common",
                class_net_assets=bs.total_net_assets,
                class_shares_outstanding=shares,
                class_nav_per_share=nav_ps,
            )]
            classes = ["common"]

    # Fair-value hierarchy (§6) — dimensional; lights up C4 when the levels reconcile to the
    # undimensioned investments-at-fair-value (which doubles as fv_total).
    fv = FairValueHierarchy()
    ifv = bs.investments_at_fair_value.value
    for field, fact in facts.fv_hierarchy(ifv).items():
        setattr(fv, field, fact)
    if any(getattr(fv, f).value is not None
           for f in ("fv_level_1", "fv_level_2", "fv_level_3", "fv_nav_practical_expedient")):
        fv.fv_total = bs.investments_at_fair_value

    extraction = FilingExtraction(
        cik=str(int(cik)).zfill(10),
        fund_name=str(getattr(company, "name", "") or company.name),
        form_type=form,
        reporting_date=reporting_date,
        period_start=period_start,
        period_months=target_months,
        filing_date=FactSet._iso(filing.filing_date) or None,
        share_classes=classes,
        balance_sheet=bs,
        fair_value=fv,
        income_statement=inc,
        statement_of_changes=changes,
        cash_flow=cash_flow,
        financial_highlights=highlights,
        distributions_leverage=dist_lev,
        fees=fees,
        tax_basis=tax_basis,
        portfolio_summary=portfolio,
        share_classes_nav=share_classes_nav,
        accession_no=str(filing.accession_no),
        extraction_source_file=None,
    )
    # Schedule of investments (§9): parse holding-level rows, derive the summary metrics into
    # portfolio_summary/liquidity, and carry the raw rows on the model (PrivateAttr, not
    # serialized) so the runner can write them to the separate per-filing holdings CSV.
    # Liquidity (§12): undrawn credit-facility capacity (see FactSet.undrawn_capacity). Set before
    # apply_holdings_summary (which fills liquidity.unfunded_commitments) and compute_derived
    # (which uses undrawn_debt_capacity for liquidity_coverage).
    extraction.liquidity.undrawn_debt_capacity = facts.undrawn_capacity()

    holdings = facts.holdings(reconcile_to=bs.investments_at_fair_value.value)
    extraction._holdings = holdings
    apply_holdings_summary(extraction, holdings)
    compute_derived(extraction)
    return extraction


def _ratio(num, den):
    if num is None or den in (None, 0):
        return None
    return num / den


def _plausible_rate(v) -> bool:
    """A rate/spread sanity gate for FV-weighted averages. Genuine rates are fractions
    (e.g. 0.05 = 5%). A minority of holdings carry mis-scaled / junk values (e.g. Apollo
    tags ~4% of spreads as >=1, up to 7.5) that would otherwise corrupt the weighted mean.
    We weight only plausible fractions; the raw value is still stored in the holdings CSV."""
    return v is not None and 0.0 < v < 1.0


def _is_affiliated(affil: str | None) -> bool:
    """Affiliation member labels: 'Non-Affiliated Issuer' (not affiliated) vs 'Affiliated' /
    'Controlled' / 'Non-Controlled Affiliate' (affiliated). Match 'affiliat' but exclude the
    'non-affiliat' prefix."""
    if not affil:
        return False
    a = affil.lower()
    return "affiliat" in a and "non-affiliat" not in a


def apply_holdings_summary(e: FilingExtraction, holdings: list[dict]) -> None:
    """Derive the §9 portfolio summary metrics from the holding-level rows and store them
    (source=COMPUTED). Each metric computes ONLY when its input covers enough of the portfolio,
    else it stays null — never emit a partial-coverage number (anti-fragility). Holding rows
    themselves are stored separately (per-filing CSV); this only fills the summary fields."""
    ps, liq = e.portfolio_summary, e.liquidity

    def mk(v):
        return Fact(value=v, source=Source.COMPUTED, confidence=0.95) if v is not None else Fact()

    if not holdings:
        return
    fv = [h["fair_value"] for h in holdings if h.get("fair_value") is not None]
    n_fv, total_fv = len(fv), sum(fv)
    # Layer-2 reconciliation gate: if the leaf holdings (after Layer-1 scale recovery) still
    # over-sum the balance-sheet investments total beyond HOLDINGS_RECON_GATE, the SOI is
    # structurally contaminated with subtotal/aggregation rows (e.g. Kennedy Lewis pre-2025,
    # whose by-industry/by-type/grand-total rows are tagged on the holding axis). Those
    # corrupt every derived metric (num_holdings, top-10, FV-weighted means), so we SUPPRESS
    # them — leave the §9 fields null rather than publish wrong numbers. The raw rows still go
    # to the per-filing CSV, and the spreadsheet's reconciliation column flags the mismatch.
    ifv = e.balance_sheet.investments_at_fair_value.value
    if ifv and total_fv and total_fv / ifv >= HOLDINGS_RECON_GATE:
        return
    if ifv and total_fv and total_fv / ifv < HOLDINGS_COVERAGE_MIN:
        return  # SOI only partially tagged -> §9 metrics unrepresentative; suppress (raw rows kept)
    if n_fv:
        ps.num_holdings = mk(float(n_fv))
        ps.pct_holdings_with_pik = mk(sum(1 for h in holdings if h.get("pik_rate")) / n_fv)
    if total_fv:
        ps.top_10_concentration = mk(sum(sorted(fv, reverse=True)[:10]) / total_fv)
        ps.pct_floating_rate = mk(
            sum(h["fair_value"] for h in holdings
                if h.get("fair_value") is not None and h.get("spread") is not None) / total_fv)
        # FV-weighted PIK exposure: share of portfolio DOLLARS in PIK-bearing holdings (vs the
        # count-basis pct_holdings_with_pik above). Mirrors the FV-weighting of pct_floating_rate /
        # pct_affiliated — answers "how much of the book carries PIK", not "how many positions".
        ps.pct_holdings_with_pik_fv_weighted = mk(
            sum(h["fair_value"] for h in holdings
                if h.get("fair_value") is not None and h.get("pik_rate")) / total_fv)
        # pct_affiliated needs the "Issuer | Affiliation" label convention. Some filers
        # (Apollo, First Eagle) cram the whole SOI row into the member with no separator ->
        # affiliation unknown. Only compute when affiliation parses for most of the portfolio;
        # else leave null rather than report a misleading 0%.
        aff_known_fv = sum(h["fair_value"] for h in holdings
                           if h.get("fair_value") is not None and h.get("affiliation"))
        if aff_known_fv / total_fv >= 0.5:
            ps.pct_affiliated = mk(
                sum(h["fair_value"] for h in holdings
                    if h.get("fair_value") is not None and _is_affiliated(h.get("affiliation"))) / total_fv)
        # FV-weighted spread (spread is tagged across filers; gate out mis-scaled outliers).
        sp = [(h["fair_value"], h["spread"]) for h in holdings
              if h.get("fair_value") is not None and _plausible_rate(h.get("spread"))]
        sp_fv = sum(f for f, _ in sp)
        if sp_fv:
            ps.weighted_avg_spread = mk(sum(f * s for f, s in sp) / sp_fv)
        # FV-weighted all-in yield — only when the (often-untagged) rate concept covers enough FV.
        rt = [(h["fair_value"], h["rate"]) for h in holdings
              if h.get("fair_value") is not None and _plausible_rate(h.get("rate"))]
        rt_fv = sum(f for f, _ in rt)
        if rt_fv and rt_fv / total_fv >= HOLDING_YIELD_COVERAGE_MIN:
            ps.weighted_avg_portfolio_yield = mk(sum(f * r for f, r in rt) / rt_fv)
    commits = [h["commitment"] for h in holdings if h.get("commitment") is not None]
    if commits:
        liq.unfunded_commitments = mk(sum(commits))


def compute_derived(e: FilingExtraction) -> FilingExtraction:
    """Compute the derived metrics (Data Dictionary §10) that depend only on fields we
    already extract. Each result is tagged source=COMPUTED. Missing inputs -> empty Fact.
    Metrics needing not-yet-extracted inputs (distribution coverage, lending spread,
    liquidity coverage) are left for later increments."""
    bs, inc, ps, d = e.balance_sheet, e.income_statement, e.portfolio_summary, e.derived
    liq = e.liquidity

    def mk(v):
        return Fact(value=v, source=Source.COMPUTED, confidence=0.95) if v is not None else Fact()

    def mk_min(v, *input_facts):
        """A derived Fact whose confidence is the MIN of its inputs' confidences — so a
        leverage_ratio built on a shaky debt figure (e.g. a V1-flagged debt at 0.50) inherits
        that doubt instead of masquerading at a hardcoded 0.95."""
        if v is None:
            return Fact()
        confs = [f.confidence for f in input_facts if f is not None and f.confidence is not None]
        return Fact(value=v, source=Source.COMPUTED, confidence=min(confs) if confs else 0.95)

    ta, tl = bs.total_assets.value, bs.total_liabilities.value
    tna, debt, cash = bs.total_net_assets.value, bs.total_debt.value, bs.cash_and_equivalents.value
    ifv, icost = bs.investments_at_fair_value.value, ps.investments_at_cost.value

    d.leverage_ratio = mk_min(_ratio(debt, tna), bs.total_debt, bs.total_net_assets)
    d.net_debt = (mk_min(debt - cash, bs.total_debt, bs.cash_and_equivalents)
                  if (debt is not None and cash is not None) else Fact())
    # Regulatory-style asset coverage: (assets - non-debt liabilities) / debt
    if None not in (ta, tl, debt) and debt:
        d.asset_coverage_pct = mk_min((ta - (tl - debt)) / debt,
                                      bs.total_assets, bs.total_liabilities, bs.total_debt)
    d.portfolio_mark = mk(_ratio(ifv, icost))
    d.pik_income_ratio = mk(_ratio(inc.pik_interest_income.value, inc.total_investment_income.value))
    d.distribution_coverage_ratio = mk(
        _ratio(inc.net_investment_income.value, e.statement_of_changes.distributions_declared.value))
    # Liquidity coverage (§10): can the fund fund its unfunded commitments from cash + undrawn
    # debt capacity? Computes only when all three inputs are present (else null, per coverage policy).
    undrawn, unfunded = liq.undrawn_debt_capacity.value, liq.unfunded_commitments.value
    if None not in (cash, undrawn, unfunded) and unfunded:
        d.liquidity_coverage = mk((cash + undrawn) / unfunded)
    # Return-of-capital % of distributions (§8): how much of what's paid out is a return of the
    # investor's own capital rather than earned income (high = a distribution-quality concern).
    dl = e.distributions_leverage
    roc, dist = dl.return_of_capital_distribution.value, e.statement_of_changes.distributions_declared.value
    if roc is not None and dist:
        dl.return_of_capital_pct = mk(roc / abs(dist))
    return e


def _fmt(v) -> str:
    return f"{v:,.0f}" if v is not None else "(missing)"


def _coverage(extraction: FilingExtraction) -> None:
    """Print which balance-sheet fields were found vs missing."""
    print(f"\n{extraction.fund_name}  |  {extraction.form_type}  |  "
          f"period {extraction.reporting_date}  |  classes={extraction.share_classes}")
    print("Balance sheet coverage:")
    for field in BALANCE_SHEET_CONCEPTS:
        fact = getattr(extraction.balance_sheet, field)
        if fact.value is not None:
            print(f"  [x] {field:28s} {fact.value:>20,.0f}")
        else:
            print(f"  [ ] {field:28s} {'(missing)':>20s}")
    inc = extraction.income_statement
    print(f"Income statement coverage (period {extraction.period_start} -> "
          f"{extraction.reporting_date}, {extraction.period_months}mo):")
    for field in INCOME_CONCEPTS:
        fact = getattr(inc, field)
        if fact.value is not None:
            print(f"  [x] {field:32s} {fact.value:>20,.0f}")
        else:
            print(f"  [ ] {field:32s} {'(missing)':>20s}")
    # Inline identity sanity checks (the real validation layer comes later)
    comps = [inc.interest_income.value, inc.pik_interest_income.value,
             inc.dividend_income.value, inc.other_investment_income.value]
    if all(c is not None for c in comps) and inc.total_investment_income.value is not None:
        diff = sum(comps) - inc.total_investment_income.value
        print(f"      C7 components sum vs total: diff={diff:,.0f}")
    if (inc.total_investment_income.value is not None and inc.total_expenses.value is not None
            and inc.net_investment_income.value is not None):
        tax = inc.income_tax_expense.value or 0.0
        diff = (inc.total_investment_income.value - inc.total_expenses.value - tax) - inc.net_investment_income.value
        print(f"      C5 income identity (TII-exp-tax vs NII): diff={diff:,.0f} (tax={tax:,.0f})")
    fees = extraction.fees
    print(f"  fees: management={_fmt(fees.management_fee.value)}  incentive={_fmt(fees.incentive_fee.value)}")
    d = extraction.derived
    def _r(f): return f"{f.value:,.3f}" if f.value is not None else "(--)"
    print("Derived metrics:")
    print(f"  leverage={_r(d.leverage_ratio)}  asset_cov_pct={_r(d.asset_coverage_pct)}  "
          f"portfolio_mark={_r(d.portfolio_mark)}  pik_ratio={_r(d.pik_income_ratio)}  "
          f"net_debt={_fmt(d.net_debt.value)}")
    print("Per-share-class (net assets / shares / NAV):")
    for sc in extraction.share_classes_nav:
        na = sc.class_net_assets.value
        sh = sc.class_shares_outstanding.value
        nav = sc.class_nav_per_share.value
        na_s = f"{na:>18,.0f}" if na is not None else f"{'(missing)':>18s}"
        sh_s = f"{sh:>16,.0f}" if sh is not None else f"{'(missing)':>16s}"
        nav_s = f"{nav:>8,.2f}" if nav is not None else f"{'(--)':>8s}"
        print(f"  class {sc.class_label:6s} NA {na_s}  sh {sh_s}  NAV {nav_s}")


if __name__ == "__main__":
    set_identity(EDGAR_IDENTITY)
    configure_http(use_system_certs=True)  # OS cert store → works behind corporate SSL inspection
    # Smoke test on Apollo Debt Solutions BDC.
    result = extract_bdc(1837532, form="10-Q")
    _coverage(result)
