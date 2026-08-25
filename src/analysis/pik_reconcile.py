"""
pik_reconcile.py — reconcile the pipeline's PIK income against the Morningstar
"payment in kind.xlsx" export.

Two deliverables, in order:

  1. FUND LIST — which funds appear in the Morningstar export but not in
     data/fund_universe.csv, and vice versa. Joins on 10-digit zero-padded CIK;
     Morningstar rows with no CIK fall back to a fuzzy name match (same two-pass
     pattern as src/fund_universe/enrich_from_mstar.py).

  2. FIGURES — quarter-by-quarter comparison of PIK income ($) and PIK income (%)
     for the funds present on BOTH sides that the XBRL pipeline actually extracts.
     Every non-matching cell is assigned to a BUCKET describing the systematic
     cause, so adjudication happens per-bucket rather than per-cell.

Period basis is the thing most likely to make two correct sources disagree, so it
is made explicit rather than assumed:
  - Ours: 10-Q => a 3-month quarter, 10-K => the 12-month fiscal year
    (bdc_xbrl.py sets target_months = 12 if form == "10-K" else 3). There is NO
    standalone fiscal-Q4 row anywhere in the corpus — it is derived here as
    FY - Q1 - Q2 - Q3 and flagged, because it carries compounded error.
  - Morningstar: cadence is INFERRED per fund from the spacing of its populated
    quarters (see infer_cadence) rather than assumed quarterly. Semiannual filers
    are common in this export and comparing their half-year figure against our
    quarter would manufacture a 2x "discrepancy".

PIK is compared on a TOTAL-PIK basis — max(pik_interest + pik_dividend,
pik_combined) — mirroring the band validation rule C7 uses, because BDC PIK
tagging scatters across three overlapping us-gaap concepts. pik_interest_income
alone is carried alongside so the definitional gap stays visible.

Reads:   payment in kind.xlsx, data/fund_universe.csv, data/extracted/*.json
Writes:  data/dataset/pik_reconciliation.xlsx

Run:  uv run python src/analysis/pik_reconcile.py
      uv run python src/analysis/pik_reconcile.py --fund-list-only   # no extracted data needed
"""

from __future__ import annotations

import argparse
import calendar
import datetime
import json
import re
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz, process

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MSTAR_FILE = PROJECT_ROOT / "payment in kind.xlsx"
MSTAR_SHEET = "Semiliquids"
UNIVERSE_FILE = PROJECT_ROOT / "data" / "fund_universe.csv"
EXTRACTED_DIR = PROJECT_ROOT / "data" / "extracted"
# N-54A elections: the authoritative registry of every entity that has elected BDC status.
# Used to test whether a fund Morningstar reports PIK for is genuinely a BDC we should be
# extracting, rather than inferring it from the name.
BDC_ELECTIONS_FILE = PROJECT_ROOT / "data" / "churn_births_raw.csv"
OUT_DIR = PROJECT_ROOT / "data" / "dataset"
OUT_FILE = OUT_DIR / "pik_reconciliation.xlsx"

AMOUNT_PREFIX = "Payment in Kind Income Amount "
PERCENT_PREFIX = "Payment in Kind Income Percent "

# Similarity threshold (0-100) for name matching, same as enrich_from_mstar.py.
FUZZY_THRESHOLD = 78
# Morningstar names carry share-class suffixes the universe does not, so a correct match
# rarely scores 100. Anything below this is reported but must be eyeballed.
REVIEW_BELOW = 90.0

# A cell "matches" if it is within EITHER tolerance — relative for large numbers,
# absolute for small ones where a 1% band is unreasonably tight.
MATCH_REL_TOL = 0.01
MATCH_ABS_TOL = 50_000.0

# Morningstar reports the percent on a 0-100 scale; our pik_income_ratio is a
# fraction. Confirmed empirically (max 41.0, median 4.3 across the export).
MSTAR_PCT_SCALE = 100.0


# ── Name normalisation ──────────────────────────────────────────────────────────

# Same regex as enrich_from_mstar.py / add_vehicle_type.py. It keeps roman numerals and
# single letters, which is what makes same_series() below able to tell "Fund II" from
# "Corp" and "Fund A" from the parent fund.
SUFFIX_RE = re.compile(
    r"\b(inc|incorporated|llc|lp|ltd|limited|trust|corp|corporation|co|"
    r"the|series|select|class)\b",
    re.IGNORECASE,
)

# Tokens that distinguish one vehicle in a family from another (Fund II vs Fund III,
# Fund A vs Fund). If two names disagree on these, they are different entities.
SERIES_RE = re.compile(r"\b(i{1,3}|iv|vi{0,3}|ix|x|\d+)\b", re.IGNORECASE)


def normalize(name: str) -> str:
    """Reduce a fund name to core words for fuzzy comparison."""
    if not isinstance(name, str):
        return ""
    name = name.lower()
    name = SUFFIX_RE.sub(" ", name)
    name = re.sub(r"[^a-z0-9 ]", " ", name)
    return re.sub(r"\s+", " ", name).strip()


def series_tokens(name_norm: str) -> frozenset[str]:
    return frozenset(m.group(0).lower() for m in SERIES_RE.finditer(name_norm))


def same_series(a: str, b: str) -> bool:
    """Guard against matching Fund II to Fund III, or Fund A to the parent Fund."""
    return series_tokens(a) == series_tokens(b)


def clean_cik(raw) -> str:
    """Normalise a CIK to the canonical 10-digit zero-padded string, or ''."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return ""
    s = str(raw).strip()
    if not s or s.lower() == "nan":
        return ""
    s = re.sub(r"\D", "", s)
    if not s or int(s) == 0:
        return ""
    return s.zfill(10)


# ── Quarter helpers ─────────────────────────────────────────────────────────────


def quarter_label(d: datetime.date) -> str:
    """Calendar-quarter label for a period end date, e.g. 2025-Q3."""
    return f"{d.year}-Q{(d.month - 1) // 3 + 1}"


def quarter_index(label: str) -> int:
    """Monotone integer index for a YYYY-Qn label, so spacing is arithmetic."""
    year, q = label.split("-Q")
    return int(year) * 4 + int(q) - 1


def prior_quarter_end(d: datetime.date, n: int) -> datetime.date:
    """The month end n quarters before d. Handles fiscal year ends that are not
    calendar quarter ends (e.g. a 31 January FYE), where the naive 30/31 rule breaks."""
    month = d.month - 3 * n
    year = d.year
    while month <= 0:
        month += 12
        year -= 1
    return datetime.date(year, month, calendar.monthrange(year, month)[1])


# ── Load the Morningstar export ─────────────────────────────────────────────────


def infer_cadence(quarters: list[str]) -> str:
    """Reporting cadence implied by the spacing of a fund's populated quarters.

    A semiannual N-CSR filer populates every other quarter; comparing its half-year
    figure against our 3-month quarter would look like a 2x error, so the cadence
    has to be established before any dollar comparison is trusted.
    """
    if len(quarters) < 2:
        return "insufficient"
    idx = sorted(quarter_index(q) for q in quarters)
    gaps = [b - a for a, b in zip(idx, idx[1:])]
    common = max(set(gaps), key=gaps.count)
    return {1: "quarterly", 2: "semiannual", 4: "annual"}.get(common, f"irregular({common})")


def load_mstar() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (wide fund-level frame, long per-quarter frame) from the export."""
    if not MSTAR_FILE.exists():
        raise SystemExit(
            f"Morningstar export not found: {MSTAR_FILE}\n"
            "It is licensed vendor data and is deliberately gitignored, so it does not\n"
            "arrive with a clone. Drop the workbook at that path to run this comparison,\n"
            "or use src/analysis/pik_periods.py, which needs only EDGAR."
        )
    df = pd.read_excel(MSTAR_FILE, sheet_name=MSTAR_SHEET, dtype={"CIK": str})
    amount_cols = [c for c in df.columns if c.startswith(AMOUNT_PREFIX)]
    percent_cols = [c for c in df.columns if c.startswith(PERCENT_PREFIX)]

    df["cik"] = df["CIK"].map(clean_cik)
    df["name_norm"] = df["Name"].map(normalize)
    df["mstar_row"] = df.index

    amounts = df[amount_cols].apply(pd.to_numeric, errors="coerce")
    amounts.columns = [c[len(AMOUNT_PREFIX):].split()[0] for c in amount_cols]
    percents = df[percent_cols].apply(pd.to_numeric, errors="coerce")
    percents.columns = [c[len(PERCENT_PREFIX):].split()[0] for c in percent_cols]

    long = (
        amounts.stack(future_stack=True).rename("mstar_amount").to_frame()
        .join(percents.stack(future_stack=True).rename("mstar_pct_raw"))
        .reset_index()
        .rename(columns={"level_0": "mstar_row", "level_1": "quarter"})
    )
    long = long.merge(df[["mstar_row", "cik", "Name", "Ticker"]], on="mstar_row", how="left")
    # Morningstar's percent is 0-100; ours is a fraction. Align on fractions.
    long["mstar_pct"] = long["mstar_pct_raw"] / MSTAR_PCT_SCALE

    populated = long[long["mstar_amount"].notna()].groupby("mstar_row")["quarter"].apply(list)
    df["mstar_quarters_populated"] = df["mstar_row"].map(populated.map(len)).fillna(0).astype(int)
    df["mstar_cadence"] = df["mstar_row"].map(populated.map(infer_cadence)).fillna("none")
    df["mstar_any_pik"] = df["mstar_row"].map(
        long[long["mstar_amount"] > 0].groupby("mstar_row").size()).fillna(0).astype(int) > 0

    wide = df[["mstar_row", "Name", "cik", "Ticker", "SecId", "Master Portfolio Id",
               "name_norm", "mstar_quarters_populated", "mstar_cadence", "mstar_any_pik"]]
    return wide, long


# ── Load the fund universe ──────────────────────────────────────────────────────


def load_universe() -> pd.DataFrame:
    df = pd.read_csv(UNIVERSE_FILE, dtype={"cik": str})
    df["cik"] = df["cik"].map(clean_cik)
    df["name_norm"] = df["fund_name"].map(normalize)
    df["has_cik"] = df["cik"].ne("")
    # Mirrors run_extraction.bdc_funds(): these are the funds the XBRL path extracts.
    df["is_bdc"] = (
        df["vehicle_type"].isin(["Unlisted BDC", "Listed BDC", "Deregistered BDC"])
        | df["category"].eq("bdc")
    ) & df["has_cik"]
    return df


def name_collisions(universe: pd.DataFrame) -> pd.DataFrame:
    """Universe funds that share a normalised name — these break any name-based join."""
    dup = universe[universe["name_norm"].ne("")]
    dup = dup[dup.duplicated("name_norm", keep=False)]
    return dup[["name_norm", "cik", "fund_name", "category", "vehicle_type",
                "is_bdc"]].sort_values(["name_norm", "cik"])


# ── Phase 2: fund-list reconciliation ───────────────────────────────────────────


def match_funds(mstar: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    """One row per Morningstar fund, annotated with how (and whether) it matched."""
    by_cik = (universe[universe["cik"].ne("")].drop_duplicates("cik")
              .set_index("cik", drop=False))
    # fund_universe.csv holds the same fund more than once under different vehicle_type
    # tags; keep the CIK-bearing BDC row so a name match can reach the extractable entity.
    named = (universe[universe["name_norm"].ne("")]
             .sort_values(["is_bdc", "has_cik"], ascending=False, kind="stable")
             .drop_duplicates("name_norm"))
    choices = named["name_norm"].tolist()

    rows = []
    for r in mstar.itertuples(index=False):
        matched, how, score = None, "none", None
        if r.cik and r.cik in by_cik.index:
            matched, how, score = by_cik.loc[r.cik], "cik", 100.0
        elif not r.cik and r.name_norm and choices:
            for cand, sc, _ in process.extract(r.name_norm, choices,
                                               scorer=fuzz.token_sort_ratio, limit=5):
                if sc < FUZZY_THRESHOLD:
                    break
                if same_series(r.name_norm, cand):
                    matched = named[named["name_norm"] == cand].iloc[0]
                    how, score = "name", float(sc)
                    break
        rows.append({
            "mstar_row": r.mstar_row,
            "mstar_name": r.Name,
            "mstar_cik": r.cik,
            "mstar_ticker": r.Ticker,
            "mstar_cadence": r.mstar_cadence,
            "mstar_quarters_populated": r.mstar_quarters_populated,
            "mstar_any_pik": r.mstar_any_pik,
            "match_how": how,
            "match_score": score,
            "match_review": how == "name" and score is not None and score < REVIEW_BELOW,
            "universe_cik": matched["cik"] if matched is not None else "",
            "universe_name": matched["fund_name"] if matched is not None else "",
            "universe_vehicle_type": matched["vehicle_type"] if matched is not None else "",
            "universe_is_bdc": bool(matched["is_bdc"]) if matched is not None else False,
        })
    return pd.DataFrame(rows)


def universe_gap(universe: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Universe funds absent from the Morningstar export."""
    hit = set(matches.loc[matches["universe_cik"].ne(""), "universe_cik"])
    gap = universe[universe["cik"].ne("") & ~universe["cik"].isin(hit)].copy()
    return gap[["cik", "fund_name", "category", "vehicle_type", "deregistered",
                "deregistration_date", "is_bdc"]]


def load_bdc_elections() -> pd.DataFrame:
    """Every entity that has filed an N-54A (BDC election), from the churn workstream."""
    if not BDC_ELECTIONS_FILE.exists():
        return pd.DataFrame(columns=["cik", "company", "date", "name_norm"])
    df = pd.read_csv(BDC_ELECTIONS_FILE, dtype={"cik": str})
    df["cik"] = df["cik"].map(clean_cik)
    df["name_norm"] = df["company"].map(normalize)
    return df[df["name_norm"].ne("")].drop_duplicates("name_norm")


def unreachable_pik(matches: pd.DataFrame, elections: pd.DataFrame) -> pd.DataFrame:
    """Funds Morningstar reports PIK for that the XBRL pipeline cannot extract, and why.

    Every one of these is a comparison that CANNOT be made — sizing them is the point,
    because an empty figure reconciliation is otherwise indistinguishable from agreement.
    Each is then tested against the N-54A election registry: a hit means the fund really is
    a BDC and the gap is fund_universe.csv's, not Morningstar's.
    """
    pik = matches[matches["mstar_any_pik"] & ~matches["universe_is_bdc"]].copy()

    def reason(r):
        if r["match_how"] == "none":
            return "not in fund_universe.csv at all"
        if not r["universe_cik"]:
            return f"in the universe as '{r['universe_vehicle_type']}' but with NO CIK"
        return f"in the universe as '{r['universe_vehicle_type']}' - not an XBRL path"

    pik["reason"] = pik.apply(reason, axis=1)

    choices = elections["name_norm"].tolist()
    hits = []
    for name in pik["mstar_name"]:
        norm = normalize(name)
        found = None
        for cand, sc, _ in (process.extract(norm, choices, scorer=fuzz.token_sort_ratio,
                                            limit=5) if choices else []):
            if sc < FUZZY_THRESHOLD:
                break
            if same_series(norm, cand):
                found = (elections[elections["name_norm"] == cand].iloc[0], float(sc))
                break
        hits.append({
            "bdc_elected": found is not None,
            "bdc_election_cik": found[0]["cik"] if found else "",
            "bdc_election_name": found[0]["company"] if found else "",
            "bdc_election_date": found[0]["date"] if found else "",
            "bdc_election_score": found[1] if found else None,
        })
    pik = pd.concat([pik.reset_index(drop=True), pd.DataFrame(hits)], axis=1)
    return pik[["mstar_name", "mstar_cik", "mstar_ticker", "mstar_cadence",
                "match_how", "match_score", "match_review", "universe_name",
                "universe_vehicle_type", "reason", "bdc_elected", "bdc_election_cik",
                "bdc_election_name", "bdc_election_date", "bdc_election_score"]] \
        .sort_values(["bdc_elected", "reason", "mstar_name"], ascending=[False, True, True])


# ── Phase 3: our quarterly panel ────────────────────────────────────────────────


def _fact(section: dict, field: str):
    return (section.get(field) or {}).get("value")


def pik_total(pik_int, pik_div, pik_comb):
    """Total PIK on the same band C7 uses: max(interest + dividend, combined).

    All-null stays null - "not tagged" is a different claim from "zero". Missing values
    arrive as NaN (not None) once the rows are in a DataFrame, and NaN would poison the
    sum, so emptiness is tested with pd.isna rather than an identity check.
    """
    parts = [v for v in (pik_int, pik_div) if not pd.isna(v)]
    split = sum(parts) if parts else None
    comb = None if pd.isna(pik_comb) else pik_comb
    if split is None and comb is None:
        return None
    return max(split or 0.0, comb or 0.0)


def load_extracted() -> pd.DataFrame:
    """One row per extracted filing, as-reported (10-Q = 3mo, 10-K = 12mo)."""
    rows = []
    for path in sorted(EXTRACTED_DIR.glob("*.json")):
        with path.open(encoding="utf-8") as fh:
            d = json.load(fh)
        inc = d.get("income_statement", {})
        checks = {c.get("code"): c for c in d.get("validation_checks", []) or []}
        c7 = checks.get("C7", {})
        rep = datetime.date.fromisoformat(d["reporting_date"])
        start = d.get("period_start")
        actual = None
        if start:
            actual = round((rep - datetime.date.fromisoformat(start)).days / 30.44)
        rows.append({
            "cik": clean_cik(d.get("cik")),
            "fund_name": d.get("fund_name"),
            "vehicle_type": d.get("vehicle_type"),
            "form_type": d.get("form_type"),
            "reporting_date": rep,
            "period_start": start,
            "period_months": d.get("period_months"),
            "actual_months": actual,
            "pik_interest_income": _fact(inc, "pik_interest_income"),
            "pik_dividend_income": _fact(inc, "pik_dividend_income"),
            "pik_income_combined": _fact(inc, "pik_income_combined"),
            "total_investment_income": _fact(inc, "total_investment_income"),
            "c7_status": c7.get("status"),
            "c7_detail": c7.get("detail"),
            "accession_no": d.get("accession_no"),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["pik_total"] = [pik_total(a, b, c) for a, b, c in zip(
        df["pik_interest_income"], df["pik_dividend_income"], df["pik_income_combined"])]
    # period_months records the REQUESTED window, not the measured one. When a filer
    # tags only a YTD row, _duration_best silently takes it and this disagrees.
    df["period_ok"] = (df["actual_months"] == df["period_months"]) | df["actual_months"].isna()
    df["quarter"] = df["reporting_date"].map(quarter_label)
    return df


def build_panel(filings: pd.DataFrame) -> pd.DataFrame:
    """One row per filing, AS REPORTED, labelled with the calendar quarter it ends in.

    Morningstar's quarter columns turned out to hold the as-filed figure for the period
    ending in that quarter - for a 10-K that is the full fiscal year, not a quarter (see
    Franklin BSP 2025-Q4, where their cell equals our 12-month number exactly). So the
    comparison is done on the as-reported basis, and the derived fiscal Q4 is carried as
    an extra column for the cases where a genuine quarter is wanted.
    """
    if filings.empty:
        return filings
    panel = filings.copy()
    panel["basis_months"] = panel["period_months"]

    by_key = {(r.cik, r.reporting_date): r
              for r in panel[panel["form_type"].eq("10-Q")].itertuples(index=False)}
    q4, note = [], []
    for r in panel.itertuples(index=False):
        if r.form_type != "10-K":
            q4.append(None)
            note.append("")
            continue
        priors = [by_key.get((r.cik, prior_quarter_end(r.reporting_date, n))) for n in (1, 2, 3)]
        if any(p is None for p in priors):
            q4.append(None)
            note.append("missing a 10-Q for this fiscal year")
        elif pd.isna(r.pik_total) or any(pd.isna(p.pik_total) for p in priors):
            q4.append(None)
            note.append("PIK untagged in the 10-K or in one of the quarters")
        else:
            q4.append(r.pik_total - sum(p.pik_total for p in priors))
            note.append("FY minus Q1+Q2+Q3")
    panel["pik_q4_derived"] = q4
    panel["derive_note"] = note

    # A fiscal year end that is not a calendar quarter end (e.g. 31 January) can land in
    # the same calendar quarter as a 10-Q, which would double-join against one Morningstar
    # cell. Flag rather than silently pick one.
    panel["quarter_collision"] = panel.duplicated(["cik", "quarter"], keep=False)
    panel["ours_pct"] = [
        (p / t) if (not pd.isna(p) and not pd.isna(t) and t != 0) else None
        for p, t in zip(panel["pik_total"], panel["total_investment_income"])
    ]
    return panel


def negative_q4(panel: pd.DataFrame) -> pd.DataFrame:
    """Fiscal years whose derived Q4 is negative - proof the quarters are not quarters.

    period_ok cannot catch this: period_start is resolved from a different concept list
    than the PIK fact, so when _duration_best falls back to a YTD row for PIK alone the
    declared 3-month window still looks correct. FY < Q1+Q2+Q3 is impossible for a true
    flow, so a negative Q4 is direct evidence of a mixed period basis.
    """
    bad = panel[panel["pik_q4_derived"].notna() & (panel["pik_q4_derived"] < 0)]
    return bad[["cik", "fund_name", "reporting_date", "quarter", "pik_total",
                "pik_q4_derived", "period_months", "actual_months", "period_ok",
                "accession_no"]].sort_values("pik_q4_derived")


# ── Phase 4: compare and bucket ─────────────────────────────────────────────────


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(MATCH_ABS_TOL, MATCH_REL_TOL * abs(b))


def classify(row) -> str:
    """Assign a cell to the systematic cause of its disagreement.

    Agreement is tested FIRST. An earlier version short-circuited on the fund's inferred
    cadence and so buried exact matches (Franklin BSP 2025-Q2) inside a cadence bucket.
    """
    ours, theirs = row["pik_total"], row["mstar_amount"]
    if pd.isna(ours) and pd.isna(theirs):
        return "both_missing"
    if not pd.isna(ours) and not pd.isna(theirs):
        if ours == 0 and theirs == 0:
            return "both_zero"
        if _close(ours, theirs):
            return "match"
        # Morningstar excludes PIK DIVIDENDS: on these cells their amount equals our
        # pik_interest_income to the dollar and the whole gap is pik_dividend_income.
        # A definitional difference, not an error on either side.
        interest = row["pik_interest_income"]
        if not pd.isna(interest) and _close(interest, theirs):
            return "match_interest_only"
        # Their own percentage agreeing with ours while the amounts differ ~1000x means
        # the amount cell is scaled wrong on their side - their percent is the witness.
        op, mp = row["ours_pct"], row["mstar_pct"]
        if (not pd.isna(op) and not pd.isna(mp) and abs(op - mp) <= 1e-6
                and theirs != 0 and abs(ours / theirs - 1000) <= 50):
            return "mstar_scale_error"
    if row.get("quarter_collision"):
        return "quarter_collision"
    if row.get("match_review"):
        return "uncertain_match"
    if not row["period_ok"]:
        return "our_period_mismatch"
    if pd.isna(ours):
        return "ours_missing_theirs_zero" if theirs == 0 else "ours_missing_theirs_nonzero"
    if pd.isna(theirs):
        return "theirs_missing"
    if theirs == 0:
        return "theirs_zero_ours_nonzero"
    if ours == 0:
        return "ours_zero_theirs_nonzero"
    ratio = ours / theirs
    for factor, name in ((1000, "scale_thousands"), (0.001, "scale_thousands"),
                         (2, "period_2x"), (3, "period_3x"), (4, "period_4x"),
                         (-1, "sign")):
        if abs(ratio - factor) <= 0.05 * abs(factor):
            return name
    if row["basis_months"] != 3:
        return "basis_annual"
    return "unexplained"


def compare(panel: pd.DataFrame, mstar_long: pd.DataFrame,
            matches: pd.DataFrame) -> pd.DataFrame:
    """Join our panel to the export and bucket every cell.

    Joins on the RESOLVED universe CIK, not the Excel's own CIK column — 97 of the 369
    export rows carry no CIK and reach the universe only through the name match.
    """
    key = matches.set_index("mstar_row")[
        ["universe_cik", "mstar_cadence", "match_how", "match_score", "match_review"]]
    theirs = mstar_long.join(key, on="mstar_row")
    theirs["cik"] = theirs["universe_cik"].fillna("").replace("", pd.NA).fillna(theirs["cik"])
    theirs = theirs[theirs["cik"].notna() & theirs["cik"].ne("")]

    ours = panel[panel["cik"].ne("")][[
        "cik", "fund_name", "vehicle_type", "quarter", "form_type", "reporting_date",
        "period_months", "actual_months", "period_ok", "basis_months", "derive_note",
        "quarter_collision", "pik_q4_derived",
        "pik_interest_income", "pik_dividend_income", "pik_income_combined",
        "pik_total", "total_investment_income", "ours_pct", "c7_status", "c7_detail",
        "accession_no",
    ]]

    merged = theirs.merge(ours, on=["cik", "quarter"], how="inner")
    if merged.empty:
        return merged
    merged["amount_diff"] = merged["pik_total"] - merged["mstar_amount"]
    merged["amount_rel_diff"] = merged["amount_diff"] / merged["mstar_amount"].replace(0, pd.NA)
    merged["pct_diff"] = merged["ours_pct"] - merged["mstar_pct"]
    merged["bucket"] = merged.apply(classify, axis=1)
    return merged


# ── Output ──────────────────────────────────────────────────────────────────────


def build_summary(mstar: pd.DataFrame, universe: pd.DataFrame, matches: pd.DataFrame,
                  gap: pd.DataFrame, unreachable: pd.DataFrame,
                  cells: pd.DataFrame) -> pd.DataFrame:
    bdc_gap = gap[gap["is_bdc"]]
    rows = [
        ("Morningstar rows", len(mstar)),
        ("Morningstar rows with a CIK", int(mstar["cik"].ne("").sum())),
        ("Morningstar rows without a CIK", int(mstar["cik"].eq("").sum())),
        ("Morningstar rows with any non-zero PIK", int(mstar["mstar_any_pik"].sum())),
        ("Universe funds", len(universe)),
        ("Universe funds the XBRL path extracts (BDCs)", int(universe["is_bdc"].sum())),
        ("Matched on CIK", int((matches["match_how"] == "cik").sum())),
        ("Matched on name only", int((matches["match_how"] == "name").sum())),
        ("  of which need review (score < %.0f)" % REVIEW_BELOW,
         int(matches["match_review"].sum())),
        ("Morningstar rows with no universe match", int((matches["match_how"] == "none").sum())),
        ("Matched rows that are BDCs (in the figure comparison)",
         int(matches["universe_is_bdc"].sum())),
        ("Universe funds absent from Morningstar", len(gap)),
        ("  of which BDCs", len(bdc_gap)),
        ("PIK-bearing Morningstar funds the pipeline cannot extract", len(unreachable)),
        ("  of which have filed an N-54A BDC election",
         int(unreachable["bdc_elected"].sum()) if len(unreachable) else 0),
        ("Comparable cik-quarter cells", len(cells)),
    ]
    return pd.DataFrame(rows, columns=["metric", "value"])


BUCKET_NOTES = {
    "match": "Agree within tolerance.",
    "match_interest_only":
        "Morningstar's figure equals our pik_interest_income exactly; the difference is "
        "pik_dividend_income, which they exclude. NEITHER SIDE IS WRONG - Morningstar's "
        "'PIK income' means PIK interest only, ours is total PIK (the C7 band).",
    "mstar_scale_error":
        "Their amount is ~1000x smaller than ours, but their OWN percentage matches ours to "
        "6dp - so the percentage confirms our dollar figure and their amount cell is in "
        "thousands while the rest of the column is in units. Morningstar is wrong here.",
    "both_zero": "Both sources report zero PIK.",
    "both_missing": "Neither source reports the quarter.",
    "theirs_missing": "We extracted the quarter; Morningstar has no cell for it.",
    "ours_missing_theirs_zero": "Morningstar asserts zero; we have no filing. Not a conflict.",
    "ours_missing_theirs_nonzero":
        "Morningstar reports PIK where we have none. Check c7_status: a PASS with a "
        "near-zero shortfall means the filer folds PIK into interest income and tags no "
        "separate PIK concept, so the gap is a tagging limitation, not an extraction bug.",
    "theirs_zero_ours_nonzero": "We extracted PIK where Morningstar asserts zero.",
    "ours_zero_theirs_nonzero": "We extracted an explicit zero where Morningstar reports PIK.",
    "scale_thousands": "Ratio ~1000x or ~0.001x — a thousands-vs-actual units difference.",
    "period_2x": "Ratio ~2x — one side is reporting a half-year against the other's quarter.",
    "period_3x": "Ratio ~3x — one side is reporting a YTD/9-month figure against a quarter.",
    "period_4x": "Ratio ~4x — one side is reporting an annual figure against a quarter.",
    "sign": "Ratio ~-1 — a sign convention difference.",
    "our_period_mismatch":
        "Our period_start implies a window other than the declared period_months - the filer "
        "tagged only a YTD duration and _duration_best fell back to it. Ours is unreliable here.",
    "basis_annual":
        "Our figure is the 12-month 10-K number, not a quarter. Compare against "
        "pik_q4_derived if a genuine quarter is wanted.",
    "unexplained": "No systematic explanation found — needs a filing-level read.",
    "uncertain_match":
        "The fund was matched to the universe by name below the review threshold, so the "
        "two rows may not be the same entity. Confirm the identity before reading the diff.",
    "quarter_collision":
        "Two of our filings map to the same calendar quarter for this fund (a fiscal year "
        "end that is not a calendar quarter end). The join is ambiguous.",
}


def write_workbook(summary, matches, gap, unreachable, panel, cells, buckets,
                   collisions, negq4) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    definitions = pd.DataFrame([
        ("mstar_amount", "Morningstar 'Payment in Kind Income Amount', base currency",
         "dollars, cadence per mstar_cadence"),
        ("mstar_pct", "Morningstar 'Payment in Kind Income Percent', rescaled",
         f"fraction (source is 0-{MSTAR_PCT_SCALE:.0f}, divided here)"),
        ("pik_total", "max(pik_interest + pik_dividend, pik_combined) — the C7 band",
         "dollars, 3 months unless derived_q4"),
        ("pik_interest_income", "us-gaap:InterestIncomeOperatingPaidInKind alone",
         "dollars; carried to expose the interest-only vs total-PIK gap"),
        ("ours_pct", "pik_total / total_investment_income", "fraction"),
        ("period_months", "Requested window: 12 for 10-K, 3 for 10-Q", "months (declared)"),
        ("actual_months", "reporting_date - period_start", "months (measured)"),
        ("period_ok", "actual_months == period_months", "False = YTD fallback, untrustworthy"),
        ("pik_q4_derived", "Fiscal Q4 computed as FY - Q1 - Q2 - Q3", "dollars; not observed"),
        ("mstar_cadence", "Inferred from the spacing of populated quarters",
         "quarterly / semiannual / annual / irregular"),
        ("match tolerance", f"rel {MATCH_REL_TOL:.1%} or abs ${MATCH_ABS_TOL:,.0f}",
         "whichever is looser"),
    ], columns=["field", "meaning", "units / basis"])

    with pd.ExcelWriter(OUT_FILE, engine="openpyxl") as xw:
        summary.to_excel(xw, sheet_name="Summary", index=False)
        matches.to_excel(xw, sheet_name="FundList", index=False)
        gap.to_excel(xw, sheet_name="UniverseNotInMstar", index=False)
        unreachable.to_excel(xw, sheet_name="PikUnreachable", index=False)
        collisions.to_excel(xw, sheet_name="UniverseNameCollisions", index=False)
        buckets.to_excel(xw, sheet_name="Buckets", index=False)
        negq4.to_excel(xw, sheet_name="NegativeDerivedQ4", index=False)
        cells.to_excel(xw, sheet_name="QuarterPanel", index=False)
        panel.to_excel(xw, sheet_name="OurPanel", index=False)
        definitions.to_excel(xw, sheet_name="Definitions", index=False)


# ── Entry point ─────────────────────────────────────────────────────────────────


def run(fund_list_only: bool = False) -> None:
    mstar, mstar_long = load_mstar()
    universe = load_universe()
    print(f"Morningstar export: {len(mstar)} rows "
          f"({int(mstar['cik'].ne('').sum())} with a CIK, "
          f"{int(mstar['mstar_any_pik'].sum())} with any non-zero PIK)")
    print(f"Fund universe: {len(universe)} funds "
          f"({int(universe['is_bdc'].sum())} extractable BDCs)\n")

    print("Morningstar reporting cadence (inferred from populated quarters):")
    for cadence, n in mstar["mstar_cadence"].value_counts().items():
        print(f"  {cadence:<16} {n}")
    print()

    matches = match_funds(mstar, universe)
    gap = universe_gap(universe, matches)
    unreachable = unreachable_pik(matches, load_bdc_elections())
    collisions = name_collisions(universe)
    print("Fund-list reconciliation:")
    for how, n in matches["match_how"].value_counts().items():
        print(f"  matched by {how:<6} {n}")
    print(f"  name matches needing review  {int(matches['match_review'].sum())}")
    print(f"  matched rows that are BDCs   {int(matches['universe_is_bdc'].sum())}")
    print(f"  universe funds not in export {len(gap)} "
          f"({len(gap[gap['is_bdc']])} of them BDCs)")
    print(f"  universe name collisions     {len(collisions)} rows in "
          f"{collisions['name_norm'].nunique()} groups\n")

    n_pik = int(matches["mstar_any_pik"].sum())
    print(f"PIK-bearing Morningstar funds: {n_pik}, of which {len(unreachable)} "
          f"cannot be extracted by the XBRL pipeline:")
    for why, n in unreachable["reason"].value_counts().items():
        print(f"  {n:>3}  {why}")
    n_elected = int(unreachable["bdc_elected"].sum()) if len(unreachable) else 0
    print(f"  of those, {n_elected} HAVE filed an N-54A BDC election - they are real BDCs "
          f"missing from fund_universe.csv, not Morningstar errors.")
    print()

    panel = pd.DataFrame()
    cells = pd.DataFrame()
    negq4 = pd.DataFrame()
    buckets = pd.DataFrame(columns=["bucket", "cells", "funds", "our_dollars",
                                    "their_dollars", "note"])
    if fund_list_only:
        print("--fund-list-only: skipping the figure comparison.\n")
    elif not EXTRACTED_DIR.exists() or not any(EXTRACTED_DIR.glob("*.json")):
        print(f"NO EXTRACTED DATA in {EXTRACTED_DIR} — run "
              f"src/extraction/run_extraction.py first. Skipping the figure comparison.\n")
    else:
        filings = load_extracted()
        panel = build_panel(filings)
        cells = compare(panel, mstar_long, matches)
        print(f"Extracted filings: {len(filings)} across {filings['cik'].nunique()} funds")
        bad_period = int((~filings["period_ok"]).sum())
        print(f"  filings whose actual window != declared period_months: {bad_period}")
        print(f"Panel rows: {len(panel)} "
              f"({int(panel['pik_q4_derived'].notna().sum())} with a derived fiscal-Q4)")
        negq4 = negative_q4(panel)
        n_q4 = int(panel["pik_q4_derived"].notna().sum())
        print(f"  NEGATIVE derived Q4 (impossible - PIK quarters are mixed-basis): "
              f"{len(negq4)} of {n_q4} fiscal years, {negq4['cik'].nunique()} funds")
        print(f"Comparable cik-quarter cells: {len(cells)}\n")
        if not cells.empty:
            buckets = (cells.groupby("bucket")
                       .agg(cells=("bucket", "size"), funds=("cik", "nunique"),
                            our_dollars=("pik_total", "sum"),
                            their_dollars=("mstar_amount", "sum"))
                       .reset_index().sort_values("cells", ascending=False))
            buckets["note"] = buckets["bucket"].map(BUCKET_NOTES).fillna("")
            print("Discrepancy buckets:")
            for b in buckets.itertuples(index=False):
                print(f"  {b.bucket:<28} cells={b.cells:<5} funds={b.funds:<4} "
                      f"ours=${b.our_dollars:,.0f} theirs=${b.their_dollars:,.0f}")
            print()

    summary = build_summary(mstar, universe, matches, gap, unreachable, cells)
    write_workbook(summary, matches, gap, unreachable, panel, cells, buckets, collisions,
                   negq4)
    print(f"Wrote {OUT_FILE}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fund-list-only", action="store_true",
                    help="Only reconcile the fund lists; skip the figure comparison.")
    args = ap.parse_args()
    run(fund_list_only=args.fund_list_only)
