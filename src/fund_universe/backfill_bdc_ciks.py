"""
backfill_bdc_ciks.py — resolve missing CIKs for funds that are really BDCs.

Why this exists: enrich_from_mstar.py only calls EDGAR for Morningstar rows that
ALREADY carry a Registrant CIK (pass 1). Rows without one go through pass 2, which
either name-matches an existing universe row or appends a new row with cik="" and
category="unknown". Nothing ever revisits them, so a fund Morningstar shipped without
a CIK can never become extractable — run_extraction.bdc_funds() filters on cik != "".

This script closes that hole using an authoritative SEC source rather than a vendor
field: data/churn_births_raw.csv is the N-54A registry (the form a company files to
ELECT business-development-company status), so a name hit there is direct evidence the
entity is a BDC, and it carries the CIK. data/churn_deaths_raw.csv (N-54C, withdrawal)
is checked too, so a fund that has since deregistered is tagged rather than queued for
a pointless extraction.

Name matching uses the same normalize() as enrich_from_mstar.py plus a series guard, so
"SL Investment Fund II LLC" cannot match "SL Investment Corp." — see same_series().

DRY RUN BY DEFAULT. Writes a proposal for review; --apply patches fund_universe.csv
in place after taking a timestamped backup.

Reads:   data/fund_universe.csv, data/churn_births_raw.csv, data/churn_deaths_raw.csv
Writes:  data/bdc_cik_backfill.csv  (proposal)
         data/fund_universe.csv     (only with --apply)

Run:  uv run python src/fund_universe/backfill_bdc_ciks.py
      uv run python src/fund_universe/backfill_bdc_ciks.py --verify
      uv run python src/fund_universe/backfill_bdc_ciks.py --verify --apply
"""

import argparse
import datetime
import re
import shutil
import time
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz, process
from edgar import set_identity, configure_http, Company

# ── Configuration ─────────────────────────────────────────────────────────────

EDGAR_IDENTITY = "brianpmoriarty@gmail.com"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
UNIVERSE_FILE = PROJECT_ROOT / "data" / "fund_universe.csv"
BIRTHS_FILE = PROJECT_ROOT / "data" / "churn_births_raw.csv"
DEATHS_FILE = PROJECT_ROOT / "data" / "churn_deaths_raw.csv"
PROPOSAL_FILE = PROJECT_ROOT / "data" / "bdc_cik_backfill.csv"

# Higher than enrich_from_mstar.py's 78: this writes the join key every other script
# depends on, so a false positive is far more expensive than a missed match.
FUZZY_THRESHOLD = 88
REVIEW_CEILING = 95      # matches below this are proposed but marked needs_review

API_PAUSE_SECONDS = 0.3


# ── Helpers (mirror enrich_from_mstar.py for consistency) ──────────────────────

SUFFIX_RE = re.compile(
    r'\b(inc|incorporated|llc|lp|ltd|limited|trust|corp|corporation|co|'
    r'the|series|select|class)\b',
    re.IGNORECASE,
)

# Tokens that distinguish one vehicle in a family from another (Fund II vs Fund III).
SERIES_RE = re.compile(r"\b(i{1,3}|iv|vi{0,3}|ix|x|\d+)\b", re.IGNORECASE)


def normalize(name: str) -> str:
    """Reduce a fund name to core words for fuzzy comparison."""
    if not isinstance(name, str):
        return ""
    name = name.lower()
    name = SUFFIX_RE.sub(" ", name)
    name = re.sub(r"[^a-z0-9 ]", " ", name)
    return re.sub(r"\s+", " ", name).strip()


def same_series(a: str, b: str) -> bool:
    """Reject matches whose ordinal/series tokens differ — those are sibling funds."""
    tokens = lambda s: frozenset(m.group(0).lower() for m in SERIES_RE.finditer(s))
    return tokens(a) == tokens(b)


def best_match(name_norm: str, choices: list[str]) -> tuple[str, float] | None:
    """Highest-scoring candidate at or above threshold that passes the series guard."""
    for cand, score, _ in process.extract(name_norm, choices,
                                          scorer=fuzz.token_sort_ratio, limit=5):
        if score < FUZZY_THRESHOLD:
            return None
        if same_series(name_norm, cand):
            return cand, float(score)
    return None


def edgar_forms(cik: str) -> tuple[str, str]:
    """(pipe-joined relevant form types, last filing date) for a CIK, or ("", "")."""
    for attempt in range(3):
        try:
            df = Company(int(cik)).get_filings().to_pandas()
            if "form" not in df.columns:
                return "", ""
            forms = set(df["form"].str.strip().unique())
            relevant = sorted(forms & {"N-CSR", "N-CSRS", "10-K", "10-Q"})
            last = ""
            if "filing_date" in df.columns and len(df):
                last = str(pd.to_datetime(df["filing_date"]).max().date())
            return "|".join(relevant), last
        except Exception as exc:
            text = str(exc).lower()
            if attempt == 2 or not any(w in text for w in
                                       ("timeout", "connect", "temporarily", "reset")):
                return "", ""
            time.sleep(2 ** attempt)
    return "", ""


# ── Core ──────────────────────────────────────────────────────────────────────

def load_registry(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    df["cik"] = df["cik"].fillna("").str.strip().str.zfill(10)
    df["name_norm"] = df["company"].map(normalize)
    return df[df["name_norm"].ne("")].drop_duplicates("name_norm")


def propose(universe: pd.DataFrame, births: pd.DataFrame,
            deaths: pd.DataFrame, verify: bool) -> pd.DataFrame:
    """One row per CIK-less universe fund that the N-54A registry identifies as a BDC."""
    known_ciks = set(universe.loc[universe["cik"].ne(""), "cik"])
    blanks = universe[universe["cik"].eq("")].copy()
    birth_choices = births["name_norm"].tolist()
    birth_by_norm = births.set_index("name_norm")
    death_by_cik = deaths.drop_duplicates("cik").set_index("cik")

    rows = []
    for r in blanks.itertuples(index=False):
        hit = best_match(r.name_norm, birth_choices) if r.name_norm else None
        if hit is None:
            continue
        cand, score = hit
        b = birth_by_norm.loc[cand]
        cik = b["cik"]
        # A CIK already on another row means these are duplicate universe entries for one
        # registrant; backfilling would create a second row for the same fund.
        if cik in known_ciks:
            rows.append({
                "cik": cik, "fund_name": r.fund_name, "matched_n54a_name": b["company"],
                "n54a_date": b["date"], "match_score": score,
                "action": "SKIP - CIK already present on another universe row",
                "needs_review": True, "new_category": "", "new_vehicle_type": "",
                "form_types": "", "last_filing_date": "", "deregistration_date": "",
            })
            continue

        dereg = death_by_cik.loc[cik, "date"] if cik in death_by_cik.index else ""
        forms, last = ("", "")
        if verify:
            forms, last = edgar_forms(cik)
            time.sleep(API_PAUSE_SECONDS)
            print(f"  [EDGAR] {cik} {r.fund_name[:48]:<48} -> {forms or 'no relevant forms'}")

        files_operating = ("10-K" in forms) or ("10-Q" in forms)
        if verify and not files_operating:
            action = "SKIP - elected BDC but files no 10-K/10-Q"
        elif dereg:
            action = "BACKFILL as Deregistered BDC"
        else:
            action = "BACKFILL"

        rows.append({
            "cik": cik,
            "fund_name": r.fund_name,
            "matched_n54a_name": b["company"],
            "n54a_date": b["date"],
            "match_score": score,
            "action": action,
            "needs_review": score < REVIEW_CEILING,
            "new_category": "bdc" if action.startswith("BACKFILL") else "",
            "new_vehicle_type": ("Deregistered BDC" if dereg else "Unlisted BDC")
                                if action.startswith("BACKFILL") else "",
            "form_types": forms,
            "last_filing_date": last,
            "deregistration_date": dereg or "",
        })
    proposal = pd.DataFrame(rows)
    if proposal.empty:
        return proposal

    # normalize() strips tokens like "select", so a feeder and its master can resolve to
    # one N-54A entry. Backfilling both would put the same CIK on two universe rows and
    # bdc_funds() would silently drop one via drop_duplicates("cik").
    accepted = proposal["action"].str.startswith("BACKFILL")
    collide = accepted & proposal["cik"].duplicated(keep=False)
    proposal.loc[collide, "action"] = "SKIP - CIK collides with another proposed row"
    proposal.loc[collide, "needs_review"] = True
    proposal.loc[collide, ["new_category", "new_vehicle_type"]] = ""
    return proposal


def apply_patch(universe: pd.DataFrame, proposal: pd.DataFrame) -> pd.DataFrame:
    """Write the accepted proposals onto the universe frame (strings throughout)."""
    accepted = proposal[proposal["action"].str.startswith("BACKFILL")]
    by_name = {r.fund_name: r for r in accepted.itertuples(index=False)}
    stamp = datetime.date.today().isoformat()

    for idx, row in universe.iterrows():
        p = by_name.get(row["fund_name"])
        if p is None or row["cik"] != "":
            continue
        universe.at[idx, "cik"] = p.cik
        universe.at[idx, "category"] = p.new_category
        universe.at[idx, "vehicle_type"] = p.new_vehicle_type
        if p.form_types:
            universe.at[idx, "form_types"] = p.form_types
        if p.last_filing_date:
            universe.at[idx, "last_filing_date"] = p.last_filing_date
        if p.deregistration_date:
            universe.at[idx, "deregistered"] = "True"
            universe.at[idx, "deregistration_date"] = p.deregistration_date
        note = (f"CIK backfilled {stamp} from N-54A election "
                f"'{p.matched_n54a_name}' ({p.n54a_date}), score {p.match_score:.0f}")
        existing = row["notes"]
        universe.at[idx, "notes"] = f"{existing}; {note}" if existing else note
    return universe


def run(verify: bool = False, apply: bool = False) -> None:
    # Read every column as a string: fund_universe.csv holds ISO dates and zero-padded
    # CIKs that any type inference would silently reformat.
    universe = pd.read_csv(UNIVERSE_FILE, dtype=str).fillna("")
    universe["cik"] = universe["cik"].str.strip()
    universe["name_norm"] = universe["fund_name"].map(normalize)

    births = load_registry(BIRTHS_FILE)
    deaths = load_registry(DEATHS_FILE)
    n_blank = int(universe["cik"].eq("").sum())
    print(f"Universe: {len(universe)} funds, {n_blank} with no CIK")
    print(f"N-54A election registry: {len(births)} distinct names")
    print(f"N-54C withdrawal registry: {len(deaths)} distinct names\n")

    if verify:
        set_identity(EDGAR_IDENTITY)
        configure_http(use_system_certs=True)
        print("Verifying candidates against EDGAR:")

    proposal = propose(universe, births, deaths, verify)
    if proposal.empty:
        print("No CIK-less universe fund matched the N-54A registry.")
        return

    PROPOSAL_FILE.parent.mkdir(parents=True, exist_ok=True)
    proposal.to_csv(PROPOSAL_FILE, index=False, encoding="utf-8")
    print(f"\nProposal ({len(proposal)} candidates) -> {PROPOSAL_FILE}")
    for action, n in proposal["action"].value_counts().items():
        print(f"  {n:>3}  {action}")
    print(f"  {int(proposal['needs_review'].sum()):>3}  flagged needs_review "
          f"(score < {REVIEW_CEILING})")

    accepted = proposal[proposal["action"].str.startswith("BACKFILL")]
    if not apply:
        print(f"\nDRY RUN. {len(accepted)} rows would be patched. "
              f"Review the proposal, then re-run with --apply.")
        return

    backup = UNIVERSE_FILE.with_suffix(
        f".backup-{datetime.datetime.now():%Y%m%d-%H%M%S}.csv")
    shutil.copy2(UNIVERSE_FILE, backup)
    print(f"\nBacked up universe -> {backup.name}")

    before = int(universe["cik"].ne("").sum())
    patched = apply_patch(universe, proposal).drop(columns=["name_norm"])
    patched.to_csv(UNIVERSE_FILE, index=False, encoding="utf-8")
    after = int(patched["cik"].ne("").sum())
    print(f"Patched {UNIVERSE_FILE.name}: funds with a CIK {before} -> {after}")
    print("Re-run src/extraction/run_extraction.py to pick up the newly extractable funds.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify", action="store_true",
                    help="Confirm each candidate CIK files 10-K/10-Q via EDGAR.")
    ap.add_argument("--apply", action="store_true",
                    help="Write the patch to fund_universe.csv (backs up first).")
    args = ap.parse_args()
    run(verify=args.verify, apply=args.apply)
