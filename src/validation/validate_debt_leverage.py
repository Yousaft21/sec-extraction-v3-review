"""
validate_debt_leverage.py — one-time audit of total_debt / total_net_assets /
interest_expense (and the leverage_ratio derived from them) across the ~107-fund BDC
universe already extracted into data/extracted/.

WHY THIS SCRIPT EXISTS: semiliquid_bdc_dataset.xlsx is shipping, but these 4 fields
have not been independently checked filing-by-filing. Three failure modes are in scope:
  1. MISSING   — the filing itself never made it into data/extracted/ (a pipeline gap),
                 or it did but this specific field is null inside it (the concept map
                 missed an alternate tag / a split-across-two-lines item).
  2. UNIT      — the correct line was found but at the wrong XBRL scale (filer tagging
                 error; edgartools itself does no manual *1000 scaling — see
                 bdc_xbrl.py's module docstring).
  3. WRONG     — the pipeline grabbed a real but incorrect value (wrong period, wrong
                 concept entirely).
leverage_ratio is never independently checked: it is COMPUTED as total_debt /
total_net_assets in bdc_xbrl.compute_derived(), so fixing the other two fixes it for free.

FOUR PHASES, each its own CLI flag (run them in order; each depends on the previous):
  --inventory   Free. Flattens every extracted JSON's 4 fields into one CSV, then (network,
                no LLM) diffs "filings EDGAR has" against "filings we extracted" to catch
                whole-filing gaps.
  --diagnose    Free (network to EDGAR, no LLM). For every null field, re-pulls that
                filing's FULL XBRL fact table (every concept, not just the ones we map) and
                keyword-searches it for an alternate tag we're missing. Also flags
                fund-level time-series outliers (>5x jump vs the adjacent quarter) as
                candidate unit/period bugs.
  --llm-estimate  Free. No API calls — builds the same fact-dump text --llm-run would send,
                measures its size on a sample, and prints a real dollar estimate before you
                spend anything.
  --llm-run     COSTS MONEY. Requires --run to actually call Bedrock (mirrors ncsr_llm.py's
                spend-gating convention). One converse() call per filing, forced tool-use
                for structured output, asking Claude to independently read the filing's own
                XBRL fact labels and report the 3 fields — a second opinion to diff against
                the pipeline's stored value. Supports --max-filings (pilot slice) and
                --only-flagged (bounded re-check after a fix, Phase 4).
  --report      Free. Diffs the LLM cache against the base table, classifies every
                filing/field into MATCH / MISSING / UNIT / WRONG / AGREE_NULL, and writes
                data/dataset/debt_leverage_audit.csv.

AUTH: --llm-run needs AWS_BEARER_TOKEN_BEDROCK set in the environment (bearer-token auth,
no SigV4 profile). Never hardcode it here — set it in your shell before running.

Run examples:
  uv run python src/validation/validate_debt_leverage.py --inventory
  uv run python src/validation/validate_debt_leverage.py --diagnose
  uv run python src/validation/validate_debt_leverage.py --llm-estimate
  uv run python src/validation/validate_debt_leverage.py --llm-run --run --max-filings 20
  uv run python src/validation/validate_debt_leverage.py --report
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _p in ("extraction", "schema", "validation"):
    sys.path.insert(0, str(PROJECT_ROOT / "src" / _p))

from edgar import set_identity, configure_http, Company  # noqa: E402
from run_extraction import bdc_funds, SINCE_YEAR, FORMS, EDGAR_IDENTITY  # noqa: E402

EXTRACTED_DIR = PROJECT_ROOT / "data" / "extracted"
ERROR_LOG = EXTRACTED_DIR / "_errors.log"
DATASET_DIR = PROJECT_ROOT / "data" / "dataset"
BASE_CSV = DATASET_DIR / "debt_leverage_base.csv"
GAPS_CSV = DATASET_DIR / "debt_leverage_gaps.csv"
DIAG_TAGS_CSV = DATASET_DIR / "debt_leverage_alt_tag_candidates.csv"
DIAG_OUTLIERS_CSV = DATASET_DIR / "debt_leverage_timeseries_outliers.csv"
LLM_CACHE_CSV = DATASET_DIR / "debt_leverage_llm_check.csv"
AUDIT_CSV = DATASET_DIR / "debt_leverage_audit.csv"

# The 4 fields in scope. leverage_ratio has no independent concept map — it's computed
# downstream from the other two, so it is tracked here only for context/reporting.
FIELD_PATHS = {
    "total_debt": ("balance_sheet", "total_debt"),
    "total_net_assets": ("balance_sheet", "total_net_assets"),
    "interest_expense": ("fees", "interest_expense"),
}
LEVERAGE_PATH = ("derived", "leverage_ratio")
# Fields the LLM is asked to read independently (leverage is recomputed from these, not asked).
LLM_FIELDS = ["total_debt", "total_net_assets", "interest_expense"]

# Keyword patterns used to search the FULL XBRL fact table for a concept we don't already
# map, per field — this is how "named something else" gets caught for free (no LLM).
ALT_TAG_PATTERNS = {
    "total_debt": re.compile(r"debt|borrow|loan(?!.{0,15}payable)|note.?payable|credit.?facilit|"
                              r"revolv", re.I),
    "total_net_assets": re.compile(r"stockholdersequity|memberscapital|membersequity|assetsnet|"
                                    r"partnerscapital|netassets", re.I),
    "interest_expense": re.compile(r"interestexpense|interest.?and.?debt", re.I),
}
# Jump ratio (vs the adjacent quarter, same fund) beyond which a value is a candidate
# unit/period bug rather than real quarter-to-quarter change.
OUTLIER_RATIO = 5.0

MODEL_ID = "us.anthropic.claude-sonnet-5"
BEDROCK_REGION = "us-east-1"
# Published per-Mtok list prices (same figures ncsr_llm.py cites for Sonnet 5 intro pricing).
# --llm-estimate uses these so its printed number is traceable to a source, not guessed.
PRICE_IN_PER_MTOK = 2.00
PRICE_OUT_PER_MTOK = 10.00
LLM_MAX_TOKENS = 600


# ── Phase 0: inventory ───────────────────────────────────────────────────────────

def _fact_value(rec: dict, path: tuple[str, str]) -> tuple[float | None, str | None, float | None]:
    section, field = path
    fact = (rec.get(section) or {}).get(field) or {}
    return fact.get("value"), fact.get("source"), fact.get("confidence")


def flatten_base_table() -> pd.DataFrame:
    """Read every JSON in data/extracted/ and pull the 4 fields (+ provenance) into one
    row-per-filing table. No network — pure re-read of what the pipeline already wrote."""
    rows = []
    for jf in sorted(EXTRACTED_DIR.glob("*.json")):
        rec = json.loads(jf.read_text(encoding="utf-8"))
        row = {
            "cik": rec["cik"], "fund_name": rec["fund_name"], "form_type": rec["form_type"],
            "reporting_date": rec["reporting_date"], "vehicle_type": rec.get("vehicle_type"),
            "accession_no": rec.get("accession_no"),
        }
        for field, path in FIELD_PATHS.items():
            v, src, conf = _fact_value(rec, path)
            row[f"{field}_value"] = v
            row[f"{field}_source"] = src
            row[f"{field}_confidence"] = conf
        row["leverage_ratio_value"], _, _ = _fact_value(rec, LEVERAGE_PATH)
        rows.append(row)
    df = pd.DataFrame(rows).sort_values(["cik", "reporting_date"]).reset_index(drop=True)
    return df


def _errors_by_cik_form() -> dict[tuple[str, str], int]:
    """Count logged extraction errors per (cik, form) — context for gaps, not an exact
    per-period match (the log doesn't carry reporting_date for every failure mode)."""
    counts: dict[tuple[str, str], int] = {}
    if not ERROR_LOG.exists():
        return counts
    for line in ERROR_LOG.read_text(encoding="utf-8").splitlines():
        m = re.match(r"(\d{6,10})\s+(10-K|10-Q):", line.strip())
        if m:
            key = (m.group(1).zfill(10), m.group(2))
            counts[key] = counts.get(key, 0) + 1
    return counts


def _period_of_report_retry(filing) -> str:
    """period_of_report triggers a full SGML fetch per filing — the same call
    run_extraction.py makes, and just as prone to transient EDGAR read timeouts. Mirrors
    its 3-attempt backoff so one slow response doesn't abort the whole gap scan."""
    for attempt in range(3):
        try:
            return str(getattr(filing, "period_of_report", "") or "")[:10]
        except Exception as ex:
            msg = repr(ex).lower()
            if attempt < 2 and any(k in msg for k in
                                   ("timeout", "timed out", "connect", "readerror",
                                    "remoteprotocol", "temporarily")):
                time.sleep(2 * (attempt + 1))
                continue
            raise
    return ""


def find_gaps(funds: list[dict], actual: pd.DataFrame) -> pd.DataFrame:
    """Whole-filing gaps: what EDGAR shows for these funds (10-K/10-Q since SINCE_YEAR,
    capped at deregistration) that never produced a JSON. Matched by ACCESSION NUMBER
    (free — it's part of the filing-listing metadata already returned by get_filings(),
    no extra fetch) rather than period_of_report (a full SGML re-download per filing that
    timed out when tried against all ~1,300 filings). period_of_report is only resolved,
    with retry, for the small number of filings that turn out to be real gaps."""
    set_identity(EDGAR_IDENTITY)
    configure_http(use_system_certs=True)
    have_accessions = set(actual["accession_no"].dropna().astype(str))
    err_counts = _errors_by_cik_form()
    rows = []
    for i, f in enumerate(funds, 1):
        cik, name = f["cik"], f["fund_name"]
        print(f"  [{i}/{len(funds)}] {name[:40]}", flush=True)
        dereg_date = (f.get("deregistration_date") or "").strip()[:10]
        try:
            company = Company(int(cik))
        except Exception as ex:
            rows.append({"cik": cik, "fund_name": name, "form_type": None, "reporting_date": None,
                         "reason": f"company load failed: {ex!r}"})
            continue
        for form in FORMS:
            try:
                filings = company.get_filings(form=form, amendments=False)
            except Exception as ex:
                rows.append({"cik": cik, "fund_name": name, "form_type": form,
                            "reporting_date": None, "reason": f"listing failed: {ex!r}"})
                continue
            for filing in filings:
                try:
                    yr = int(str(filing.filing_date)[:4])
                except Exception:
                    yr = None
                if yr is not None and yr < SINCE_YEAR:
                    continue
                if str(filing.accession_no) in have_accessions:
                    continue  # already extracted — skip without the expensive period fetch
                try:
                    rd = _period_of_report_retry(filing)
                except Exception as ex:
                    rows.append({"cik": cik, "fund_name": name, "form_type": form,
                                "reporting_date": None, "accession_no": str(filing.accession_no),
                                "reason": f"period_of_report failed: {ex!r}"})
                    continue
                if not rd:
                    continue
                if dereg_date and rd > dereg_date:
                    continue
                n_err = err_counts.get((cik.zfill(10), form), 0)
                reason = (f"~{n_err} logged extraction error(s) for {cik} {form} "
                         f"(see _errors.log)" if n_err else "no _errors.log entry — unexplained")
                rows.append({"cik": cik, "fund_name": name, "form_type": form,
                            "reporting_date": rd, "accession_no": str(filing.accession_no),
                            "reason": reason})
            time.sleep(0.2)
    return pd.DataFrame(rows)


def phase_inventory() -> None:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    print("Flattening extracted JSONs ...")
    base = flatten_base_table()
    base.to_csv(BASE_CSV, index=False, encoding="utf-8")
    n_null = {f: int(base[f"{f}_value"].isna().sum()) for f in FIELD_PATHS}
    print(f"  {len(base)} filings -> {BASE_CSV}")
    print(f"  nulls: {n_null}")

    print("Checking for whole-filing gaps vs EDGAR (network) ...")
    funds = bdc_funds()
    gaps = find_gaps(funds, base)
    gaps.to_csv(GAPS_CSV, index=False, encoding="utf-8")
    print(f"  {len(gaps)} gap(s) -> {GAPS_CSV}")


# ── Phase 1: free diagnostics ────────────────────────────────────────────────────

def _facts_df_for(cik: str, form: str, accession_no: str):
    """Re-fetch one filing's FULL XBRL fact table (every concept, not just mapped ones), by
    accession number scoped to its own company (Company.get_filings(accession_number=...)) —
    this reuses that company's lightweight submissions JSON. `get_by_accession_number`
    (tried first) instead downloads a FULL SEC-wide quarterly index per never-seen-before
    quarter — fine for one lookup, far too slow across ~250 filings spanning many quarters."""
    if not accession_no or pd.isna(accession_no):
        return None
    try:
        filing = Company(int(cik)).get_filings(form=form, accession_number=str(accession_no)).latest()
    except Exception:
        filing = None
    if filing is None:
        return None
    xbrl = filing.xbrl()
    if xbrl is None:
        return None
    return xbrl.facts.query().with_dimensions().to_dataframe()


def search_alt_concepts(base: pd.DataFrame) -> pd.DataFrame:
    """For every null in the 3 fields, search the filing's FULL fact table for a concept
    we don't already map that matches the field's keyword pattern — a free "named
    something else" detector. One network re-fetch per null filing (not per null field).
    Each row also carries `fund_ever_nonnull` — whether THIS fund has a real value for
    THIS field in any OTHER filing. False across a fund's entire history usually means a
    genuinely unlevered/no-debt fund (not a bug); True-elsewhere-but-null-here is the
    actionable signal (an isolated gap in an otherwise-populated series)."""
    set_identity(EDGAR_IDENTITY)
    configure_http(use_system_certs=True)
    ever_nonnull = {(cik, f): base.loc[base["cik"] == cik, f"{f}_value"].notna().any()
                   for cik in base["cik"].unique() for f in FIELD_PATHS}
    rows = []
    null_mask = base[[f"{f}_value" for f in FIELD_PATHS]].isna().any(axis=1)
    nulls = base[null_mask]
    print(f"  {len(nulls)} filing(s) with >=1 null field to re-scan")
    for n, (_, r) in enumerate(nulls.iterrows(), 1):
        cik, form, rd = r["cik"], r["form_type"], r["reporting_date"]
        print(f"    [{n}/{len(nulls)}] {cik} {form} {rd}", flush=True)
        try:
            facts_df = _facts_df_for(cik, form, r["accession_no"])
        except Exception as ex:
            rows.append({"cik": cik, "form_type": form, "reporting_date": rd, "field": None,
                        "candidate_concept": None, "candidate_value": None,
                        "fund_ever_nonnull": None, "note": f"refetch failed: {ex!r}"})
            continue
        if facts_df is None or facts_df.empty:
            rows.append({"cik": cik, "form_type": form, "reporting_date": rd, "field": None,
                        "candidate_concept": None, "candidate_value": None,
                        "fund_ever_nonnull": None, "note": "filing/xbrl not found on re-fetch"})
            continue
        for field in FIELD_PATHS:
            if pd.notna(r[f"{field}_value"]):
                continue
            everseen = ever_nonnull.get((cik, field), False)
            pattern = ALT_TAG_PATTERNS[field]
            hits = facts_df[facts_df["concept"].astype(str).str.contains(pattern, na=False)]
            if hits.empty:
                rows.append({"cik": cik, "form_type": form, "reporting_date": rd, "field": field,
                            "candidate_concept": None, "candidate_value": None,
                            "fund_ever_nonnull": everseen,
                            "note": "no matching concept anywhere in filing's XBRL"})
                continue
            for concept, grp in hits.groupby("concept"):
                vals = grp["numeric_value"].dropna()
                rows.append({"cik": cik, "form_type": form, "reporting_date": rd, "field": field,
                            "candidate_concept": concept,
                            "candidate_value": float(vals.iloc[0]) if not vals.empty else None,
                            "fund_ever_nonnull": everseen,
                            "note": f"{len(grp)} fact row(s), untried by current concept map"})
        time.sleep(0.2)
    return pd.DataFrame(rows)


def time_series_outliers(base: pd.DataFrame) -> pd.DataFrame:
    """Per fund, per field: flag a quarter whose value jumps >OUTLIER_RATIO vs the adjacent
    reporting period — a candidate unit-scale or wrong-period bug. Pure pandas, no network."""
    rows = []
    for cik, g in base.sort_values("reporting_date").groupby("cik"):
        name = g["fund_name"].iloc[0]
        for field in list(FIELD_PATHS) + ["leverage_ratio"]:
            col = f"{field}_value" if field != "leverage_ratio" else "leverage_ratio_value"
            s = g[col]
            for i in range(1, len(s)):
                prev, cur = s.iloc[i - 1], s.iloc[i]
                if pd.isna(prev) or pd.isna(cur) or prev == 0 or cur == 0:
                    continue
                ratio = abs(cur / prev)
                if ratio > OUTLIER_RATIO or ratio < 1 / OUTLIER_RATIO:
                    rows.append({
                        "cik": cik, "fund_name": name, "field": field,
                        "prior_date": g["reporting_date"].iloc[i - 1], "prior_value": prev,
                        "flagged_date": g["reporting_date"].iloc[i], "flagged_value": cur,
                        "ratio_vs_prior": ratio,
                    })
    return pd.DataFrame(rows).sort_values("ratio_vs_prior", ascending=False) \
        if rows else pd.DataFrame(rows)


def phase_diagnose() -> None:
    if not BASE_CSV.exists():
        sys.exit("Run --inventory first (need debt_leverage_base.csv).")
    base = pd.read_csv(BASE_CSV, dtype={"cik": str, "reporting_date": str})
    print("Searching full XBRL fact tables for alternate tags on every null ...")
    alt = search_alt_concepts(base)
    alt.to_csv(DIAG_TAGS_CSV, index=False, encoding="utf-8")
    print(f"  -> {DIAG_TAGS_CSV} ({len(alt)} row(s))")
    if not alt.empty:
        per_filing = alt.drop_duplicates(subset=["cik", "form_type", "reporting_date", "field"])
        genuine = int((per_filing["fund_ever_nonnull"] == False).sum())  # noqa: E712
        actionable = int((per_filing["fund_ever_nonnull"] == True).sum())  # noqa: E712
        print(f"  of which: {genuine} likely genuine (fund never reports this field anywhere), "
             f"{actionable} ACTIONABLE (fund has a real value elsewhere — isolated gap)")

    print("Scanning per-fund time series for magnitude outliers ...")
    outliers = time_series_outliers(base)
    outliers.to_csv(DIAG_OUTLIERS_CSV, index=False, encoding="utf-8")
    print(f"  -> {DIAG_OUTLIERS_CSV} ({len(outliers)} row(s))")


# ── Phase 2: LLM second opinion (Bedrock) ────────────────────────────────────────

def build_fact_dump(facts_df, reporting_date: str) -> str:
    """Plain-text listing of every XBRL fact (as-filed label, concept, value, period) for
    the primary period — reuses the SAME fact table the pipeline itself parses, so the LLM
    is reading exactly what the pipeline saw, not a separately-scraped copy of the filing."""
    df = facts_df.copy()
    df["_inst"] = df["period_instant"].astype(str).str.slice(0, 10)
    df["_end"] = df["period_end"].astype(str).str.slice(0, 10)
    keep = df[(df["is_dimensioned"] == False) &  # noqa: E712
              ((df["_inst"] == reporting_date) | (df["_end"] == reporting_date))]
    keep = keep[keep["numeric_value"].notna()].drop_duplicates(subset=["concept", "numeric_value"])
    lines = [f"{r.get('label') or r['concept']} | {r['concept']} | {r['numeric_value']:,.0f}"
             for _, r in keep.iterrows()]
    return "\n".join(lines)


def _tool_spec() -> dict:
    props = {f: {"type": "object", "properties": {
        "found": {"type": "boolean"},
        "value": {"type": ["number", "null"]},
        "label_as_reported": {"type": ["string", "null"]},
    }, "required": ["found", "value", "label_as_reported"]} for f in LLM_FIELDS}
    return {
        "toolSpec": {
            "name": "report_bdc_fields",
            "description": "Report the 3 requested BDC financial figures as found in the "
                           "supplied XBRL fact list, in actual dollars (not thousands).",
            "inputSchema": {"json": {"type": "object", "properties": props,
                                     "required": LLM_FIELDS}},
        }
    }


def _bedrock_client():
    import boto3
    from botocore.config import Config
    # Explicit timeouts: a hung/slow-retrying request was blocking a worker thread
    # indefinitely (observed stalling a live run) with boto3's open-ended defaults.
    config = Config(connect_timeout=20, read_timeout=60, retries={"max_attempts": 3,
                                                                  "mode": "standard"})
    return boto3.client("bedrock-runtime", region_name=BEDROCK_REGION, config=config)


def call_llm(client, fact_dump: str, meta: str) -> dict:
    """One converse() call, forced tool-use so the reply is guaranteed structured JSON."""
    prompt = (
        f"Filing: {meta}\n\n"
        "Below is every XBRL fact tagged for this filing's primary reporting period "
        "(label | concept | value). Independently identify total debt (borrowings), "
        "total net assets (stockholders'/members' equity), and interest expense. "
        "If a total isn't a single line, sum the components that make it up. "
        "If a value truly isn't present anywhere in this list, set found=false.\n\n"
        f"{fact_dump}"
    )
    resp = client.converse(
        modelId=MODEL_ID,
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        toolConfig={"tools": [_tool_spec()], "toolChoice": {"tool": {"name": "report_bdc_fields"}}},
        inferenceConfig={"maxTokens": LLM_MAX_TOKENS},
    )
    usage = resp.get("usage", {})
    for block in resp["output"]["message"]["content"]:
        if "toolUse" in block:
            return {"result": block["toolUse"]["input"], "usage": usage}
    return {"result": None, "usage": usage, "error": "no tool_use block in response"}


def phase_llm_estimate(sample_n: int = 10) -> None:
    """No API calls. Builds real fact-dump text for a sample of filings and projects the
    full-corpus cost from its measured size, so the number is traceable, not guessed."""
    if not BASE_CSV.exists():
        sys.exit("Run --inventory first.")
    base = pd.read_csv(BASE_CSV, dtype={"cik": str, "reporting_date": str})
    set_identity(EDGAR_IDENTITY)
    configure_http(use_system_certs=True)
    sample = base.sample(min(sample_n, len(base)), random_state=0)
    char_counts = []
    for _, r in sample.iterrows():
        facts_df = _facts_df_for(r["cik"], r["form_type"], r["accession_no"])
        if facts_df is None:
            continue
        dump = build_fact_dump(facts_df, r["reporting_date"])
        char_counts.append(len(dump))
    if not char_counts:
        sys.exit("Could not build a sample fact dump — check EDGAR connectivity.")
    avg_chars = sum(char_counts) / len(char_counts)
    avg_in_tokens = avg_chars / 4 + 150  # ~4 chars/token + fixed prompt overhead
    total_filings = len(base)
    total_in = avg_in_tokens * total_filings
    total_out = LLM_MAX_TOKENS * 0.5 * total_filings  # most replies well under the cap
    cost_in = total_in / 1_000_000 * PRICE_IN_PER_MTOK
    cost_out = total_out / 1_000_000 * PRICE_OUT_PER_MTOK
    print(f"Sampled {len(char_counts)} filing(s): avg fact-dump ~{avg_chars:.0f} chars "
          f"(~{avg_in_tokens:.0f} input tokens incl. prompt).")
    print(f"Projected for all {total_filings} filings:")
    print(f"  input:  ~{total_in/1e6:.2f}M tokens -> ${cost_in:.2f}")
    print(f"  output: ~{total_out/1e6:.2f}M tokens -> ${cost_out:.2f}")
    print(f"  TOTAL ESTIMATE: ~${cost_in + cost_out:.2f} "
          f"(at ${PRICE_IN_PER_MTOK}/${PRICE_OUT_PER_MTOK} per Mtok in/out, {MODEL_ID})")
    print("Re-run with --llm-run --run to actually spend this.")


def _load_llm_cache() -> pd.DataFrame:
    if LLM_CACHE_CSV.exists():
        return pd.read_csv(LLM_CACHE_CSV, dtype={"cik": str, "reporting_date": str})
    return pd.DataFrame(columns=["cik", "form_type", "reporting_date"] +
                        [f"llm_{f}_{s}" for f in LLM_FIELDS for s in ("value", "found", "label")])


def phase_llm_run(run: bool, max_filings: int | None, only_flagged: bool, workers: int) -> None:
    if not run:
        sys.exit("This spends money. Re-run with --llm-run --run to confirm.")
    if not BASE_CSV.exists():
        sys.exit("Run --inventory first.")
    base = pd.read_csv(BASE_CSV, dtype={"cik": str, "reporting_date": str})
    cache = _load_llm_cache()
    done = set(zip(cache["cik"], cache["form_type"], cache["reporting_date"]))

    targets = base
    if only_flagged:
        if not AUDIT_CSV.exists():
            sys.exit("--only-flagged needs a prior --report run (debt_leverage_audit.csv).")
        audit = pd.read_csv(AUDIT_CSV, dtype={"cik": str, "reporting_date": str})
        flagged_keys = set(zip(audit.loc[audit["category"] != "MATCH", "cik"],
                              audit.loc[audit["category"] != "MATCH", "form_type"],
                              audit.loc[audit["category"] != "MATCH", "reporting_date"]))
        targets = base[base.apply(lambda r: (r["cik"], r["form_type"],
                                             r["reporting_date"]) in flagged_keys, axis=1)]
    targets = targets[~targets.apply(lambda r: (r["cik"], r["form_type"],
                                                r["reporting_date"]) in done, axis=1)]
    if max_filings:
        targets = targets.head(max_filings)
    if targets.empty:
        print("Nothing to check (all filings already cached, or filter matched none).")
        return

    set_identity(EDGAR_IDENTITY)
    configure_http(use_system_certs=True)
    client = _bedrock_client()
    print(f"Checking {len(targets)} filing(s) against {MODEL_ID} via Bedrock ...")

    new_rows = []
    total_in_tok = total_out_tok = 0

    def _one(row):
        cik, form, rd, name = row["cik"], row["form_type"], row["reporting_date"], row["fund_name"]
        facts_df = _facts_df_for(cik, form, row["accession_no"])
        if facts_df is None:
            return {"cik": cik, "form_type": form, "reporting_date": rd, "error": "refetch failed"}
        dump = build_fact_dump(facts_df, rd)
        out = call_llm(client, dump, f"{name} ({cik}) {form} period {rd}")
        row_out = {"cik": cik, "form_type": form, "reporting_date": rd}
        r = out.get("result") or {}
        for f in LLM_FIELDS:
            fr = r.get(f) or {}
            row_out[f"llm_{f}_value"] = fr.get("value")
            row_out[f"llm_{f}_found"] = fr.get("found")
            row_out[f"llm_{f}_label"] = fr.get("label_as_reported")
        row_out["_in_tok"] = out.get("usage", {}).get("inputTokens", 0)
        row_out["_out_tok"] = out.get("usage", {}).get("outputTokens", 0)
        return row_out

    def _flush(rows: list[dict]) -> None:
        """Write cache + everything completed SO FAR — a crash/interrupt loses at most
        one flush interval's worth of already-paid-for API calls, not the whole run."""
        new_df = pd.DataFrame(rows).drop(columns=["_in_tok", "_out_tok"], errors="ignore")
        pd.concat([cache, new_df], ignore_index=True).to_csv(LLM_CACHE_CSV, index=False,
                                                             encoding="utf-8")

    # SEQUENTIAL ON PURPOSE — measured this session: the identical fetch (edgartools'
    # httpx client under `configure_http(use_system_certs=True)`, i.e. the Windows cert
    # store) hangs indefinitely when called from a ThreadPoolExecutor worker thread, but
    # completes reliably (just slowly, ~30s/filing today vs ~1-1.5s the prior session) when
    # called from the main thread. `workers` is accepted for interface stability but unused.
    if workers != 1:
        print(f"  (ignoring --workers {workers}: sequential main-thread execution only — "
             f"see module comment, threaded edgar fetches hang on this machine)")
    for i, (_, row) in enumerate(targets.iterrows(), 1):
        try:
            r = _one(row)
        except Exception as ex2:
            r = {"cik": row["cik"], "form_type": row["form_type"],
                "reporting_date": row["reporting_date"], "error": repr(ex2)}
        new_rows.append(r)
        total_in_tok += r.get("_in_tok", 0) or 0
        total_out_tok += r.get("_out_tok", 0) or 0
        if i % 10 == 0 or i == len(targets):
            print(f"  {i}/{len(targets)} checked", flush=True)
            _flush(new_rows)

    cost = (total_in_tok / 1e6 * PRICE_IN_PER_MTOK) + (total_out_tok / 1e6 * PRICE_OUT_PER_MTOK)
    print(f"Done. {len(new_rows)} new result(s) -> {LLM_CACHE_CSV}")
    print(f"Actual spend this run: ~${cost:.2f} "
          f"({total_in_tok:,} in / {total_out_tok:,} out tokens)")


# ── Phase 3/4: diff, classify, report ─────────────────────────────────────────────

def classify_row(pipe_val, llm_val, llm_found) -> str:
    if pd.isna(pipe_val) and (llm_found is False or pd.isna(llm_val)):
        return "AGREE_NULL"
    if pd.isna(pipe_val) and llm_found and pd.notna(llm_val):
        return "MISSING"  # pipeline null, LLM found a value -> concept-map gap
    if pd.notna(pipe_val) and (llm_found is False or pd.isna(llm_val)):
        return "LLM_NOT_FOUND"  # pipeline has a value the LLM couldn't confirm - needs a look
    if pd.isna(pipe_val) or pd.isna(llm_val) or llm_val == 0:
        return "REVIEW"
    ratio = pipe_val / llm_val
    for scale in (1000.0, 100.0, 10.0):
        if abs(ratio - scale) / scale < 0.05 or abs(ratio - 1 / scale) * scale < 0.05:
            return "UNIT"
    if abs(ratio - 1.0) < 0.01:
        return "MATCH"
    return "WRONG"


def phase_report() -> None:
    if not BASE_CSV.exists() or not LLM_CACHE_CSV.exists():
        sys.exit("Need --inventory and at least one --llm-run pass first.")
    base = pd.read_csv(BASE_CSV, dtype={"cik": str, "reporting_date": str})
    llm = pd.read_csv(LLM_CACHE_CSV, dtype={"cik": str, "reporting_date": str})
    merged = base.merge(llm, on=["cik", "form_type", "reporting_date"], how="left")

    rows = []
    for _, r in merged.iterrows():
        for f in LLM_FIELDS:
            cat = classify_row(r.get(f"{f}_value"), r.get(f"llm_{f}_value"), r.get(f"llm_{f}_found"))
            rows.append({
                "cik": r["cik"], "fund_name": r["fund_name"], "form_type": r["form_type"],
                "reporting_date": r["reporting_date"], "field": f, "category": cat,
                "pipeline_value": r.get(f"{f}_value"), "llm_value": r.get(f"llm_{f}_value"),
                "llm_label": r.get(f"llm_{f}_label"),
            })
    audit = pd.DataFrame(rows)
    audit.to_csv(AUDIT_CSV, index=False, encoding="utf-8")
    print(f"-> {AUDIT_CSV} ({len(audit)} field-checks)")
    print(audit["category"].value_counts().to_string())


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inventory", action="store_true", help="Phase 0: flatten + gap-check")
    ap.add_argument("--diagnose", action="store_true", help="Phase 1: free alt-tag + outlier scan")
    ap.add_argument("--llm-estimate", action="store_true", help="Phase 2 cost preview, no spend")
    ap.add_argument("--llm-run", action="store_true", help="Phase 2: actual Bedrock check")
    ap.add_argument("--run", action="store_true", help="confirm real spend for --llm-run")
    ap.add_argument("--max-filings", type=int, default=None)
    ap.add_argument("--only-flagged", action="store_true",
                    help="with --llm-run: only re-check filings --report flagged non-MATCH")
    ap.add_argument("--workers", type=int, default=1,
                    help="unused — kept for interface stability, execution is sequential "
                         "(see phase_llm_run's module comment)")
    ap.add_argument("--report", action="store_true", help="Phase 3/4: diff + classify + write audit")
    args = ap.parse_args()

    if args.inventory:
        phase_inventory()
    elif args.diagnose:
        phase_diagnose()
    elif args.llm_estimate:
        phase_llm_estimate()
    elif args.llm_run:
        phase_llm_run(run=args.run, max_filings=args.max_filings,
                     only_flagged=args.only_flagged, workers=args.workers)
    elif args.report:
        phase_report()
    else:
        ap.print_help()
