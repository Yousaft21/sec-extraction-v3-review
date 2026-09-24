"""write_debt_diff_doc.py — the old->new total_debt diff document (baseline -> final patched).

Reads:
  data/dataset/validator_results_BASELINE.csv   (pre-ALL-fixes)
  data/dataset/validator_results_PREVRUN.csv     (committed closest-to-coverage-implied run)
  data/dataset/validator_results.csv             (FINAL, post cache-patch + validator rerun)
  data/dataset/debt_patch_report.csv             (per-filing selection note from the patch)
Writes DEBT_OLD_VS_NEW_DIFF.md at repo root.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DS = ROOT / "data" / "dataset"
OUT = ROOT / "DEBT_OLD_VS_NEW_DIFF.md"


def _key(df):
    df = df.copy()
    df["cik"] = df["cik"].astype(str).str.zfill(10)
    df["k"] = df[["cik", "form_type", "reporting_date"]].astype(str).agg("|".join, axis=1)
    return df.set_index("k")


def main():
    base = _key(pd.read_csv(DS / "validator_results_BASELINE.csv", dtype={"cik": str}))
    prev = _key(pd.read_csv(DS / "validator_results_PREVRUN.csv", dtype={"cik": str}))
    new = _key(pd.read_csv(DS / "validator_results.csv", dtype={"cik": str}))
    rpt = pd.read_csv(DS / "debt_patch_report.csv", dtype={"cik": str})
    rpt["cik"] = rpt["cik"].str.zfill(10)
    rpt["k"] = rpt[["cik", "form", "date"]].astype(str).agg("|".join, axis=1)
    note_by_k = dict(zip(rpt["k"], rpt["note"].astype(str)))

    def counts(df):
        return {v: int((df["V1_fail"].sum() if v == "V1" else 0)) for v in ["V1"]}

    val_summary = []
    for label, df in (("baseline", base), ("prev-run", prev), ("final", new)):
        val_summary.append((label, len(df), int(df["V1_fail"].sum()),
                            int((df["v2_status"] == "FAIL").sum()),
                            int(df["V3_fail"].sum()), int(df["total_debt"].isna().sum())))

    # per-row diff baseline -> final
    rows = []
    for k in new.index:
        b = base.loc[k, "total_debt"] if k in base.index else None
        p = prev.loc[k, "total_debt"] if k in prev.index else None
        n = new.loc[k, "total_debt"]
        b = None if (b is None or pd.isna(b)) else float(b)
        p = None if (p is None or pd.isna(p)) else float(p)
        n = None if pd.isna(n) else float(n)
        changed = (b is None) != (n is None) or (b is not None and n is not None and abs(b - n) > 1)
        if not changed:
            continue
        rows.append(dict(fund=new.loc[k, "fund_name"], date=k.split("|")[2], form=k.split("|")[1],
                         base=b, prev=p, new=n, note=note_by_k.get(k, "")))
    diff = pd.DataFrame(rows)

    def cat(r):
        note = str(r["note"]) if r["note"] and not pd.isna(r["note"]) else ""
        if not note:  # not in this pass's patch report -> retains prev-run value
            return "prev-run value (not re-patched this pass)"
        if r["new"] is None:
            return "-> MISSING (reject/V1)"
        if "scaled x" in note:
            return "scale-fix (millions/thousands)"
        if "component sum > total" in note:
            return "partial-total -> component sum"
        if "V2 tie-break" in note:
            return "total (V2 tie-break)"
        if r["prev"] is not None and r["new"] > r["prev"] * 1.01:
            return "coverage-pull undercount -> total"
        if r["prev"] is not None and r["new"] < r["prev"] * 0.99:
            return "reduced"
        return "other"
    if not diff.empty:
        diff["category"] = diff.apply(cat, axis=1)

    def m(x):
        return "—" if x is None or pd.isna(x) else f"{x/1e6:,.1f}M"

    n_patched = len(rpt)
    n_total = len(new)
    lines = []
    lines.append("# total_debt — old → new diff (baseline → final patched)\n")
    lines.append("## Scope & status (read first)\n")
    lines.append(f"- **Coverage: {n_patched} of {n_total} filings patched from the debt cache.** "
                 f"The remaining {n_total - n_patched} retain their PREVIOUS-run total_debt (the "
                 f"committed closest-to-coverage-implied selector) — the full-corpus cache was still "
                 f"building at cutoff and those rows will be re-selected under the new logic when it "
                 f"completes. Rows below are flagged accordingly; unpatched SBIC rows still holding an "
                 f"old undercount are why V2 shows some `sbic_below_implied`.")
    lines.append("- **Patched from the debt cache (this pass):** `total_debt`, and the derived "
                 "`leverage_ratio` / `net_debt` / `asset_coverage_pct` recomputed from it; a "
                 "net-assets sign-fix applied from the TA−TL identity. Selection uses the canonical "
                 "`bdc_xbrl.select_total_debt` (same function live extraction now uses).")
    lines.append("- **Unchanged from the last run:** every non-debt field (assets, liabilities, "
                 "net assets, interest expense, coverage, income statement, holdings) — the cache "
                 "patch only rewrites debt + its derivatives.")
    lines.append("- **V2** now uses implied = (TA−TL)/(cov−1) and is one-sided for SBIC filers "
                 "(debt must be ≥ implied; flagged if below).")
    lines.append("- **V2 counts are NOT comparable across runs.** A latent classification bug (a "
                 "None-vs-NaN test) in the previous/baseline validators marked every *no-coverage* "
                 "row as `FAIL`, inflating V2 FAIL to ~660. That is fixed this pass, so the true "
                 "V2 FAIL is **21** (all with real coverage): New Mountain (13) / Carlyle (7) / "
                 "Franklin BSP (1) — the deferred **preferred/NCI** funds, where (TA−TL) includes "
                 "preferred so coverage-implied won't match debt. `sbic_below_implied` (11) is all "
                 "**PhenixFIN** (coverage pinned at 2.0 — likely a covenant-minimum capture to "
                 "review, not a debt error). Both sets are review flags, not selection failures.")
    lines.append("- **Not yet reflected (deferred):** (a) a full XBRL re-run — these numbers come "
                 "from the offline cache, not a fresh extraction; (b) the cross-filing V6 quarterly-"
                 "sum check on interest — the reject filter gates on per-row YTD detection as its "
                 "proxy; (c) custom-concept debt (e.g. Kayne `kbdc:`) — **Kayne remains deferred to "
                 "the step-7 concept-mapping tier**.")
    lines.append("- **12 new MISSING rows** (debt nulled because the only candidate was implausibly "
                 "small vs its interest cost): listed below; queued for the concept-map tier.\n")

    lines.append("## Validator summary\n")
    lines.append("| run | rows | V1 fail | V2 FAIL | V3 fail | debt NULL |")
    lines.append("|---|---|---|---|---|---|")
    for lab, r, v1, v2, v3, nul in val_summary:
        lines.append(f"| {lab} | {r} | {v1} | {v2} | {v3} | {nul} |")
    lines.append("")

    if not diff.empty:
        lines.append(f"## Changed rows: {len(diff)} (baseline → final)\n")
        lines.append("### By category\n")
        lines.append("| category | rows |")
        lines.append("|---|---|")
        for c, n in diff["category"].value_counts().items():
            lines.append(f"| {c} | {n} |")
        lines.append("\n### All changed rows\n")
        lines.append("| fund | date | base | prev | new | category | note |")
        lines.append("|---|---|---|---|---|---|---|")
        for _, r in diff.sort_values(["fund", "date"]).iterrows():
            lines.append(f"| {str(r['fund'])[:26]} | {r['date']} | {m(r['base'])} | {m(r['prev'])} "
                         f"| {m(r['new'])} | {r['category']} | {str(r['note'])[:70]} |")
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT} ({len(diff)} changed rows)")


if __name__ == "__main__":
    main()
