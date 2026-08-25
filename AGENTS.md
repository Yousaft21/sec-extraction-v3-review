# AGENTS.md

Pipeline that extracts structured financial data from SEC EDGAR filings for semiliquid funds,
plus a research layer of cross-fund analyses. Plain Python scripts — **not an installable
package** (`package = false` in [pyproject.toml](pyproject.toml)).

## Read these first

| Question | Source of truth |
|---|---|
| What runs, in what order, and why | [README.md](README.md) — three workflows: XBRL extraction, fund universe/download, research layer |
| Current state, what's next, blockers | [PROJECT_STATUS.md](PROJECT_STATUS.md) — read only the `⏩ RESUME HERE` block at top; the rest is a session log |
| Which fields we extract, units, validation rules C1–C11 | [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md) |
| N-CSR LLM extraction architecture + milestones | [docs/NCSR_LLM_PLAN.md](docs/NCSR_LLM_PLAN.md) |
| Holdings matcher / mark comparison methodology | [docs/HOLDINGS_COMPARISON_PLAN.md](docs/HOLDINGS_COMPARISON_PLAN.md) |
| Other analyses | [docs/MARKING_BIAS_PLAN.md](docs/MARKING_BIAS_PLAN.md), [docs/PORTFOLIO_OVERLAP_PLAN.md](docs/PORTFOLIO_OVERLAP_PLAN.md), [docs/CREDIT_MIGRATION_PLAN.md](docs/CREDIT_MIGRATION_PLAN.md), [docs/XBRL_EXPANSION_PLAN.md](docs/XBRL_EXPANSION_PLAN.md) |

Do not duplicate those docs here. When you add a field, update
[docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md) in the same change.

## Running things

Everything runs through `uv` from the repo root:

```bash
uv run python src/extraction/run_extraction.py --max-funds 2 --max-filings 2   # quick smoke test
```

- There is **no test suite and no linter config**. Verification = run the script on a small
  slice (`--max-funds` / `--max-filings` / `--dry-run`) and check the printed summary.
- Full runs are network-bound and long (~70 min); never kick one off unprompted.
- On OneDrive/cloud-synced checkouts, installs need `uv pip install ... --link-mode=copy`.
- The BDC quarterly refresh is a **9-step ordered runbook** — see `PROJECT_STATUS.md`
  (`🔁 BDC quarterly refresh runbook`). Steps read files written by earlier steps.

## Pitfalls that will silently corrupt results

- **Re-running the extractor after changing it is a no-op** — `run_extraction.py` skips
  filings whose JSON already exists. Clear `data/extracted/`, `data/holdings/`, and
  `data/review_queue/index.txt` first. If you changed only a *validation rule*, use
  `--revalidate` instead (in-place, no network).
- **CIKs are 10-digit zero-padded strings.** Always
  `pd.read_csv(..., dtype={"cik": str})`, then `.fillna("").str.strip().str.zfill(10)`.
  CIK is the canonical join key; `fund_name` is display-only.
- **Never open `data/fund_universe.csv` in Excel and save it** — it rewrites ISO
  `YYYY-MM-DD` dates into `M/D/YYYY`.
- **`holdings_compare.py --from-cache` reuses cached CSVs.** Valid only if the holdings
  parser is unchanged; otherwise re-run `--build`.
- `PermissionError` writing a workbook is usually OneDrive sync, not an Excel lock — retry
  once; check for `~$` files in `data/dataset/` for a real lock.
- `data/extracted/`, `data/holdings/`, `data/review_queue/`, `data/dataset/`, and
  `data/download_state.csv` are gitignored, regenerable output. Don't commit them.

## Code conventions

Match the existing style in `src/` — these are consistent throughout:

- **Module docstring on every script**: what it reads/writes, why it exists, and the
  `uv run python …` command to run it. Section separators use `# ── Name ──…` comment rules.
- **Paths**: `PROJECT_ROOT = Path(__file__).resolve().parents[2]`, then all paths derived
  from it as module-level constants at the top of the file. `filings/` lives *outside* the
  repo at `PROJECT_ROOT.parent / "filings"`.
- **Entry point**: a `run()`/`main()` function plus an `if __name__ == "__main__":` block
  using `argparse`. Every script is independently runnable.
- **Output is `print()`** — no `logging`. Runs end with a printed counter summary.
- **File I/O always names the encoding**: `encoding="utf-8"`, and `newline=""` for
  `csv.writer`. `mkdir(parents=True, exist_ok=True)` before every write.
- **EDGAR setup, always both lines, in this order**:
  ```python
  set_identity(EDGAR_IDENTITY)
  configure_http(use_system_certs=True)   # corporate SSL inspection; harmless elsewhere
  ```
  Don't remove `configure_http` — without it EDGAR fails with `CERTIFICATE_VERIFY_FAILED`
  on corporate networks. For `httpx`/Anthropic the equivalent is
  `truststore.inject_into_ssl()`, which **must run before** `import anthropic`.
- **EDGAR calls**: pause `time.sleep(0.3)` between requests; retry up to 3 times with
  backoff, but only when the exception text looks transient (timeout/connect/etc.).
  `company.get_filings(form=..., amendments=False)` — `amendments=False` is load-bearing.
- **Schema** ([src/schema/models.py](src/schema/models.py)): every numeric field is a `Fact`
  (value + `source` enum + confidence + `raw_text`), declared as
  `Field(default_factory=Fact)`. Pydantic v2 API (`model_dump_json`, `model_validate`).
- **Validation** ([src/validation/rules.py](src/validation/rules.py)): rules are coded
  `C1`, `C1b`, … with tier `identity` | `reasonableness` | `temporal` and status
  `pass` | `fail` | `skipped`. Missing inputs → `skipped`, never `fail`. Reasonableness
  rules are **flag-and-keep**: they never discard an extraction. Compare with the `_tol()`
  helper, never `==`.
- Helpers are occasionally duplicated across independent entry points (e.g. `safe()` in
  both downloader scripts) — there is no shared `utils` module, and that's deliberate.

## Dependencies

[pyproject.toml](pyproject.toml) pins exact versions (`==`) because the pipeline was
hand-validated against them — notably `edgartools==5.35.1`. Upgrading is a deliberate,
re-verified act, not a drive-by change.

## Verifying analytical work

Personal verification skills are installed at `~/.claude/skills/` (from
[bpmoriarty/claude-code-skills](https://github.com/bpmoriarty/claude-code-skills)) and load
on demand. Reach for them before a result is circulated or called done:

- `preflight` — quick go/no-go before committing or sharing.
- `verification-suite` — full ordered audit; front door to the four below.
- `data-integrity-verification` — point-in-time correctness, survivorship bias, coverage
  gaps (the non-Dec-FYE and deregistered-BDC problems live here).
- `pipeline-verification` — clean-rebuild, determinism, seam reconciliation across the
  extract → transform → analyze chain.
- `statistical-verification` — for `marking_bias.py` and anything with regressions,
  bootstraps, CIs, or FDR.
- `claims-evidence-reconciliation` — checks a writeup against its evidence; pairs with the
  MEASURED vs ASSUMED discipline below.

## When you finish a work session

Update the `⏩ RESUME HERE` block at the top of [PROJECT_STATUS.md](PROJECT_STATUS.md) and
append to the session log. Mark claims **MEASURED** (backed by a run or probe) vs
**ASSUMED**/**HYPOTHESIS**; supersede stale claims in place rather than deleting them.
