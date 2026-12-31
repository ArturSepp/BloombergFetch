# Changelog

All notable changes to bbg-fetch are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [3.3.1] - 2026-12-31

When a request contains only bulk fields, `bdp` now keeps the security row
and returns `NaN` for each bulk field. Previously, the row disappeared.
The warning still directs callers to `bds` for the bulk data.

## [3.3.0] - 2026-12-31

`fetch_fields_timeseries_per_ticker`, `fetch_vol_timeseries`, `fetch_vol_surface`,
`fetch_div_yields` and `fetch_active_futures` now propagate request and connection
errors that previously led to `None`, empty results or unrelated exceptions.
Timeouts also propagate except in `fetch_active_futures`, which retries them up to
`max_attempts` per contract. `recover_option_forward` raises `ValueError` for a
strike repeated in one leg (previously `TypeError`). `fetch_tickers_from_isins`
raises `ValueError` for unresolved ISINs (previously `AttributeError`).
`run(expiry=None)` raises before any request. If `blpapi` is missing,
`import bbg_fetch` raises an error with the install command. Field errors and
bulk fields passed to `bdp` are logged at WARNING. The eight acquisition
examples introduced in 3.2.3 have left the public examples directory.

### Added

- `diagnose_terminal` and `python -m bbg_fetch` check one scalar request and
  report versions, status and schema without printing the returned value.
- `fetch_option_chain_snapshot` combines chain retrieval and parity recovery
  for a specified underlying, expiry and option ticker suffix.

### Changed

- The README and examples now use `fetch_option_chain_snapshot` and explain
  `diagnose_terminal`. The README links to the research scripts that use Bloomberg inputs.
- The guides explain when to use `bdp`, `bdh`, `bds` and the high-level
  fetchers, their defaults and missing-data behaviour, and `python -m bbg_fetch`.
- Documented public parameters and return types, including request overrides,
  dates, adjustment flags and errors for `bdp`, `bdh` and `bds`.
- `run` delegates to `fetch_option_chain_snapshot` with its existing defaults.
  `run(expiry=None)` now raises `ValueError` before making a request.
- `bbg_fetch.__all__` declares 40 public names. The checkout diagnostic uses
  `diagnose_terminal` with the defaults. Use the module command to select other inputs.
- `fetch_fields_timeseries_per_ticker` propagates exceptions from `bdh` through
  `fetch_vol_timeseries`, `fetch_vol_surface`, `fetch_div_yields` and
  `fetch_active_futures`. Only `fetch_active_futures` retries timeouts and empty results.
- `bdp`, `bdh` and `bds` log field errors at WARNING. For bulk fields, `bdp`
  logs a warning directing callers to `bds`.

### Fixed

- `import bbg_fetch` includes the Bloomberg installation command when `blpapi` is missing.
- `recover_option_forward` raises `ValueError` listing repeated strikes by leg.
- `fetch_tickers_from_isins` raises `ValueError` listing all unresolved ISINs.
- Require Docutils 0.23.1 or later to address CVE-2026-144963 and CVE-2026-144966.
  Documentation builds use Python 3.13. Runtime Python support is unchanged.

### Removed

- Moved `fetch_hyg_inputs.py`, `fetch_tlt_inputs.py`, `fetch_tlt_economic_inputs.py`,
  `fetch_regional_chains.py`, `fetch_regional_conventions.py`, `fetch_regional_coverage.py`,
  `fetch_sx5e_monthly.py` and `fetch_sx5e_historical_pilot.py` from `examples/` to an
  untracked project workspace.

## [3.2.3] - 2026-12-14

### Added

- Added eight source-checkout examples for fetching HYG and TLT inputs,
  regional option chains and conventions, and historical SX5E data.

### Changed

- Expanded the Bloomberg Python setup guide, request examples and troubleshooting tips.

### Fixed

- `bdp`, `bdh` and `bds` now raise `RuntimeError` for Bloomberg request-level
  errors such as daily capacity exhaustion, preserving partial-message evidence
  instead of returning misleading empty or incomplete market-data tables.

## [3.2.2] - 2026-10-22

### Added

- Documented a reproducible released quickstart with explicit Bloomberg SDK prerequisites,
  pinned source, synthetic inputs, and a clear boundary between offline checks and live access.
- Added bounded contributor starter tasks and verification guidance.

### Changed

- Preserved separate canonical URLs for stable and development documentation and included
  the built package version in the documentation site title.
- Revised README navigation and setup guidance; made the core-data example default to
  last prices rather than a volatility surface.
- Updated Ruff and GitHub Actions, keeping the package and shared-check Ruff pins aligned.

### Fixed

- Corrected the Bloomberg SDK index URL and replaced an unpublished contributor-guide link.
- Updated the locked certifi dependency to 2026.10.19 to resolve PYSEC-2026-4320 in optional
  dependency audits. Runtime dependency declarations and public API behavior are unchanged.

## [3.2.1] - 2026-10-07

### Fixed

- Titled documentation pages other than the homepage `<page title> - bbg-fetch`
  instead of ending every title with the full site title, which search results cut off.

- Made documentation pages built for the `stable` version name their `latest` address as
  canonical, so search engines no longer see each page twice. Numbered versions keep their own
  address. No signature or computed value changes.

## [3.2.0] - 2026-09-08

### Added

- Added explicit stack dependency and optional-import boundary checks, including
  isolated maintainer adapters, plus a fresh Python 3.10 lowest-direct dependency CI lane.

- Added tag-driven PyPI Trusted Publishing with release-identity and distribution
  validation; creating a GitHub Release remains optional.

### Changed

- Migrated licence metadata to the PEP 639 SPDX expression and declared `LICENSE.txt` as the
  packaged licence file.

- Aligned package summaries, software citations, README navigation, and documentation
  landing pages with the canonical package identity and Read the Docs documentation.

- Replaced the legacy GitHub Pages documentation build with redirects to Read the Docs
  and consolidated README release history in this changelog.

### Removed

- Retired the development-only `dev` extra. Repository tests and lint now use the PEP 735
  `test` and `lint` dependency groups; the user-facing `docs` extra is unchanged.

## [3.1.0] - 2026-08-22

### Changed
- Separated live automated pytest from component development diagnostics: the adjusted-price
  assertions remain under `src/bbg_fetch/tests/*_test.py`, while interactive core and
  adjusted-price diagnostics now live in source-only `run_local/*_run.py` modules.
- Standardized development runners and repository examples on `Locals` and
  `run_local(local=...)`; pytest modules no longer contain executable main guards.
- Excluded the implicit-namespace `run_local` folder from wheels and source distributions; it
  intentionally contains no `__init__.py`.

## [3.0.0] - 2026-08-16

### Changed
- **Breaking:** Dropped Python 3.9 support. The package now requires Python 3.10 or newer and
  declares the supported live environment as Windows with a local Bloomberg Desktop API session.
- Migrated the import package from the repository root to `src/bbg_fetch/` while preserving the
  `bbg_fetch` import name and public API. CI now builds and installs the wheel before running the
  terminal-free suite, so repository-root import shadowing cannot hide packaging defects.
- Established `examples/` at repository root as the authoritative example surface, with a
  deterministic terminal-free installation check and clearly labelled live Bloomberg scripts.
- Aligned the package description, README opening, Python/platform support, and citation metadata
  on the request/response Desktop API identity. Installation guidance now points to
  Bloomberg's current API Library instead of pinning a stale wheel-version range.
- Added a Sphinx documentation foundation with installation, first-success, API, and
  troubleshooting pages, warning/link checks in CI, a GitHub Pages deployment workflow, and a
  persistent Search Console verification tag. Repository metadata and the README now link to the
  deployed canonical documentation root.
- Published task-oriented installation, request-contract, and research-workflow guides plus a
  dated, primary-source comparison of `bbg-fetch`, direct `blpapi`, `xbbg`, and `blp`.
- Unified first success around two authoritative root scripts: a deterministic installation/API
  check that CI runs against the built wheel outside the checkout, and a redacted one-request
  local Terminal diagnostic that prints status, dimensions, and schema rather than returned data.

### Fixed
- Every `axis=1` `pd.concat` in `bbg_fetch` states `sort=` explicitly, all three `sort=True`.
  Each series here arrives from its own Bloomberg request with its own history, so these are
  unions of differing DatetimeIndexes: pandas 2.2 sorted them whatever the argument said,
  pandas 3.0 honours an explicit `sort=False`, and pandas 4 drops the implicit sort as well. An
  unsorted price panel leaving this leaf reaches every package downstream, where it either
  raises deep inside a pandas resample or forward-fills a later price onto an earlier date and
  raises nothing. `fetch_vol_timeseries_per_ticker` (`core.py:522`), the rate join in
  `core.py:549` and the frame assembly in `_blp_api.py:342` are the three sites; the third was
  already followed by `sort_index()`.

### Added
- `tests/test_concat_sort_convention.py`: an `axis=1` `pd.concat` in `bbg_fetch` without an
  explicit `sort=` fails the suite. The check reads the source with `ast` and imports nothing,
  so it runs without a Bloomberg terminal.

## [2.3.0] - 2026-07-24

### Added
- `fetch_vol_surface()` returns the implied-vol surface for one date as a DataFrame indexed by
  tenor with moneyness columns (the OVDV moneyness grid), reshaping the same
  `{tenor}_IMPVOL_{mny}%MNY_DF` fields `fetch_vol_timeseries` uses. Each cell is the last quote
  on or before `value_date`. The default covers the five standard BVOL tenors
  (`30d, 60d, 3m, 6m, 12m`) at nine moneyness points; pass further tenor dicts to widen it.

## [2.2.0] - 2026-07-24

### Added
- New module `bbg_fetch.option_chain` (re-exported from the package top level) for option
  chain retrieval and put-call parity recovery.
- `fetch_option_chain()` returns a listed option chain for an underlying, one row per
  option indexed by ticker over the `OPTION_CHAIN_FIELDS` set. Strikes are selected
  either by `num_strikes_per_side` (a window around the ATM strike) or by an explicit
  `strike_grid` (the listed strike nearest each target value is kept); selection happens
  before the per-option `bdp`, bounding the hit count. `num_strikes_per_side=None` with
  no `strike_grid` fetches the full chain. `expiry` is validated as a `YYYYMMDD` date,
  so a malformed value raises instead of silently resolving to a different expiry.
- `recover_option_forward()` recovers the implied forward and rate from put-call parity
  (`C(K) - P(K) = exp(-r T)(F - K)`), returning `forward`, `rate`, `r2`,
  `num_strikes_used`. The forward is well determined; the rate is only indicative at
  short maturity (a 1e-3 error in the parity slope moves it by order 1%), so prefer a
  money-market curve for the rate when precision matters.
- `run()` fetches a chain and recovers the forward and rate in one call, inferring spot
  and the year fraction from the chain (`opt_undl_px`, `opt_expire_dt`), and returns an
  `OptionChainResult` snapshot.
- `OptionPriceSource` enum (`MID`, `LAST`), the `OptionChainResult` dataclass with
  `to_csv(path)` / `OptionChainResult.read_csv(path)` for a dependency-free single-file
  round trip (scalars as a commented header, the chain below), and the
  `OPTION_CHAIN_FIELDS` default field set.

## [2.0.3] - 2026-07-17

### Changed
- `fetch_div_yields()` now returns a 3-tuple `(divs, divs_1y, divs_yield)`;
  previously `(divs, divs_1y)`. Callers unpacking two values must update. The
  new `divs_yield` is the trailing-twelve-month dividend divided by the
  dividend-UNADJUSTED price (`PX_LAST` fetched with cash adjustment off), so the
  denominator is the actual traded price that drops on each ex-date, not a
  total-return price — dividing by a cash-adjusted price would understate the
  yield. Returned as a decimal (`0.03 == 3%`) on the daily price grid, columns
  matching `divs`.

## [2.0.2] - 2026-05-02

Tags the same commit as 2.0.1.

### Added
- CI test workflow and docstrings across `core`.

### Changed
- README rewritten for the direct-`blpapi` interface.

## [2.0.1] - 2026-05-02

### Added
- Extended fetching of volatility data.

## [2.0.0] - 2026-03-25

### Changed
- Removed the `xbbg` dependency in favour of a direct `blpapi` interface.

---

Versions prior to 2.0.0 predate this changelog. Run `git log --tags --oneline`
for earlier history.
