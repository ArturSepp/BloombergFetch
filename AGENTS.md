## Python environment (mandatory)

- On this Windows workspace, always use **uv-managed Python 3.12** to create or repair
  environments, including build and test environments. Never use a Codex runtime, system
  Python, the `py` launcher or a bare `python` command as the base interpreter.
- In PowerShell set
  `$base = Join-Path $env:APPDATA 'uv\python\cpython-3.12-windows-x86_64-none\python.exe'`.
  If missing, run `uv python install 3.12` and recheck. If uv is off PATH, use
  `C:\Python\ArturSepp312\Scripts\uv.exe`. Stop if the managed runtime is unavailable.
- Keep environments under `C:\Python`. Never create, use or install into an environment in
  OneDrive. Report any existing OneDrive environment for removal.
- If the environment is missing, run `& $base -m venv C:\Python\BloombergFetch312` before
  invoking any setup helper that requires the environment to exist.
- For repairs, back up `pyvenv.cfg` and the launchers. Preserve installed packages. For a
  standard Python 3.12 venv run `& $base -m venv --upgrade --without-pip C:\Python\BloombergFetch312`.
  For a uv-created 3.12 environment (`uv =` in `pyvenv.cfg`), update only `home` to the
  directory returned by `Split-Path -Parent $base`. Preserve uv's launchers and settings.
- After creation or repair, run the environment's `Scripts\python.exe` with
  `-I -B -c "import encodings, sys; print(sys.version, sys.prefix, sys.base_prefix)"`.
  Verify Python 3.12, the intended environment and the managed base directory before proceeding.
- Use `C:\Python\BloombergFetch312\Scripts\python.exe` for Python, tests, lint and package installation.
  Before any uv project command, set `$env:UV_PROJECT_ENVIRONMENT = 'C:\Python\BloombergFetch312'`
  in the same shell. Never let uv create a checkout-local `.venv`. For `uv pip`, pass
  `--python C:\Python\BloombergFetch312\Scripts\python.exe`.
- Run standard portfolio tasks through
  `& "$env:USERPROFILE\OneDrive\analytics\my_github\ArturSepp\scripts\repo_governance\Invoke-Repo.ps1" -Task verify`.
  Use `-Task check` or `-Task test` for a narrower run. The launcher selects this repository's
  external interpreter and routes generated state to C:.

<!-- BEGIN PRIVATE CI -->
## Local verification and private CI

- Run focused checks locally while editing. Before an authorised push, run the repository's
  local verification (use `Invoke-Repo.ps1 -Task verify` where registered). Batch related,
  verified commits into one push per milestone. Keep unrelated changes separate.
- The $12 monthly GitHub Free compute allowance is shared across each billing owner's
  private repositories. Keep paid usage at $0 with the spending limit enabled.
  Keep standard public CI intact. It does not consume this allowance.
- Before triggering private CI, check the owner's remaining allowance against the estimated
  cost of all jobs, using recent runtimes and accounting for runs in flight.
  Reserve room for required checks. Defer optional runs if usage is unknown. When the
  remaining allowance cannot cover a run, continue locally and report CI as pending
  until the allowance resets.
- Check the exact commit for queued, running or successful checks before dispatching.
  Avoid duplicate runs and empty trigger commits. Diagnose failures locally and retry
  only affected jobs when possible. Retry a billing failure only after the block clears.
- Preserve required PR, packaging and release checks. Report local results separately
  from hosted CI. Never bypass checks, enable paid usage or change repository visibility
  to work around a limit.
<!-- END PRIVATE CI -->

<!-- BEGIN ENVIRONMENT REUSE -->
## Environment reuse and cleanup on Windows

- Reuse `C:\Python\BloombergFetch312` across branches, worktrees, tests, examples,
  documentation and retries. Check `sys.prefix` and the imported source path. Never
  repoint a shared editable install to another checkout. Use a fresh process or output
  directory for repeat runs. Do not create persistent environments per stage or task.
- Preserve explicitly required paper, production, candidate and rollback environments.
  Historical run instructions do not authorise recreating them. Never replace a missing
  production environment with a different version. Follow its qualification procedure.
- For a required clean install, use approved inputs locally or in an existing CI job.
  Locally use at most one temporary `C:\Python\BloombergFetchCheck312`. Run independent profiles
  sequentially from empty installs. Keep all existing test and isolation requirements.
  Never nest environments or accumulate package copies inside an existing environment.
- If the temporary path is occupied, report it and stop that check. Never choose another
  name or clear a pre-existing path. Set `UV_PROJECT_ENVIRONMENT` to the exact target
  and use its explicit interpreter. Save versions, artifact hashes and results before cleanup.
- In `finally` restore prior settings and remove only the temporary installation created by
  this run, including on failure. First verify ownership, the resolved absolute path, absence
  of links or junctions that could redirect deletion, and that no process is using it.
  Preserve shared caches. Removing any pre-existing environment needs explicit approval.
- Compare `C:\Python` before and after installation or release work. Report any residue.
  A completed check leaves no new temporary environment, package tree or build directory.
<!-- END ENVIRONMENT REUSE -->

<!-- BEGIN LOCAL RUNNERS -->
## Local Python runners (mandatory)

- Every local runner, including research scripts, backtests, diagnostics, examples and
  paper replication scripts, must define `class Locals(Enum)` and `run_local(local: Locals)`.
  This applies in every directory, even for a single case. Keep any additional parameters.
- The `if __name__ == '__main__':` guard must contain only a direct call to
  `run_local(local=Locals.<CASE>)` with an explicit enum member. Preserve the user's selected
  case and settings when editing. Put any run-all logic inside the dispatcher.
- Never replace `Locals` or `run_local` with `main()`, wrap the local entry point in `main()`,
  or route it through a command-line parser. If a CLI is needed, keep it separate and
  have it call `run_local(local=...)`.
<!-- END LOCAL RUNNERS -->

# AGENTS.md

Guidance for AI coding agents working in the **BloombergFetch** repository.

## OSS documentation standard

- Before creating or substantively revising reader-facing documentation, read the
  [shared OSS documentation standard](https://github.com/ArturSepp/ArturSepp/blob/main/docs/documentation_standard.md).
  It owns the common layout, author/date attribution, portable Markdown mathematics,
  references, reproducible figures, and review requirements.
- Apply this repository's API, docstring, data, build, and validation conventions alongside
  that guide. Keep package-specific procedures here or in the local documentation supplement;
  update common rules in the shared guide instead of maintaining another copy.
- Linking the standard does not mark legacy pages migrated or reviewed. Preserve explicit
  pending work and record checks actually performed.
- Keep site pages in native RST. Every human-authored reader page, including the README,
  contribution guide and example guide, uses the linked Artur Sepp author/date header followed
  by the repository and software-citation block shown in `docs/api.rst`. Link to
  `https://github.com/ArturSepp/BloombergFetch` and its `blob/main/CITATION.cff` file;
  Markdown guides express the same links in Markdown.
- Each First recorded date uses that page's earliest verified committer date and links its full
  commit SHA, following renames and earlier source formats. Confirm that the commit contains
  the source. A new uncommitted page keeps the author-only byline until commit evidence exists.

## Project overview

`bbg-fetch` wraps the Bloomberg Desktop API (`blpapi`) and returns prices, implied
volatilities, fundamentals, and index constituents as analysis-ready pandas DataFrames.
It is a thin request/response layer with no streaming support and only two runtime
dependencies (numpy, pandas) besides `blpapi` itself.

Distribution name `bbg-fetch`; import name `bbg_fetch`. Licensed MIT (`LICENSE.txt`).

## Ecosystem position

This package is one of ten public Python libraries maintained at
[github.com/ArturSepp](https://github.com/ArturSepp). Check the owning package before
adding a capability or copying code between repositories.

| Package | Repository | Purpose |
|---|---|---|
| `qis` | QuantInvestStrats | performance analytics, backtesting, and factsheet reporting |
| `optimalportfolios` | OptimalPortfolios | portfolio construction and rolling backtesting |
| `factorlasso` | FactorLasso | sparse factor-model estimation |
| `bbg-fetch` | BloombergFetch | Bloomberg data in pandas DataFrames |
| `stochvolmodels` | StochVolModels | stochastic-volatility pricing and calibration |
| `trendfollowing` | TrendFollowingSystems | closed-form trend-following analytics |
| `privateassets` | PrivateAssets | multi-factor PME for private assets |
| `goal-based-allocation` | GoalBasedAllocation | goal-based allocation under regime-switching jump-diffusions |
| `vanilla-option-pricers` | VanillaOptionPricers | Numba-vectorised BSM and Bachelier pricing |
| `option-chain-analytics` | OptionChainAnalytics | point-in-time option-chain data and queries |

Core dependency edges: `optimalportfolios` consumes `qis` and `factorlasso`;
`trendfollowing` and `privateassets` consume `qis`; `stochvolmodels` consumes
`vanilla-option-pricers`; `option-chain-analytics` consumes `qis` and
`vanilla-option-pricers`. The remaining packages have no core stack dependencies.

Optional edges: PrivateAssets' `factors` extra adds `factorlasso`; StochVolModels'
`research` extra adds `qis` and `option-chain-analytics`; OCA's `bloomberg` and `all`
extras add `bbg-fetch`. Core imports must work without optional dependencies.
OCA never imports StochVolModels or the private SigmaStrats consumer. Exact
maintainer-tool exceptions are recorded in `.github/stack-policy.json`; they do
not authorise adding those dependencies to core or importing them at package root.

## Repository layout

```
src/bbg_fetch/
  core.py         public fetch functions returning DataFrames
  option_chain.py option-chain fetching and parity recovery
  diagnostics.py  redacted single-request terminal diagnostic
  __main__.py     command-line interface for the diagnostic
  _blp_api.py     direct blpapi session handling (private)
  tests/          live-Bloomberg pytest modules (*_test.py)
  run_local/      source-checkout development runners (*_run.py; no __init__.py)
tests/
  test_pure.py    tests that run without a terminal
examples/         authoritative runnable examples at repository root
```

## Commands

```bash
uv sync --locked --group test
uv pip install --python "$UV_PROJECT_ENVIRONMENT" --index-url=https://blpapi.bloomberg.com/repository/releases/python/simple blpapi
uv run --no-sync pytest                    # terminal-free tests only, as CI runs them
uv run --locked --only-group lint ruff check src/bbg_fetch tests examples
python -m bbg_fetch                       # one live request, no market value printed
```

Supported Python is >= 3.10; CI runs Linux 3.10–3.14 plus Windows and macOS 3.12.

## Conventions

- Terminal-free tests go in the top-level `tests/` directory and are named `test_*.py`.
  Tests that need a live Bloomberg session go in `src/bbg_fetch/tests/` and are named
  `*_test.py`. Every pytest module collects tests and has no executable main guard.
- Component development diagnostics live in `src/bbg_fetch/run_local/<subject>_run.py`, expose
  `Locals` and `run_local(local=...)`, and are excluded from built distributions. The
  `run_local` folder intentionally has no `__init__.py`; Python treats it as an implicit namespace
  for explicit source-checkout execution with `python -m`.
- Broader repository examples remain under `examples/` and use the same `Locals` /
  `run_local(local=...)` dispatcher names. Production modules and public `__init__.py` files never
  import `run_local`.
- Line length is not enforced (`ruff` rules `E`, `F`, `W` with `E501` ignored) because
  existing code has many long field-name lines.
- **Two invariants are enforced by ruff rather than written down**, both green on the package, so
  a violation is always something you just introduced:
  - `TID251` fails any import of `qis`, `optimalportfolios`, `factorlasso`, `trendfollowing` or
    `privateassets`. `bbg-fetch` is a leaf with no stack dependencies in either direction: a
    consumer imports this package, and this package imports nothing from the stack. Analytics on
    fetched data belong in the consumer, not here.
  - `ICN` pins `import numpy as np` and `import pandas as pd`.
- Use NumPy-style public docstrings. `tests/test_public_api_contract.py` checks that
  documented parameters match the signatures and that return values are documented.
- `bdp` and `bds` lower-case field names and replace spaces and hyphens with underscores.
  `bdh` keeps the caller's spelling in its two-level columns.
- `blpapi` access is confined to `_blp_api.py`. The public API is `bbg_fetch.__all__`.

## Constraints — do not do these

- Do not mock `blpapi` to make terminal-dependent tests pass in CI. Tests that need a
  session belong in `src/bbg_fetch/tests/` and are not run by CI by design.
- Do not add streaming or subscription support: this package is request/response only.
- Do not add runtime dependencies. Anything beyond numpy, pandas and `blpapi` needs a
  strong justification — `xbbg` was deliberately removed in favour of direct `blpapi`.
- Do not commit fetched Bloomberg data, credentials, or terminal output. Bloomberg data
  is licensed and must not enter the repository.
- Do not add a security default to a library function. The fifteen existing defaults stay.
  The command-line defaults of `python -m bbg_fetch` are the one place a new default is
  allowed. Do not hardcode field names or entitlement assumptions outside the documented
  field mappings.

<!-- ===== SHARED AGENT CORE (standalone variant) — begin =====
     Generated from SHARED_AGENT_CORE.md in the maintainer's project knowledge. Do not hand-edit
     between these markers — propose the change to the maintainer instead. Variants: builder
     (qis) / consumer / standalone. Last synced 2026-09-13, agent core v1.6 -->

## Dependency surface

This package is a leaf: it imports nothing from the stack (see Conventions, `TID251`), and its
runtime surface — numpy, pandas and `blpapi` — is a design constraint, not a preference. Ask
before adding any dependency.

**Never invent a symbol.** If a function, class, or keyword argument is not in the export
surface of this package or of a dependency, it does not exist. Check in one line —
`python -c "import bbg_fetch; print([n for n in dir(bbg_fetch) if not n.startswith('_')])"`
— and say a symbol is missing rather than producing code that calls it.

## Verification loop

- Plan → patch → verify. Name the verification command and its result when proposing a patch.
- A second pass is mandatory where a plausible patch can be numerically wrong and still run
  clean. Verify against a reference computed a different way, and say which.
- Prove a new test fails before trusting that it passes: reintroduce the defect, watch it fail,
  restore.

## Escalation and scope

- Stop and propose before proceeding when a change would exceed roughly five files, alter a
  public signature, or touch a numerical path.
- Never change numerical results, random seeds, or computed values unless the change is the
  request.
- A public-signature change carries a `CHANGELOG.md` entry and a version bump in the same
  change. Removing a keyword argument from a function taking `**kwargs` is a silent break — the
  caller's keyword is swallowed and nothing raises. Treat it as breaking.
- Do not refactor beyond the requested scope. Propose the wider change; do not perform it.

## Concurrent sessions

More than one agent or session may work on this checkout at the same time, so a file can change
between your read of it and your write.

- Re-read a file from disk immediately before editing it. Never write a file from an earlier
  read: a whole-file write from a stale copy silently reverts another session's work.
- Prefer minimal anchored edits over whole-file replacement. If the on-disk content is not what
  you expected, stop and reconcile your change onto the current content rather than overwrite.

## Agent-generated artifacts

All agent-generated roadmaps, execution plans, audits, reports, handoffs, and other working
outputs live under the repository-root `agents/` directory, which is local and ignored by Git.
Never create `ROADMAP_*.md`, `Claude outputs/`, `Codex outputs/`, or similar agent-output
artifacts at the repository root. Name feature roadmaps `agents/ROADMAP_<feature>.md`. An
execution request names the file and stage. A stage is complete when its stated verification
command passes; its out-of-scope list is binding.

<!-- ===== SHARED AGENT CORE — end ===== -->

## Release checklist

A release touches three version locations. All three must agree:

1. `version` in `pyproject.toml`
2. `version` and `date-released` in `CITATION.cff`
3. the software BibTeX entry in `README.md` (if it pins a version)

For an authorized publication: commit, tag that exact main-reachable commit as
`v<version>`, then build, verify and publish its artifacts. Frequent PyPI updates are
supported. A GitHub Release page is optional and created only when requested; it is not
required for a local build, pip installation or routine package publication. Development
versions on main may be ahead of PyPI. Do not publish or bump a version for unrelated work.

## Temporary workspace hygiene

- Pytest's cache is configured outside OneDrive at `~/.cache/bbg-fetch/pytest`.
- Never create `tmp/`, `.pytest*`, or `.codex*` work directories inside the checkout.
- Use a task-specific directory below `tempfile.gettempdir()` under
  `BloombergFetch/<task-id>`, and remove it after verification.
