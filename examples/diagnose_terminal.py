"""BLOOMBERG TERMINAL REQUIRED: run one redacted Desktop API diagnostic."""

from __future__ import annotations

from enum import Enum

try:
    import bbg_fetch
except ModuleNotFoundError as error:
    if error.name != "blpapi":
        raise
    print("diagnostic: FAIL")
    print("category: import")
    print("next_step: install blpapi from Bloomberg's official package index")
    raise SystemExit(1) from error


DEFAULT_TICKER = "AAPL US Equity"
DEFAULT_FIELD = "PX_LAST"


class Locals(Enum):
    """Available terminal-diagnostic workflows."""

    TERMINAL_DIAGNOSTIC = 1


def run_local(local: Locals) -> None:
    """Run the selected terminal diagnostic and preserve its process status."""
    if local != Locals.TERMINAL_DIAGNOSTIC:
        raise NotImplementedError(f"unsupported local: {local}")
    raise SystemExit(bbg_fetch.diagnose_terminal(ticker=DEFAULT_TICKER,
                                                  field=DEFAULT_FIELD))


if __name__ == "__main__":
    run_local(local=Locals.TERMINAL_DIAGNOSTIC)
