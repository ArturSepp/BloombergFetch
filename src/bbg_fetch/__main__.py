"""Parse the arguments to python -m bbg_fetch and return the diagnostic status.

The request and redacted report belong in diagnose_terminal.
"""

import argparse

from bbg_fetch.diagnostics import diagnose_terminal

DEFAULT_TICKER = "AAPL US Equity"
DEFAULT_FIELD = "PX_LAST"


def _parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Make one Bloomberg Desktop API scalar request and print no returned value. "
            "Bloomberg Professional must be open, logged in, and entitled."
        )
    )
    parser.add_argument(
        "--ticker",
        default=DEFAULT_TICKER,
        help=f"Bloomberg security identifier (default: {DEFAULT_TICKER!r})",
    )
    parser.add_argument(
        "--field",
        default=DEFAULT_FIELD,
        help=f"Bloomberg scalar field mnemonic (default: {DEFAULT_FIELD!r})",
    )
    return parser


def main() -> int:
    """Run the packaged diagnostic with the selected security and field."""
    args = _parser().parse_args()
    return diagnose_terminal(ticker=args.ticker,
                             field=args.field)


raise SystemExit(main())
