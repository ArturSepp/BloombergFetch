"""Check one scalar request with diagnose_terminal and report its status.

The report excludes returned values. Command-line parsing belongs in __main__.
"""

import platform
from importlib.metadata import version

from bbg_fetch import __version__
from bbg_fetch._blp_api import bdp, disconnect


def diagnose_terminal(ticker: str,
                      field: str,
                      ) -> int:
    """Check one Bloomberg request and print versions, status and schema.

    Parameters
    ----------
    ticker : str
        Bloomberg security identifier, e.g. ``AAPL US Equity``.
    field : str
        Scalar field mnemonic, e.g. ``PX_LAST``.

    Returns
    -------
    int
        0 for a non-missing value, 1 for a failed request or 2 for no data.
        The diagnostic closes the shared session after the request.

    Raises
    ------
    ValueError
        If either argument is empty or is not a string.
    """
    if not isinstance(ticker, str) or not ticker.strip():
        raise ValueError(f"ticker must be a non-empty string, got {ticker!r}")
    if not isinstance(field, str) or not field.strip():
        raise ValueError(f"field must be a non-empty string, got {field!r}")

    print(f"versions: python={platform.python_version()}; "
          f"bbg-fetch={__version__}; blpapi={version('blpapi')}")
    try:
        frame = bdp(ticker, field)
    except ConnectionError:
        print("diagnostic: FAIL")
        print("category: session")
        print("next_step: open and log in to Bloomberg Professional, then check localhost:8194")
        return 1
    except TimeoutError as error:
        partial = len(getattr(error, "partial_messages", ()))
        print("diagnostic: FAIL")
        print("category: timeout")
        print(f"partial_message_count: {partial}")
        print("next_step: retry this one-security/one-field request before a larger request")
        return 1
    except Exception as error:
        print("diagnostic: FAIL")
        print("category: unexpected")
        print(f"exception_type: {type(error).__name__}")
        print("next_step: use the exception type and redacted request shape in a bug report")
        return 1
    finally:
        disconnect()

    has_data = not frame.empty and bool(frame.notna().any().any())
    print(f"diagnostic: {'PASS' if has_data else 'NO DATA'}")
    print(f"shape: rows={len(frame.index)}; columns={len(frame.columns)}")
    print(
        "schema: "
        f"columns={frame.columns.to_list()}; "
        f"index_name={frame.index.name!r}; "
        f"index_type={type(frame.index).__name__}"
    )
    if not has_data:
        print("category: empty/field/security/entitlement")
        print("next_step: verify the ticker, field, request type, and user entitlement")
        return 2
    return 0
