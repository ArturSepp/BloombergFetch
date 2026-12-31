"""Check the module command and redacted diagnostic with synthetic outcomes.

Only the help command runs in a child process. No test opens a session.
"""

import pandas as pd
import pytest
import subprocess
import sys

import bbg_fetch


def test_module_help() -> None:
    """Expose both request options in the installed command."""
    result = subprocess.run([sys.executable, "-B", "-m", "bbg_fetch", "--help"],
                            text=True,
                            capture_output=True)
    assert result.returncode == 0
    assert "--ticker" in result.stdout and "--field" in result.stdout


@pytest.mark.parametrize("outcome, code, status, detail", [
    (ConnectionError("12345.678"), 1, "FAIL", "category: session"),
    (TimeoutError("12345.678"), 1, "FAIL", "category: timeout"),
    (RuntimeError("12345.678"), 1, "FAIL", "category: unexpected"),
    (12345.678, 0, "PASS", "shape: rows=1; columns=1"),
    (float("nan"), 2, "NO DATA", "category: empty/field/security/entitlement"),
])
def test_redacted_diagnostic(monkeypatch: pytest.MonkeyPatch,
                             capsys: pytest.CaptureFixture[str],
                             outcome: Exception | float,
                             code: int,
                             status: str,
                             detail: str,
                             ) -> None:
    """Check status without disclosing data or exception contents."""
    calls = []

    def request(ticker: str, field: str) -> pd.DataFrame:
        calls.append((ticker, field))
        if isinstance(outcome, Exception):
            raise outcome
        return pd.DataFrame({field: [outcome]}, index=[ticker])

    monkeypatch.setattr("bbg_fetch.diagnostics.bdp", request)
    assert bbg_fetch.diagnose_terminal("TEST", "FIELD") == code
    assert calls == [("TEST", "FIELD")]
    output = capsys.readouterr()
    assert output.out.startswith("versions: python=")
    assert f"bbg-fetch={bbg_fetch.__version__}; blpapi=" in output.out
    assert f"diagnostic: {status}" in output.out
    assert detail in output.out
    assert "12345.678" not in output.out + output.err
    if isinstance(outcome, TimeoutError):
        assert "partial_message_count: 0" in output.out


@pytest.mark.parametrize("ticker, field", [("", "FIELD"), ("TEST", " ")])
def test_blank_input(monkeypatch: pytest.MonkeyPatch, ticker: str, field: str) -> None:
    """Reject blank arguments before making the request."""
    def unexpected(*args: object) -> pd.DataFrame:
        pytest.fail("unexpected request")

    monkeypatch.setattr("bbg_fetch.diagnostics.bdp", unexpected)
    with pytest.raises(ValueError) as error:
        bbg_fetch.diagnose_terminal(ticker, field)
    assert repr(ticker if not ticker else field) in str(error.value)
