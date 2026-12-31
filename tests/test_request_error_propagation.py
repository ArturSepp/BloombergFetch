"""Exercise historical request failures through the public wrappers.

Replace only core.bdh. No session or vendor responses are needed.
"""

import pandas as pd
import pytest
from collections.abc import Callable, Sequence

import bbg_fetch as b


@pytest.mark.parametrize("request_call", [
    lambda: b.fetch_fields_timeseries_per_ticker("TEST"),
    lambda: b.fetch_vol_timeseries(vol_fields={"F": "30d100.0"}),
    lambda: b.fetch_vol_timeseries(vol_fields=[{"F": "30d100.0"}]),
    b.fetch_vol_surface,
    b.fetch_active_futures,
], ids=["fields", "one_tenor", "several_tenors", "surface", "futures"])
@pytest.mark.parametrize("error", [RuntimeError("DAILY_CAPACITY_REACHED"), ConnectionError("session")])
def test_request_error_propagates(monkeypatch: pytest.MonkeyPatch,
                                  request_call: Callable[[], object],
                                  error: Exception,
                                  ) -> None:
    """The original exception must reach the caller on the first attempt."""
    calls = 0

    def fail(*args: object, **kwargs: object) -> pd.DataFrame:
        nonlocal calls
        calls += 1
        raise error

    monkeypatch.setattr("bbg_fetch.core.bdh", fail)
    with pytest.raises(type(error)) as raised:
        request_call()
    assert raised.value is error
    assert calls == 1


@pytest.mark.parametrize("always_timeout", [False, True])
def test_futures_retry_timeouts(monkeypatch: pytest.MonkeyPatch,
                                always_timeout: bool,
                                ) -> None:
    """Each contract has its own attempt limit."""
    calls = []
    limit = 3

    def history(ticker: str,
                fields: Sequence[str],
                *args: object,
                **kwargs: object,
                ) -> pd.DataFrame:
        calls.append(ticker)
        if always_timeout or len(calls) == 1:
            raise TimeoutError("no response")
        return pd.DataFrame([[1.0]],
                            columns=pd.MultiIndex.from_product([[ticker], fields]),
                            index=pd.to_datetime(["2026-01-02"]))

    monkeypatch.setattr("bbg_fetch.core.bdh", history)
    with pytest.warns(UserWarning) as warnings:
        front, second = b.fetch_active_futures(max_attempts=limit)
    assert any("retrying" in str(w.message) for w in warnings)
    assert front.empty == second.empty == always_timeout
    assert len(calls) == (2 * limit if always_timeout else 3)
    assert calls.count("ES1 Index") == (limit if always_timeout else 2)
