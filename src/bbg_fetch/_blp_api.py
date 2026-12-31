"""
Direct blpapi interface for Bloomberg data access.

Implements bdp(), bdh(), bds() as thin wrappers over blpapi's //blp/refdata
service, returning DataFrames with stable output contracts used by bbg_fetch.

Install blpapi:
    pip install --index-url=https://blpapi.bloomberg.com/repository/releases/python/simple blpapi
"""

import atexit
import logging
import datetime
import threading
from typing import Any, Dict, List, Optional, Sequence, Union

try:
    import blpapi
except ModuleNotFoundError as error:
    if error.name != "blpapi":
        raise
    raise ModuleNotFoundError(
        "bbg-fetch needs Bloomberg's blpapi package, which is not on PyPI. Install it with: "
        "python -m pip install --index-url=https://blpapi.bloomberg.com/repository/releases/python/simple/ blpapi",
        name="blpapi",
    ) from error

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Session singleton (thread-safe, lazy-init)
# ---------------------------------------------------------------------------

_session: Optional[blpapi.Session] = None
_session_lock = threading.Lock()

REFDATA_SERVICE = "//blp/refdata"


def _get_session(host: str = "localhost", port: int = 8194) -> blpapi.Session:
    """Return a shared blpapi Session, creating one on first call."""
    global _session
    if _session is not None:
        return _session
    with _session_lock:
        if _session is not None:
            return _session
        opts = blpapi.SessionOptions()
        opts.setServerHost(host)
        opts.setServerPort(port)
        session = blpapi.Session(opts)
        if not session.start():
            raise ConnectionError(
                f"Failed to start blpapi session at {host}:{port}. "
                "Is the Bloomberg Terminal running and logged in?"
            )
        if not session.openService(REFDATA_SERVICE):
            raise ConnectionError(
                f"Failed to open {REFDATA_SERVICE} on {host}:{port}"
            )
        _session = session
        return _session


def disconnect() -> None:
    """Explicitly stop and discard the shared session."""
    global _session
    with _session_lock:
        if _session is not None:
            try:
                _session.stop()
            except Exception:
                pass
            _session = None


# Register cleanup so the blpapi session is stopped at interpreter exit.
atexit.register(disconnect)


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def _as_list(x: Any) -> list:
    """Coerce scalar or sequence to list."""
    if isinstance(x, str):
        return [x]
    if isinstance(x, (list, tuple, np.ndarray, pd.Index)):
        return list(x)
    try:
        return list(x)
    except TypeError:
        return [x]


def _normalize_name(name: str) -> str:
    """Normalize Bloomberg field/sub-element names: lowercase, spaces and hyphens to underscores."""
    return name.lower().replace(' ', '_').replace('-', '_')


def _element_to_value(elem: blpapi.Element) -> Any:
    """Convert a scalar blpapi Element to a Python value."""
    if elem.numValues() == 0:
        return None

    dtype = elem.datatype()
    try:
        if dtype in (blpapi.DataType.FLOAT32, blpapi.DataType.FLOAT64):
            return elem.getValueAsFloat()
        if dtype in (blpapi.DataType.INT32, blpapi.DataType.INT64):
            return elem.getValueAsInteger()
        if dtype == blpapi.DataType.STRING:
            return elem.getValueAsString()
        if dtype in (blpapi.DataType.DATE, blpapi.DataType.DATETIME, blpapi.DataType.TIME):
            return elem.getValueAsDatetime()
        if dtype == blpapi.DataType.BOOL:
            return elem.getValueAsBool()
        return elem.getValueAsString()
    except Exception as exc:
        logger.debug("Failed to convert blpapi element %s (dtype=%s): %s",
                     elem.name(), dtype, exc)
        return None


def _log_field_exceptions(sec_data: blpapi.Element, ticker: str) -> None:
    """Log each field error without discarding the security's valid fields."""
    if not sec_data.hasElement("fieldExceptions"):
        return
    errors = sec_data.getElement("fieldExceptions")
    for index in range(errors.numValues()):
        entry = errors.getValueAsElement(index)
        logger.warning("Field error for %s / %s: %s", ticker,
                       entry.getElementAsString("fieldId"), entry.getElement("errorInfo"))


def _set_overrides(request: blpapi.Request, overrides: Dict[str, Any]) -> None:
    """Append override key-value pairs to a blpapi request."""
    if not overrides:
        return
    ov_elem = request.getElement("overrides")
    for key, val in overrides.items():
        ov = ov_elem.appendElement()
        ov.setElement("fieldId", key)
        ov.setElement("value", str(val))


def _collect_responses(session: blpapi.Session,
                       timeout_ms: int = 60_000
                       ) -> List[blpapi.Message]:
    """Drain the event queue until a final RESPONSE event; return all data messages.

    Collects messages from both PARTIAL_RESPONSE and RESPONSE events that
    contain a 'securityData' element (i.e., actual data messages).
    Admin, session-status, and service-status events are silently skipped.

    Raises
    ------
    RuntimeError
        If Bloomberg returns a request-level responseError, including capacity
        or authorization failures. Partial payloads are attached for diagnosis
        and are not returned as successful market data.
    TimeoutError
        If the event loop times out before a final RESPONSE event arrives.
        Any partial messages collected so far are attached to the exception
        as ``exc.partial_messages``.
    """
    messages: List[blpapi.Message] = []
    while True:
        ev = session.nextEvent(timeout_ms)
        ev_type = ev.eventType()

        if ev_type in (blpapi.Event.PARTIAL_RESPONSE, blpapi.Event.RESPONSE):
            for msg in ev:
                if msg.hasElement("responseError"):
                    err = RuntimeError(
                        f"Bloomberg request failed: {msg.getElement('responseError')}"
                    )
                    err.partial_messages = list(messages)
                    raise err
                if msg.hasElement("securityData"):
                    messages.append(msg)
            if ev_type == blpapi.Event.RESPONSE:
                return messages

        elif ev_type == blpapi.Event.TIMEOUT:
            err = TimeoutError(
                f"blpapi event loop timed out after {timeout_ms} ms "
                f"(collected {len(messages)} partial message(s))"
            )
            err.partial_messages = messages  # type: ignore[attr-defined]
            raise err

        # else: ADMIN, SESSION_STATUS, SERVICE_STATUS, etc. — skip


# ---------------------------------------------------------------------------
# bdp  —  Bloomberg Data Point  (ReferenceDataRequest)
# ---------------------------------------------------------------------------

def bdp(tickers: Union[str, Sequence[str]],
        flds: Union[str, Sequence[str]],
        **overrides: Any,
        ) -> pd.DataFrame:
    """
    Point-in-time reference data — equivalent to BDP in Excel.

    Parameters
    ----------
    tickers : str or sequence of str
        Bloomberg security identifiers.
    flds : str or sequence of str
        Scalar fields, e.g. ``PX_LAST``. Use ``bds`` for bulk fields.
    overrides : Any
        Extra keywords become Bloomberg overrides after ``str()`` conversion
        of each value. Misspelt keywords are sent to Bloomberg too.

    Returns
    -------
    pd.DataFrame
        Tickers on the index and requested fields in column order. Field
        names are lower-cased with spaces and hyphens replaced by underscores.
        For example, ``PX_LAST`` becomes ``px_last``. Missing values are NaN.

    Raises
    ------
    ConnectionError
        The Desktop API session or reference data service could not open.
    TimeoutError
        The event queue timed out before the final response.
    RuntimeError
        Bloomberg returned a request-level error, including a capacity limit.
    """
    tickers_list = _as_list(tickers)
    flds_list = _as_list(flds)

    session = _get_session()
    service = session.getService(REFDATA_SERVICE)
    request = service.createRequest("ReferenceDataRequest")

    for t in tickers_list:
        request.getElement("securities").appendValue(t)
    for f in flds_list:
        request.getElement("fields").appendValue(f)

    _set_overrides(request, overrides)
    session.sendRequest(request)
    return _bdp_frame(tickers_list, flds_list, _collect_responses(session))


def _bdp_frame(tickers_list: Sequence[str],
               flds_list: Sequence[str],
               messages: Sequence[blpapi.Message],
               ) -> pd.DataFrame:
    """Shape reference data responses into the requested scalar columns."""
    records: Dict[str, Dict[str, Any]] = {t: {} for t in tickers_list}
    for msg in messages:
        sec_data_array = msg.getElement("securityData")
        for i in range(sec_data_array.numValues()):
            sec_data = sec_data_array.getValueAsElement(i)
            ticker = sec_data.getElementAsString("security")
            _log_field_exceptions(sec_data, ticker)

            if sec_data.hasElement("securityError"):
                logger.warning("Security error for %s: %s",
                               ticker, sec_data.getElement("securityError"))
                continue

            field_data = sec_data.getElement("fieldData")
            row: Dict[str, Any] = {}
            for j in range(field_data.numElements()):
                elem = field_data.getElement(j)
                name = str(elem.name())
                if elem.isArray():
                    logger.warning("%s is a bulk field for %s; request it with bds", name, ticker)
                    # pandas drops empty records when every requested field is bulk.
                    row[_normalize_name(name)] = np.nan
                    continue
                row[_normalize_name(name)] = _element_to_value(elem)
            if ticker in records:
                records[ticker].update(row)

    df = pd.DataFrame.from_dict(records, orient="index")
    expected_cols = [_normalize_name(f) for f in flds_list]
    for c in expected_cols:
        if c not in df.columns:
            df[c] = np.nan
    df = df.reindex(columns=expected_cols)
    df.index.name = None
    return df


# ---------------------------------------------------------------------------
# bdh  —  Bloomberg Data History  (HistoricalDataRequest)
# ---------------------------------------------------------------------------

def bdh(tickers: Union[str, Sequence[str]],
        flds: Union[str, Sequence[str]],
        start_date: Any = None,
        end_date: Any = None,
        CshAdjNormal: bool = False,
        CshAdjAbnormal: bool = False,
        CapChg: bool = False,
        **overrides: Any,
        ) -> pd.DataFrame:
    """
    Historical end-of-day data — equivalent to BDH in Excel.

    Parameters
    ----------
    tickers : str or sequence of str
        Bloomberg security identifiers in the desired order.
    flds : str or sequence of str
        Historical fields in the desired order.
    start_date, end_date : date-like, optional
        Inclusive date bounds. Each omitted bound defaults to today.
    CshAdjNormal : bool
        Adjust for normal cash dividends. Defaults to False.
    CshAdjAbnormal : bool
        Adjust for special dividends. Defaults to False.
    CapChg : bool
        Adjust for splits and capital changes. Defaults to False.
    overrides : Any
        Extra keywords become Bloomberg overrides after ``str()`` conversion
        of each value. Misspelt keywords are sent to Bloomberg too.

    Returns
    -------
    pd.DataFrame
        A sorted ``DatetimeIndex`` with two-level ``(ticker, field)``
        columns in request order. Field names keep the caller's spelling.
        If no observations arrive, the empty frame retains these columns.

    Raises
    ------
    ConnectionError
        The Desktop API session or reference data service could not open.
    TimeoutError
        The event queue timed out before the final response.
    RuntimeError
        Bloomberg returned a request-level error, including a capacity limit.
    """
    tickers_list = _as_list(tickers)
    flds_list = _as_list(flds)

    session = _get_session()
    service = session.getService(REFDATA_SERVICE)
    request = service.createRequest("HistoricalDataRequest")

    for t in tickers_list:
        request.getElement("securities").appendValue(t)
    for f in flds_list:
        request.getElement("fields").appendValue(f)

    def _fmt_date(d: Any) -> str:
        if d is None:
            return datetime.date.today().strftime("%Y%m%d")
        if isinstance(d, str):
            return pd.Timestamp(d).strftime("%Y%m%d")
        if isinstance(d, (pd.Timestamp, datetime.datetime, datetime.date)):
            return d.strftime("%Y%m%d")
        return str(d)

    request.set("startDate", _fmt_date(start_date))
    request.set("endDate", _fmt_date(end_date))

    if CshAdjNormal:
        request.set("adjustmentNormal", True)
    if CshAdjAbnormal:
        request.set("adjustmentAbnormal", True)
    if CapChg:
        request.set("adjustmentSplit", True)

    _set_overrides(request, overrides)
    session.sendRequest(request)

    per_ticker: Dict[str, pd.DataFrame] = {}
    for msg in _collect_responses(session):
        sec_data = msg.getElement("securityData")
        ticker = sec_data.getElementAsString("security")
        _log_field_exceptions(sec_data, ticker)

        if sec_data.hasElement("securityError"):
            logger.warning("Security error for %s: %s",
                           ticker, sec_data.getElement("securityError"))
            continue

        field_data_array = sec_data.getElement("fieldData")
        rows = []
        for k in range(field_data_array.numValues()):
            row_elem = field_data_array.getValueAsElement(k)
            row: Dict[str, Any] = {}
            for j in range(row_elem.numElements()):
                elem = row_elem.getElement(j)
                name = str(elem.name())
                row[name] = _element_to_value(elem)
            rows.append(row)

        if rows:
            df_t = pd.DataFrame(rows)
            if "date" in df_t.columns:
                df_t["date"] = pd.to_datetime(df_t["date"])
                df_t = df_t.set_index("date")
            per_ticker[ticker] = df_t

    # assemble MultiIndex columns (ticker, field)
    fld_map = {_normalize_name(f): f for f in flds_list}

    if not per_ticker:
        cols = pd.MultiIndex.from_product([tickers_list, flds_list])
        return pd.DataFrame(columns=cols)

    frames = []
    for t in tickers_list:
        if t in per_ticker:
            df_t = per_ticker[t]
            df_t.columns = [fld_map.get(_normalize_name(c), c) for c in df_t.columns]
            for f in flds_list:
                if f not in df_t.columns:
                    df_t[f] = np.nan
            df_t = df_t[flds_list]
            df_t.columns = pd.MultiIndex.from_product([[t], df_t.columns])
            frames.append(df_t)
        else:
            idx = frames[0].index if frames else pd.DatetimeIndex([])
            empty = pd.DataFrame(
                np.nan, index=idx,
                columns=pd.MultiIndex.from_product([[t], flds_list])
            )
            frames.append(empty)

    result = pd.concat(frames, axis=1, sort=True)
    result.index = pd.to_datetime(result.index)
    result = result.sort_index()
    return result


# ---------------------------------------------------------------------------
# bds  —  Bloomberg Data Set  (ReferenceDataRequest with bulk field)
# ---------------------------------------------------------------------------

def bds(tickers: Union[str, Sequence[str]],
        flds: Union[str, Sequence[str]],
        **overrides: Any,
        ) -> pd.DataFrame:
    """
    Bulk reference data — equivalent to BDS in Excel.

    Parameters
    ----------
    tickers : str or sequence of str
        Bloomberg security identifiers.
    flds : str or sequence of str
        Bulk fields, e.g. ``INDX_MEMBERS`` for index constituents.
    overrides : Any
        Extra keywords become Bloomberg overrides after ``str()`` conversion
        of each value. Misspelt keywords are sent to Bloomberg too.

    Returns
    -------
    pd.DataFrame
        One row per bulk element with the source ticker repeated on the
        index. Column names come from sub-elements and are lower-cased
        with spaces and hyphens replaced by underscores. An empty result
        has no columns.

    Raises
    ------
    ConnectionError
        The Desktop API session or reference data service could not open.
    TimeoutError
        The event queue timed out before the final response.
    RuntimeError
        Bloomberg returned a request-level error, including a capacity limit.
    """
    tickers_list = _as_list(tickers)
    flds_list = _as_list(flds)

    session = _get_session()
    service = session.getService(REFDATA_SERVICE)
    request = service.createRequest("ReferenceDataRequest")

    for t in tickers_list:
        request.getElement("securities").appendValue(t)
    for f in flds_list:
        request.getElement("fields").appendValue(f)

    _set_overrides(request, overrides)
    session.sendRequest(request)

    all_rows: List[Dict[str, Any]] = []
    all_tickers: List[str] = []

    msgs = _collect_responses(session)
    for msg in msgs:
        sec_data_array = msg.getElement("securityData")
        for i in range(sec_data_array.numValues()):
            sec_data = sec_data_array.getValueAsElement(i)
            ticker = sec_data.getElementAsString("security")
            _log_field_exceptions(sec_data, ticker)

            if sec_data.hasElement("securityError"):
                logger.warning("Security error for %s: %s",
                               ticker, sec_data.getElement("securityError"))
                continue

            field_data = sec_data.getElement("fieldData")
            for j in range(field_data.numElements()):
                bulk_elem = field_data.getElement(j)
                if not bulk_elem.isArray():
                    continue
                for k in range(bulk_elem.numValues()):
                    row_elem = bulk_elem.getValueAsElement(k)
                    row: Dict[str, Any] = {}
                    for m in range(row_elem.numElements()):
                        sub = row_elem.getElement(m)
                        row[_normalize_name(str(sub.name()))] = _element_to_value(sub)
                    all_rows.append(row)
                    all_tickers.append(ticker)

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)
    df.index = all_tickers
    df.index.name = None
    return df
