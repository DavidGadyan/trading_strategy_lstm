# pip install ccxt yfinance pandas numpy python-dateutil

from __future__ import annotations
import time
from datetime import datetime, timedelta, timezone
from dateutil.relativedelta import relativedelta
from typing import Optional, Tuple, List
import re
import pandas as pd
import numpy as np

import ccxt
import yfinance as yf


# -----------------------------
# Helpers: filenames & reading
# -----------------------------
def get_filename(from_symbol: str,
                 to_symbol: str,
                 exchange: str,
                 datetime_interval: str,
                 download_date: Optional[str] = None) -> str:
    if download_date is None:
        download_date = datetime.now().date().isoformat()
    return f"{from_symbol}_{to_symbol}_{exchange}_{datetime_interval}_{download_date}.csv"


def read_dataset(filename: str) -> pd.DataFrame:
    df = pd.read_csv(filename)
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True, infer_datetime_format=True)
    df = df.set_index("datetime").sort_index()
    return df


# -------------------------------------------
# Interval & date parsing across providers
# -------------------------------------------
_CCXT_TIMEFRAMES = {
    "1m": "1m", "3m": "3m", "5m": "5m", "15m": "15m", "30m": "30m",
    "1h": "1h", "2h": "2h", "4h": "4h", "6h": "6h", "8h": "8h", "12h": "12h",
    "1d": "1d", "3d": "3d", "1w": "1w", "1mo": "1M"  # ccxt uses '1M' for month
}

_YF_INTERVALS = {
    "1m": "1m", "2m": "2m", "5m": "5m", "15m": "15m", "30m": "30m", "60m": "60m", "90m": "90m",
    "1h": "1h",
    "1d": "1d", "5d": "5d",
    "1w": "1wk",
    "1mo": "1mo", "3mo": "3mo"
}

def _infer_market(ticker: str, market: Optional[str]) -> str:
    """
    market in {'crypto','stock','auto'}; if auto, infer crypto if 'BASE/QUOTE' form.
    """
    if market is None or market == "auto":
        return "crypto" if "/" in ticker else "stock"
    if market not in {"crypto", "stock"}:
        raise ValueError("market must be 'crypto', 'stock', or 'auto'")
    return market

def _parse_lookback(text: str) -> relativedelta:
    """
    Convert lookback strings like '90d', '12h', '24m', '2y', '3mo', '10w' to relativedelta.
    """
    m = re.fullmatch(r"(?i)\s*(\d+)\s*(m|min|minute|minutes|h|hour|hours|d|day|days|w|wk|week|weeks|mo|month|months|y|yr|year|years)\s*", text)
    if not m:
        raise ValueError(f"Invalid lookback '{text}'. Examples: '90d', '2y', '12h'.")
    qty = int(m.group(1))
    unit = m.group(2).lower()
    if unit in {"m", "min", "minute", "minutes"}:
        return relativedelta(minutes=qty)
    if unit in {"h", "hour", "hours"}:
        return relativedelta(hours=qty)
    if unit in {"d", "day", "days"}:
        return relativedelta(days=qty)
    if unit in {"w", "wk", "week", "weeks"}:
        return relativedelta(weeks=qty)
    if unit in {"mo", "month", "months"}:
        return relativedelta(months=qty)
    if unit in {"y", "yr", "year", "years"}:
        return relativedelta(years=qty)
    raise ValueError(f"Unsupported lookback unit in '{text}'.")

def _default_lookback_for_interval(interval: str) -> relativedelta:
    """
    Sensible defaults to avoid huge downloads.
    """
    iv = interval.lower()
    if iv in {"1m", "2m", "3m"}:
        return relativedelta(days=7)
    if iv in {"5m", "15m", "30m"}:
        return relativedelta(days=30)
    if iv in {"60m", "90m", "1h", "2h"}:
        return relativedelta(days=365)           # 1 year
    if iv in {"4h", "6h", "8h", "12h"}:
        return relativedelta(years=3)
    if iv in {"1d", "3d"}:
        return relativedelta(years=10)
    if iv in {"1w", "1wk"}:
        return relativedelta(years=20)
    if iv in {"1mo", "3mo"}:
        return relativedelta(years=30)
    return relativedelta(years=2)

def _resolve_dates(interval: str,
                   start_date: Optional[str],
                   end_date: Optional[str],
                   lookback: Optional[str]) -> Tuple[pd.Timestamp, pd.Timestamp]:
    """
    Returns UTC-aware pandas Timestamps for [start, end).
    """
    now = pd.Timestamp.utcnow().floor("s")

    # End
    if end_date:
        end = pd.to_datetime(end_date, utc=True)
    else:
        end = now

    # Start
    if start_date:
        start = pd.to_datetime(start_date, utc=True)
    else:
        delta = _parse_lookback(lookback) if lookback else _default_lookback_for_interval(interval)
        # end is UTC-aware; subtracting relativedelta keeps tz-aware python datetime
        end_dt = end.to_pydatetime()             # timezone-aware (UTC)
        start_dt = end_dt - delta                # still timezone-aware (UTC)
        start = pd.Timestamp(start_dt)           # DO NOT pass tz= here

    if start >= end:
        raise ValueError("start_date must be before end_date.")

    return start.tz_convert("UTC"), end.tz_convert("UTC")



# -------------------------------------------
# Main unified fetcher
# -------------------------------------------
def fetch_price_data(ticker: str,
                     interval: str = "1h",
                     start_date: Optional[str] = None,
                     end_date: Optional[str] = None,
                     lookback: Optional[str] = None,
                     market: Optional[str] = "auto",
                     exchange_id: str = "binance",
                     limit_per_call: int = 1000) -> pd.DataFrame:
    """
    Unified OHLCV downloader.

    Parameters
    ----------
    ticker : str
        'BTC/USDT' for crypto on Binance via ccxt, or 'AAPL' for yfinance.
    interval : str
        One of: 1m,2m,3m,5m,15m,30m,60m,90m,1h,2h,4h,6h,8h,12h,1d,3d,1w,1mo,3mo
        Notes:
          - Binance via ccxt supports: 1m,3m,5m,15m,30m,1h,2h,4h,6h,8h,12h,1d,3d,1w,1mo.
          - yfinance supports many above (weekly/monthly differ slightly).
    start_date, end_date : str (ISO-like) or pandas-friendly
        If omitted, will be inferred using `lookback` or sensible defaults.
    lookback : str
        Strings like '90d', '12h', '2y'. Ignored if start_date is provided.
    market : {'auto','crypto','stock'}
    exchange_id : str
        ccxt exchange id for crypto, default 'binance'.
    limit_per_call : int
        Used for ccxt pagination. Binance typically allows up to 1000.

    Returns
    -------
    pd.DataFrame with columns: datetime, open, high, low, close, volume (UTC times)
    """
    mkt = _infer_market(ticker, market)
    start, end = _resolve_dates(interval, start_date, end_date, lookback)

    if mkt == "crypto":
        if interval.lower() not in _CCXT_TIMEFRAMES:
            raise ValueError(f"Interval '{interval}' not supported by ccxt/binance.")
        timeframe = _CCXT_TIMEFRAMES[interval.lower()]

        exchange = getattr(ccxt, exchange_id)()
        if not exchange.has.get("fetchOHLCV", False):
            raise RuntimeError(f"Exchange '{exchange_id}' does not support fetchOHLCV.")

        since_ms = int(start.timestamp() * 1000)
        end_ms = int(end.timestamp() * 1000)

        all_rows: List[List] = []
        symbol = ticker  # e.g., 'BTC/USDT'
        while True:
            batch = exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=since_ms, limit=limit_per_call)
            if not batch:
                break
            all_rows.extend(batch)
            # batch[-1][0] is last timestamp in ms
            last_ts = batch[-1][0]
            # If we already reached or surpassed end, stop
            if last_ts >= end_ms:
                break
            # Advance since to next millisecond after last returned candle
            since_ms = last_ts + 1
            # Gentle rate-limit
            time.sleep(exchange.rateLimit / 1000.0 if hasattr(exchange, "rateLimit") else 0.2)

        if not all_rows:
            return pd.DataFrame(columns=["datetime","open","high","low","close","volume"])

        df = pd.DataFrame(all_rows, columns=["ts","open","high","low","close","volume"])
        df["datetime"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
        df = df[(df["datetime"] >= start) & (df["datetime"] < end)]
        df = df[["datetime","open","high","low","close","volume"]].reset_index(drop=True)
        return df

    # Stocks via yfinance
    if interval.lower() not in _YF_INTERVALS:
        raise ValueError(f"Interval '{interval}' not supported by yfinance.")
    yf_interval = _YF_INTERVALS[interval.lower()]

    # yfinance works best with start/end or period. We use start/end we resolved.
    df = yf.download(
        tickers=ticker,
        interval=yf_interval,
        start=start.tz_convert(None).to_pydatetime(),   # naive dt expected
        end=end.tz_convert(None).to_pydatetime(),       # naive dt expected
        auto_adjust=False,
        actions=False,
        progress=False,
        threads=False,
    )

    if df is None or df.empty:
        return pd.DataFrame(columns=["datetime","open","high","low","close","volume"])

    # Normalize
    # yfinance index is tz-naive in local or UTC depending on interval, make UTC-aware
    idx = pd.to_datetime(df.index, utc=True)
    df = df.rename(columns={
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Adj Close": "adj_close",
        "Volume": "volume",
    })
    df.insert(0, "datetime", idx)
    df = df[["datetime","open","high","low","close","volume"]].reset_index(drop=True)
    # Clip to requested bounds just in case
    df = df[(df["datetime"] >= start) & (df["datetime"] < end)].reset_index(drop=True)
    return df


# ------------------------------------------------
# Optional: save helper mirroring your reference
# ------------------------------------------------
def collect_and_save(ticker: str,
                     interval: str,
                     market: Optional[str] = "auto",
                     start_date: Optional[str] = None,
                     end_date: Optional[str] = None,
                     lookback: Optional[str] = None,
                     exchange_id: str = "binance") -> str:
    """
    Fetch data, then save to CSV using your filename convention.
    For crypto, from_symbol/to_symbol derive from 'BASE/QUOTE'.
    For stocks, to_symbol = 'USD' and exchange = 'yfinance'.
    """
    df = fetch_price_data(
        ticker=ticker,
        interval=interval,
        start_date=start_date,
        end_date=end_date,
        lookback=lookback,
        market=market,
        exchange_id=exchange_id,
    )
    if "/" in ticker:
        from_symbol, to_symbol = ticker.split("/", 1)
        exchange = exchange_id
    else:
        from_symbol, to_symbol = ticker, "USD"
        exchange = "yfinance"
    filename = get_filename(from_symbol, to_symbol, exchange, interval, datetime.now().date().isoformat())
    df.to_csv(filename, index=False)
    return filename


# ---------------------------------------------
# Your series_to_supervised intact (minor tidy)
# ---------------------------------------------
def series_to_supervised(data, n_in: int = 1, n_out: int = 1) -> pd.DataFrame:
    n_vars = 1 if isinstance(data, list) else data.shape[1]
    df = pd.DataFrame(data)
    cols, names = [], []
    # lag inputs
    for i in range(n_in, 0, -1):
        cols.append(df.shift(i))
        names += [f"var{j+1}(t-{i})" for j in range(n_vars)]
    # forecast outputs
    for i in range(0, n_out):
        cols.append(df.shift(-i))
        if i == 0:
            names += [f"var{j+1}(t)" for j in range(n_vars)]
        else:
            names += [f"var{j+1}(t+{i})" for j in range(n_vars)]
    agg = pd.concat(cols, axis=1)
    agg.columns = names
    agg.dropna(inplace=True)
    return agg
