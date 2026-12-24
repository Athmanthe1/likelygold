"""Resilient multi-source market data ingestion, spike filtering, and caching."""

from __future__ import annotations

import argparse
import io
import json
import logging
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup
from dotenv import load_dotenv

from engine.config.constants import (
    DEFAULT_HTTP_TIMEOUT_SEC,
    DEFAULT_LOCAL_SPREAD_INR_PER_10G,
    SPIKE_ZSCORE_THRESHOLD,
    SPOT_DIVERGENCE_THRESHOLD,
)
from engine.pricing import calculate_rate_table

load_dotenv()

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_PATH = PROJECT_ROOT / "data" / "market_cache.parquet"
DEFAULT_HOURLY_PROFILE_PATH = PROJECT_ROOT / "data" / "hourly_vol_profile.json"

SMOOTH_LONDON_NY_PRIOR: tuple[float, ...] = (
    0.022, 0.020, 0.020, 0.022, 0.024, 0.028,  # 00-05 UTC (Asia)
    0.036, 0.048, 0.055, 0.052, 0.048, 0.052,  # 06-11 UTC (London morning + IBJA windows)
    0.070, 0.085, 0.088, 0.080, 0.068, 0.050,  # 12-17 UTC (NY / COMEX overlap)
    0.038, 0.032, 0.028, 0.026, 0.024, 0.024,  # 18-23 UTC (Late NY / Asia handoff)
)

GOLD_API_XAU_URL = "https://api.gold-api.com/price/XAU"
PYTH_XAU_FEED_ID = "765d2ba906dbc32ca17cc11f5310a89e9ee1f6420508c63861f2f8ba4ee34bb2"
PYTH_USD_INR_FEED_ID = "0ac0f9a2886fc2dd708bc66cc2cea359052ce89d324f45d95fadbc6c4fcf1809"
PYTH_HERMES_LATEST_URL = (
    "https://hermes.pyth.network/v2/updates/price/latest"
    f"?ids[]=0x{PYTH_XAU_FEED_ID}&ids[]=0x{PYTH_USD_INR_FEED_ID}"
)
SWISSQUOTE_XAU_BBO_URL = "https://forex-data-feed.swissquote.com/public-quotes/bboquotes/instrument/XAU/USD"
TWELVE_DATA_BASE_URL = "https://api.twelvedata.com"
FRED_CSV_URL_TEMPLATE = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
FRANKFURTER_V2_USD_INR_URL = "https://api.frankfurter.dev/v2/rate/usd/inr"
FRANKFURTER_V1_USD_INR_URL = "https://api.frankfurter.dev/v1/latest?base=USD&symbols=INR"
IBJA_RATES_URL = "https://ibjarates.com/"

TWELVE_DATA_SYMBOLS: tuple[str, ...] = (
    "XAU/USD",
    "USD/INR",
    "GLD",
    "GDX",
)

TWELVE_DATA_FALLBACK_MAP: dict[str, str] = {
    "XAU/USD": "GC=F",
    "USD/INR": "INR=X",
    "GLD": "GLD",
    "GDX": "GDX",
}

FRED_HTTP_TIMEOUT_SEC: float = 12.0

YFINANCE_SYMBOLS: tuple[str, ...] = (
    "GC=F",
    "INR=X",
    "SI=F",
    "HG=F",
    "CL=F",
    "^GVZ",
    "^GSPC",
    "^VIX",
    "^TNX",
    "DX-Y.NYB",
    "4GLD.DE",
    "GOLDBEES.NS",
    "GOLDIETF.NS",
    "^NSEI",
    "TIP",
    "TLT",
)

FRED_SERIES: tuple[str, ...] = (
    "GVZCLS",
    "DFII10",
    "DGS10",
    "DTWEXBGS",
    "DCOILWTICO",
)

CACHE_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "symbol",
    "source",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "fetched_at",
)


@dataclass(frozen=True)
class SpotQuote:
    """Normalized single-tick live price quote."""

    symbol: str
    price: float
    source: str
    timestamp: datetime


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _robust_return_sigma(returns: pd.Series) -> float:
    """Estimate return scale using MAD with standard-deviation fallback."""
    clean = pd.Series(returns).dropna().astype(float)
    if len(clean) < 2:
        return 0.0
    med = float(np.median(clean))
    mad = float(np.median(np.abs(clean - med)))
    sigma = 1.4826 * mad
    if sigma > 1e-12:
        return sigma
    std = float(clean.std(ddof=1))
    return std if math.isfinite(std) and std > 1e-12 else 0.0


def is_single_tick_spike(
    candidate_price: float,
    history_prices: Sequence[float] | pd.Series,
    z_threshold: float = SPIKE_ZSCORE_THRESHOLD,
) -> bool:
    """Return True if candidate_price is a >z_threshold-sigma jump from recent history."""
    if not math.isfinite(candidate_price) or candidate_price <= 0:
        return True

    hist = pd.Series(list(history_prices), dtype=float).dropna()
    hist = hist[hist > 0]
    if len(hist) < 5:
        return False

    log_returns = np.log(hist / hist.shift(1)).dropna()
    sigma = _robust_return_sigma(log_returns)
    if sigma <= 0:
        return False

    last_price = float(hist.iloc[-1])
    candidate_ret = math.log(candidate_price / last_price)
    med_ret = float(np.median(log_returns))
    z_score = abs(candidate_ret - med_ret) / sigma
    return z_score > z_threshold


def filter_single_tick_spikes(
    series: pd.Series,
    z_threshold: float = SPIKE_ZSCORE_THRESHOLD,
    window: int = 20,
) -> tuple[pd.Series, list[Any]]:
    """Detect and remove >5-sigma single-tick spikes in a price series.

    A spike is flagged when a single observation jumps > z_threshold * robust_sigma
    relative to its prior rolling window AND either reverts on the following tick
    or sits at the trailing edge of the series. Masked spikes are linearly
    interpolated (or forward-filled at edges) so downstream series remain clean.
    """
    cleaned = pd.Series(series, copy=True, dtype=float)
    if len(cleaned) < 6:
        return cleaned, []

    valid = cleaned.where(cleaned > 0)
    log_rets = np.log(valid / valid.shift(1))
    flagged_indices: list[Any] = []

    values = valid.to_numpy(dtype=float)
    n = len(values)

    for i in range(5, n):
        prev_val = values[i - 1]
        curr_val = values[i]
        if not (math.isfinite(prev_val) and prev_val > 0 and math.isfinite(curr_val) and curr_val > 0):
            continue

        start_idx = max(1, i - window)
        hist_rets = pd.Series(log_rets.iloc[start_idx:i]).dropna()
        if len(hist_rets) < 4:
            continue

        sigma = _robust_return_sigma(hist_rets)
        if sigma <= 0:
            continue

        med_ret = float(np.median(hist_rets))
        curr_ret = math.log(curr_val / prev_val)
        z_score = abs(curr_ret - med_ret) / sigma
        if z_score <= z_threshold:
            continue

        is_reverting = False
        if i + 1 < n and math.isfinite(values[i + 1]) and values[i + 1] > 0:
            bridge_move = abs(math.log(values[i + 1] / prev_val))
            is_reverting = bridge_move < 0.5 * abs(curr_ret)
        elif i == n - 1:
            is_reverting = True

        if is_reverting:
            flagged_indices.append(cleaned.index[i])

    if flagged_indices:
        logger.warning("Filtered %d single-tick spike(s): %s", len(flagged_indices), flagged_indices)
        cleaned.loc[flagged_indices] = np.nan
        cleaned = cleaned.interpolate(method="linear").ffill().bfill()

    return cleaned, flagged_indices


def check_spot_divergence(
    prices_by_source: dict[str, float],
    threshold: float = SPOT_DIVERGENCE_THRESHOLD,
) -> dict[str, Any]:
    """Check cross-source spot quotes for >2% divergence."""
    valid_sources = {
        k: float(v)
        for k, v in prices_by_source.items()
        if v is not None and math.isfinite(float(v)) and float(v) > 0
    }
    if len(valid_sources) < 2:
        return {
            "diverged": False,
            "max_divergence_pct": 0.0,
            "sources": valid_sources,
            "warning": None,
        }

    vals = list(valid_sources.values())
    median_val = float(np.median(vals))
    max_div = (max(vals) - min(vals)) / median_val
    max_div_pct = round(max_div * 100.0, 4)
    diverged = max_div > threshold
    warning = None
    if diverged:
        warning = (
            f"Spot price divergence of {max_div_pct:.2f}% exceeds "
            f"{threshold * 100:.1f}% threshold across {valid_sources}"
        )
        logger.warning(warning)

    return {
        "diverged": diverged,
        "max_divergence_pct": max_div_pct,
        "sources": valid_sources,
        "warning": warning,
    }


def fetch_gold_api_spot(
    timeout: float = DEFAULT_HTTP_TIMEOUT_SEC,
    session: requests.Session | None = None,
) -> SpotQuote:
    """Fetch live XAU/USD spot price from gold-api.com."""
    client = session or requests
    resp = client.get(GOLD_API_XAU_URL, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()

    price = float(payload["price"])
    if not math.isfinite(price) or price <= 0:
        raise ValueError(f"Invalid Gold-API price: {payload!r}")

    updated_at_raw = payload.get("updatedAt")
    ts = (
        datetime.fromisoformat(updated_at_raw.replace("Z", "+00:00"))
        if isinstance(updated_at_raw, str) and updated_at_raw
        else _utc_now()
    )
    return SpotQuote(symbol="XAU/USD", price=price, source="gold-api", timestamp=ts)


def fetch_pyth_quotes(
    timeout: float = DEFAULT_HTTP_TIMEOUT_SEC,
    session: requests.Session | None = None,
    max_age_sec: int = 86400 * 3,
) -> dict[str, SpotQuote]:
    """Fetch keyless XAU/USD and USD/INR quotes from Pyth Network Hermes v2."""
    client = session or requests
    resp = client.get(
        PYTH_HERMES_LATEST_URL,
        headers={"User-Agent": "Mozilla/5.0 (compatible; GoldForecastBot/1.0)"},
        timeout=min(timeout, 5.0),
    )
    resp.raise_for_status()
    payload = resp.json()
    parsed_items = payload.get("parsed") or []
    now_ts = _utc_now()
    out: dict[str, SpotQuote] = {}

    for item in parsed_items:
        feed_id = str(item.get("id", "")).lower().removeprefix("0x")
        price_obj = item.get("price") or {}
        raw_p = int(price_obj["price"])
        expo = int(price_obj["expo"])
        pub_time = int(price_obj.get("publish_time", 0) or 0)
        val = float(raw_p) * (10.0 ** expo)
        if not math.isfinite(val) or val <= 0:
            continue
        ts = datetime.fromtimestamp(pub_time, tz=timezone.utc) if pub_time > 0 else now_ts
        if pub_time > 0 and (now_ts.timestamp() - pub_time) > max_age_sec:
            continue
        if feed_id == PYTH_XAU_FEED_ID:
            out["XAU/USD"] = SpotQuote(symbol="XAU/USD", price=val, source="pyth", timestamp=ts)
        elif feed_id == PYTH_USD_INR_FEED_ID:
            out["USD/INR"] = SpotQuote(symbol="USD/INR", price=val, source="pyth", timestamp=ts)

    if not out:
        raise ValueError(f"No fresh Pyth quotes in payload: {payload!r}")
    return out


def fetch_swissquote_xau_spot(
    timeout: float = DEFAULT_HTTP_TIMEOUT_SEC,
    session: requests.Session | None = None,
) -> SpotQuote:
    """Fetch public XAU/USD BBO midpoint from Swissquote."""
    client = session or requests
    resp = client.get(
        SWISSQUOTE_XAU_BBO_URL,
        headers={"User-Agent": "Mozilla/5.0 (compatible; GoldForecastBot/1.0)"},
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()
    if not isinstance(data, list) or not data:
        raise ValueError(f"Unexpected Swissquote response: {data!r}")

    profiles = data[0].get("spreadProfilePrices") or []
    preferred = ("standard", "prime", "premium", "elite")
    chosen = None
    for target_prof in preferred:
        for entry in profiles:
            if str(entry.get("spreadProfile", "")).lower() == target_prof:
                chosen = entry
                break
        if chosen is not None:
            break
    if chosen is None and profiles:
        chosen = profiles[0]
    if chosen is None:
        raise ValueError(f"No spreadProfilePrices in Swissquote response: {data[0]!r}")

    bid = float(chosen["bid"])
    ask = float(chosen["ask"])
    mid = 0.5 * (bid + ask)
    if not math.isfinite(mid) or mid <= 0:
        raise ValueError(f"Invalid Swissquote midpoint: {chosen!r}")
    return SpotQuote(symbol="XAU/USD", price=mid, source="swissquote", timestamp=_utc_now())


def _get_twelve_data_api_key(api_key: str | None = None) -> str | None:
    key = api_key if api_key is not None else os.getenv("TWELVE_DATA_API_KEY", "")
    key = key.strip()
    return key or None


def fetch_twelvedata_price(
    symbol: str,
    api_key: str | None = None,
    timeout: float = DEFAULT_HTTP_TIMEOUT_SEC,
    session: requests.Session | None = None,
) -> SpotQuote | None:
    """Fetch latest price from Twelve Data; returns None if API key is missing."""
    key = _get_twelve_data_api_key(api_key)
    if not key:
        logger.info("TWELVE_DATA_API_KEY not set; skipping Twelve Data price for %s", symbol)
        return None

    client = session or requests
    resp = client.get(
        f"{TWELVE_DATA_BASE_URL}/price",
        params={"symbol": symbol, "apikey": key},
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()
    if "price" not in payload:
        raise ValueError(f"Unexpected Twelve Data response for {symbol}: {payload!r}")

    price = float(payload["price"])
    if not math.isfinite(price) or price <= 0:
        raise ValueError(f"Invalid Twelve Data price for {symbol}: {payload!r}")

    return SpotQuote(symbol=symbol, price=price, source="twelvedata", timestamp=_utc_now())


def fetch_twelvedata_history(
    symbol: str,
    outputsize: int = 1500,
    interval: str = "1day",
    api_key: str | None = None,
    timeout: float = DEFAULT_HTTP_TIMEOUT_SEC,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch historical OHLCV from Twelve Data; returns empty DataFrame if key unset or rate-limited."""
    key = _get_twelve_data_api_key(api_key)
    if not key:
        logger.info("TWELVE_DATA_API_KEY not set; skipping Twelve Data history for %s", symbol)
        return pd.DataFrame(columns=CACHE_COLUMNS)

    client = session or requests
    resp = client.get(
        f"{TWELVE_DATA_BASE_URL}/time_series",
        params={
            "symbol": symbol,
            "interval": interval,
            "outputsize": outputsize,
            "apikey": key,
        },
        timeout=timeout,
    )
    if resp.status_code == 429:
        raise RuntimeError(f"Twelve Data HTTP 429 rate limit for {symbol}")
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("status") == "error" or payload.get("code") == 429:
        raise RuntimeError(f"Twelve Data API error for {symbol}: {payload!r}")
    values = payload.get("values")
    if not values:
        raise ValueError(f"No values returned by Twelve Data for {symbol}: {payload!r}")

    raw_df = pd.DataFrame(values)
    fetched_at = _utc_now()
    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(raw_df["datetime"], utc=True),
            "symbol": symbol,
            "source": "twelvedata",
            "open": pd.to_numeric(raw_df.get("open"), errors="coerce"),
            "high": pd.to_numeric(raw_df.get("high"), errors="coerce"),
            "low": pd.to_numeric(raw_df.get("low"), errors="coerce"),
            "close": pd.to_numeric(raw_df["close"], errors="coerce"),
            "volume": pd.to_numeric(raw_df.get("volume"), errors="coerce"),
            "fetched_at": fetched_at,
        }
    )
    df = df.dropna(subset=["timestamp", "close"]).sort_values("timestamp").reset_index(drop=True)
    cleaned_close, _ = filter_single_tick_spikes(df["close"])
    df["close"] = cleaned_close
    return df[list(CACHE_COLUMNS)]


def fetch_frankfurter_usd_inr(
    timeout: float = DEFAULT_HTTP_TIMEOUT_SEC,
    session: requests.Session | None = None,
) -> SpotQuote:
    """Fetch USD/INR exchange rate from Frankfurter API (v2 with v1 fallback)."""
    client = session or requests
    try:
        resp = client.get(FRANKFURTER_V2_USD_INR_URL, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        rate = float(payload["rate"])
    except Exception:
        resp = client.get(FRANKFURTER_V1_USD_INR_URL, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        rate = float(payload["rates"]["INR"])

    if not math.isfinite(rate) or rate <= 0:
        raise ValueError(f"Invalid Frankfurter USD/INR rate: {rate!r}")

    return SpotQuote(symbol="USD/INR", price=rate, source="frankfurter", timestamp=_utc_now())


def fetch_yfinance_history(
    symbols: Sequence[str] = YFINANCE_SYMBOLS,
    period: str = "1mo",
    interval: str = "1d",
    timeout: float = DEFAULT_HTTP_TIMEOUT_SEC,
) -> pd.DataFrame:
    """Fetch historical OHLCV bars from yfinance for global & Indian cross-assets."""
    frames: list[pd.DataFrame] = []
    fetched_at = _utc_now()

    for symbol in symbols:
        try:
            ticker = yf.Ticker(symbol)
            hist = ticker.history(period=period, interval=interval, timeout=timeout)
            if hist is None or hist.empty:
                logger.warning("yfinance returned empty history for %s", symbol)
                continue

            hist = hist.copy()
            idx = pd.to_datetime(hist.index)
            if idx.tz is None:
                idx = idx.tz_localize("UTC")
            else:
                idx = idx.tz_convert("UTC")

            df = pd.DataFrame(
                {
                    "timestamp": idx,
                    "symbol": symbol,
                    "source": "yfinance",
                    "open": pd.to_numeric(hist.get("Open"), errors="coerce").to_numpy(),
                    "high": pd.to_numeric(hist.get("High"), errors="coerce").to_numpy(),
                    "low": pd.to_numeric(hist.get("Low"), errors="coerce").to_numpy(),
                    "close": pd.to_numeric(hist.get("Close"), errors="coerce").to_numpy(),
                    "volume": pd.to_numeric(hist.get("Volume"), errors="coerce").to_numpy(),
                    "fetched_at": fetched_at,
                }
            )
            df = df.dropna(subset=["timestamp", "close"]).sort_values("timestamp").reset_index(drop=True)
            if not df.empty:
                cleaned_close, _ = filter_single_tick_spikes(df["close"])
                df["close"] = cleaned_close
                frames.append(df[list(CACHE_COLUMNS)])
        except Exception as exc:
            logger.warning("Failed yfinance fetch for %s: %s", symbol, exc)

    if not frames:
        return pd.DataFrame(columns=list(CACHE_COLUMNS))
    return pd.concat(frames, ignore_index=True)


def fetch_yfinance_spot(
    symbol: str,
    timeout: float = DEFAULT_HTTP_TIMEOUT_SEC,
) -> SpotQuote:
    """Fetch latest available close/price from yfinance for a given symbol."""
    df = fetch_yfinance_history(symbols=(symbol,), period="5d", interval="1d", timeout=timeout)
    if df.empty:
        raise ValueError(f"yfinance returned no spot/close data for {symbol}")
    last_row = df.iloc[-1]
    return SpotQuote(
        symbol=symbol,
        price=float(last_row["close"]),
        source="yfinance",
        timestamp=pd.Timestamp(last_row["timestamp"]).to_pydatetime(),
    )


def fetch_fred_series(
    series_id: str,
    timeout: float = FRED_HTTP_TIMEOUT_SEC,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch zero-key daily macro series directly from FRED CSV endpoint (with 1 timeout retry)."""
    client = session or requests
    url = FRED_CSV_URL_TEMPLATE.format(series_id=series_id)
    resp = None
    for attempt in range(2):
        try:
            resp = client.get(
                url,
                timeout=timeout,
                headers={"User-Agent": "Mozilla/5.0 (compatible; GoldForecastResearch/1.0)"},
            )
            resp.raise_for_status()
            break
        except requests.Timeout:
            if attempt == 1:
                raise
            logger.info("FRED timeout for %s; retrying once (timeout=%.1fs)", series_id, timeout)
    assert resp is not None

    raw = pd.read_csv(io.StringIO(resp.text), na_values=[".", ""])
    if raw.shape[1] < 2:
        raise ValueError(f"Malformed FRED CSV for {series_id}")

    date_col, val_col = raw.columns[0], raw.columns[1]
    fetched_at = _utc_now()
    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(raw[date_col], utc=True, errors="coerce"),
            "symbol": series_id,
            "source": "fred",
            "open": np.nan,
            "high": np.nan,
            "low": np.nan,
            "close": pd.to_numeric(raw[val_col], errors="coerce"),
            "volume": np.nan,
            "fetched_at": fetched_at,
        }
    )
    df = df.dropna(subset=["timestamp", "close"]).sort_values("timestamp").reset_index(drop=True)
    return df[list(CACHE_COLUMNS)]


def fetch_all_fred(
    series_ids: Sequence[str] = FRED_SERIES,
    timeout: float = FRED_HTTP_TIMEOUT_SEC,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch all configured FRED series concurrently when no shared session is provided."""
    ids = list(series_ids)
    if not ids:
        return pd.DataFrame(columns=list(CACHE_COLUMNS))

    def _fetch_one(sid: str) -> pd.DataFrame:
        try:
            return fetch_fred_series(sid, timeout=timeout, session=session)
        except Exception as exc:
            logger.warning("Failed FRED fetch for %s: %s", sid, exc)
            return pd.DataFrame(columns=list(CACHE_COLUMNS))

    if session is None and len(ids) > 1:
        with ThreadPoolExecutor(max_workers=min(5, len(ids))) as pool:
            raw_frames = list(pool.map(_fetch_one, ids))
    else:
        raw_frames = [_fetch_one(sid) for sid in ids]

    frames = [df for df in raw_frames if not df.empty]
    if not frames:
        return pd.DataFrame(columns=list(CACHE_COLUMNS))
    return pd.concat(frames, ignore_index=True)


def _parse_inr_number(text: str) -> float | None:
    cleaned = text.replace(",", "").replace("₹", "").strip()
    if not cleaned:
        return None
    try:
        val = float(cleaned)
        return val if math.isfinite(val) and val > 0 else None
    except ValueError:
        return None


def parse_ibja_html(html: str) -> dict[str, Any] | None:
    """Extract the latest valid AM/PM 24K/22K/18K rates from IBJA HTML."""
    soup = BeautifulSoup(html, "lxml")

    # Format 1: Live summary table with rows like ["Gold 999", "126178", "125780"]
    summary: dict[str, dict[str, float | None]] = {}
    for tr in soup.find_all("tr"):
        cells = [td.get_text(strip=True) for td in tr.find_all(["td", "th"], recursive=False)]
        if len(cells) >= 3:
            label = cells[0].lower()
            am_val = _parse_inr_number(cells[1])
            pm_val = _parse_inr_number(cells[2])
            if "gold 999" in label and (am_val or pm_val):
                summary["24K"] = {"am": am_val, "pm": pm_val, "latest": pm_val or am_val}
            elif "gold 916" in label and (am_val or pm_val):
                summary["22K"] = {"am": am_val, "pm": pm_val, "latest": pm_val or am_val}
            elif "gold 750" in label and (am_val or pm_val):
                summary["18K"] = {"am": am_val, "pm": pm_val, "latest": pm_val or am_val}

    if "24K" in summary:
        return {
            "date": _utc_now().strftime("%Y-%m-%d"),
            "24K": summary["24K"],
            "22K": summary.get("22K", {"am": None, "pm": None, "latest": None}),
            "18K": summary.get("18K", {"am": None, "pm": None, "latest": None}),
            "unit": "10g",
            "with_gst": False,
            "source": "ibja",
        }

    # Format 2: Combined historical table [Date, 999_AM, 999_PM, 916_AM, 916_PM, 750_AM, 750_PM]
    for tr in soup.find_all("tr"):
        if tr.find("table") is not None:
            continue
        cells = [td.get_text(strip=True) for td in tr.find_all(["td", "th"], recursive=False)]
        if len(cells) < 7:
            continue
        p24_am = _parse_inr_number(cells[1])
        p24_pm = _parse_inr_number(cells[2])
        p22_am = _parse_inr_number(cells[3])
        p22_pm = _parse_inr_number(cells[4])
        p18_am = _parse_inr_number(cells[5])
        p18_pm = _parse_inr_number(cells[6])
        # Guard against purity header rows like ["", "999", "995", "916", "750", ...]
        if (p24_am is not None and p24_am >= 10000) or (p24_pm is not None and p24_pm >= 10000):
            return {
                "date": cells[0],
                "24K": {"am": p24_am, "pm": p24_pm, "latest": p24_pm or p24_am},
                "22K": {"am": p22_am, "pm": p22_pm, "latest": p22_pm or p22_am},
                "18K": {"am": p18_am, "pm": p18_pm, "latest": p18_pm or p18_am},
                "unit": "10g",
                "with_gst": False,
                "source": "ibja",
            }
    return None


def fetch_ibja_rates(
    xau_usd_fallback: float | None = None,
    usd_inr_fallback: float | None = None,
    timeout: float = DEFAULT_HTTP_TIMEOUT_SEC,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Scrape IBJA AM/PM benchmark rates with deterministic landed-parity fallback."""
    client = session or requests
    try:
        resp = client.get(
            IBJA_RATES_URL,
            headers={"User-Agent": "Mozilla/5.0 (compatible; GoldForecastBot/1.0)"},
            timeout=timeout,
        )
        resp.raise_for_status()
        parsed = parse_ibja_html(resp.text)
        if parsed is not None:
            return parsed
        logger.warning("IBJA HTML parsed without valid numeric rate rows; falling back to parity")
    except Exception as exc:
        logger.warning("IBJA fetch failed (%s); falling back to parity", exc)

    if xau_usd_fallback is None or usd_inr_fallback is None:
        raise RuntimeError(
            "IBJA scrape failed and fallback spot/FX quotes were not provided"
        )

    parity = calculate_rate_table(
        xau_usd=xau_usd_fallback,
        usd_inr=usd_inr_fallback,
        local_spread=DEFAULT_LOCAL_SPREAD_INR_PER_10G,
    )["without_gst"]
    return {
        "date": _utc_now().strftime("%Y-%m-%d"),
        "24K": {"am": None, "pm": None, "latest": parity["24K"]["10g"]},
        "22K": {"am": None, "pm": None, "latest": parity["22K"]["10g"]},
        "18K": {"am": None, "pm": None, "latest": parity["18K"]["10g"]},
        "unit": "10g",
        "with_gst": False,
        "source": "parity_fallback",
    }


def _fetch_with_fallback(
    providers: Sequence[tuple[str, Callable[[], SpotQuote | None]]],
    history_prices: Sequence[float] | pd.Series | None = None,
) -> tuple[SpotQuote, dict[str, float]]:
    """Run ordered providers, collect valid quotes for cross-check, and return first valid."""
    collected: dict[str, float] = {}
    selected: SpotQuote | None = None
    errors: list[str] = []

    for name, fn in providers:
        try:
            quote = fn()
            if quote is None:
                continue
            if history_prices is not None and is_single_tick_spike(quote.price, history_prices):
                logger.warning(
                    "Rejected %s quote %.4f as >5-sigma single-tick spike",
                    name,
                    quote.price,
                )
                errors.append(f"{name}: rejected as >5-sigma spike")
                continue
            collected[name] = quote.price
            if selected is None:
                selected = quote
        except Exception as exc:
            safe_msg = str(exc).split("apikey=")[0]
            logger.warning("Provider %s failed: %s", name, safe_msg)
            errors.append(f"{name}: {safe_msg}")

    if selected is None:
        raise RuntimeError(f"All providers failed: {'; '.join(errors)}")
    return selected, collected


def get_live_spot_and_fx(
    timeout: float = DEFAULT_HTTP_TIMEOUT_SEC,
    session: requests.Session | None = None,
    xau_history: Sequence[float] | pd.Series | None = None,
    fx_history: Sequence[float] | pd.Series | None = None,
) -> dict[str, Any]:
    """Fetch live XAU/USD and USD/INR with Pyth/Swissquote/gold-api/TwelveData/Frankfurter fallbacks."""
    pyth_cache: dict[str, SpotQuote] = {}
    try:
        pyth_cache = fetch_pyth_quotes(timeout=timeout, session=session)
    except Exception as exc:
        logger.info("Pyth Hermes skipped/unavailable (%s); using secondary providers", exc)

    def _pyth_xau() -> SpotQuote | None:
        return pyth_cache.get("XAU/USD")

    def _pyth_fx() -> SpotQuote | None:
        return pyth_cache.get("USD/INR")

    xau_quote, xau_sources = _fetch_with_fallback(
        providers=[
            ("pyth", _pyth_xau),
            ("gold-api", lambda: fetch_gold_api_spot(timeout=timeout, session=session)),
            ("swissquote", lambda: fetch_swissquote_xau_spot(timeout=timeout, session=session)),
            (
                "twelvedata",
                lambda: fetch_twelvedata_price("XAU/USD", timeout=timeout, session=session),
            ),
            ("yfinance:GC=F", lambda: fetch_yfinance_spot("GC=F", timeout=timeout)),
        ],
        history_prices=xau_history,
    )

    fx_quote, fx_sources = _fetch_with_fallback(
        providers=[
            ("pyth", _pyth_fx),
            (
                "twelvedata",
                lambda: fetch_twelvedata_price("USD/INR", timeout=timeout, session=session),
            ),
            ("frankfurter", lambda: fetch_frankfurter_usd_inr(timeout=timeout, session=session)),
            ("yfinance:INR=X", lambda: fetch_yfinance_spot("INR=X", timeout=timeout)),
        ],
        history_prices=fx_history,
    )

    spot_check = check_spot_divergence(xau_sources)
    fx_check = check_spot_divergence(fx_sources)

    return {
        "xau_usd": xau_quote,
        "usd_inr": fx_quote,
        "xau_divergence": spot_check,
        "fx_divergence": fx_check,
    }


def fetch_hourly_gc_bars(
    period: str = "60d",
    interval: str = "1h",
    timeout: float = DEFAULT_HTTP_TIMEOUT_SEC,
) -> pd.DataFrame:
    """Fetch 60 days of 1h GC=F bars via yfinance for empirical intraday variance profiling."""
    ticker = yf.Ticker("GC=F")
    hist = ticker.history(period=period, interval=interval, timeout=timeout)
    if hist is None or hist.empty:
        return pd.DataFrame(columns=["timestamp", "close"])

    idx = pd.to_datetime(hist.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")

    df = pd.DataFrame(
        {
            "timestamp": idx,
            "close": pd.to_numeric(hist["Close"], errors="coerce"),
        }
    )
    return df.dropna(subset=["timestamp", "close"]).sort_values("timestamp").reset_index(drop=True)


def compute_hourly_variance_profile(
    hourly_df: pd.DataFrame | None = None,
    target_utc_hour: float = 11.5,
    empirical_weight: float = 0.80,
) -> dict[str, Any]:
    """Compute 24-hour UTC variance shares (80% empirical / 20% smooth prior) and remaining-vol multipliers."""
    prior = np.asarray(SMOOTH_LONDON_NY_PRIOR, dtype=float)
    prior = prior / float(prior.sum())

    emp_shares = prior.copy()
    source = "prior_fallback"
    n_bars = 0

    if hourly_df is not None and not hourly_df.empty and {"timestamp", "close"}.issubset(hourly_df.columns):
        df = hourly_df.dropna(subset=["timestamp", "close"]).sort_values("timestamp").copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df["close"] = pd.to_numeric(df["close"], errors="coerce")
        df = df[df["close"] > 0].reset_index(drop=True)
        n_bars = len(df)
        if n_bars >= 48:
            dt_hours = df["timestamp"].diff().dt.total_seconds() / 3600.0
            log_ret = np.log(df["close"] / df["close"].shift(1))
            valid = (dt_hours > 0) & (dt_hours <= 2.1) & log_ret.notna() & np.isfinite(log_ret)
            if valid.sum() >= 24:
                ret_sq = (log_ret[valid] ** 2).groupby(df.loc[valid, "timestamp"].dt.hour)
                means = ret_sq.mean()
                counts = ret_sq.count()
                raw_emp = prior.copy() * float(means.mean()) if len(means) > 0 else prior.copy()
                for hr in range(24):
                    if hr in means.index and int(counts.loc[hr]) >= 3 and float(means.loc[hr]) > 0:
                        raw_emp[hr] = float(means.loc[hr])
                emp_sum = float(raw_emp.sum())
                if emp_sum > 0 and math.isfinite(emp_sum):
                    emp_shares = raw_emp / emp_sum
                    source = "yfinance_gc_1h_blended"

    w_emp = float(empirical_weight) if source != "prior_fallback" else 0.0
    blended = w_emp * emp_shares + (1.0 - w_emp) * prior
    blended = blended / float(blended.sum())

    tgt_floor = int(math.floor(target_utc_hour)) % 24
    tgt_frac = float(target_utc_hour - math.floor(target_utc_hour))
    multipliers: list[float] = []
    for h in range(24):
        if h == tgt_floor:
            rem_var = max(0.0, tgt_frac) * float(blended[tgt_floor])
        else:
            steps = (tgt_floor - h) % 24
            rem_var = sum(float(blended[(h + s) % 24]) for s in range(steps)) + tgt_frac * float(
                blended[tgt_floor]
            )
        mult = math.sqrt(max(0.0, rem_var))
        multipliers.append(round(max(0.40, min(1.00, mult)), 4))

    return {
        "schema_version": "1.0",
        "updated_at_utc": _utc_now().isoformat(),
        "source": source,
        "n_bars": int(n_bars),
        "target_ibja_pm_utc_hour": float(target_utc_hour),
        "hourly_variance_shares": [round(float(x), 6) for x in blended],
        "remaining_vol_multiplier_by_utc_hour": multipliers,
    }


def load_or_sync_hourly_vol_profile(
    profile_path: Path = DEFAULT_HOURLY_PROFILE_PATH,
    refresh: bool = True,
    timeout: float = DEFAULT_HTTP_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Load cached hourly variance profile or refresh from 60d 1h GC=F bars."""
    if refresh:
        try:
            bars = fetch_hourly_gc_bars(period="60d", interval="1h", timeout=timeout)
            profile = compute_hourly_variance_profile(bars)
            if profile["source"] != "prior_fallback":
                profile_path.parent.mkdir(parents=True, exist_ok=True)
                profile_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
                return profile
        except Exception as exc:
            logger.warning("Hourly GC=F fetch failed (%s); falling back to cached/prior profile", exc)

    if profile_path.exists():
        try:
            cached = json.loads(profile_path.read_text(encoding="utf-8"))
            mults = cached.get("remaining_vol_multiplier_by_utc_hour")
            if isinstance(mults, list) and len(mults) == 24:
                return cached
        except Exception:
            pass

    fallback = compute_hourly_variance_profile(None)
    if refresh:
        try:
            profile_path.parent.mkdir(parents=True, exist_ok=True)
            profile_path.write_text(json.dumps(fallback, indent=2), encoding="utf-8")
        except Exception:
            pass
    return fallback


def load_market_cache(cache_path: Path = DEFAULT_CACHE_PATH) -> pd.DataFrame:
    """Load local incremental market cache Parquet file if it exists."""
    if not cache_path.exists():
        return pd.DataFrame(columns=list(CACHE_COLUMNS))
    df = pd.read_parquet(cache_path)
    for col in CACHE_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    return df[list(CACHE_COLUMNS)]


def update_market_cache(
    new_data: pd.DataFrame,
    cache_path: Path = DEFAULT_CACHE_PATH,
) -> pd.DataFrame:
    """Incrementally merge and deduplicate market data into local Parquet cache."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_market_cache(cache_path)

    if new_data.empty:
        if not cache_path.exists():
            existing.to_parquet(cache_path, index=False)
        return existing

    incoming = new_data.copy()
    for col in CACHE_COLUMNS:
        if col not in incoming.columns:
            incoming[col] = np.nan
    incoming = incoming[list(CACHE_COLUMNS)]

    if existing.empty:
        combined = incoming
    else:
        combined = pd.concat([existing, incoming], ignore_index=True)
    combined["timestamp"] = pd.to_datetime(combined["timestamp"], utc=True)
    combined["fetched_at"] = pd.to_datetime(combined["fetched_at"], utc=True)
    combined = (
        combined.sort_values("fetched_at")
        .drop_duplicates(subset=["timestamp", "symbol", "source"], keep="last")
        .sort_values(["symbol", "timestamp"])
        .reset_index(drop=True)
    )
    combined.to_parquet(cache_path, index=False)
    return combined


def sync_historical_cache(
    years: int = 5,
    cache_path: Path = DEFAULT_CACHE_PATH,
    force_full: bool = False,
    timeout: float = DEFAULT_HTTP_TIMEOUT_SEC,
) -> pd.DataFrame:
    """Fetch and incrementally cache 4-5 years (1,000+ days) of multi-source OHLCV history."""
    existing = load_market_cache(cache_path)
    existing_counts: dict[tuple[str, str], int] = {}
    if not existing.empty:
        grouped = existing.groupby(["symbol", "source"]).size()
        existing_counts = {k: int(v) for k, v in grouped.items()}

    min_days_for_incremental = 950
    frames: list[pd.DataFrame] = []
    cutoff_ts = pd.Timestamp(_utc_now()) - pd.DateOffset(years=years, months=2)

    # 1. Twelve Data primary series with automatic yfinance fallback
    td_key = _get_twelve_data_api_key()
    fallback_yf_symbols: list[str] = []
    if td_key:
        for sym in TWELVE_DATA_SYMBOLS:
            have_rows = existing_counts.get((sym, "twelvedata"), 0)
            out_size = 60 if (not force_full and have_rows >= min_days_for_incremental) else min(5000, years * 265)
            try:
                td_df = fetch_twelvedata_history(sym, outputsize=out_size, timeout=timeout)
                if not td_df.empty:
                    frames.append(td_df)
                    continue
            except Exception as exc:
                safe_msg = str(exc).split("apikey=")[0]
                logger.warning("Twelve Data history failed for %s (%s); queuing yfinance fallback", sym, safe_msg)
            fb_sym = TWELVE_DATA_FALLBACK_MAP.get(sym)
            if fb_sym and fb_sym not in YFINANCE_SYMBOLS and fb_sym not in fallback_yf_symbols:
                fallback_yf_symbols.append(fb_sym)
    else:
        for sym in TWELVE_DATA_SYMBOLS:
            fb_sym = TWELVE_DATA_FALLBACK_MAP.get(sym)
            if fb_sym and fb_sym not in YFINANCE_SYMBOLS and fb_sym not in fallback_yf_symbols:
                fallback_yf_symbols.append(fb_sym)

    # 2. yfinance cross-exchange & fallback symbols
    all_yf = list(YFINANCE_SYMBOLS) + fallback_yf_symbols
    full_yf_syms = [
        s for s in all_yf if force_full or existing_counts.get((s, "yfinance"), 0) < min_days_for_incremental
    ]
    inc_yf_syms = [s for s in all_yf if s not in full_yf_syms]

    if full_yf_syms:
        yf_full = fetch_yfinance_history(symbols=full_yf_syms, period=f"{years}y", interval="1d", timeout=timeout)
        if not yf_full.empty:
            frames.append(yf_full)
    if inc_yf_syms:
        yf_inc = fetch_yfinance_history(symbols=inc_yf_syms, period="1mo", interval="1d", timeout=timeout)
        if not yf_inc.empty:
            frames.append(yf_inc)

    # 3. FRED macro backbone
    fred_df = fetch_all_fred(series_ids=FRED_SERIES, timeout=max(timeout, FRED_HTTP_TIMEOUT_SEC))
    if not fred_df.empty:
        fred_df = fred_df[fred_df["timestamp"] >= cutoff_ts].reset_index(drop=True)
        frames.append(fred_df)

    if not frames:
        return existing

    batch = pd.concat(frames, ignore_index=True)
    return update_market_cache(batch, cache_path=cache_path)


def build_daily_panel(cache_df: pd.DataFrame) -> pd.DataFrame:
    """Pivot normalized cache into a UTC-date-indexed daily panel for modeling.

    Prefers Twelve Data for XAU/USD and USD/INR when available, seamlessly filling
    missing dates from yfinance GC=F and INR=X.
    """
    if cache_df.empty:
        return pd.DataFrame()

    df = cache_df.copy()
    df["date"] = pd.to_datetime(df["timestamp"], utc=True).dt.normalize()
    df = (
        df.sort_values("fetched_at")
        .drop_duplicates(subset=["date", "symbol", "source"], keep="last")
    )

    def _series(symbol: str, source: str | None = None, col: str = "close") -> pd.Series:
        sub = df[df["symbol"] == symbol]
        if source is not None:
            sub = sub[sub["source"] == source]
        if sub.empty:
            return pd.Series(dtype=float)
        return sub.set_index("date")[col].sort_index()

    # Primary XAU/USD (Twelve Data -> GC=F fallback) and OHLC
    xau_td = _series("XAU/USD", "twelvedata", "close")
    xau_yf = _series("GC=F", "yfinance", "close")
    xau_close = xau_td.combine_first(xau_yf) if not xau_td.empty else xau_yf

    xau_open = _series("XAU/USD", "twelvedata", "open").combine_first(_series("GC=F", "yfinance", "open"))
    xau_high = _series("XAU/USD", "twelvedata", "high").combine_first(_series("GC=F", "yfinance", "high"))
    xau_low = _series("XAU/USD", "twelvedata", "low").combine_first(_series("GC=F", "yfinance", "low"))

    # Primary USD/INR (Twelve Data -> INR=X fallback)
    fx_td = _series("USD/INR", "twelvedata", "close")
    fx_yf = _series("INR=X", "yfinance", "close")
    fx_close = fx_td.combine_first(fx_yf) if not fx_td.empty else fx_yf

    panel = pd.DataFrame(
        {
            "xau_open": xau_open,
            "xau_high": xau_high,
            "xau_low": xau_low,
            "xau_close": xau_close,
            "usd_inr": fx_close,
            "xag_usd": _series("XAG/USD", "twelvedata").combine_first(_series("SI=F", "yfinance")),
            "gld": _series("GLD", "twelvedata").combine_first(_series("GLD", "yfinance")),
            "gdx": _series("GDX", "twelvedata").combine_first(_series("GDX", "yfinance")),
        }
    )

    for sym in YFINANCE_SYMBOLS:
        col_name = sym.lower().replace("^", "").replace("=", "_").replace("-", "_").replace(".", "_")
        panel[col_name] = _series(sym, "yfinance")

    for sid in FRED_SERIES:
        panel[sid.lower()] = _series(sid, "fred")

    panel = panel.sort_index()
    panel = panel.dropna(subset=["xau_close", "usd_inr"])
    return panel


def run_smoke_check() -> None:
    """Print today's estimated live Indian 24K/22K/18K rates using free keyless sources."""
    live = get_live_spot_and_fx()
    xau: SpotQuote = live["xau_usd"]
    fx: SpotQuote = live["usd_inr"]
    rates = calculate_rate_table(xau_usd=xau.price, usd_inr=fx.price)
    ibja = fetch_ibja_rates(xau_usd_fallback=xau.price, usd_inr_fallback=fx.price)

    print("=== Live Indian Gold Parity Smoke Check ===")
    print(f"XAU/USD : ${xau.price:,.2f}/oz (source: {xau.source})")
    print(f"USD/INR : ₹{fx.price:,.4f} (source: {fx.source})")
    if live["xau_divergence"]["warning"]:
        print(f"WARNING : {live['xau_divergence']['warning']}")
    else:
        print(
            f"Spot Check: max divergence {live['xau_divergence']['max_divergence_pct']:.2f}% "
            f"across {list(live['xau_divergence']['sources'].keys())}"
        )

    print("\nEstimated Landed Indian Gold Rates (per 10g):")
    print(f"{'Purity':<8} {'Without 3% GST':>16} {'With 3% GST':>16}")
    for purity in ("24K", "22K", "18K"):
        base_10g = rates["without_gst"][purity]["10g"]
        gst_10g = rates["with_gst"][purity]["10g"]
        print(f"{purity:<8} ₹{base_10g:>14,.2f} ₹{gst_10g:>14,.2f}")

    print(
        f"\nIBJA Reference ({ibja['source']}, {ibja['date']}): "
        f"24K=₹{ibja['24K']['latest']:,.2f}/10g (excl. GST)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Market ingestion & live rate smoke check")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run live keyless smoke check and print Indian gold parity rates.",
    )
    parser.add_argument(
        "--sync-cache",
        action="store_true",
        help="Fetch and incrementally update 5-year multi-source market_cache.parquet.",
    )
    parser.add_argument("--years", type=int, default=5, help="Years of history to cache.")
    args = parser.parse_args()
    if args.sync_cache:
        df = sync_historical_cache(years=args.years)
        panel = build_daily_panel(df)
        print(
            f"Synced cache: {len(df)} total rows across {df['symbol'].nunique()} symbols; "
            f"aligned daily panel has {len(panel)} trading days "
            f"({panel.index.min().date()} to {panel.index.max().date()})."
        )
    else:
        run_smoke_check()


if __name__ == "__main__":
    main()
