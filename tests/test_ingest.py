"""Unit tests for multi-source ingestion, spike filtering, divergence checks, and caching."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import requests

from engine import ingest


class _MockResponse:
    def __init__(self, json_data=None, text: str = "", status_code: int = 200):
        self._json_data = json_data
        self.text = text
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self._json_data


def test_gold_api_adapter_success(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_resp = _MockResponse(
        {
            "symbol": "XAU",
            "price": 3700.5,
            "updatedAt": "2026-12-14T12:00:00Z",
        }
    )
    monkeypatch.setattr(ingest.requests, "get", lambda *args, **kwargs: mock_resp)
    quote = ingest.fetch_gold_api_spot()
    assert quote.symbol == "XAU/USD"
    assert quote.price == 3700.5
    assert quote.source == "gold-api"
    assert quote.timestamp.tzinfo is not None


def test_twelvedata_skips_gracefully_without_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TWELVE_DATA_API_KEY", raising=False)
    assert ingest.fetch_twelvedata_price("XAU/USD") is None
    df = ingest.fetch_twelvedata_history("XAU/USD")
    assert df.empty
    assert list(df.columns) == list(ingest.CACHE_COLUMNS)


def test_twelvedata_parses_when_key_present(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TWELVE_DATA_API_KEY", "test-key")
    mock_resp = _MockResponse({"price": "91.45"})
    monkeypatch.setattr(ingest.requests, "get", lambda *args, **kwargs: mock_resp)
    quote = ingest.fetch_twelvedata_price("USD/INR")
    assert quote is not None
    assert quote.price == 91.45
    assert quote.source == "twelvedata"


def test_frankfurter_v2_and_v1_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def fake_get(url: str, **kwargs):
        calls.append(url)
        if "v2" in url:
            raise requests.Timeout("v2 timed out")
        return _MockResponse({"base": "USD", "date": "2026-12-14", "rates": {"INR": 92.15}})

    monkeypatch.setattr(ingest.requests, "get", fake_get)
    quote = ingest.fetch_frankfurter_usd_inr()
    assert quote.price == 92.15
    assert quote.source == "frankfurter"
    assert len(calls) == 2


def test_fred_csv_adapter_handles_missing_dots(monkeypatch: pytest.MonkeyPatch) -> None:
    csv_body = "observation_date,GVZCLS\n2026-12-10,16.5\n2026-12-11,.\n2026-12-12,17.2\n"
    calls: list[tuple[float | None, dict | None]] = []

    def fake_get(*args, **kwargs):
        calls.append((kwargs.get("timeout"), kwargs.get("headers")))
        if len(calls) == 1:
            raise requests.Timeout("FRED first attempt timed out")
        return _MockResponse(text=csv_body)

    monkeypatch.setattr(ingest.requests, "get", fake_get)
    df = ingest.fetch_fred_series("GVZCLS")
    assert len(calls) == 2
    assert calls[0][0] == ingest.FRED_HTTP_TIMEOUT_SEC
    assert "User-Agent" in (calls[0][1] or {})
    assert len(df) == 2
    assert df["symbol"].unique().tolist() == ["GVZCLS"]
    assert df["source"].unique().tolist() == ["fred"]
    assert df["close"].tolist() == [16.5, 17.2]
    assert "XAG/USD" not in ingest.TWELVE_DATA_SYMBOLS


def test_yfinance_adapter_normalizes_and_handles_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    dates = pd.date_range("2026-12-01", periods=8, freq="D", tz="America/New_York")
    sample_hist = pd.DataFrame(
        {
            "Open": np.linspace(2600, 2635, 8),
            "High": np.linspace(2610, 2645, 8),
            "Low": np.linspace(2590, 2625, 8),
            "Close": np.linspace(2605, 2640, 8),
            "Volume": [1000] * 8,
        },
        index=dates,
    )

    def fake_ticker(symbol: str):
        mock = MagicMock()
        if symbol == "BAD.TICKER":
            mock.history.side_effect = RuntimeError("network error")
        else:
            mock.history.return_value = sample_hist
        return mock

    monkeypatch.setattr(ingest.yf, "Ticker", fake_ticker)
    df = ingest.fetch_yfinance_history(symbols=("GC=F", "BAD.TICKER"))
    assert not df.empty
    assert df["symbol"].unique().tolist() == ["GC=F"]
    assert str(df["timestamp"].dt.tz) == "UTC"


def test_ibja_html_parser_and_parity_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    html = """
    <table>
      <tr><td>13-Dec-26</td><td colspan="6">SUN (Market Closed)</td></tr>
      <tr>
        <td>11-Dec-26</td>
        <td>125,145</td><td>127,241</td>
        <td>114,633</td><td>116,553</td>
        <td>93,859</td><td>95,431</td>
      </tr>
    </table>
    """
    monkeypatch.setattr(ingest.requests, "get", lambda *args, **kwargs: _MockResponse(text=html))
    parsed = ingest.fetch_ibja_rates(xau_usd_fallback=3600.0, usd_inr_fallback=90.0)
    assert parsed["source"] == "ibja"
    assert parsed["24K"]["latest"] == 127241.0
    assert parsed["22K"]["am"] == 114633.0
    assert parsed["18K"]["pm"] == 95431.0

    # Force network failure -> deterministic parity fallback
    def failing_get(*args, **kwargs):
        raise requests.ConnectionError("IBJA unreachable")

    monkeypatch.setattr(ingest.requests, "get", failing_get)
    fallback = ingest.fetch_ibja_rates(xau_usd_fallback=3600.0, usd_inr_fallback=90.0)
    assert fallback["source"] == "parity_fallback"
    assert fallback["24K"]["latest"] > fallback["22K"]["latest"] > fallback["18K"]["latest"]


def test_ibja_live_summary_table_ignores_nested_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    html = """
    <table>
      <tr><th>Purity</th><th>AM</th><th>PM</th></tr>
      <tr><td>Gold 999</td><td>126178</td><td>125780</td></tr>
      <tr><td>Gold 916</td><td>115579</td><td>115214</td></tr>
      <tr><td>Gold 750</td><td>94634</td><td>94335</td></tr>
    </table>
    """
    monkeypatch.setattr(ingest.requests, "get", lambda *args, **kwargs: _MockResponse(text=html))
    parsed = ingest.fetch_ibja_rates(xau_usd_fallback=3600.0, usd_inr_fallback=90.0)
    assert parsed["source"] == "ibja"
    assert parsed["24K"]["am"] == 126178.0
    assert parsed["24K"]["pm"] == 125780.0
    assert parsed["24K"]["latest"] == 125780.0
    assert parsed["22K"]["latest"] == 115214.0
    assert parsed["18K"]["latest"] == 94335.0


def test_single_tick_spike_filter_removes_glitch_preserves_regime_shift() -> None:
    rng = np.random.default_rng(42)
    base = 2600.0 + np.cumsum(rng.normal(0.0, 4.0, size=30))
    series = pd.Series(base.copy())
    # Inject a massive >5-sigma single-tick spike at index 20 that immediately reverts
    series.iloc[20] = 9500.0

    cleaned, flagged = ingest.filter_single_tick_spikes(series)
    assert 20 in flagged
    assert cleaned.iloc[20] < 2750.0

    # Persistent regime shift (does NOT revert on next tick) should not be flagged mid-series
    regime = pd.Series([100.0, 100.2, 99.8, 100.1, 99.9, 100.0, 100.2, 130.0, 130.3, 129.9])
    _, regime_flagged = ingest.filter_single_tick_spikes(regime)
    assert 7 not in regime_flagged


def test_is_single_tick_spike_live_quote() -> None:
    history = [2600.0, 2605.0, 2598.0, 2603.0, 2601.0, 2604.0, 2599.0, 2602.0]
    assert ingest.is_single_tick_spike(5200.0, history) is True
    assert ingest.is_single_tick_spike(2606.0, history) is False


def test_cross_source_spot_divergence_check() -> None:
    ok = ingest.check_spot_divergence({"gold-api": 2700.0, "yfinance:GC=F": 2715.0})
    assert ok["diverged"] is False
    assert ok["warning"] is None

    bad = ingest.check_spot_divergence({"gold-api": 2700.0, "yfinance:GC=F": 2800.0})
    assert bad["diverged"] is True
    assert bad["max_divergence_pct"] > 2.0
    assert bad["warning"] is not None


def test_live_spot_and_fx_multi_source_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TWELVE_DATA_API_KEY", raising=False)
    # Pyth, Gold-API, and Swissquote fail -> should fall back to yfinance GC=F
    monkeypatch.setattr(
        ingest,
        "fetch_pyth_quotes",
        lambda **kwargs: (_ for _ in ()).throw(requests.Timeout("pyth timeout")),
    )
    monkeypatch.setattr(
        ingest,
        "fetch_gold_api_spot",
        lambda **kwargs: (_ for _ in ()).throw(requests.Timeout("gold-api timeout")),
    )
    monkeypatch.setattr(
        ingest,
        "fetch_swissquote_xau_spot",
        lambda **kwargs: (_ for _ in ()).throw(requests.Timeout("swissquote timeout")),
    )
    monkeypatch.setattr(
        ingest,
        "fetch_frankfurter_usd_inr",
        lambda **kwargs: ingest.SpotQuote("USD/INR", 90.5, "frankfurter", datetime.now(timezone.utc)),
    )

    def fake_yf_spot(symbol: str, **kwargs):
        if symbol == "GC=F":
            return ingest.SpotQuote("GC=F", 3680.0, "yfinance", datetime.now(timezone.utc))
        return ingest.SpotQuote("INR=X", 90.6, "yfinance", datetime.now(timezone.utc))

    monkeypatch.setattr(ingest, "fetch_yfinance_spot", fake_yf_spot)

    res = ingest.get_live_spot_and_fx()
    assert res["xau_usd"].source == "yfinance"
    assert res["xau_usd"].price == 3680.0
    assert res["usd_inr"].source == "frankfurter"
    assert res["usd_inr"].price == 90.5
    assert res["fx_divergence"]["diverged"] is False


def test_pyth_hermes_and_swissquote_bbo_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeResp:
        def __init__(self, status_code: int, payload: object):
            self.status_code = status_code
            self._payload = payload

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise requests.HTTPError(f"HTTP {self.status_code}")

        def json(self) -> object:
            return self._payload

    now_epoch = int(datetime.now(timezone.utc).timestamp())
    pyth_payload = {
        "parsed": [
            {
                "id": ingest.PYTH_XAU_FEED_ID.replace("0x", ""),
                "price": {"price": "445025000000", "expo": -8, "publish_time": now_epoch},
            },
            {
                "id": ingest.PYTH_USD_INR_FEED_ID.replace("0x", ""),
                "price": {"price": "9125000000", "expo": -8, "publish_time": now_epoch},
            },
        ]
    }
    swissquote_payload = [
        {
            "spreadProfilePrices": [
                {"spreadProfile": "standard", "bid": 4449.5, "ask": 4450.5},
                {"spreadProfile": "prime", "bid": 4450.0, "ask": 4450.6},
            ]
        }
    ]

    monkeypatch.setattr(ingest.requests, "get", lambda *a, **k: _FakeResp(200, pyth_payload))
    pyth_res = ingest.fetch_pyth_quotes()
    assert pyth_res["XAU/USD"].source == "pyth"
    assert pyth_res["XAU/USD"].price == pytest.approx(4450.25)
    assert pyth_res["USD/INR"].source == "pyth"
    assert pyth_res["USD/INR"].price == pytest.approx(91.25)

    monkeypatch.setattr(ingest.requests, "get", lambda *a, **k: _FakeResp(200, swissquote_payload))
    sq = ingest.fetch_swissquote_xau_spot()
    assert sq.source == "swissquote"
    assert sq.price == pytest.approx(4450.0)

    # Pyth & gold-api fail -> fallback to Swissquote before yfinance
    monkeypatch.setattr(
        ingest,
        "fetch_pyth_quotes",
        lambda **kwargs: (_ for _ in ()).throw(requests.HTTPError("401")),
    )
    monkeypatch.setattr(
        ingest,
        "fetch_gold_api_spot",
        lambda **kwargs: (_ for _ in ()).throw(requests.Timeout("timeout")),
    )
    monkeypatch.setattr(ingest, "fetch_swissquote_xau_spot", lambda **kwargs: sq)
    monkeypatch.setattr(
        ingest,
        "fetch_frankfurter_usd_inr",
        lambda **kwargs: ingest.SpotQuote("USD/INR", 91.2, "frankfurter", datetime.now(timezone.utc)),
    )
    monkeypatch.setattr(
        ingest,
        "fetch_yfinance_spot",
        lambda symbol, **k: ingest.SpotQuote(symbol, 4450.0 if symbol == "GC=F" else 91.2, "yfinance", datetime.now(timezone.utc)),
    )
    res = ingest.get_live_spot_and_fx()
    assert res["xau_usd"].source == "swissquote"
    assert res["xau_usd"].price == pytest.approx(4450.0)


def test_incremental_parquet_cache(tmp_path: Path) -> None:
    cache_file = tmp_path / "market_cache.parquet"
    t1 = pd.Timestamp("2026-12-10T00:00:00Z")
    t2 = pd.Timestamp("2026-12-11T00:00:00Z")

    batch1 = pd.DataFrame(
        [
            {
                "timestamp": t1,
                "symbol": "GC=F",
                "source": "yfinance",
                "open": 2650.0,
                "high": 2660.0,
                "low": 2640.0,
                "close": 2655.0,
                "volume": 1000.0,
                "fetched_at": pd.Timestamp("2026-12-11T01:00:00Z"),
            }
        ]
    )
    ingest.update_market_cache(batch1, cache_path=cache_file)

    # Update t1 with newer fetched_at and append t2
    batch2 = pd.DataFrame(
        [
            {
                "timestamp": t1,
                "symbol": "GC=F",
                "source": "yfinance",
                "open": 2650.0,
                "high": 2660.0,
                "low": 2640.0,
                "close": 2658.0,
                "volume": 1100.0,
                "fetched_at": pd.Timestamp("2026-12-12T01:00:00Z"),
            },
            {
                "timestamp": t2,
                "symbol": "GC=F",
                "source": "yfinance",
                "open": 2658.0,
                "high": 2670.0,
                "low": 2650.0,
                "close": 2665.0,
                "volume": 1200.0,
                "fetched_at": pd.Timestamp("2026-12-12T01:00:00Z"),
            },
        ]
    )
    merged = ingest.update_market_cache(batch2, cache_path=cache_file)
    assert len(merged) == 2
    assert merged.loc[merged["timestamp"] == t1, "close"].iloc[0] == 2658.0

    reloaded = ingest.load_market_cache(cache_path=cache_file)
    assert len(reloaded) == 2
