"""Deterministic technical indicators, pivot S/R levels, and macro snapshot."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
import pandas as pd

from engine.model_lgbm import compute_duty_adjusted_parity_series

SignalDirection = Literal["Bullish", "Neutral", "Bearish"]


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Compute Wilder-smoothed Relative Strength Index (0..100)."""
    clean = pd.to_numeric(series, errors="coerce").astype(float)
    delta = clean.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.where(avg_loss > 0.0, 100.0).where(avg_gain.notna() & avg_loss.notna())


def compute_macd(
    series: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return (macd_line, signal_line, histogram)."""
    clean = pd.to_numeric(series, errors="coerce").astype(float)
    ema_fast = clean.ewm(span=fast, adjust=False).mean()
    ema_slow = clean.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - signal_line
    return macd_line, signal_line, hist


def compute_stochastic_k(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    k_period: int = 14,
    smooth_k: int = 3,
) -> pd.Series:
    """Compute smoothed %K stochastic oscillator (0..100)."""
    lowest_low = pd.to_numeric(low, errors="coerce").rolling(k_period, min_periods=5).min()
    highest_high = pd.to_numeric(high, errors="coerce").rolling(k_period, min_periods=5).max()
    denom = (highest_high - lowest_low).replace(0.0, np.nan)
    raw_k = 100.0 * (pd.to_numeric(close, errors="coerce") - lowest_low) / denom
    return raw_k.rolling(smooth_k, min_periods=1).mean()


def compute_classic_pivots(high: float, low: float, close: float) -> dict[str, float]:
    """Compute Classic Floor Pivot, Support (S1..S3), and Resistance (R1..R3)."""
    pivot = (high + low + close) / 3.0
    rng = max(0.0, high - low)
    r1 = 2.0 * pivot - low
    s1 = 2.0 * pivot - high
    r2 = pivot + rng
    s2 = pivot - rng
    r3 = high + 2.0 * (pivot - low)
    s3 = low - 2.0 * (high - pivot)
    return {
        "s3": s3,
        "s2": s2,
        "s1": s1,
        "pivot": pivot,
        "r1": r1,
        "r2": r2,
        "r3": r3,
    }


def _classify_summary(bullish: int, bearish: int, total: int) -> str:
    if total <= 0:
        return "Neutral"
    score = (bullish - bearish) / total
    if score >= 0.55:
        return "Strong Bullish"
    if score >= 0.18:
        return "Bullish"
    if score <= -0.55:
        return "Strong Bearish"
    if score <= -0.18:
        return "Bearish"
    return "Neutral"


def _safe_float(val: Any) -> float | None:
    try:
        num = float(val)
        return num if math.isfinite(num) else None
    except Exception:
        return None


def compute_technical_snapshot(panel: pd.DataFrame) -> dict[str, Any]:
    """Build Pro-Trader technical summary, oscillators, MAs, S/R pivots, and macro pulse.

    All price levels are stored as relative `pct_from_spot` offsets so the frontend can
    scale them cleanly onto live parity quotes for any purity (24K/22K/18K), unit, or GST mode.
    """
    if panel.empty or "xau_close" not in panel or "usd_inr" not in panel:
        raise ValueError("Panel must contain xau_close and usd_inr columns")

    df = panel.sort_index().copy()
    parity = compute_duty_adjusted_parity_series(df).ffill()
    spot_now = float(parity.iloc[-1])

    # Build OHLC parity approximations using XAU intraday range ratio * spot parity
    xau_c = pd.to_numeric(df["xau_close"], errors="coerce").ffill()
    xau_h = pd.to_numeric(df.get("xau_high", xau_c), errors="coerce").fillna(xau_c)
    xau_l = pd.to_numeric(df.get("xau_low", xau_c), errors="coerce").fillna(xau_c)

    parity_h = parity * (xau_h / xau_c).clip(lower=1.0)
    parity_l = parity * (xau_l / xau_c).clip(upper=1.0)

    # Previous completed session H/L/C for classic pivots
    ref_idx = -2 if len(df) >= 2 else -1
    pivots = compute_classic_pivots(
        high=float(parity_h.iloc[ref_idx]),
        low=float(parity_l.iloc[ref_idx]),
        close=float(parity.iloc[ref_idx]),
    )

    high_20d = float(parity_h.tail(20).max())
    low_20d = float(parity_l.tail(20).min())
    high_52w = float(parity_h.tail(252).max())
    low_52w = float(parity_l.tail(252).min())

    def _pct_offset(level_price: float) -> float:
        return round((level_price / spot_now) - 1.0, 6)

    pivot_levels = {k: _pct_offset(v) for k, v in pivots.items()}
    range_levels = {
        "high_20d": _pct_offset(high_20d),
        "low_20d": _pct_offset(low_20d),
        "high_52w": _pct_offset(high_52w),
        "low_52w": _pct_offset(low_52w),
    }

    # Oscillators
    rsi_series = compute_rsi(parity, period=14)
    rsi_val = _safe_float(rsi_series.iloc[-1]) or 50.0
    if rsi_val >= 70.0:
        rsi_sig: SignalDirection = "Bearish"  # Overbought pullback risk
        rsi_note = "Overbought"
    elif rsi_val <= 30.0:
        rsi_sig = "Bullish"  # Oversold bounce setup
        rsi_note = "Oversold"
    elif rsi_val >= 55.0:
        rsi_sig = "Bullish"
        rsi_note = "Positive Momentum"
    elif rsi_val <= 45.0:
        rsi_sig = "Bearish"
        rsi_note = "Soft Momentum"
    else:
        rsi_sig = "Neutral"
        rsi_note = "Balanced"

    macd_line, signal_line, macd_hist = compute_macd(parity)
    macd_val = _safe_float(macd_line.iloc[-1]) or 0.0
    sig_val = _safe_float(signal_line.iloc[-1]) or 0.0
    hist_val = _safe_float(macd_hist.iloc[-1]) or 0.0
    if macd_val > sig_val and hist_val > 0:
        macd_sig: SignalDirection = "Bullish"
        macd_note = "Above Signal"
    elif macd_val < sig_val and hist_val < 0:
        macd_sig = "Bearish"
        macd_note = "Below Signal"
    else:
        macd_sig = "Neutral"
        macd_note = "Flat Crossover"

    stoch_k = compute_stochastic_k(parity_h, parity_l, parity)
    stoch_val = _safe_float(stoch_k.iloc[-1]) or 50.0
    if stoch_val >= 80.0:
        stoch_sig: SignalDirection = "Bearish"
        stoch_note = "Overbought"
    elif stoch_val <= 20.0:
        stoch_sig = "Bullish"
        stoch_note = "Oversold"
    else:
        stoch_sig = "Neutral"
        stoch_note = "Mid-Range"

    roc_10 = 0.0
    if len(parity) > 10 and float(parity.iloc[-11]) > 0:
        roc_10 = ((spot_now / float(parity.iloc[-11])) - 1.0) * 100.0
    if roc_10 >= 0.6:
        roc_sig: SignalDirection = "Bullish"
    elif roc_10 <= -0.6:
        roc_sig = "Bearish"
    else:
        roc_sig = "Neutral"

    oscillators = [
        {
            "name": "RSI (14)",
            "value": f"{rsi_val:.1f}",
            "note": rsi_note,
            "signal": rsi_sig,
        },
        {
            "name": "MACD (12, 26, 9)",
            "value": f"{hist_val:+.0f}",
            "note": macd_note,
            "signal": macd_sig,
        },
        {
            "name": "Stochastic (14, 3)",
            "value": f"{stoch_val:.1f}",
            "note": stoch_note,
            "signal": stoch_sig,
        },
        {
            "name": "10-Day Momentum",
            "value": f"{roc_10:+.2f}%",
            "note": "10-session shift",
            "signal": roc_sig,
        },
    ]

    # Moving Averages Ladder (SMA & EMA across key trader horizons)
    moving_averages: list[dict[str, Any]] = []
    for window in (5, 10, 20, 50, 100, 200):
        if len(parity) < min(window, 5):
            continue
        sma_val = float(parity.rolling(window, min_periods=min(window, 5)).mean().iloc[-1])
        ema_val = float(parity.ewm(span=window, adjust=False).mean().iloc[-1])
        pct_sma = _pct_offset(sma_val)
        pct_ema = _pct_offset(ema_val)
        ma_sig: SignalDirection = (
            "Bullish" if spot_now > sma_val * 1.0005 else "Bearish" if spot_now < sma_val * 0.9995 else "Neutral"
        )
        moving_averages.append(
            {
                "period": f"{window}D",
                "sma_pct_from_spot": pct_sma,
                "ema_pct_from_spot": pct_ema,
                "signal": ma_sig,
            }
        )

    osc_counts = {
        "bullish": sum(1 for o in oscillators if o["signal"] == "Bullish"),
        "neutral": sum(1 for o in oscillators if o["signal"] == "Neutral"),
        "bearish": sum(1 for o in oscillators if o["signal"] == "Bearish"),
    }
    ma_counts = {
        "bullish": sum(1 for m in moving_averages if m["signal"] == "Bullish"),
        "neutral": sum(1 for m in moving_averages if m["signal"] == "Neutral"),
        "bearish": sum(1 for m in moving_averages if m["signal"] == "Bearish"),
    }

    total_votes = len(oscillators) + len(moving_averages)
    total_bull = osc_counts["bullish"] + ma_counts["bullish"]
    total_bear = osc_counts["bearish"] + ma_counts["bearish"]

    # Macro & Cross-Market Pulse
    dxy_val = _safe_float(df["dx_y_nyb"].ffill().iloc[-1]) if "dx_y_nyb" in df else None
    real_yield_val = _safe_float(df["dfii10"].ffill().iloc[-1]) if "dfii10" in df else None
    vix_val = _safe_float(df["vix"].ffill().iloc[-1]) if "vix" in df else None
    xag_val = _safe_float(df["xag_usd"].ffill().iloc[-1]) if "xag_usd" in df else None
    gsr = round(float(xau_c.iloc[-1]) / xag_val, 2) if (xag_val and xag_val > 0) else None

    nifty_5d_pct = None
    if "nsei" in df and df["nsei"].dropna().shape[0] > 5:
        nsei_clean = df["nsei"].dropna()
        nifty_5d_pct = round(((float(nsei_clean.iloc[-1]) / float(nsei_clean.iloc[-6])) - 1.0) * 100.0, 2)

    etf_premium_pct = None
    if "goldbees_ns" in df and df["goldbees_ns"].dropna().shape[0] > 5:
        gb = df["goldbees_ns"].dropna()
        # Compare 5-day domestic ETF move vs 5-day landed parity move
        if len(parity) > 5:
            gb_5d = (float(gb.iloc[-1]) / float(gb.iloc[-6])) - 1.0
            par_5d = (spot_now / float(parity.iloc[-6])) - 1.0
            etf_premium_pct = round((gb_5d - par_5d) * 100.0, 2)

    return {
        "summary": {
            "overall_signal": _classify_summary(total_bull, total_bear, total_votes),
            "oscillator_signal": _classify_summary(
                osc_counts["bullish"], osc_counts["bearish"], len(oscillators)
            ),
            "moving_average_signal": _classify_summary(
                ma_counts["bullish"], ma_counts["bearish"], len(moving_averages)
            ),
            "osc_counts": osc_counts,
            "ma_counts": ma_counts,
        },
        "pivots_pct_from_spot": pivot_levels,
        "range_pct_from_spot": range_levels,
        "oscillators": oscillators,
        "moving_averages": moving_averages,
        "macro_pulse": {
            "dxy": round(dxy_val, 2) if dxy_val is not None else None,
            "real_yield_10y_pct": round(real_yield_val, 2) if real_yield_val is not None else None,
            "vix": round(vix_val, 2) if vix_val is not None else None,
            "gold_silver_ratio": gsr,
            "nifty_5d_pct": nifty_5d_pct,
            "etf_spread_5d_pct": etf_premium_pct,
        },
    }
