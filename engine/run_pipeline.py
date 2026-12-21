"""Milestone 2 production inference pipeline, ledger backfill, and schema validation."""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from engine.config.constants import (
    DEFAULT_LOCAL_SPREAD_INR_PER_10G,
    GRAMS_PER_UNIT,
    GST_RATE,
    PURITY_FACTORS,
)
from engine.conformal import AdaptiveConformalCalibrator, blend_and_calibrate
from engine.ingest import (
    DEFAULT_CACHE_PATH,
    SpotQuote,
    build_daily_panel,
    fetch_ibja_rates,
    get_live_spot_and_fx,
    load_market_cache,
    sync_historical_cache,
)
from engine.model_garch import forecast_garch_fhs
from engine.model_lgbm import compute_duty_adjusted_parity_series, forecast_lgbm_quantiles
from engine.pricing import calculate_landed_price, calculate_rate_table
from engine.technicals import compute_technical_snapshot

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LEDGER_PATH = PROJECT_ROOT / "data" / "ledger.jsonl"
DEFAULT_LATEST_PATH = PROJECT_ROOT / "web" / "public" / "data" / "latest.json"
DEFAULT_SCORECARD_PATH = PROJECT_ROOT / "web" / "public" / "data" / "scorecard.json"
DEFAULT_NEWS_PATH = PROJECT_ROOT / "web" / "public" / "data" / "news.json"

FORBIDDEN_UI_JARGON: tuple[str, ...] = (
    "gjr-garch",
    "garch",
    "conformal",
    "quantile",
    "winkler",
    "fhs",
    "log-return",
    "std dev",
    "inav",
    "heteroskedasticity",
    "variance",
    "ablation",
    "ewma",
)


def _assert_no_ui_jargon(obj: Any, path: str = "root") -> None:
    """Ensure user-facing JSON payloads contain zero banned statistical jargon."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_ui_jargon(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_ui_jargon(item, f"{path}[{idx}]")
    elif isinstance(obj, str):
        lower = obj.lower()
        for term in FORBIDDEN_UI_JARGON:
            if re.search(rf"\b{re.escape(term)}\b", lower):
                raise ValueError(f"Forbidden UI jargon {term!r} found at {path}: {obj!r}")


def validate_latest_schema(payload: dict[str, Any]) -> None:
    """Validate latest.json structure, quantile nesting, 101-pt CDFs, and plain-English rules."""
    required_top = {
        "schema_version",
        "generated_at_utc",
        "spot_context",
        "rates",
        "horizons",
        "market_mood",
        "event_alert",
        "takeaway",
    }
    missing = required_top - set(payload.keys())
    if missing:
        raise ValueError(f"latest.json missing required keys: {sorted(missing)}")

    for h_key in ("1d", "7d"):
        h = payload["horizons"][h_key]
        bands = h["bands_pct"]
        if not (
            bands["safe_low"]
            <= bands["likely_low"]
            <= bands["median"]
            <= bands["likely_high"]
            <= bands["safe_high"]
        ):
            raise ValueError(f"Invalid band ordering in horizon {h_key}: {bands}")

        cdf = h["cdf_101"]
        if not isinstance(cdf, list) or len(cdf) != 101:
            raise ValueError(f"Horizon {h_key} cdf_101 must have length 101")
        if any(cdf[i] > cdf[i + 1] for i in range(100)):
            raise ValueError(f"Horizon {h_key} cdf_101 is not non-decreasing")

        for purity in PURITY_FACTORS:
            for unit in GRAMS_PER_UNIT:
                for gst_key in ("with_gst", "without_gst"):
                    r_b = h["price_bands"][gst_key][purity][unit]
                    if not (
                        r_b["safe_low"]
                        <= r_b["likely_low"]
                        <= r_b["median"]
                        <= r_b["likely_high"]
                        <= r_b["safe_high"]
                    ):
                        raise ValueError(f"Invalid INR band order for {h_key}.{gst_key}.{purity}.{unit}")

    daily_path = payload["horizons"].get("7d", {}).get("daily_path", [])
    for step in daily_path:
        b = step["bands_pct"]
        if not (b["safe_low"] <= b["likely_low"] <= b["median"] <= b["likely_high"] <= b["safe_high"]):
            raise ValueError(f"Invalid daily_path band order for day {step.get('day')}: {b}")

    # Check UI text fields specifically for jargon
    _assert_no_ui_jargon(
        {
            "market_mood": payload["market_mood"],
            "event_alert": payload["event_alert"],
            "takeaway": payload["takeaway"],
            "labels": payload.get("ui_labels", {}),
            "technicals": payload.get("technicals", {}),
        }
    )


def validate_scorecard_schema(payload: dict[str, Any]) -> None:
    """Validate scorecard.json structure and plain-English compliance."""
    required = {
        "schema_version",
        "updated_at_utc",
        "title",
        "window_days",
        "resolved_days",
        "likely_hits",
        "safe_hits",
        "likely_accuracy_pct",
        "safe_accuracy_pct",
        "avg_error_inr_10g",
        "summary_text",
        "recent_entries",
    }
    missing = required - set(payload.keys())
    if missing:
        raise ValueError(f"scorecard.json missing required keys: {sorted(missing)}")
    _assert_no_ui_jargon({"title": payload["title"], "summary_text": payload["summary_text"]})


def _load_ledger(ledger_path: Path) -> list[dict[str, Any]]:
    if not ledger_path.exists():
        return []
    entries: list[dict[str, Any]] = []
    with open(ledger_path, "r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                entries.append(json.loads(stripped))
    return entries


def _write_ledger(ledger_path: Path, entries: list[dict[str, Any]]) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger_path, "w", encoding="utf-8") as fh:
        for entry in entries:
            fh.write(json.dumps(entry, sort_keys=False) + "\n")


def backfill_ledger(
    entries: list[dict[str, Any]],
    panel: pd.DataFrame,
    calibrator: AdaptiveConformalCalibrator,
) -> list[dict[str, Any]]:
    """Backfill realized parity outcomes on prior unresolved ledger predictions."""
    if not entries or panel.empty:
        return entries

    parity = compute_duty_adjusted_parity_series(panel)
    parity_by_date = {str(ts.date()): float(val) for ts, val in parity.items()}
    latest_market_date = str(panel.index.max().date())

    updated: list[dict[str, Any]] = []
    for entry in entries:
        # Replay already-resolved conformal updates if not yet synced
        if entry.get("resolved") and "conformal_state_after" in entry:
            st = entry["conformal_state_after"]
            calibrator.q_likely = float(st.get("q_likely", calibrator.q_likely))
            calibrator.q_safe = float(st.get("q_safe", calibrator.q_safe))
            updated.append(entry)
            continue

        target_date = entry.get("target_date")
        if not entry.get("resolved") and target_date in parity_by_date and target_date <= latest_market_date:
            actual_inr = round(parity_by_date[target_date], 2)
            anchor_inr = float(entry["anchor_24k_10g"])
            actual_ret = (actual_inr / anchor_inr) - 1.0

            bands_pct = entry["bands_pct_1d"]
            q_dict = {
                "p05": float(bands_pct["safe_low"]),
                "p15": float(bands_pct["likely_low"]),
                "p50": float(bands_pct["median"]),
                "p85": float(bands_pct["likely_high"]),
                "p95": float(bands_pct["safe_high"]),
            }
            conf_res = calibrator.update(actual_ret, q_dict)

            likely_lo_inr = anchor_inr * (1.0 + q_dict["p15"])
            likely_hi_inr = anchor_inr * (1.0 + q_dict["p85"])
            safe_lo_inr = anchor_inr * (1.0 + q_dict["p05"])
            safe_hi_inr = anchor_inr * (1.0 + q_dict["p95"])
            med_inr = anchor_inr * (1.0 + q_dict["p50"])

            entry = dict(entry)
            entry["resolved"] = True
            entry["actual_24k_10g"] = actual_inr
            entry["actual_return_1d"] = round(actual_ret, 6)
            entry["error_inr_10g"] = round(abs(actual_inr - med_inr), 2)
            entry["hit_likely"] = bool(likely_lo_inr <= actual_inr <= likely_hi_inr)
            entry["hit_safe"] = bool(safe_lo_inr <= actual_inr <= safe_hi_inr)
            entry["conformal_state_after"] = {
                "q_likely": round(conf_res["q_likely"], 6),
                "q_safe": round(conf_res["q_safe"], 6),
            }
        updated.append(entry)
    return updated


def _build_inr_bands(
    xau_usd: float,
    usd_inr: float,
    bands_pct: dict[str, float],
    local_spread: float = DEFAULT_LOCAL_SPREAD_INR_PER_10G,
) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    out: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for gst_key, with_gst in (("with_gst", True), ("without_gst", False)):
        out[gst_key] = {}
        for purity in PURITY_FACTORS:
            out[gst_key][purity] = {}
            for unit in GRAMS_PER_UNIT:
                anchor = calculate_landed_price(
                    xau_usd=xau_usd,
                    usd_inr=usd_inr,
                    purity=purity,
                    unit=unit,
                    with_gst=with_gst,
                    local_spread=local_spread,
                )
                out[gst_key][purity][unit] = {
                    k: round(anchor * (1.0 + float(ret)), 2)
                    for k, ret in bands_pct.items()
                }
    return out


def _plain_english_takeaway(
    bands_1d: dict[str, float],
    vol_regime_high: bool,
    is_macro_event: bool,
    anchor_24k_10g_gst: float,
) -> str:
    lo_inr = round(anchor_24k_10g_gst * (1.0 + bands_1d["likely_low"]))
    hi_inr = round(anchor_24k_10g_gst * (1.0 + bands_1d["likely_high"]))
    if is_macro_event:
        return (
            f"Major global economic news is scheduled soon, so 24K gold may swing between "
            f"₹{lo_inr:,} and ₹{hi_inr:,} per 10g tomorrow."
        )
    if vol_regime_high:
        return (
            f"Global prices have been choppy recently; 24K gold is likely to trade between "
            f"₹{lo_inr:,} and ₹{hi_inr:,} per 10g tomorrow."
        )
    return (
        f"Gold markets look steady right now, with 24K rates likely to stay between "
        f"₹{lo_inr:,} and ₹{hi_inr:,} per 10g tomorrow."
    )


def build_scorecard(entries: list[dict[str, Any]], now_utc: datetime) -> dict[str, Any]:
    """Create schema-validated scorecard.json from last 30 resolved ledger entries (1 per target_date)."""
    by_target_date: dict[str, dict[str, Any]] = {}
    passthrough: list[dict[str, Any]] = []
    for entry in entries:
        if not entry.get("resolved"):
            continue
        tdate = entry.get("target_date")
        if isinstance(tdate, str) and tdate:
            by_target_date[tdate] = entry
        else:
            passthrough.append(entry)

    resolved = [by_target_date[d] for d in sorted(by_target_date)] + passthrough
    recent = resolved[-30:]
    n_res = len(recent)
    likely_hits = sum(1 for e in recent if e.get("hit_likely"))
    safe_hits = sum(1 for e in recent if e.get("hit_safe"))
    avg_err = (
        round(sum(float(e.get("error_inr_10g", 0.0)) for e in recent) / n_res, 2)
        if n_res > 0
        else None
    )
    likely_pct = round((likely_hits / n_res) * 100.0, 1) if n_res > 0 else None
    safe_pct = round((safe_hits / n_res) * 100.0, 1) if n_res > 0 else None

    if n_res > 0:
        summary_text = f"{likely_hits} of {n_res} days landed inside our Likely Range"
    else:
        summary_text = "Tracking started today — accuracy results will appear after tomorrow's close"

    payload = {
        "schema_version": "1.0",
        "updated_at_utc": now_utc.isoformat(),
        "title": "Accuracy Track Record (Last 30 Days)",
        "window_days": 30,
        "resolved_days": n_res,
        "likely_hits": likely_hits,
        "safe_hits": safe_hits,
        "likely_accuracy_pct": likely_pct,
        "safe_accuracy_pct": safe_pct,
        "avg_error_inr_10g": avg_err,
        "summary_text": summary_text,
        "recent_entries": [
            {
                "date": e.get("target_date"),
                "predicted_median_24k_10g": e.get("predicted_median_24k_10g"),
                "actual_24k_10g": e.get("actual_24k_10g"),
                "hit_likely": e.get("hit_likely"),
                "hit_safe": e.get("hit_safe"),
                "error_inr_10g": e.get("error_inr_10g"),
            }
            for e in recent
        ],
    }
    validate_scorecard_schema(payload)
    return payload


def _build_daily_7d_path(
    now_utc: datetime,
    garch_daily: tuple[dict[str, float], ...],
    lgbm_1d: dict[str, float],
    lgbm_7d: dict[str, float],
    calibrator: AdaptiveConformalCalibrator,
    is_macro_event: bool,
    garch_weight: float,
    xau_usd: float,
    usd_inr: float,
) -> list[dict[str, Any]]:
    """Build real Day 1..Day 7 forecast entries from GARCH-FHS trajectories + LGBM + Conformal."""
    if len(garch_daily) < 7:
        return []
    out: list[dict[str, Any]] = []
    sqrt1 = 1.0
    sqrt7 = 7.0 ** 0.5
    cur_ts = pd.Timestamp(now_utc.date(), tz="UTC")

    for day in range(1, 8):
        cur_ts += pd.Timedelta(days=1)
        while cur_ts.day_of_week >= 5:
            cur_ts += pd.Timedelta(days=1)

        frac = (day ** 0.5 - sqrt1) / (sqrt7 - sqrt1)
        lgbm_h = {
            k: float(lgbm_1d[k]) + (float(lgbm_7d[k]) - float(lgbm_1d[k])) * frac
            for k in ("p05", "p15", "p50", "p85", "p95")
        }
        q_h, _ = blend_and_calibrate(
            garch_daily[day - 1],
            lgbm_h,
            calibrator=calibrator,
            is_macro_event=is_macro_event,
            horizon_days=day,
            garch_weight=garch_weight,
        )
        bands_pct_h = {
            "safe_low": round(q_h["p05"], 6),
            "likely_low": round(q_h["p15"], 6),
            "median": round(q_h["p50"], 6),
            "likely_high": round(q_h["p85"], 6),
            "safe_high": round(q_h["p95"], 6),
        }
        out.append(
            {
                "day": day,
                "date": str(cur_ts.date()),
                "bands_pct": bands_pct_h,
                "price_bands": _build_inr_bands(xau_usd, usd_inr, bands_pct_h),
            }
        )
    return out


def run_pipeline(
    cache_path: Path = DEFAULT_CACHE_PATH,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    latest_path: Path = DEFAULT_LATEST_PATH,
    scorecard_path: Path = DEFAULT_SCORECARD_PATH,
    news_path: Path = DEFAULT_NEWS_PATH,
    refresh_cache: bool = True,
    use_live_quotes: bool = True,
    include_news: bool | None = None,
    garch_weight: float = 0.35,
) -> dict[str, Any]:
    """Run full Milestone 2 forecast, ledger backfill, and JSON emission."""
    now_utc = datetime.now(timezone.utc)

    if refresh_cache or not cache_path.exists():
        cache_df = sync_historical_cache(years=5, cache_path=cache_path)
    else:
        cache_df = load_market_cache(cache_path)

    panel = build_daily_panel(cache_df)
    if panel.empty:
        raise RuntimeError("Daily market panel is empty; run ingest --sync-cache first")

    if use_live_quotes:
        live = get_live_spot_and_fx(
            xau_history=panel["xau_close"].iloc[-60:],
            fx_history=panel["usd_inr"].iloc[-60:],
        )
        xau_quote: SpotQuote = live["xau_usd"]
        fx_quote: SpotQuote = live["usd_inr"]
        divergence_warning = live["xau_divergence"]["warning"]
    else:
        last_ts = pd.Timestamp(panel.index.max()).to_pydatetime()
        xau_quote = SpotQuote("XAU/USD", float(panel["xau_close"].iloc[-1]), "cache", last_ts)
        fx_quote = SpotQuote("USD/INR", float(panel["usd_inr"].iloc[-1]), "cache", last_ts)
        divergence_warning = None

    try:
        ibja = fetch_ibja_rates(
            xau_usd_fallback=xau_quote.price,
            usd_inr_fallback=fx_quote.price,
        )
    except Exception:
        ibja = None

    # Ledger load + backfill prior entries + recover conformal state
    calibrator = AdaptiveConformalCalibrator(
        eta_likely=0.0008,
        eta_safe=0.0012,
        event_widen_multiplier=1.10,
        event_extra_margin=0.0010,
    )
    ledger_entries = _load_ledger(ledger_path)
    ledger_entries = backfill_ledger(ledger_entries, panel, calibrator)

    # Fit Hybrid Quant Core
    utc_hour = now_utc.hour + now_utc.minute / 60.0
    garch_fc = forecast_garch_fhs(
        xau_series=panel["xau_close"],
        fx_series=panel["usd_inr"],
        n_paths=10_000,
        current_utc_hour=utc_hour,
        apply_clock_lag=True,
    )
    lgbm_fc = forecast_lgbm_quantiles(panel)

    q_1d, cdf_1d = blend_and_calibrate(
        garch_fc.quantiles_1d,
        lgbm_fc.quantiles_1d,
        calibrator=calibrator,
        is_macro_event=lgbm_fc.is_macro_event,
        horizon_days=1,
        garch_weight=garch_weight,
    )
    q_7d, cdf_7d = blend_and_calibrate(
        garch_fc.quantiles_7d,
        lgbm_fc.quantiles_7d,
        calibrator=calibrator,
        is_macro_event=lgbm_fc.is_macro_event,
        horizon_days=7,
        garch_weight=garch_weight,
    )

    bands_pct_1d = {
        "safe_low": round(q_1d["p05"], 6),
        "likely_low": round(q_1d["p15"], 6),
        "median": round(q_1d["p50"], 6),
        "likely_high": round(q_1d["p85"], 6),
        "safe_high": round(q_1d["p95"], 6),
    }
    bands_pct_7d = {
        "safe_low": round(q_7d["p05"], 6),
        "likely_low": round(q_7d["p15"], 6),
        "median": round(q_7d["p50"], 6),
        "likely_high": round(q_7d["p85"], 6),
        "safe_high": round(q_7d["p95"], 6),
    }

    rates_now = calculate_rate_table(xau_usd=xau_quote.price, usd_inr=fx_quote.price)
    prev_xau = float(panel["xau_close"].iloc[-2]) if len(panel) >= 2 else xau_quote.price
    overnight_xau_pct = round(((xau_quote.price / prev_xau) - 1.0) * 100.0, 2)

    mood_label = "Big Swings Expected" if garch_fc.vol_regime_high else "Calm Market"
    event_alert = (
        "Major News Event Tonight (Prices may jump)" if lgbm_fc.is_macro_event else None
    )
    anchor_24k_10g_base = rates_now["without_gst"]["24K"]["10g"]
    anchor_24k_10g_gst = rates_now["with_gst"]["24K"]["10g"]

    latest_payload: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at_utc": now_utc.isoformat(),
        "ui_labels": {
            "likely_band": "Likely Range",
            "safe_band": "Safe Outer Range",
        },
        "spot_context": {
            "xau_usd": round(xau_quote.price, 2),
            "xau_source": xau_quote.source,
            "usd_inr": round(fx_quote.price, 4),
            "fx_source": fx_quote.source,
            "overnight_global_shift_pct": overnight_xau_pct,
            "gst_rate": GST_RATE,
            "ibja_reference_24k_10g": ibja["24K"]["latest"] if ibja else None,
            "ibja_source": ibja["source"] if ibja else None,
            "spot_divergence_warning": divergence_warning,
        },
        "rates": rates_now,
        "market_mood": mood_label,
        "event_alert": event_alert,
        "takeaway": _plain_english_takeaway(
            bands_pct_1d,
            vol_regime_high=garch_fc.vol_regime_high,
            is_macro_event=lgbm_fc.is_macro_event,
            anchor_24k_10g_gst=anchor_24k_10g_gst,
        ),
        "horizons": {
            "1d": {
                "label": "Tomorrow",
                "bands_pct": bands_pct_1d,
                "cdf_101": cdf_1d,
                "price_bands": _build_inr_bands(xau_quote.price, fx_quote.price, bands_pct_1d),
            },
            "7d": {
                "label": "7 Days",
                "bands_pct": bands_pct_7d,
                "cdf_101": cdf_7d,
                "price_bands": _build_inr_bands(xau_quote.price, fx_quote.price, bands_pct_7d),
                "daily_path": _build_daily_7d_path(
                    now_utc=now_utc,
                    garch_daily=garch_fc.daily_quantiles_7d,
                    lgbm_1d=lgbm_fc.quantiles_1d,
                    lgbm_7d=lgbm_fc.quantiles_7d,
                    calibrator=calibrator,
                    is_macro_event=lgbm_fc.is_macro_event,
                    garch_weight=garch_weight,
                    xau_usd=xau_quote.price,
                    usd_inr=fx_quote.price,
                ),
            },
        },
        "technicals": compute_technical_snapshot(panel),
    }

    validate_latest_schema(latest_payload)

    # Determine next trading target date (next weekday after today UTC date)
    pred_date = now_utc.date()
    target_ts = pd.Timestamp(pred_date, tz="UTC") + pd.Timedelta(days=1)
    while target_ts.day_of_week >= 5:
        target_ts += pd.Timedelta(days=1)
    target_date_str = str(target_ts.date())

    today_entry = {
        "prediction_date": str(pred_date),
        "target_date": target_date_str,
        "generated_at_utc": now_utc.isoformat(),
        "xau_usd": round(xau_quote.price, 2),
        "usd_inr": round(fx_quote.price, 4),
        "sources": {"xau": xau_quote.source, "fx": fx_quote.source},
        "anchor_24k_10g": anchor_24k_10g_base,
        "predicted_median_24k_10g": round(anchor_24k_10g_base * (1.0 + bands_pct_1d["median"]), 2),
        "bands_pct_1d": bands_pct_1d,
        "regime": mood_label,
        "is_macro_event": lgbm_fc.is_macro_event,
        "conformal_state_before": {
            "q_likely": round(calibrator.q_likely, 6),
            "q_safe": round(calibrator.q_safe, 6),
        },
        "resolved": False,
    }

    # Replace any existing unresolved entry for same prediction_date to avoid duplicates on re-run
    ledger_entries = [
        e for e in ledger_entries if not (e.get("prediction_date") == str(pred_date) and not e.get("resolved"))
    ]
    ledger_entries.append(today_entry)
    _write_ledger(ledger_path, ledger_entries)

    scorecard_payload = build_scorecard(ledger_entries, now_utc)

    latest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(latest_path, "w", encoding="utf-8") as fh:
        json.dump(latest_payload, fh, indent=2)

    scorecard_path.parent.mkdir(parents=True, exist_ok=True)
    with open(scorecard_path, "w", encoding="utf-8") as fh:
        json.dump(scorecard_payload, fh, indent=2)

    run_news = use_live_quotes if include_news is None else include_news
    news_payload = None
    if run_news:
        from engine.news_pipeline import run_news_pipeline

        news_payload = run_news_pipeline(output_path=news_path)

    return {
        "latest": latest_payload,
        "scorecard": scorecard_payload,
        "news": news_payload,
        "ledger_count": len(ledger_entries),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Milestone 2 production forecast pipeline")
    parser.add_argument(
        "--no-refresh",
        action="store_true",
        help="Use existing market_cache.parquet without network cache sync.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use cached prices instead of live API spot/FX quotes.",
    )
    parser.add_argument(
        "--no-news",
        action="store_true",
        help="Skip news_pipeline execution (used when news runs on its own schedule).",
    )
    args = parser.parse_args()
    res = run_pipeline(
        refresh_cache=not args.no_refresh,
        use_live_quotes=not args.offline,
        include_news=False if args.no_news else None,
    )
    news_note = (
        f", news.json ({len(res['news']['india'])} IN / {len(res['news']['global'])} Global)"
        if res.get("news") is not None
        else ""
    )
    print(
        f"Pipeline complete: emitted latest.json, scorecard.json{news_note} "
        f"(ledger entries: {res['ledger_count']})."
    )


if __name__ == "__main__":
    main()
