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

from engine.basis_kalman import (
    DEFAULT_BASIS_STATE_PATH,
    load_or_bootstrap_basis_filter,
    save_basis_state,
)
from engine.config.constants import (
    DEFAULT_LOCAL_SPREAD_INR_PER_10G,
    GRAMS_PER_UNIT,
    GST_RATE,
    PURITY_FACTORS,
)
from engine.conformal import (
    AdaptiveConformalCalibrator,
    BoundedAdditiveHpdCalibrator,
    CqrRwcCalibrator,
    blend_and_calibrate,
)
from engine.ingest import (
    DEFAULT_CACHE_PATH,
    SpotQuote,
    build_daily_panel,
    fetch_ibja_rates,
    get_live_spot_and_fx,
    load_market_cache,
    sync_historical_cache,
)
from engine.intraday_features import (
    MIN_INTRADAY_MULTIPLIER,
    build_intraday_sparkline,
    load_or_calibrate_next_fix_profile,
    sync_intraday_features,
)
from engine.model_garch import forecast_garch_fhs
from engine.model_lgbm import (
    EXTENDED_QUANTILE_ALPHAS,
    EXTENDED_QUANTILE_NAMES,
    align_features_strictly_utc,
    build_features_and_targets,
    compute_duty_adjusted_parity_series,
    compute_online_hedge_weights,
    fit_dual_quantile_learners,
    forecast_lgbm_quantiles,
    load_calendar,
    predict_dual_quantile_learners,
    quantiles_to_cdf_101,
)
from engine.model_vol import MIN_SIGMA_FLOOR, estimate_causal_vol_backbone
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
        if "core_low" in bands and "core_high" in bands:
            if not (bands["likely_low"] <= bands["core_low"] <= bands["median"] <= bands["core_high"] <= bands["likely_high"]):
                raise ValueError(f"Invalid 50% core band ordering in horizon {h_key}: {bands}")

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
                    if "core_low" in r_b and "core_high" in r_b:
                        if not (r_b["likely_low"] <= r_b["core_low"] <= r_b["median"] <= r_b["core_high"] <= r_b["likely_high"]):
                            raise ValueError(f"Invalid 50% core INR band order for {h_key}.{gst_key}.{purity}.{unit}")

    daily_path = payload["horizons"].get("7d", {}).get("daily_path", [])
    for step in daily_path:
        b = step["bands_pct"]
        if not (b["safe_low"] <= b["likely_low"] <= b["median"] <= b["likely_high"] <= b["safe_high"]):
            raise ValueError(f"Invalid daily_path band order for day {step.get('day')}: {b}")

    # Validate optional additive intraday hourly multiplier curve when present
    h1d = payload["horizons"]["1d"]
    if "remaining_vol_multiplier_by_utc_hour" in h1d:
        mults = h1d["remaining_vol_multiplier_by_utc_hour"]
        if not isinstance(mults, list) or len(mults) != 24:
            raise ValueError("remaining_vol_multiplier_by_utc_hour must be a 24-element list")
        if not all(MIN_INTRADAY_MULTIPLIER <= float(m) <= 1.00 for m in mults):
            raise ValueError(f"remaining_vol_multiplier_by_utc_hour values must lie in [{MIN_INTRADAY_MULTIPLIER}, 1.00]")

    if "intraday_sparkline" in payload:
        spark = payload["intraday_sparkline"]
        if not isinstance(spark, list) or len(spark) > 36:
            raise ValueError("intraday_sparkline must be a list of at most 36 points")
        for pt in spark:
            if not isinstance(pt, dict) or not isinstance(pt.get("ts_utc"), str):
                raise ValueError(f"Invalid intraday_sparkline entry: {pt}")
            val = float(pt.get("rate_24k_10g_base", 0.0))
            if val <= 0:
                raise ValueError(f"intraday_sparkline rate must be positive: {pt}")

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
    calibrator: AdaptiveConformalCalibrator | CqrRwcCalibrator | BoundedAdditiveHpdCalibrator,
) -> list[dict[str, Any]]:
    """Backfill realized parity outcomes on prior unresolved ledger predictions."""
    if not entries or panel.empty:
        return entries

    parity = compute_duty_adjusted_parity_series(panel)
    parity_ret = (parity / parity.shift(1)) - 1.0
    parity_vol_22 = parity_ret.rolling(22, min_periods=5).std().shift(1).clip(lower=MIN_SIGMA_FLOOR).fillna(0.008)
    parity_by_date = {str(ts.date()): float(val) for ts, val in parity.items()}
    vol_by_date = {str(ts.date()): float(val) for ts, val in parity_vol_22.items()}
    latest_market_date = str(panel.index.max().date())

    updated: list[dict[str, Any]] = []
    for entry in entries:
        # Replay already-resolved conformal updates if not yet synced
        if entry.get("resolved"):
            if isinstance(calibrator, BoundedAdditiveHpdCalibrator):
                actual_ret = entry.get("actual_return_1d")
                eval_pct = entry.get("bands_pct_1d")
                base_pct = entry.get("base_bands_pct_1d") or eval_pct
                if actual_ret is not None and isinstance(base_pct, dict) and isinstance(eval_pct, dict):
                    pre_q = {
                        "p05": float(base_pct["safe_low"]),
                        "p15": float(base_pct["likely_low"]),
                        "p50": float(base_pct["median"]),
                        "p85": float(base_pct["likely_high"]),
                        "p95": float(base_pct["safe_high"]),
                    }
                    eval_q = {
                        "p05": float(eval_pct["safe_low"]),
                        "p15": float(eval_pct["likely_low"]),
                        "p50": float(eval_pct["median"]),
                        "p85": float(eval_pct["likely_high"]),
                        "p95": float(eval_pct["safe_high"]),
                    }
                    calibrator.update(float(actual_ret), pre_q, calibrated_quantiles=eval_q)
            elif isinstance(calibrator, CqrRwcCalibrator):
                actual_ret = entry.get("actual_return_1d")
                bands_pct = entry.get("bands_pct_1d")
                tdate = str(entry.get("target_date") or "")
                sig_i = float(entry.get("sigma_hat") or vol_by_date.get(tdate, 0.008))
                if actual_ret is not None and isinstance(bands_pct, dict):
                    q_dict = {
                        "p05": float(bands_pct["safe_low"]),
                        "p15": float(bands_pct["likely_low"]),
                        "p50": float(bands_pct["median"]),
                        "p85": float(bands_pct["likely_high"]),
                        "p95": float(bands_pct["safe_high"]),
                    }
                    base_pct = entry.get("base_bands_pct_1d") or bands_pct
                    base_q = {
                        "p05": float(base_pct["safe_low"]),
                        "p15": float(base_pct["likely_low"]),
                        "p50": float(base_pct["median"]),
                        "p85": float(base_pct["likely_high"]),
                        "p95": float(base_pct["safe_high"]),
                    }
                    calibrator.update(float(actual_ret), base_q, q_dict, sigma_hat=sig_i)
            elif "conformal_state_after" in entry:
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
            if isinstance(calibrator, BoundedAdditiveHpdCalibrator):
                base_pct = entry.get("base_bands_pct_1d") or bands_pct
                pre_q = {
                    "p05": float(base_pct["safe_low"]),
                    "p15": float(base_pct["likely_low"]),
                    "p50": float(base_pct["median"]),
                    "p85": float(base_pct["likely_high"]),
                    "p95": float(base_pct["safe_high"]),
                }
                conf_res = calibrator.update(actual_ret, pre_q, calibrated_quantiles=q_dict)
                state_after = {
                    "trim_likely": round(conf_res["trim_likely"], 6),
                    "trim_safe": round(conf_res["trim_safe"], 6),
                }
            elif isinstance(calibrator, CqrRwcCalibrator):
                sig_i = float(entry.get("sigma_hat") or vol_by_date.get(str(target_date), 0.008))
                base_pct = entry.get("base_bands_pct_1d") or bands_pct
                base_q = {
                    "p05": float(base_pct["safe_low"]),
                    "p15": float(base_pct["likely_low"]),
                    "p50": float(base_pct["median"]),
                    "p85": float(base_pct["likely_high"]),
                    "p95": float(base_pct["safe_high"]),
                }
                conf_res = calibrator.update(actual_ret, base_q, q_dict, sigma_hat=sig_i)
                state_after = {
                    "pid_likely": round(conf_res["pid_likely"], 6),
                    "pid_safe": round(conf_res["pid_safe"], 6),
                }
            else:
                conf_res = calibrator.update(actual_ret, q_dict)
                state_after = {
                    "q_likely": round(conf_res["q_likely"], 6),
                    "q_safe": round(conf_res["q_safe"], 6),
                }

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
            entry["conformal_state_after"] = state_after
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
    calibrator: AdaptiveConformalCalibrator | CqrRwcCalibrator | BoundedAdditiveHpdCalibrator,
    is_macro_event: bool,
    garch_weight: float,
    xau_usd: float,
    usd_inr: float,
    sigma_hat: float = 0.008,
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
            sigma_hat=sigma_hat,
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


def _compute_oof_hedge_and_warmstart(
    panel: pd.DataFrame,
    calibrator: BoundedAdditiveHpdCalibrator,
    garch_fc: Any,
    window: int = 60,
) -> tuple[float, float, float]:
    """Compute leak-free trailing-60d Hedge weights and warm-start BoundedAdditiveHpd residuals."""
    default_w = (0.34, 0.33, 0.33)
    if len(panel) < 180:
        return default_w

    cal = load_calendar()
    X_all, y_1d, _ = build_features_and_targets(panel, calendar_data=cal, target_decision_hour_utc=6.5)
    valid_idx = y_1d.dropna().index
    if len(valid_idx) < 160:
        return default_w

    X_v = X_all.loc[valid_idx]
    y_v = y_1d.loc[valid_idx]
    clean_panel = panel.sort_index().copy()
    clean_panel.index = pd.to_datetime(clean_panel.index, utc=True)
    obs_v = align_features_strictly_utc(clean_panel, target_decision_hour_utc=6.5).loc[valid_idx]

    eval_win = min(120, max(window, len(valid_idx) - 80))
    split = len(valid_idx) - eval_win
    sigma_full, _, _ = estimate_causal_vol_backbone(obs_v, y_v, train_end_pos=split)
    bundle = fit_dual_quantile_learners(
        X_v.iloc[:split],
        y_v.iloc[:split],
        sigma_full.iloc[:split],
        alphas=EXTENDED_QUANTILE_ALPHAS,
        names=EXTENDED_QUANTILE_NAMES,
    )
    lgbm_oof, lin_oof = predict_dual_quantile_learners(bundle, X_v.iloc[split:], sigma_full.iloc[split:])

    sig_tail = sigma_full.iloc[split:].to_numpy(dtype=float)
    z_garch = {
        k: float(garch_fc.quantiles_1d_ext[k]) / max(MIN_SIGMA_FLOOR, garch_fc.cond_daily_vol_pct / 100.0)
        for k in EXTENDED_QUANTILE_NAMES
    }
    garch_oof = {k: sig_tail * z_garch[k] for k in EXTENDED_QUANTILE_NAMES}
    lgbm_dict = {k: lgbm_oof[k].to_numpy(dtype=float) for k in EXTENDED_QUANTILE_NAMES}
    lin_dict = {k: lin_oof[k].to_numpy(dtype=float) for k in EXTENDED_QUANTILE_NAMES}

    y_tail = y_v.iloc[split:].to_numpy(dtype=float)
    w = compute_online_hedge_weights(
        realized_returns=y_tail[-window:],
        sigma_values=sig_tail[-window:],
        learner_preds=[
            {k: v[-window:] for k, v in garch_oof.items()},
            {k: v[-window:] for k, v in lgbm_dict.items()},
            {k: v[-window:] for k, v in lin_dict.items()},
        ],
        window=window,
        eta=2.0,
        min_weight=0.10,
    )
    weights = (float(w[0]), float(w[1]), float(w[2]))

    # Warm-start trailing 120d residual buffer when ledger has < 20 resolved entries
    if len(calibrator.residuals_likely) < 20:
        for i in range(len(y_tail)):
            q_base = {
                k: float(w[0] * garch_oof[k][i] + w[1] * lgbm_dict[k][i] + w[2] * lin_dict[k][i])
                for k in EXTENDED_QUANTILE_NAMES
            }
            raw_cdf = quantiles_to_cdf_101(q_base)
            pre_q = calibrator.pre_guard_bounds(q_base, raw_cdf_101=raw_cdf)
            q_cal = calibrator.apply(q_base, raw_cdf_101=raw_cdf)
            calibrator.update(float(y_tail[i]), pre_q, calibrated_quantiles=q_cal)

    return weights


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
    """Run full v2 forecast, ledger backfill, hourly variance sync, and JSON emission."""
    now_utc = datetime.now(timezone.utc)

    if refresh_cache or not cache_path.exists():
        cache_df = sync_historical_cache(years=5, cache_path=cache_path)
    else:
        cache_df = load_market_cache(cache_path)

    panel = build_daily_panel(cache_df)
    if panel.empty:
        raise RuntimeError("Daily market panel is empty; run ingest --sync-cache first")

    if refresh_cache:
        try:
            sync_intraday_features(refresh=True)
        except Exception as exc:
            logger.warning("Intraday 5m feature sync failed (%s); continuing with cache/fallback", exc)

    hourly_profile, xau_1h_df, fx_1h_df = load_or_calibrate_next_fix_profile(panel, refresh=refresh_cache)
    intraday_sparkline = build_intraday_sparkline(xau_1h_df, fx_1h_df, max_points=36, lookback_hours=36)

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

    # Ledger load + backfill prior entries + recover BoundedAdditiveHpd conformal state
    calibrator = BoundedAdditiveHpdCalibrator(use_additive_guard=True, use_hpd=True)
    ledger_entries = _load_ledger(ledger_path)
    ledger_entries = backfill_ledger(ledger_entries, panel, calibrator)

    # Fit Stage 2 Quant Core (Gate A winner: Reg+MZ HARX + Dual + Hedge + Deadband + Strict HPD)
    garch_fc = forecast_garch_fhs(
        xau_series=panel["xau_close"],
        fx_series=panel["usd_inr"],
        n_paths=10_000,
        current_utc_hour=None,
        apply_clock_lag=False,
        use_mixture_recency=False,
    )
    lgbm_fc = forecast_lgbm_quantiles(panel)
    hedge_weights = _compute_oof_hedge_and_warmstart(panel, calibrator, garch_fc, window=60)

    q_1d, cdf_1d = blend_and_calibrate(
        garch_fc.quantiles_1d_ext or garch_fc.quantiles_1d,
        lgbm_fc.quantiles_1d_lgbm or lgbm_fc.quantiles_1d,
        calibrator=calibrator,
        is_macro_event=lgbm_fc.is_macro_event,
        horizon_days=1,
        garch_weight=garch_weight,
        sigma_hat=lgbm_fc.sigma_hat_next,
        lin_q=lgbm_fc.quantiles_1d_lin,
        learner_weights=hedge_weights,
    )
    core_lo_1d, core_hi_1d = calibrator.compute_core_50_bounds(q_1d, raw_cdf_101=cdf_1d)
    q_7d, cdf_7d = blend_and_calibrate(
        garch_fc.quantiles_7d,
        lgbm_fc.quantiles_7d,
        calibrator=calibrator,
        is_macro_event=lgbm_fc.is_macro_event,
        horizon_days=7,
        garch_weight=garch_weight,
        sigma_hat=lgbm_fc.sigma_hat_next,
    )

    bands_pct_1d = {
        "safe_low": round(q_1d["p05"], 6),
        "likely_low": round(q_1d["p15"], 6),
        "core_low": round(core_lo_1d, 6),
        "median": round(q_1d["p50"], 6),
        "core_high": round(core_hi_1d, 6),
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
    basis_state_path = (
        DEFAULT_BASIS_STATE_PATH
        if ledger_path == DEFAULT_LEDGER_PATH
        else ledger_path.parent / "basis_state.json"
    )
    basis_kf = load_or_bootstrap_basis_filter(ledger_entries, state_path=basis_state_path)
    if ibja and ibja.get("source") == "ibja" and isinstance(ibja.get("24K"), dict) and ibja["24K"].get("latest"):
        obs_basis_inr = float(ibja["24K"]["latest"]) - float(rates_now["without_gst"]["24K"]["10g"])
        basis_kf.update(obs_basis_inr, obs_date=str(now_utc.date()))
    save_basis_state(basis_kf, state_path=basis_state_path)

    prev_xau = float(panel["xau_close"].iloc[-2]) if len(panel) >= 2 else xau_quote.price
    overnight_xau_pct = round(((xau_quote.price / prev_xau) - 1.0) * 100.0, 2)

    mood_label = "Big Swings Expected" if garch_fc.vol_regime_high else "Calm Market"
    event_alert = (
        "Major News Event Tonight (Prices may jump)" if lgbm_fc.is_macro_event else None
    )
    anchor_24k_10g_base = rates_now["without_gst"]["24K"]["10g"]
    anchor_24k_10g_gst = rates_now["with_gst"]["24K"]["10g"]

    utc_hour_int = int(now_utc.hour)
    utc_minute_int = int(now_utc.minute)
    utc_weekday = int(now_utc.weekday())  # Mon=0 .. Fri=4, Sat=5, Sun=6
    is_weekend_closed = (utc_weekday == 4 and utc_hour_int >= 21) or (utc_weekday == 5) or (utc_weekday == 6 and utc_hour_int < 22)
    hourly_mults = hourly_profile["remaining_vol_multiplier_by_utc_hour"]
    if is_weekend_closed:
        active_mult = 1.0
    elif utc_minute_int <= 0 or utc_hour_int in (6, 11):
        active_mult = float(hourly_mults[utc_hour_int])
    else:
        cur_m = float(hourly_mults[utc_hour_int])
        nxt_m = float(hourly_mults[(utc_hour_int + 1) % 24])
        active_mult = cur_m + (nxt_m - cur_m) * (utc_minute_int / 60.0)

    next_fix_by_hour = hourly_profile.get("next_fix_target_by_utc_hour") or ["AM_1200_IST"] * 24
    active_session_preview = {
        "utc_hour": utc_hour_int,
        "utc_minute": utc_minute_int,
        "next_fix": next_fix_by_hour[utc_hour_int],
        "multiplier": round(active_mult, 4),
        "is_weekend": bool(is_weekend_closed),
        "core_width_24k_10g_gst": round(
            anchor_24k_10g_gst * (bands_pct_1d["core_high"] - bands_pct_1d["core_low"]) * active_mult,
            2,
        ),
        "likely_width_24k_10g_gst": round(
            anchor_24k_10g_gst * (bands_pct_1d["likely_high"] - bands_pct_1d["likely_low"]) * active_mult,
            2,
        ),
        "safe_width_24k_10g_gst": round(
            anchor_24k_10g_gst * (bands_pct_1d["safe_high"] - bands_pct_1d["safe_low"]) * active_mult,
            2,
        ),
    }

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
            "kalman_basis_inr": round(basis_kf.effective_basis_inr, 2),
            "kalman_basis_n_obs": int(basis_kf.n_obs),
        },
        "rates": rates_now,
        "intraday_sparkline": intraday_sparkline,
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
                "remaining_vol_multiplier_by_utc_hour": hourly_profile["remaining_vol_multiplier_by_utc_hour"],
                "next_fix_target_by_utc_hour": next_fix_by_hour,
                "weekend_multiplier": 1.0,
                "active_session_preview": active_session_preview,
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
                    sigma_hat=lgbm_fc.sigma_hat_next,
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
        "sigma_hat": round(lgbm_fc.sigma_hat_next, 6),
        "regime": mood_label,
        "is_macro_event": lgbm_fc.is_macro_event,
        "conformal_state_before": {
            "trim_likely": round(calibrator.last_trim_likely, 6),
            "trim_safe": round(calibrator.last_trim_safe, 6),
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
        json.dump(latest_payload, fh, separators=(",", ":"))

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
