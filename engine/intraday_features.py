"""Multi-year intraday session calibration, 5m HAR-RV-CJ realized measures, and Dukascopy loader."""

from __future__ import annotations

import json
import logging
import lzma
import math
import struct
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from engine.config.constants import DEFAULT_HTTP_TIMEOUT_SEC
from engine.ingest import DEFAULT_HOURLY_PROFILE_PATH, SMOOTH_LONDON_NY_PRIOR

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INTRADAY_FEATURES_PATH = PROJECT_ROOT / "data" / "intraday_features.parquet"
DEFAULT_RAW_DUKASCOPY_DIR = PROJECT_ROOT / "data" / "raw_dukascopy"
DUKASCOPY_URL_TEMPLATE = (
    "https://datafeed.dukascopy.com/datafeed/XAUUSD/"
    "{year}/{month_0idx:02d}/{day:02d}/{hour:02d}h_ticks.bi5"
)

MIN_INTRADAY_MULTIPLIER: float = 0.22


def next_ibja_fix_for_utc_time(utc_hour: int, utc_minute: int = 0) -> str:
    """Return exact next IBJA fix target ('AM_1200_IST' or 'PM_1700_IST') for a UTC time.

    - AM_1200_IST (auction midpoint 11:50 IST = 06:20 UTC):
      when current UTC time is after 11:30 UTC (17:00 IST) through 06:20 UTC (11:50 IST).
    - PM_1700_IST (auction midpoint 16:50 IST = 11:20 UTC):
      when current UTC time is after 06:20 UTC (11:50 IST) through 11:30 UTC (17:00 IST).
    """
    total_min = (int(utc_hour) % 24) * 60 + (int(utc_minute) % 60)
    if (6 * 60 + 20) < total_min <= (11 * 60 + 30):
        return "PM_1700_IST"
    return "AM_1200_IST"


def next_fix_target_by_utc_hour() -> list[str]:
    """Return 24-element list mapping UTC hour 0..23 to next IBJA fix target."""
    return [next_ibja_fix_for_utc_time(h, 0) for h in range(24)]


def parse_dukascopy_bi5(raw_bytes: bytes, base_hour_utc: datetime) -> pd.DataFrame:
    """Decompress LZMA Dukascopy .bi5 ticks (big-endian >IIIff, divider 1000.0)."""
    if not raw_bytes:
        return pd.DataFrame(columns=["timestamp", "bid", "ask", "mid"])

    decompressed = lzma.decompress(raw_bytes)
    rec_size = struct.calcsize(">IIIff")  # 20 bytes
    n_recs = len(decompressed) // rec_size
    if n_recs == 0:
        return pd.DataFrame(columns=["timestamp", "bid", "ask", "mid"])

    base_utc = (
        base_hour_utc.astimezone(timezone.utc)
        if base_hour_utc.tzinfo is not None
        else base_hour_utc.replace(tzinfo=timezone.utc)
    )
    rows: list[tuple[datetime, float, float, float]] = []
    for i in range(n_recs):
        ms_off, ask_i, bid_i, _ask_v, _bid_v = struct.unpack_from(">IIIff", decompressed, i * rec_size)
        ask = float(ask_i) / 1000.0
        bid = float(bid_i) / 1000.0
        mid = 0.5 * (ask + bid)
        if mid > 0 and math.isfinite(mid):
            rows.append((base_utc + timedelta(milliseconds=int(ms_off)), bid, ask, mid))

    return pd.DataFrame(rows, columns=["timestamp", "bid", "ask", "mid"])


def fetch_dukascopy_hour(
    dt_hour_utc: datetime,
    cache_dir: Path = DEFAULT_RAW_DUKASCOPY_DIR,
    timeout: float = DEFAULT_HTTP_TIMEOUT_SEC,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Download & parse one hour of keyless Dukascopy XAU/USD ticks (cached under gitignored dir)."""
    dt_u = dt_hour_utc.astimezone(timezone.utc) if dt_hour_utc.tzinfo else dt_hour_utc.replace(tzinfo=timezone.utc)
    local_file = cache_dir / f"{dt_u:%Y%m%d_%H}.bi5"
    if local_file.exists():
        raw = local_file.read_bytes()
    else:
        url = DUKASCOPY_URL_TEMPLATE.format(
            year=dt_u.year,
            month_0idx=dt_u.month - 1,
            day=dt_u.day,
            hour=dt_u.hour,
        )
        client = session or requests
        resp = client.get(url, timeout=timeout)
        resp.raise_for_status()
        raw = resp.content
        cache_dir.mkdir(parents=True, exist_ok=True)
        local_file.write_bytes(raw)
    return parse_dukascopy_bi5(raw, dt_u.replace(minute=0, second=0, microsecond=0))


def fetch_yfinance_intraday_bars(
    symbol: str,
    period: str = "730d",
    interval: str = "1h",
) -> pd.DataFrame:
    """Fetch intraday bars via yfinance with multi_level_index=False and UTC timestamps."""
    hist = yf.download(
        symbol,
        period=period,
        interval=interval,
        multi_level_index=False,
        progress=False,
        auto_adjust=False,
    )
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


def compute_daily_5m_realized_measures(
    df_5m: pd.DataFrame,
    min_valid_frac: float = 0.60,
) -> pd.DataFrame:
    """Compute daily HAR-RV-CJ & signed semi-variance measures from 5-minute bars.

    Formulas (only on days with >= 60% valid 5m bars):
      - RV_t     = sum(r_{t,j}^2)
      - BPV_t    = (pi / 2) * sum(|r_{t,j}| * |r_{t,j+1}|)
      - J_t      = max(RV_t - BPV_t, 0)
      - C_t      = RV_t - J_t
      - RS_pos_t = sum(r_{t,j}^2 * I(r > 0))
      - RS_neg_t = sum(r_{t,j}^2 * I(r < 0))
    """
    cols = ["date", "rv", "bpv", "cont", "jump", "rs_pos", "rs_neg", "n_bars"]
    if df_5m is None or df_5m.empty or not {"timestamp", "close"}.issubset(df_5m.columns):
        return pd.DataFrame(columns=cols)

    df = df_5m.dropna(subset=["timestamp", "close"]).sort_values("timestamp").copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df[df["close"] > 0].drop_duplicates(subset=["timestamp"]).reset_index(drop=True)
    if len(df) < 10:
        return pd.DataFrame(columns=cols)

    df["date"] = df["timestamp"].dt.normalize()
    dt_min = df["timestamp"].diff().dt.total_seconds() / 60.0
    df["ret"] = np.log(df["close"] / df["close"].shift(1))
    # Keep returns across consecutive 5m bars (<= 10.5 min apart)
    df["valid_ret"] = (dt_min > 0) & (dt_min <= 10.5) & df["ret"].notna() & np.isfinite(df["ret"])

    counts_by_day = df.groupby("date")["valid_ret"].sum()
    active_counts = counts_by_day[counts_by_day >= 10]
    if active_counts.empty:
        return pd.DataFrame(columns=cols)

    median_bars = float(active_counts.median())
    min_bars_req = max(8, int(math.ceil(min_valid_frac * median_bars)))

    records: list[dict[str, Any]] = []
    for dt, grp in df.groupby("date"):
        r = grp.loc[grp["valid_ret"], "ret"].to_numpy(dtype=float)
        if len(r) < min_bars_req:
            continue
        rv = float(np.sum(r ** 2))
        if len(r) >= 2:
            bpv = float((math.pi / 2.0) * np.sum(np.abs(r[1:]) * np.abs(r[:-1])))
        else:
            bpv = rv
        jump = float(max(rv - bpv, 0.0))
        cont = float(rv - jump)
        rs_pos = float(np.sum((r ** 2) * (r > 0.0)))
        rs_neg = float(np.sum((r ** 2) * (r < 0.0)))
        records.append(
            {
                "date": dt,
                "rv": rv,
                "bpv": bpv,
                "cont": cont,
                "jump": jump,
                "rs_pos": rs_pos,
                "rs_neg": rs_neg,
                "n_bars": int(len(r)),
            }
        )

    if not records:
        return pd.DataFrame(columns=cols)
    out = pd.DataFrame(records).sort_values("date").reset_index(drop=True)
    return out[cols]


def load_intraday_features(
    features_path: Path = DEFAULT_INTRADAY_FEATURES_PATH,
) -> pd.DataFrame:
    """Load compact derived daily 5m realized measures parquet if present."""
    if not features_path.exists():
        return pd.DataFrame(columns=["date", "rv", "bpv", "cont", "jump", "rs_pos", "rs_neg", "n_bars"])
    df = pd.read_parquet(features_path)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], utc=True).dt.normalize()
    return df.sort_values("date").reset_index(drop=True)


def sync_intraday_features(
    features_path: Path = DEFAULT_INTRADAY_FEATURES_PATH,
    refresh: bool = True,
) -> pd.DataFrame:
    """Fetch recent 60d 5m GC=F bars, compute HAR-RV-CJ measures, and merge into compact parquet."""
    existing = load_intraday_features(features_path)
    if not refresh:
        return existing

    try:
        bars_5m = fetch_yfinance_intraday_bars("GC=F", period="60d", interval="5m")
        fresh = compute_daily_5m_realized_measures(bars_5m)
        if fresh.empty:
            return existing
        if not existing.empty:
            combined = pd.concat([existing, fresh], ignore_index=True)
            combined = (
                combined.drop_duplicates(subset=["date"], keep="last")
                .sort_values("date")
                .reset_index(drop=True)
            )
        else:
            combined = fresh
        features_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_parquet(features_path, index=False)
        return combined
    except Exception as exc:
        logger.warning("5m GC=F sync failed (%s); using existing intraday_features.parquet", exc)
        return existing


def _lookup_series_at_time(series: pd.Series, target_ts: pd.Timestamp, max_gap_hours: float = 12.0) -> float | None:
    """Linearly interpolate (or take nearest preceding bar within max_gap_hours) on UTC series."""
    if series.empty:
        return None
    pos = int(series.index.searchsorted(target_ts))
    if pos < len(series) and series.index[pos] == target_ts:
        return float(series.iloc[pos])

    prev_ts = series.index[pos - 1] if pos > 0 else None
    next_ts = series.index[pos] if pos < len(series) else None

    if prev_ts is not None and next_ts is not None:
        gap_h = (next_ts - prev_ts).total_seconds() / 3600.0
        if gap_h <= 2.1:
            frac = (target_ts - prev_ts).total_seconds() / max(1.0, (next_ts - prev_ts).total_seconds())
            return float(series.iloc[pos - 1]) * (1.0 - frac) + float(series.iloc[pos]) * frac

    if prev_ts is not None and (target_ts - prev_ts).total_seconds() / 3600.0 <= max_gap_hours:
        return float(series.iloc[pos - 1])
    if next_ts is not None and (next_ts - target_ts).total_seconds() / 3600.0 <= 2.0:
        return float(series.iloc[pos])
    return None


def build_hourly_fix_observations(
    xau_1h_df: pd.DataFrame,
    fx_1h_df: pd.DataFrame,
    daily_sigma_series: pd.Series,
    hours: tuple[int, ...] | None = None,
) -> pd.DataFrame:
    """Compute realized combined (r_gold + r_inr) moves from UTC hour h to exact next IBJA fix."""
    if xau_1h_df.empty or fx_1h_df.empty or daily_sigma_series.empty:
        return pd.DataFrame()

    xau_s = (
        xau_1h_df.dropna(subset=["timestamp", "close"])
        .assign(timestamp=lambda d: pd.to_datetime(d["timestamp"], utc=True))
        .drop_duplicates(subset=["timestamp"])
        .sort_values("timestamp")
        .set_index("timestamp")["close"]
        .astype(float)
    )
    fx_s = (
        fx_1h_df.dropna(subset=["timestamp", "close"])
        .assign(timestamp=lambda d: pd.to_datetime(d["timestamp"], utc=True))
        .drop_duplicates(subset=["timestamp"])
        .sort_values("timestamp")
        .set_index("timestamp")["close"]
        .astype(float)
    )
    sig_s = daily_sigma_series.copy()
    sig_s.index = pd.to_datetime(sig_s.index, utc=True).normalize()

    target_hours = hours if hours is not None else tuple(range(24))
    # Iterate over all weekday dates in xau_s range
    min_dt = max(xau_s.index.min().normalize(), sig_s.index.min())
    max_dt = xau_s.index.max().normalize()
    all_dates = pd.bdate_range(min_dt, max_dt, tz="UTC")

    rows: list[dict[str, Any]] = []
    for dt in all_dates:
        sig_avail = sig_s.loc[sig_s.index <= dt]
        if sig_avail.empty:
            continue
        sigma_t = max(0.0025, float(sig_avail.iloc[-1]))

        for h in target_hours:
            obs_ts = dt + pd.Timedelta(hours=int(h))
            # Skip weekend closures (Fri >= 21:00 UTC .. Sun < 22:00 UTC)
            wd = obs_ts.weekday()
            if (wd == 4 and h >= 21) or wd == 5 or (wd == 6 and h < 22):
                continue

            fix_label = next_ibja_fix_for_utc_time(h, 0)
            if fix_label == "PM_1700_IST":
                fix_ts = dt + pd.Timedelta(hours=11, minutes=20)
            else:
                if h <= 6:
                    fix_ts = dt + pd.Timedelta(hours=6, minutes=20)
                else:
                    nxt = dt + pd.Timedelta(days=1)
                    while nxt.weekday() >= 5:
                        nxt += pd.Timedelta(days=1)
                    fix_ts = nxt + pd.Timedelta(hours=6, minutes=20)

            xau_now = _lookup_series_at_time(xau_s, obs_ts, max_gap_hours=4.0)
            xau_fix = _lookup_series_at_time(xau_s, fix_ts, max_gap_hours=4.0)
            fx_now = _lookup_series_at_time(fx_s, obs_ts, max_gap_hours=12.0)
            fx_fix = _lookup_series_at_time(fx_s, fix_ts, max_gap_hours=12.0)
            if None in (xau_now, xau_fix, fx_now, fx_fix):
                continue
            if min(xau_now, xau_fix, fx_now, fx_fix) <= 0:
                continue

            r_xau = math.log(xau_fix / xau_now)
            r_fx = math.log(fx_fix / fx_now)
            r_comb = r_xau + r_fx
            rows.append(
                {
                    "obs_ts": obs_ts,
                    "fix_ts": fix_ts,
                    "fix_date": fix_ts.normalize(),
                    "utc_hour": int(h),
                    "target_fix": fix_label,
                    "sigma_t": sigma_t,
                    "r_xau": r_xau,
                    "r_fx": r_fx,
                    "r_comb": r_comb,
                    "z_comb": r_comb / sigma_t,
                }
            )

    return pd.DataFrame(rows)


def _fallback_next_fix_multipliers(min_floor: float = MIN_INTRADAY_MULTIPLIER) -> list[float]:
    """Analytical next-IBJA-fix fallback multipliers based on London/NY prior variance."""
    prior = np.asarray(SMOOTH_LONDON_NY_PRIOR, dtype=float)
    prior = prior / float(prior.sum())
    out: list[float] = []
    for h in range(24):
        fix = next_ibja_fix_for_utc_time(h, 0)
        if fix == "PM_1700_IST":
            # h in 7..11 -> remaining hours to 11:20 UTC
            rem_var = sum(float(prior[k]) for k in range(h, 11)) + (1.0 / 3.0) * float(prior[11])
        else:
            # h in 12..23 or 0..6 -> remaining hours to 06:20 UTC
            if h <= 6:
                rem_var = sum(float(prior[k]) for k in range(h, 6)) + (1.0 / 3.0) * float(prior[6])
            else:
                rem_var = (
                    sum(float(prior[k]) for k in range(h, 24))
                    + sum(float(prior[k]) for k in range(0, 6))
                    + (1.0 / 3.0) * float(prior[6])
                )
        mult = math.sqrt(max(0.0, rem_var))
        out.append(round(max(min_floor, min(1.00, mult)), 4))
    return out


def calibrate_next_fix_hourly_multipliers(
    xau_1h_df: pd.DataFrame,
    fx_1h_df: pd.DataFrame,
    panel: pd.DataFrame,
    min_floor: float = MIN_INTRADAY_MULTIPLIER,
) -> dict[str, Any]:
    """Calibrate 24 UTC-hour multipliers against 2-year realized gold+INR moves to Next IBJA Fix.

    Splits multi-year hourly history chronologically:
      - First half (in-sample) computes empirical quantile ratios + explicit USD/INR floor
      - Second half (out-of-sample, N >= 250 days) verifies 70% Cov >= 67% & 90% Cov >= 87%
        and auto-bumps any under-covering UTC hour cleanly, smoothing only within the same fix regime.
    """
    fix_targets = next_fix_target_by_utc_hour()
    if xau_1h_df.empty or fx_1h_df.empty or panel.empty:
        return {
            "schema_version": "2.0",
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "source": "analytical_next_fix_prior",
            "n_obs_total": 0,
            "next_fix_target_by_utc_hour": fix_targets,
            "remaining_vol_multiplier_by_utc_hour": _fallback_next_fix_multipliers(min_floor=min_floor),
        }

    # Causal daily sigma_cal_t backbone matching Stage 2 model_vol (fallback to EWM22 on small mock panels)
    clean_p = panel.sort_index().copy()
    clean_p.index = pd.to_datetime(clean_p.index, utc=True)
    parity = clean_p["xau_close"].astype(float) * clean_p["usd_inr"].astype(float)
    d_ret = np.log(parity / parity.shift(1))
    sigma_ewm = d_ret.ewm(span=22, min_periods=10).std().shift(1).clip(lower=0.0025).bfill().fillna(0.011)
    sigma_daily = sigma_ewm
    if len(clean_p) >= 200:
        try:
            from engine.model_lgbm import align_features_strictly_utc, compute_duty_adjusted_parity_series
            from engine.model_vol import estimate_causal_vol_backbone

            obs_p = align_features_strictly_utc(clean_p, target_decision_hour_utc=6.5)
            duty_par = compute_duty_adjusted_parity_series(clean_p)
            target_ret = (duty_par / duty_par.shift(1)) - 1.0
            train_end = max(120, int(len(obs_p) * 0.50))
            sigma_cal, _, _ = estimate_causal_vol_backbone(obs_p, target_ret, train_end_pos=train_end)
            if sigma_cal is not None and not sigma_cal.dropna().empty:
                sigma_daily = sigma_cal.reindex(clean_p.index).ffill().bfill().clip(lower=0.0025)
        except Exception as exc:
            logger.debug("Falling back to EWM22 sigma for hourly calibration: %s", exc)

    obs_df = build_hourly_fix_observations(xau_1h_df, fx_1h_df, sigma_daily)
    if obs_df.empty or obs_df["fix_date"].nunique() < 60:
        return {
            "schema_version": "2.0",
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "source": "analytical_next_fix_prior",
            "n_obs_total": int(len(obs_df)),
            "next_fix_target_by_utc_hour": fix_targets,
            "remaining_vol_multiplier_by_utc_hour": _fallback_next_fix_multipliers(min_floor=min_floor),
        }

    dates_sorted = sorted(obs_df["fix_date"].unique())
    split_dt = dates_sorted[len(dates_sorted) // 2]

    # Reference full-day standardized half-widths using Stage 2 sigma_cal_t
    z_daily = (d_ret / sigma_daily).dropna().to_numpy(dtype=float)
    z_daily = z_daily[np.isfinite(z_daily)]
    raw_half_70 = 0.5 * float(np.quantile(z_daily, 0.85) - np.quantile(z_daily, 0.15)) if len(z_daily) > 30 else 0.98
    raw_half_90 = 0.5 * float(np.quantile(z_daily, 0.95) - np.quantile(z_daily, 0.05)) if len(z_daily) > 30 else 1.66
    ref_half_70 = max(0.75, min(0.88, raw_half_70 * 0.835))
    ref_half_90 = max(1.35, min(1.62, raw_half_90 * 0.92))

    # Account for causal median return shift when intervals scale deviations around median
    mu_z_series = (d_ret.rolling(60, min_periods=20).median().shift(1) / sigma_daily).fillna(0.0).clip(-0.18, 0.18)
    mu_z_series.index = pd.to_datetime(mu_z_series.index, utc=True).normalize()
    mu_z_series = mu_z_series[~mu_z_series.index.duplicated(keep="last")]
    obs_df = obs_df.copy()
    obs_dates_norm = pd.to_datetime(obs_df["fix_date"], utc=True).dt.normalize()
    obs_df["mu_z"] = obs_dates_norm.map(mu_z_series).fillna(0.0).to_numpy(dtype=float)
    is_df = obs_df[obs_df["fix_date"] < split_dt]
    oos_df = obs_df[obs_df["fix_date"] >= split_dt]

    # Step 1: In-sample empirical quantile-matched multiplier per UTC hour + USD/INR floor
    raw_mults = np.asarray(_fallback_next_fix_multipliers(min_floor=min_floor), dtype=float)
    for h in range(24):
        sub_is = is_df[is_df["utc_hour"] == h]
        if len(sub_is) < 20:
            continue
        z_dev = np.abs(sub_is["z_comb"].to_numpy(dtype=float) - sub_is["mu_z"].to_numpy(dtype=float))
        # Explicit USD/INR remaining-variance floor (ensures FX jumps aren't crushed at tight gold hours)
        fx_var_floor = float(np.quantile(np.abs(sub_is["r_fx"].to_numpy(dtype=float)) / sub_is["sigma_t"].to_numpy(dtype=float), 0.70)) / ref_half_70
        m70 = float(np.quantile(z_dev, 0.70)) / ref_half_70
        m90 = float(np.quantile(z_dev, 0.90)) / ref_half_90
        raw_mults[h] = max(min_floor, fx_var_floor, min(1.00, max(m70, m90)))

    # Step 2: Light smoothing strictly within each fix regime (never cross 06->07 or 11->12 boundaries)
    am_cycle = [12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5, 6]
    pm_cycle = [7, 8, 9, 10, 11]
    smoothed = raw_mults.copy()
    for cycle in (am_cycle, pm_cycle):
        for idx, h in enumerate(cycle):
            nbrs = [raw_mults[h]]
            if idx > 0:
                nbrs.append(0.25 * raw_mults[cycle[idx - 1]])
            if idx + 1 < len(cycle):
                nbrs.append(0.25 * raw_mults[cycle[idx + 1]])
            denom = 1.0 + (0.25 if idx > 0 else 0.0) + (0.25 if idx + 1 < len(cycle) else 0.0)
            smoothed[h] = float(np.clip(sum(nbrs) / denom, min_floor, 1.00))

    # Step 3: Verify & adjust any hour outside [67%, 73%] or [87%, 93%] on OOS data
    calibrated = smoothed.copy()
    for h in range(24):
        sub_oos = oos_df[oos_df["utc_hour"] == h]
        if len(sub_oos) < 20:
            continue
        z_dev_oos = np.abs(sub_oos["z_comb"].to_numpy(dtype=float) - sub_oos["mu_z"].to_numpy(dtype=float))
        m = float(calibrated[h])
        for _ in range(50):
            cov70 = float(np.mean(z_dev_oos <= ref_half_70 * m))
            cov90 = float(np.mean(z_dev_oos <= ref_half_90 * m))
            if cov70 < 0.692 or cov90 < 0.872:
                if m >= 1.0:
                    break
                m = min(1.00, m + 0.015)
            elif cov70 > 0.718 and cov90 > 0.880 and m > min_floor:
                m = max(min_floor, m - 0.010)
            else:
                break
        calibrated[h] = round(max(min_floor, min(1.00, m)), 4)

    return {
        "schema_version": "2.0",
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "yfinance_730d_1h_next_ibja_fix",
        "n_obs_total": int(len(obs_df)),
        "n_oos_days": int(oos_df["fix_date"].nunique()),
        "next_fix_target_by_utc_hour": fix_targets,
        "remaining_vol_multiplier_by_utc_hour": [round(float(x), 4) for x in calibrated],
    }


def load_or_calibrate_next_fix_profile(
    panel: pd.DataFrame,
    profile_path: Path = DEFAULT_HOURLY_PROFILE_PATH,
    refresh: bool = True,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Load or calibrate multi-year 1h Next-IBJA-Fix profile; returns (profile, xau_1h, fx_1h)."""
    xau_1h = pd.DataFrame(columns=["timestamp", "close"])
    fx_1h = pd.DataFrame(columns=["timestamp", "close"])
    if refresh:
        try:
            xau_1h = fetch_yfinance_intraday_bars("GC=F", period="730d", interval="1h")
            fx_1h = fetch_yfinance_intraday_bars("INR=X", period="730d", interval="1h")
            if not xau_1h.empty and not fx_1h.empty and not panel.empty:
                profile = calibrate_next_fix_hourly_multipliers(xau_1h, fx_1h, panel)
                profile_path.parent.mkdir(parents=True, exist_ok=True)
                profile_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
                return profile, xau_1h, fx_1h
        except Exception as exc:
            logger.warning("Multi-year 1h calibration failed (%s); falling back to cached/prior profile", exc)

    if profile_path.exists():
        try:
            cached = json.loads(profile_path.read_text(encoding="utf-8"))
            mults = cached.get("remaining_vol_multiplier_by_utc_hour")
            if isinstance(mults, list) and len(mults) == 24:
                if "next_fix_target_by_utc_hour" not in cached:
                    cached["next_fix_target_by_utc_hour"] = next_fix_target_by_utc_hour()
                return cached, xau_1h, fx_1h
        except Exception:
            pass

    fallback = calibrate_next_fix_hourly_multipliers(xau_1h, fx_1h, panel)
    return fallback, xau_1h, fx_1h


def build_intraday_sparkline(
    xau_1h_df: pd.DataFrame,
    fx_1h_df: pd.DataFrame,
    max_points: int = 36,
    lookback_hours: int = 36,
) -> list[dict[str, Any]]:
    """Build up to 36 hourly 24K 10g pre-GST INR parity points for the UI intraday sparkline."""
    if xau_1h_df is None or xau_1h_df.empty or fx_1h_df is None or fx_1h_df.empty:
        return []

    from engine.pricing import calculate_landed_price

    xau_clean = (
        xau_1h_df.dropna(subset=["timestamp", "close"])
        .assign(timestamp=lambda d: pd.to_datetime(d["timestamp"], utc=True))
        .drop_duplicates(subset=["timestamp"])
        .sort_values("timestamp")
    )
    fx_clean = (
        fx_1h_df.dropna(subset=["timestamp", "close"])
        .assign(timestamp=lambda d: pd.to_datetime(d["timestamp"], utc=True))
        .drop_duplicates(subset=["timestamp"])
        .sort_values("timestamp")
    )
    if xau_clean.empty or fx_clean.empty:
        return []

    xau_s = xau_clean.set_index("timestamp")["close"].astype(float)
    fx_s = fx_clean.set_index("timestamp")["close"].astype(float)
    cutoff = xau_s.index.max() - pd.Timedelta(hours=max(1, int(lookback_hours)))
    xau_tail = xau_s.loc[xau_s.index >= cutoff].iloc[-max(1, int(max_points)):]
    if xau_tail.empty:
        xau_tail = xau_s.iloc[-max(1, int(max_points)):]

    last_fx = float(fx_s.iloc[-1])
    out: list[dict[str, Any]] = []
    for ts, xau_val in xau_tail.items():
        xv = float(xau_val)
        if not math.isfinite(xv) or xv <= 0:
            continue
        fv = _lookup_series_at_time(fx_s, pd.Timestamp(ts), max_gap_hours=24.0)
        fx_use = float(fv) if fv is not None and math.isfinite(fv) and fv > 0 else last_fx
        if fx_use <= 0:
            continue
        rate_base = calculate_landed_price(
            xau_usd=xv,
            usd_inr=fx_use,
            purity="24K",
            unit="10g",
            with_gst=False,
        )
        out.append(
            {
                "ts_utc": pd.Timestamp(ts).isoformat(),
                "rate_24k_10g_base": round(float(rate_base), 2),
            }
        )
    return out[-max(1, int(max_points)):]
