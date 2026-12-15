"""Walk-forward LightGBM Quantile Regression with strict UTC zero-look-ahead alignment."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd

from engine.config.constants import IMPORT_DUTY_RATE, TROY_OUNCE_IN_GRAMS

DEFAULT_CALENDAR_PATH = Path(__file__).resolve().parent / "config" / "calendar.json"
QUANTILE_ALPHAS: tuple[float, ...] = (0.05, 0.15, 0.50, 0.85, 0.95)
QUANTILE_NAMES: tuple[str, ...] = ("p05", "p15", "p50", "p85", "p95")

# UTC hour when each column's daily close becomes observable on date `d`.
# Features with `available_hour_utc >= 24` reflect T+1 publication lag (e.g. FRED).
COLUMN_AVAILABILITY_UTC_HOURS: dict[str, float] = {
    # Indian NSE closes at 10:00 UTC (15:30 IST)
    "goldbees_ns": 10.0,
    "goldietf_ns": 10.0,
    "nsei": 10.0,
    # European Xetra closes at 16:30 UTC
    "4gld_de": 16.5,
    # US / COMEX / Global FX daily closes at 21:00 UTC
    "xau_open": 21.0,
    "xau_high": 21.0,
    "xau_low": 21.0,
    "xau_close": 21.0,
    "usd_inr": 21.0,
    "xag_usd": 21.0,
    "gld": 21.0,
    "gdx": 21.0,
    "tip": 21.0,
    "tlt": 21.0,
    "gc_f": 21.0,
    "inr_x": 21.0,
    "si_f": 21.0,
    "hg_f": 21.0,
    "cl_f": 21.0,
    "gvz": 21.0,
    "gspc": 21.0,
    "vix": 21.0,
    "tnx": 21.0,
    "dx_y_nyb": 21.0,
    # FRED macro series publish the following business day (~14:00 UTC -> +38h from date midnight)
    "gvzcls": 38.0,
    "dfii10": 38.0,
    "dgs10": 38.0,
    "dtwexbgs": 38.0,
    "dcoilwtico": 38.0,
}


@dataclass(frozen=True)
class LgbmQuantileForecast:
    """LightGBM quantile forecast for 1-day and 7-day horizons."""

    quantiles_1d: dict[str, float]
    quantiles_7d: dict[str, float]
    cdf_1d: list[float]
    cdf_7d: list[float]
    is_macro_event: bool
    feature_names: tuple[str, ...]


def load_calendar(calendar_path: Path = DEFAULT_CALENDAR_PATH) -> dict:
    """Load macro and seasonal event calendar."""
    with open(calendar_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def enforce_quantile_order(quantiles: dict[str, float]) -> dict[str, float]:
    """Ensure monotonic non-crossing quantiles: p05 <= p15 <= p50 <= p85 <= p95."""
    ordered = sorted(float(quantiles[k]) for k in QUANTILE_NAMES)
    return {k: v for k, v in zip(QUANTILE_NAMES, ordered)}


def quantiles_to_cdf_101(quantiles: dict[str, float]) -> list[float]:
    """Interpolate 5 quantiles into a smooth 101-point empirical CDF (0%..100%)."""
    q = enforce_quantile_order(quantiles)
    p05, p15, p50, p85, p95 = (q["p05"], q["p15"], q["p50"], q["p85"], q["p95"])

    # Linear tail extrapolation for 0.00 and 1.00 endpoints
    p00 = p05 - 0.8 * max(1e-4, p15 - p05)
    p100 = p95 + 0.8 * max(1e-4, p95 - p85)

    anchor_probs = np.array([0.00, 0.05, 0.15, 0.50, 0.85, 0.95, 1.00], dtype=float)
    anchor_vals = np.array([p00, p05, p15, p50, p85, p95, p100], dtype=float)
    grid = np.linspace(0.0, 1.0, 101)
    interp_vals = np.interp(grid, anchor_probs, anchor_vals)
    return [round(float(x), 6) for x in interp_vals]


def compute_garman_klass_vol(
    open_s: pd.Series,
    high_s: pd.Series,
    low_s: pd.Series,
    close_s: pd.Series,
    window: int = 5,
) -> pd.Series:
    """Compute rolling Garman-Klass range volatility estimator."""
    o = pd.to_numeric(open_s, errors="coerce").where(lambda s: s > 0)
    h = pd.to_numeric(high_s, errors="coerce").where(lambda s: s > 0)
    l = pd.to_numeric(low_s, errors="coerce").where(lambda s: s > 0)
    c = pd.to_numeric(close_s, errors="coerce").where(lambda s: s > 0)

    log_hl = np.log(h / l)
    log_co = np.log(c / o)
    gk_var = (0.5 * (log_hl ** 2) - (2.0 * math.log(2.0) - 1.0) * (log_co ** 2)).clip(lower=0.0)
    return np.sqrt(gk_var.rolling(window=window, min_periods=max(2, window // 2)).mean())


def compute_calendar_flags(
    dates: pd.DatetimeIndex,
    calendar_data: dict | None = None,
) -> pd.DataFrame:
    """Build macro catalyst and Indian seasonal flags for each target UTC date."""
    cal = calendar_data or load_calendar()
    macro_dates: set[pd.Timestamp] = set()
    for _, date_list in cal.get("macro_events", {}).items():
        for d_str in date_list:
            macro_dates.add(pd.Timestamp(d_str, tz="UTC").normalize())

    festival_dates: set[pd.Timestamp] = set()
    for item in cal.get("indian_seasonal", {}).get("bullish_festivals", []):
        festival_dates.add(pd.Timestamp(item["date"], tz="UTC").normalize())

    subdued_ranges: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for item in cal.get("indian_seasonal", {}).get("subdued_periods", []):
        subdued_ranges.append(
            (
                pd.Timestamp(item["start"], tz="UTC").normalize(),
                pd.Timestamp(item["end"], tz="UTC").normalize(),
            )
        )

    norm_dates = pd.DatetimeIndex(dates).tz_convert("UTC").normalize()
    is_macro = []
    macro_near = []
    is_festival = []
    is_subdued = []

    for dt in norm_dates:
        prev_day = dt - pd.Timedelta(days=1)
        next_day = dt + pd.Timedelta(days=1)
        # Overnight US macro (on prev_day evening UTC) or same-day RBI/Budget impacts target date `dt`
        is_macro.append(int(dt in macro_dates or prev_day in macro_dates))
        macro_near.append(int(dt in macro_dates or prev_day in macro_dates or next_day in macro_dates))
        is_festival.append(
            int(any(abs((dt - f_dt).days) <= 3 for f_dt in festival_dates))
        )
        is_subdued.append(
            int(any(start <= dt <= end for start, end in subdued_ranges))
        )

    return pd.DataFrame(
        {
            "cal_macro_event": is_macro,
            "cal_macro_near": macro_near,
            "cal_festival_window": is_festival,
            "cal_subdued_period": is_subdued,
            "cal_day_of_week": norm_dates.day_of_week.astype(int),
        },
        index=dates,
    )


def compute_duty_adjusted_parity_series(panel: pd.DataFrame) -> pd.Series:
    """Compute continuous 24K/10g duty-adjusted parity series (free of duty-jump breaks)."""
    base_10g = (panel["xau_close"] / TROY_OUNCE_IN_GRAMS) * 10.0 * panel["usd_inr"]
    return base_10g * (1.0 + IMPORT_DUTY_RATE)


def align_features_strictly_utc(
    panel: pd.DataFrame,
    target_decision_hour_utc: float = 6.5,
) -> pd.DataFrame:
    """Lag every raw market column so Day T targets only see observables available before T + cutoff.

    For example, when target_decision_hour_utc=6.5 (Indian AM IBJA window):
      - US close (21:00 UTC) on date D is only available on target dates T >= D + 1 (lag >= 1).
      - FRED release (+38h) on date D is only available on target dates T >= D + 2 (lag >= 2).
      - NSE close (10:00 UTC) on date D is only available on target dates T >= D + 1 (lag >= 1).
    """
    df = panel.sort_index().copy()
    idx = pd.to_datetime(df.index, utc=True)
    df.index = idx

    aligned = pd.DataFrame(index=idx)
    for col in df.columns:
        avail_hour = COLUMN_AVAILABILITY_UTC_HOURS.get(col, 21.0)
        # Minimum calendar/bar lag so (date_d + avail_hour) < (date_T + target_decision_hour_utc)
        lag_days = max(1, int(math.ceil((avail_hour - target_decision_hour_utc) / 24.0)))
        aligned[col] = df[col].ffill().shift(lag_days)
    return aligned


def build_features_and_targets(
    panel: pd.DataFrame,
    calendar_data: dict | None = None,
    target_decision_hour_utc: float = 6.5,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Construct zero-look-ahead feature matrix X and 1d/7d parity return targets."""
    if panel.empty or "xau_close" not in panel or "usd_inr" not in panel:
        raise ValueError("Panel must contain xau_close and usd_inr columns")

    clean_panel = panel.sort_index().copy()
    clean_panel.index = pd.to_datetime(clean_panel.index, utc=True)

    # Targets on target date T:
    # y_1d[T] = (parity[T] / parity[T-1]) - 1  (realized move on date T)
    # y_7d[T] = (parity[T+6] / parity[T-1]) - 1 (7-trading-day move starting from T-1 close)
    parity = compute_duty_adjusted_parity_series(clean_panel)
    y_1d = (parity / parity.shift(1)) - 1.0
    y_7d = (parity.shift(-6) / parity.shift(1)) - 1.0

    # Strictly lagged observable inputs for target date T
    obs = align_features_strictly_utc(
        clean_panel, target_decision_hour_utc=target_decision_hour_utc
    )

    obs_parity = (obs["xau_close"] / TROY_OUNCE_IN_GRAMS) * 10.0 * obs["usd_inr"] * (1.0 + IMPORT_DUTY_RATE)
    parity_log_ret = np.log(obs_parity / obs_parity.shift(1))
    xau_log_ret = np.log(obs["xau_close"] / obs["xau_close"].shift(1))
    fx_log_ret = np.log(obs["usd_inr"] / obs["usd_inr"].shift(1))

    features = pd.DataFrame(index=obs.index)

    # HAR Volatility (1d, 5d, 22d)
    features["har_vol_1d"] = parity_log_ret.abs()
    features["har_vol_5d"] = parity_log_ret.rolling(5, min_periods=3).std()
    features["har_vol_22d"] = parity_log_ret.rolling(22, min_periods=10).std()

    features["xau_ret_1d"] = xau_log_ret
    features["xau_ret_5d"] = np.log(obs["xau_close"] / obs["xau_close"].shift(5))
    features["fx_ret_1d"] = fx_log_ret
    features["fx_ret_5d"] = np.log(obs["usd_inr"] / obs["usd_inr"].shift(5))
    features["parity_ret_5d"] = np.log(obs_parity / obs_parity.shift(5))
    features["parity_ret_22d"] = np.log(obs_parity / obs_parity.shift(22))

    # Garman-Klass range volatility
    if all(c in obs.columns for c in ("xau_open", "xau_high", "xau_low", "xau_close")):
        features["gk_vol_5d"] = compute_garman_klass_vol(
            obs["xau_open"], obs["xau_high"], obs["xau_low"], obs["xau_close"], window=5
        )
        features["gk_vol_22d"] = compute_garman_klass_vol(
            obs["xau_open"], obs["xau_high"], obs["xau_low"], obs["xau_close"], window=22
        )

    # FRED real yields & implied vol
    if "dfii10" in obs.columns:
        features["fred_real_yield_10y"] = obs["dfii10"]
        features["fred_real_yield_chg_5d"] = obs["dfii10"] - obs["dfii10"].shift(5)
    if "dgs10" in obs.columns:
        features["fred_nominal_10y"] = obs["dgs10"]
    if "gvzcls" in obs.columns:
        features["fred_gvz"] = obs["gvzcls"]
    if "dtwexbgs" in obs.columns:
        features["fred_usd_broad_ret_5d"] = np.log(obs["dtwexbgs"] / obs["dtwexbgs"].shift(5))
    if "dcoilwtico" in obs.columns:
        features["fred_oil_ret_5d"] = np.log(obs["dcoilwtico"] / obs["dcoilwtico"].shift(5))

    # Cross-market yfinance features
    if "vix" in obs.columns:
        features["yf_vix"] = obs["vix"]
        features["yf_vix_chg_1d"] = obs["vix"] - obs["vix"].shift(1)
    if "gvz" in obs.columns:
        features["yf_gvz"] = obs["gvz"]
    if "gdx" in obs.columns and "gld" in obs.columns:
        gdx_gld = obs["gdx"] / obs["gld"].replace(0, np.nan)
        features["gdx_gld_ratio"] = gdx_gld
        features["gdx_gld_ret_5d"] = np.log(gdx_gld / gdx_gld.shift(5))
    if "goldbees_ns" in obs.columns:
        etf_ret_5d = np.log(obs["goldbees_ns"] / obs["goldbees_ns"].shift(5))
        features["goldbees_premium_5d"] = etf_ret_5d - features["parity_ret_5d"]
        raw_ratio = np.log(obs["goldbees_ns"] / obs_parity)
        features["goldbees_premium_z22"] = (
            raw_ratio - raw_ratio.rolling(22, min_periods=10).mean()
        ) / raw_ratio.rolling(22, min_periods=10).std().replace(0, np.nan)
    if "si_f" in obs.columns:
        features["silver_ret_5d"] = np.log(obs["si_f"] / obs["si_f"].shift(5))
    if "hg_f" in obs.columns:
        features["copper_ret_5d"] = np.log(obs["hg_f"] / obs["hg_f"].shift(5))
    if "dx_y_nyb" in obs.columns:
        features["dxy_ret_5d"] = np.log(obs["dx_y_nyb"] / obs["dx_y_nyb"].shift(5))
    if "tnx" in obs.columns:
        features["us10y_chg_5d"] = obs["tnx"] - obs["tnx"].shift(5)
    if "nsei" in obs.columns:
        features["nsei_ret_5d"] = np.log(obs["nsei"] / obs["nsei"].shift(5))
    if "tip" in obs.columns:
        features["tip_ret_5d"] = np.log(obs["tip"] / obs["tip"].shift(5))
    if "tlt" in obs.columns:
        features["tlt_ret_5d"] = np.log(obs["tlt"] / obs["tlt"].shift(5))
    if "xag_usd" in obs.columns:
        gsr = obs["xau_close"] / obs["xag_usd"].replace(0, np.nan)
        features["gold_silver_ratio_chg_5d"] = np.log(gsr / gsr.shift(5))

    # Calendar flags (deterministic schedule known ahead of time)
    cal_df = compute_calendar_flags(obs.index, calendar_data=calendar_data)
    features = pd.concat([features, cal_df], axis=1)

    features = features.replace([np.inf, -np.inf], np.nan)
    return features, y_1d, y_7d


def train_and_predict_quantiles(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_pred: pd.DataFrame,
    alphas: Sequence[float] = QUANTILE_ALPHAS,
    random_state: int = 42,
) -> dict[str, float]:
    """Train LightGBM quantile regressors on historical window and predict for latest row."""
    valid_mask = y_train.notna() & X_train.notna().any(axis=1)
    X_tr = X_train.loc[valid_mask]
    y_tr = y_train.loc[valid_mask]

    if len(X_tr) < 80:
        # Fallback empirical quantiles if warm-up window is small
        q_vals = np.quantile(y_tr.to_numpy(dtype=float), alphas)
        return enforce_quantile_order(
            {name: float(v) for name, v in zip(QUANTILE_NAMES, q_vals)}
        )

    preds: dict[str, float] = {}
    for name, alpha in zip(QUANTILE_NAMES, alphas):
        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=float(alpha),
            n_estimators=120,
            learning_rate=0.04,
            num_leaves=15,
            min_child_samples=25,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=random_state,
            n_jobs=1,
            verbose=-1,
        )
        model.fit(X_tr, y_tr)
        pred_val = float(model.predict(X_pred.iloc[[-1]])[0])
        preds[name] = pred_val

    return enforce_quantile_order(preds)


def forecast_lgbm_quantiles(
    panel: pd.DataFrame,
    calendar_data: dict | None = None,
    target_decision_hour_utc: float = 6.5,
    random_state: int = 42,
) -> LgbmQuantileForecast:
    """Fit LightGBM quantile models on available history and forecast next 1d & 7d."""
    cal = calendar_data or load_calendar()
    # Append one future target row `T_next` so we predict tomorrow's return using today's closed features!
    last_ts = pd.to_datetime(panel.index.max(), utc=True)
    next_ts = last_ts + pd.Timedelta(days=1)
    while next_ts.day_of_week >= 5:
        next_ts += pd.Timedelta(days=1)

    ext_panel = panel.copy()
    ext_panel.index = pd.to_datetime(ext_panel.index, utc=True)
    ext_panel.loc[next_ts] = np.nan

    X, y_1d, y_7d = build_features_and_targets(
        ext_panel,
        calendar_data=cal,
        target_decision_hour_utc=target_decision_hour_utc,
    )

    X_hist = X.iloc[:-1]
    X_next = X.iloc[[-1]]

    q_1d = train_and_predict_quantiles(X_hist, y_1d.iloc[:-1], X_next, random_state=random_state)
    q_7d = train_and_predict_quantiles(X_hist, y_7d.iloc[:-1], X_next, random_state=random_state)

    return LgbmQuantileForecast(
        quantiles_1d=q_1d,
        quantiles_7d=q_7d,
        cdf_1d=quantiles_to_cdf_101(q_1d),
        cdf_7d=quantiles_to_cdf_101(q_7d),
        is_macro_event=bool(int(X_next["cal_macro_event"].iloc[0]) == 1),
        feature_names=tuple(X.columns),
    )
