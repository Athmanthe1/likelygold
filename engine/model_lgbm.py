"""Standardized Dual-Learner Quantile Engine (LightGBM + Linear QuantileRegressor) + Hedge Blending."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import QuantileRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from engine.config.constants import IMPORT_DUTY_RATE, TROY_OUNCE_IN_GRAMS
from engine.model_vol import (
    MIN_SIGMA_FLOOR,
    compute_yang_zhang_volatility,
    estimate_causal_vol_backbone,
)

DEFAULT_CALENDAR_PATH = Path(__file__).resolve().parent / "config" / "calendar.json"

QUANTILE_ALPHAS: tuple[float, ...] = (0.05, 0.15, 0.50, 0.85, 0.95)
QUANTILE_NAMES: tuple[str, ...] = ("p05", "p15", "p50", "p85", "p95")

EXTENDED_QUANTILE_ALPHAS: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.50, 0.80, 0.85, 0.90, 0.95)
EXTENDED_QUANTILE_NAMES: tuple[str, ...] = ("p05", "p10", "p15", "p20", "p50", "p80", "p85", "p90", "p95")

PRUNED_FEATURE_NAMES: tuple[str, ...] = (
    "log_yz_1d",
    "log_yz_5d",
    "log_yz_22d",
    "log_gvz_daily",
    "gvz_chg_5d",
    "dfii10_chg_5d",
    "dxy_ret_5d",
    "xau_xag_ratio_ret_5d",
    "goldbees_premium_z22",
    "vix_level",
    "usdinr_vol_5d",
    "is_macro_event_day",
)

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
class DualQuantileBundle:
    """Fitted standardized LightGBM + Linear QuantileRegressor bundle for a training fold."""

    lgbm_models: dict[str, lgb.LGBMRegressor] | None
    lin_models: dict[str, Pipeline] | None
    fallback_z_quantiles: dict[str, float]
    feature_names: tuple[str, ...]
    alphas: tuple[float, ...] = EXTENDED_QUANTILE_ALPHAS
    names: tuple[str, ...] = EXTENDED_QUANTILE_NAMES


@dataclass(frozen=True)
class LgbmQuantileForecast:
    """Quantile forecast for 1-day and 7-day horizons from the dual-learner engine."""

    quantiles_1d: dict[str, float]
    quantiles_7d: dict[str, float]
    cdf_1d: list[float]
    cdf_7d: list[float]
    is_macro_event: bool
    feature_names: tuple[str, ...]
    quantiles_1d_lgbm: dict[str, float] | None = None
    quantiles_1d_lin: dict[str, float] | None = None
    sigma_hat_next: float = 0.008
    sigma_hat_series: pd.Series | None = None


def load_calendar(calendar_path: Path = DEFAULT_CALENDAR_PATH) -> dict:
    """Load macro and seasonal event calendar."""
    with open(calendar_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def enforce_quantile_order(
    quantiles: dict[str, float],
    keys: Sequence[str] | None = None,
) -> dict[str, float]:
    """Ensure monotonic non-crossing quantiles via Chernozhukov rearrangement (sorting)."""
    if keys is None:
        ordered_keys = tuple(
            k for k in EXTENDED_QUANTILE_NAMES if k in quantiles
        ) or QUANTILE_NAMES
    else:
        ordered_keys = tuple(keys)
    ordered_vals = sorted(float(quantiles[k]) for k in ordered_keys)
    return {k: v for k, v in zip(ordered_keys, ordered_vals)}


def rearrange_quantile_matrix(mat: np.ndarray) -> np.ndarray:
    """Apply Chernozhukov row-wise monotone rearrangement so quantile crossing is strictly 0%."""
    arr = np.asarray(mat, dtype=float)
    if arr.ndim == 1:
        return np.sort(arr)
    return np.sort(arr, axis=1)


def quantiles_to_cdf_101(quantiles: dict[str, float]) -> list[float]:
    """Interpolate 5-point or 9-point quantiles into a smooth 101-point empirical CDF (0%..100%)."""
    if all(k in quantiles for k in EXTENDED_QUANTILE_NAMES):
        q = enforce_quantile_order(quantiles, keys=EXTENDED_QUANTILE_NAMES)
        p00 = q["p05"] - 0.8 * max(1e-4, q["p10"] - q["p05"])
        p100 = q["p95"] + 0.8 * max(1e-4, q["p95"] - q["p90"])
        anchor_probs = np.array([0.00, 0.05, 0.10, 0.15, 0.20, 0.50, 0.80, 0.85, 0.90, 0.95, 1.00], dtype=float)
        anchor_vals = np.array(
            [p00, q["p05"], q["p10"], q["p15"], q["p20"], q["p50"], q["p80"], q["p85"], q["p90"], q["p95"], p100],
            dtype=float,
        )
    else:
        q = enforce_quantile_order(quantiles, keys=QUANTILE_NAMES)
        p05, p15, p50, p85, p95 = (q["p05"], q["p15"], q["p50"], q["p85"], q["p95"])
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
            "is_macro_event_day": is_macro,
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
    """Lag every raw market column so Day T targets only see observables available before T + cutoff."""
    df = panel.sort_index().copy()
    idx = pd.to_datetime(df.index, utc=True)
    df.index = idx

    aligned = pd.DataFrame(index=idx)
    for col in df.columns:
        avail_hour = COLUMN_AVAILABILITY_UTC_HOURS.get(col, 21.0)
        lag_days = max(1, int(math.ceil((avail_hour - target_decision_hour_utc) / 24.0)))
        aligned[col] = df[col].ffill().shift(lag_days)
    return aligned


def build_features_and_targets(
    panel: pd.DataFrame,
    calendar_data: dict | None = None,
    target_decision_hour_utc: float = 6.5,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Construct the 12 pruned, strictly t-1 UTC-lagged features and 1d/7d parity return targets."""
    if panel.empty or "xau_close" not in panel or "usd_inr" not in panel:
        raise ValueError("Panel must contain xau_close and usd_inr columns")

    clean_panel = panel.sort_index().copy()
    clean_panel.index = pd.to_datetime(clean_panel.index, utc=True)

    parity = compute_duty_adjusted_parity_series(clean_panel)
    y_1d = (parity / parity.shift(1)) - 1.0
    y_7d = (parity.shift(-6) / parity.shift(1)) - 1.0

    obs = align_features_strictly_utc(
        clean_panel, target_decision_hour_utc=target_decision_hour_utc
    )
    obs_parity = (obs["xau_close"] / TROY_OUNCE_IN_GRAMS) * 10.0 * obs["usd_inr"] * (1.0 + IMPORT_DUTY_RATE)

    # 1-3: Winsorized Yang-Zhang OHLC log volatilities (1d, 5d, 22d)
    yz = compute_yang_zhang_volatility(
        open_s=obs.get("xau_open"),
        high_s=obs.get("xau_high"),
        low_s=obs.get("xau_low"),
        close_s=obs["xau_close"],
        windows=(1, 5, 22),
    )

    # 4-5: GVZ level & 5d change
    gvz_raw = obs["gvz"] if "gvz" in obs.columns else pd.Series(np.nan, index=obs.index)
    if "gvzcls" in obs.columns:
        gvz_raw = gvz_raw.combine_first(obs["gvzcls"])
    gvz_pct = pd.to_numeric(gvz_raw, errors="coerce")
    gvz_daily = ((gvz_pct / 100.0) / math.sqrt(252.0)).fillna(yz["yz_22d"]).clip(lower=MIN_SIGMA_FLOOR)
    gvz_chg_5d = (gvz_pct - gvz_pct.shift(5)).fillna(0.0)

    # 6: 10Y real yield 5d change
    if "dfii10" in obs.columns:
        dfii10_chg_5d = pd.to_numeric(obs["dfii10"], errors="coerce") - pd.to_numeric(obs["dfii10"], errors="coerce").shift(5)
    else:
        dfii10_chg_5d = pd.Series(0.0, index=obs.index)

    # 7: DXY 5d return
    dxy_col = obs["dx_y_nyb"] if "dx_y_nyb" in obs.columns else obs.get("dtwexbgs")
    if dxy_col is not None:
        dxy_s = pd.to_numeric(dxy_col, errors="coerce").where(lambda s: s > 0)
        dxy_ret_5d = np.log(dxy_s / dxy_s.shift(5))
    else:
        dxy_ret_5d = pd.Series(0.0, index=obs.index)

    # 8: Gold/Silver ratio 5d return
    ag_col = obs["xag_usd"] if "xag_usd" in obs.columns else obs.get("si_f")
    if ag_col is not None:
        ag_s = pd.to_numeric(ag_col, errors="coerce").where(lambda s: s > 0)
        gsr = obs["xau_close"] / ag_s
        xau_xag_ratio_ret_5d = np.log(gsr / gsr.shift(5))
    else:
        xau_xag_ratio_ret_5d = pd.Series(0.0, index=obs.index)

    # 9: GOLDBEES domestic ETF premium z-score (22d)
    if "goldbees_ns" in obs.columns:
        etf_s = pd.to_numeric(obs["goldbees_ns"], errors="coerce").where(lambda s: s > 0)
        raw_ratio = np.log(etf_s / obs_parity)
        roll_mean = raw_ratio.rolling(22, min_periods=10).mean()
        roll_std = raw_ratio.rolling(22, min_periods=10).std().replace(0, np.nan)
        goldbees_premium_z22 = (raw_ratio - roll_mean) / roll_std
    else:
        goldbees_premium_z22 = pd.Series(0.0, index=obs.index)

    # 10: VIX level
    vix_level = pd.to_numeric(obs["vix"], errors="coerce") if "vix" in obs.columns else pd.Series(16.0, index=obs.index)

    # 11: USD/INR 5d realized volatility
    fx_log_ret = np.log(obs["usd_inr"] / obs["usd_inr"].shift(1))
    usdinr_vol_5d = fx_log_ret.rolling(5, min_periods=3).std().clip(lower=1e-4)

    # 12: Macro catalyst day flag
    cal_df = compute_calendar_flags(obs.index, calendar_data=calendar_data)

    features = pd.DataFrame(
        {
            "log_yz_1d": np.log(yz["yz_1d"]),
            "log_yz_5d": np.log(yz["yz_5d"]),
            "log_yz_22d": np.log(yz["yz_22d"]),
            "log_gvz_daily": np.log(gvz_daily),
            "gvz_chg_5d": gvz_chg_5d,
            "dfii10_chg_5d": dfii10_chg_5d,
            "dxy_ret_5d": dxy_ret_5d,
            "xau_xag_ratio_ret_5d": xau_xag_ratio_ret_5d,
            "goldbees_premium_z22": goldbees_premium_z22,
            "vix_level": vix_level,
            "usdinr_vol_5d": usdinr_vol_5d,
            "is_macro_event_day": cal_df["is_macro_event_day"],
        },
        index=obs.index,
    )
    features = features.replace([np.inf, -np.inf], np.nan)
    return features[list(PRUNED_FEATURE_NAMES)], y_1d, y_7d


def fit_dual_quantile_learners(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    sigma_train: pd.Series,
    alphas: Sequence[float] = EXTENDED_QUANTILE_ALPHAS,
    names: Sequence[str] = EXTENDED_QUANTILE_NAMES,
    random_state: int = 42,
) -> DualQuantileBundle:
    """Fit shallow regularized LightGBM + StandardScaler/QuantileRegressor on z_t = r_t / sigma_hat_t."""
    valid_mask = y_train.notna() & sigma_train.notna() & (sigma_train > 0) & X_train.notna().any(axis=1)
    X_tr = X_train.loc[valid_mask]
    y_tr = y_train.loc[valid_mask].astype(float)
    sig_tr = sigma_train.loc[valid_mask].astype(float).clip(lower=MIN_SIGMA_FLOOR)

    # Standardize training targets and clip training targets ONLY at [-6, +6]
    z_tr = (y_tr / sig_tr).clip(-6.0, 6.0)
    fallback_z = {
        name: float(np.quantile(z_tr.to_numpy(dtype=float), alpha)) if len(z_tr) > 0 else 0.0
        for name, alpha in zip(names, alphas)
    }

    if len(X_tr) < 80:
        return DualQuantileBundle(
            lgbm_models=None,
            lin_models=None,
            fallback_z_quantiles=fallback_z,
            feature_names=tuple(X_train.columns),
            alphas=tuple(alphas),
            names=tuple(names),
        )

    lgbm_models: dict[str, lgb.LGBMRegressor] = {}
    lin_models: dict[str, Pipeline] = {}

    for q_name, alpha in zip(names, alphas):
        lgbm = lgb.LGBMRegressor(
            objective="quantile",
            alpha=float(alpha),
            n_estimators=120,
            learning_rate=0.04,
            max_depth=3,
            num_leaves=7,
            min_child_samples=40,
            reg_alpha=1.0,
            reg_lambda=5.0,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            n_jobs=1,
            force_col_wise=True,
            verbose=-1,
            random_state=random_state,
        )
        lgbm.fit(X_tr, z_tr)
        lgbm_models[q_name] = lgbm

        lin_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scaler", StandardScaler()),
                (
                    "qreg",
                    QuantileRegressor(
                        quantile=float(alpha),
                        alpha=0.05,
                        solver="highs",
                    ),
                ),
            ]
        )
        lin_pipe.fit(X_tr, z_tr)
        lin_models[q_name] = lin_pipe

    return DualQuantileBundle(
        lgbm_models=lgbm_models,
        lin_models=lin_models,
        fallback_z_quantiles=fallback_z,
        feature_names=tuple(X_train.columns),
        alphas=tuple(alphas),
        names=tuple(names),
    )


def predict_dual_quantile_learners(
    bundle: DualQuantileBundle,
    X_rows: pd.DataFrame,
    sigma_rows: pd.Series | np.ndarray | float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reconstruct raw return quantiles r_hat = sigma_hat * q_hat(z) and apply Chernozhukov rearrangement."""
    n = len(X_rows)
    if np.isscalar(sigma_rows):
        sig_arr = np.full(n, max(MIN_SIGMA_FLOOR, float(sigma_rows)), dtype=float)
    else:
        sig_arr = np.maximum(MIN_SIGMA_FLOOR, np.asarray(sigma_rows, dtype=float))

    X_in = X_rows[list(bundle.feature_names)]
    names = list(bundle.names)

    if bundle.lgbm_models is None or bundle.lin_models is None:
        base_z = np.array([bundle.fallback_z_quantiles[q] for q in names], dtype=float)
        raw_mat = np.outer(sig_arr, base_z)
        sorted_mat = rearrange_quantile_matrix(raw_mat)
        df_fb = pd.DataFrame(sorted_mat, index=X_rows.index, columns=names)
        return df_fb.copy(), df_fb.copy()

    lgbm_mat = np.column_stack(
        [bundle.lgbm_models[q].predict(X_in) for q in names]
    ) * sig_arr[:, None]
    lin_mat = np.column_stack(
        [bundle.lin_models[q].predict(X_in) for q in names]
    ) * sig_arr[:, None]

    # Chernozhukov row-wise monotone rearrangement -> strictly 0.0% quantile crossing
    lgbm_df = pd.DataFrame(rearrange_quantile_matrix(lgbm_mat), index=X_rows.index, columns=names)
    lin_df = pd.DataFrame(rearrange_quantile_matrix(lin_mat), index=X_rows.index, columns=names)
    return lgbm_df, lin_df


def pinball_loss(y_true: np.ndarray, q_pred: np.ndarray, tau: float) -> np.ndarray:
    """Quantile pinball loss rho_tau(y - q)."""
    err = np.asarray(y_true, dtype=float) - np.asarray(q_pred, dtype=float)
    return np.where(err >= 0.0, tau * err, (tau - 1.0) * err)


def compute_online_hedge_weights(
    realized_returns: np.ndarray,
    sigma_values: np.ndarray,
    learner_preds: Sequence[dict[str, np.ndarray]],
    window: int = 60,
    eta: float = 0.6,
    min_weight: float = 0.10,
    alphas: Sequence[float] = EXTENDED_QUANTILE_ALPHAS,
    names: Sequence[str] = EXTENDED_QUANTILE_NAMES,
) -> np.ndarray:
    """Compute trailing-window Online Exponential Pinball-Loss (Hedge) weights in pure NumPy.

    Weights strictly sum to 1.0 and each learner receives at least `min_weight` (default 0.10).
    """
    n_learners = len(learner_preds)
    if n_learners == 0:
        raise ValueError("Need at least one learner")
    uniform = np.full(n_learners, 1.0 / n_learners, dtype=float)

    y = np.asarray(realized_returns, dtype=float)
    sig = np.maximum(MIN_SIGMA_FLOOR, np.asarray(sigma_values, dtype=float))
    if len(y) == 0:
        return uniform

    y_win = y[-window:]
    sig_win = sig[-window:]
    valid = np.isfinite(y_win) & np.isfinite(sig_win)
    if valid.sum() < 5:
        return uniform

    cum_losses = np.zeros(n_learners, dtype=float)
    for m_idx, pred_dict in enumerate(learner_preds):
        loss_sum = 0.0
        q_count = 0
        for q_name, tau in zip(names, alphas):
            if q_name not in pred_dict:
                continue
            q_arr = np.asarray(pred_dict[q_name], dtype=float)[-window:]
            if len(q_arr) != len(y_win):
                continue
            # Volatility-normalized pinball loss keeps Hedge scale-invariant across regimes
            pl = pinball_loss(y_win[valid] / sig_win[valid], q_arr[valid] / sig_win[valid], float(tau))
            loss_sum += float(np.sum(pl))
            q_count += 1
        cum_losses[m_idx] = loss_sum / max(1, q_count)

    shifted = cum_losses - float(np.min(cum_losses))
    raw_w = np.exp(-eta * shifted)
    raw_sum = float(np.sum(raw_w))
    if not np.isfinite(raw_sum) or raw_sum <= 0.0:
        return uniform
    norm_w = raw_w / raw_sum

    floor = min(float(min_weight), 1.0 / n_learners)
    weights = floor + (1.0 - n_learners * floor) * norm_w
    return weights / float(np.sum(weights))


def blend_learner_quantiles(
    learner_dicts: Sequence[dict[str, float]],
    weights: Sequence[float],
    names: Sequence[str] = EXTENDED_QUANTILE_NAMES,
) -> dict[str, float]:
    """Blend multiple learner quantile dicts using Hedge weights and enforce monotonicity."""
    w_arr = np.asarray(weights, dtype=float)
    w_arr = w_arr / float(np.sum(w_arr))
    available_names = tuple(k for k in names if all(k in d for d in learner_dicts))
    if not available_names:
        available_names = QUANTILE_NAMES
    blended = {
        k: float(sum(w_arr[i] * float(learner_dicts[i][k]) for i in range(len(learner_dicts))))
        for k in available_names
    }
    return enforce_quantile_order(blended, keys=available_names)


def train_and_predict_quantiles(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_pred: pd.DataFrame,
    alphas: Sequence[float] = QUANTILE_ALPHAS,
    random_state: int = 42,
) -> dict[str, float]:
    """Compatibility helper: train dual learners with realized rolling vol scale & predict latest row."""
    sig_proxy = (
        y_train.rolling(22, min_periods=5).std().shift(1).clip(lower=MIN_SIGMA_FLOOR).bfill().fillna(0.008)
    )
    bundle = fit_dual_quantile_learners(
        X_train=X_train,
        y_train=y_train,
        sigma_train=sig_proxy,
        alphas=tuple(alphas),
        names=QUANTILE_NAMES if len(alphas) == 5 else EXTENDED_QUANTILE_NAMES,
        random_state=random_state,
    )
    sig_pred = float(sig_proxy.iloc[-1]) if len(sig_proxy) > 0 else 0.008
    lgbm_df, lin_df = predict_dual_quantile_learners(bundle, X_pred.iloc[[-1]], sig_pred)
    q_lgbm = {c: float(lgbm_df[c].iloc[0]) for c in lgbm_df.columns}
    q_lin = {c: float(lin_df[c].iloc[0]) for c in lin_df.columns}
    return blend_learner_quantiles([q_lgbm, q_lin], [0.5, 0.5], names=list(lgbm_df.columns))


def forecast_lgbm_quantiles(
    panel: pd.DataFrame,
    calendar_data: dict | None = None,
    target_decision_hour_utc: float = 6.5,
    random_state: int = 42,
) -> LgbmQuantileForecast:
    """Fit QLIKE vol + dual quantile learners on available history and forecast next 1d & 7d."""
    cal = calendar_data or load_calendar()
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

    clean_panel = ext_panel.sort_index()
    obs_ext = align_features_strictly_utc(clean_panel, target_decision_hour_utc=target_decision_hour_utc)
    sigma_full, _, _ = estimate_causal_vol_backbone(
        obs_ext,
        y_1d,
        train_end_pos=len(obs_ext) - 1,
    )

    X_hist = X.iloc[:-1]
    X_next = X.iloc[[-1]]
    y1_hist = y_1d.iloc[:-1]
    y7_hist = y_7d.iloc[:-1]
    sig_hist = sigma_full.iloc[:-1]
    sig_next = float(sigma_full.iloc[-1])

    bundle_1d = fit_dual_quantile_learners(
        X_hist, y1_hist, sig_hist,
        alphas=EXTENDED_QUANTILE_ALPHAS,
        names=EXTENDED_QUANTILE_NAMES,
        random_state=random_state,
    )
    lgbm_1d_df, lin_1d_df = predict_dual_quantile_learners(bundle_1d, X_next, sig_next)
    q_1d_lgbm = {c: float(lgbm_1d_df[c].iloc[0]) for c in EXTENDED_QUANTILE_NAMES}
    q_1d_lin = {c: float(lin_1d_df[c].iloc[0]) for c in EXTENDED_QUANTILE_NAMES}
    q_1d_blend = blend_learner_quantiles([q_1d_lgbm, q_1d_lin], [0.5, 0.5], names=EXTENDED_QUANTILE_NAMES)

    # 7-day horizon scaled cleanly by sqrt(7) conditional volatility
    sig_7d_hist = sig_hist * math.sqrt(7.0)
    sig_7d_next = sig_next * math.sqrt(7.0)
    bundle_7d = fit_dual_quantile_learners(
        X_hist, y7_hist, sig_7d_hist,
        alphas=QUANTILE_ALPHAS,
        names=QUANTILE_NAMES,
        random_state=random_state,
    )
    lgbm_7d_df, lin_7d_df = predict_dual_quantile_learners(bundle_7d, X_next, sig_7d_next)
    q_7d_lgbm = {c: float(lgbm_7d_df[c].iloc[0]) for c in QUANTILE_NAMES}
    q_7d_lin = {c: float(lin_7d_df[c].iloc[0]) for c in QUANTILE_NAMES}
    q_7d_blend = blend_learner_quantiles([q_7d_lgbm, q_7d_lin], [0.5, 0.5], names=QUANTILE_NAMES)

    return LgbmQuantileForecast(
        quantiles_1d={k: q_1d_blend[k] for k in QUANTILE_NAMES},
        quantiles_7d=q_7d_blend,
        cdf_1d=quantiles_to_cdf_101(q_1d_blend),
        cdf_7d=quantiles_to_cdf_101(q_7d_blend),
        is_macro_event=bool(int(X_next["is_macro_event_day"].iloc[0]) == 1),
        feature_names=tuple(X.columns),
        quantiles_1d_lgbm=q_1d_lgbm,
        quantiles_1d_lin=q_1d_lin,
        sigma_hat_next=sig_next,
        sigma_hat_series=sig_hist,
    )
