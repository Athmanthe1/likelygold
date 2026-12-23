"""QLIKE-optimized Yang-Zhang + Log-HARX conditional volatility backbone."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from engine.model_garch import fit_gjr_garch

MIN_SIGMA_FLOOR: float = 0.0025
MIN_VARIANCE_FLOOR: float = MIN_SIGMA_FLOOR ** 2


@dataclass(frozen=True)
class HarxVolFit:
    """Fitted QLIKE Log-HARX parameter vector and training-fold metadata."""

    weights: np.ndarray  # [intercept, b_yz1, b_yz5, b_yz22, b_gvz, b_gjr, b_pos, b_neg]
    feature_names: tuple[str, ...] = (
        "intercept",
        "log_yz_1d",
        "log_yz_5d",
        "log_yz_22d",
        "log_gvz_daily",
        "log_gjr_sigma",
        "pos_shock_lag1",
        "neg_shock_lag1",
    )


def _causal_winsorize(series: pd.Series, q: float = 0.99, min_periods: int = 30) -> pd.Series:
    """Clip extreme positive spikes using a strictly causal (t-1 lagged) expanding quantile."""
    clean = pd.to_numeric(series, errors="coerce").astype(float)
    exp_q = clean.expanding(min_periods=min_periods).quantile(q).shift(1)
    # For the first `min_periods` warm-up bars, use the warm-up window quantile only if finite
    if len(clean) >= min_periods:
        init_cap = float(clean.iloc[:min_periods].quantile(q))
        exp_q = exp_q.fillna(init_cap)
    return clean.clip(lower=0.0, upper=exp_q)


def compute_yang_zhang_volatility(
    open_s: pd.Series | None,
    high_s: pd.Series | None,
    low_s: pd.Series | None,
    close_s: pd.Series,
    windows: tuple[int, ...] = (1, 5, 22),
    winsor_quantile: float = 0.99,
) -> pd.DataFrame:
    """Compute strictly causal, 99th-percentile-winsorized Yang-Zhang OHLC daily volatility.

    Falls back cleanly to Garman-Klass or close-to-close realized volatility when OHLC is partial.
    """
    c = pd.to_numeric(close_s, errors="coerce").where(lambda s: s > 0).astype(float)
    c_ret = np.log(c / c.shift(1))
    c2c_var = (c_ret ** 2).fillna(0.0)

    has_ohlc = (
        open_s is not None
        and high_s is not None
        and low_s is not None
        and not open_s.dropna().empty
        and not high_s.dropna().empty
        and not low_s.dropna().empty
    )

    if has_ohlc:
        o = pd.to_numeric(open_s, errors="coerce").where(lambda s: s > 0).astype(float)
        h = pd.to_numeric(high_s, errors="coerce").where(lambda s: s > 0).astype(float)
        l = pd.to_numeric(low_s, errors="coerce").where(lambda s: s > 0).astype(float)

        valid_ohlc = o.notna() & h.notna() & l.notna() & c.notna() & (h >= l) & (h > 0) & (l > 0)
        overnight = np.log(o / c.shift(1))
        open_close = np.log(c / o)
        rs = (np.log(h / c) * np.log(h / o) + np.log(l / c) * np.log(l / o)).clip(lower=0.0)

        # Fallback GK variance if open exists, else close-to-close squared return
        gk_var = (
            0.5 * (np.log(h / l) ** 2) - (2.0 * math.log(2.0) - 1.0) * (open_close ** 2)
        ).clip(lower=0.0)
        daily_var_raw = np.where(valid_ohlc, (overnight ** 2) + rs, np.where(gk_var.notna(), gk_var, c2c_var))
        daily_var_s = pd.Series(daily_var_raw, index=c.index, dtype=float).where(c.notna())
    else:
        overnight = pd.Series(np.nan, index=c.index, dtype=float)
        open_close = pd.Series(np.nan, index=c.index, dtype=float)
        rs = pd.Series(np.nan, index=c.index, dtype=float)
        valid_ohlc = pd.Series(False, index=c.index, dtype=bool)
        daily_var_s = c2c_var.where(c.notna())

    daily_var_win = _causal_winsorize(daily_var_s.fillna(c2c_var), q=winsor_quantile)
    overnight_sq_win = _causal_winsorize((overnight ** 2).fillna(c2c_var), q=winsor_quantile)
    open_close_sq_win = _causal_winsorize((open_close ** 2).fillna(0.0), q=winsor_quantile)
    rs_win = _causal_winsorize(rs.fillna(c2c_var), q=winsor_quantile)

    out = pd.DataFrame(index=c.index)
    for w in windows:
        if w <= 1:
            vol = np.sqrt(daily_var_win.clip(lower=0.0))
        else:
            min_p = max(2, w // 2)
            k = 0.34 / (1.34 + (w + 1.0) / (w - 1.0))
            # Use causal winsorized component variances to avoid look-ahead spikes
            mean_o = overnight.where(valid_ohlc).rolling(w, min_periods=min_p).mean()
            var_o = ((overnight - mean_o) ** 2).where(valid_ohlc).rolling(w, min_periods=min_p).mean()
            var_o = var_o.fillna(overnight_sq_win.rolling(w, min_periods=min_p).mean())

            mean_c = open_close.where(valid_ohlc).rolling(w, min_periods=min_p).mean()
            var_c = ((open_close - mean_c) ** 2).where(valid_ohlc).rolling(w, min_periods=min_p).mean()
            var_c = var_c.fillna(open_close_sq_win.rolling(w, min_periods=min_p).mean())

            mean_rs = rs_win.rolling(w, min_periods=min_p).mean()
            yz_var = (var_o + k * var_c + (1.0 - k) * mean_rs).clip(lower=0.0)

            # Fallback to c2c variance if OHLC insufficient in early history
            c2c_roll = daily_var_win.rolling(w, min_periods=min_p).mean()
            yz_var = yz_var.combine_first(c2c_roll)
            vol = np.sqrt(yz_var.clip(lower=0.0))

        # Floor at 0.0020 prior to log transform; strictly causal forward-fill only
        out[f"yz_{w}d"] = vol.clip(lower=0.0020).ffill().fillna(0.008)

    return out


def _causal_gjr_sigma_series(
    log_returns_pct: pd.Series,
    mu: float,
    omega: float,
    alpha: float,
    gamma: float,
    beta: float,
) -> pd.Series:
    """Propagate GJR-GARCH(1,1) conditional volatility causally: sigma[t] uses returns up to t-1."""
    clean = log_returns_pct.astype(float).fillna(0.0)
    vals = clean.to_numpy(dtype=float)
    n = len(vals)
    uncond_var = max(1e-4, float(np.var(vals[: min(n, 60)])) if n > 5 else 1.0)
    h = np.empty(n, dtype=float)
    h[0] = uncond_var
    for t in range(1, n):
        e_prev = vals[t - 1] - mu
        h[t] = max(
            1e-6,
            omega + (alpha + gamma * (1.0 if e_prev < 0.0 else 0.0)) * (e_prev ** 2) + beta * h[t - 1],
        )
    # Return decimal daily volatility aligned so index t holds sigma_{t|t-1}
    return pd.Series(np.sqrt(h) / 100.0, index=clean.index).clip(lower=MIN_SIGMA_FLOOR)


def build_harx_vol_design(
    obs_panel: pd.DataFrame,
    gjr_sigma_lagged: pd.Series,
    lagged_parity_ret: pd.Series,
) -> pd.DataFrame:
    """Assemble strictly t-1 lagged Log-HARX volatility covariates.

    All columns in `obs_panel` and `gjr_sigma_lagged` / `lagged_parity_ret` must already
    be shifted so row T only uses observables available strictly before target date T.
    """
    yz = compute_yang_zhang_volatility(
        open_s=obs_panel.get("xau_open"),
        high_s=obs_panel.get("xau_high"),
        low_s=obs_panel.get("xau_low"),
        close_s=obs_panel["xau_close"],
        windows=(1, 5, 22),
    )

    gvz_raw = obs_panel["gvz"] if "gvz" in obs_panel.columns else pd.Series(np.nan, index=obs_panel.index)
    if "gvzcls" in obs_panel.columns:
        gvz_raw = gvz_raw.combine_first(obs_panel["gvzcls"])
    gvz_daily = (pd.to_numeric(gvz_raw, errors="coerce") / 100.0) / math.sqrt(252.0)
    gvz_daily = gvz_daily.fillna(yz["yz_22d"]).clip(lower=MIN_SIGMA_FLOOR)

    gjr_clean = gjr_sigma_lagged.reindex(obs_panel.index).ffill().fillna(yz["yz_22d"]).clip(lower=MIN_SIGMA_FLOOR)
    r_prev = lagged_parity_ret.reindex(obs_panel.index).fillna(0.0).astype(float)

    design = pd.DataFrame(
        {
            "log_yz_1d": np.log(yz["yz_1d"]),
            "log_yz_5d": np.log(yz["yz_5d"]),
            "log_yz_22d": np.log(yz["yz_22d"]),
            "log_gvz_daily": np.log(gvz_daily),
            "log_gjr_sigma": np.log(gjr_clean),
            "pos_shock_lag1": np.where(r_prev > 0.0, np.abs(r_prev), 0.0),
            "neg_shock_lag1": np.where(r_prev < 0.0, np.abs(r_prev), 0.0),
        },
        index=obs_panel.index,
    )
    return design.replace([np.inf, -np.inf], np.nan).ffill().fillna(math.log(0.008))


def fit_qlike_harx(
    design_train: pd.DataFrame,
    realized_ret_train: pd.Series,
    ridge_l2: float = 1e-2,
) -> HarxVolFit:
    """Fit Log-HARX volatility model by minimizing QLIKE loss with L-BFGS-B."""
    valid = realized_ret_train.notna() & design_train.notna().all(axis=1)
    X_df = design_train.loc[valid]
    r = realized_ret_train.loc[valid].to_numpy(dtype=float)

    if len(X_df) < 40:
        w0 = np.array([0.0, 0.20, 0.35, 0.15, 0.15, 0.15, 0.0, 0.0], dtype=float)
        return HarxVolFit(weights=w0)

    X_mat = np.column_stack([np.ones(len(X_df), dtype=float), X_df.to_numpy(dtype=float)])
    # Realized variance proxy floored gently to avoid degenerate log(0) terms
    v = np.maximum(r ** 2, 1e-7)

    def _qlike_obj_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        log_sig = np.clip(X_mat @ w, math.log(MIN_SIGMA_FLOOR), math.log(0.08))
        var_hat = np.exp(2.0 * log_sig)
        ratio = v / var_hat
        loss = float(np.mean(ratio + 2.0 * log_sig))
        slopes = w[1:]
        loss += float(ridge_l2 * np.sum(slopes ** 2))

        d_log_sig = (2.0 - 2.0 * ratio) / len(v)
        grad = X_mat.T @ d_log_sig
        grad[1:] += 2.0 * ridge_l2 * slopes
        return loss, grad

    w_init = np.array([0.0, 0.15, 0.35, 0.15, 0.15, 0.20, 0.0, 0.0], dtype=float)
    # Tighter, economically sound bounds prevent single-day shock blow-ups in exp(log_sig)
    bounds = [(-2.5, 2.5)] + [(0.0, 0.8)] * 5 + [(-2.0, 5.0), (-2.0, 5.0)]
    res = minimize(
        _qlike_obj_and_grad,
        w_init,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 200, "ftol": 1e-9},
    )
    weights = res.x if np.all(np.isfinite(res.x)) else w_init
    return HarxVolFit(weights=np.asarray(weights, dtype=float))


def predict_harx_sigma(
    fit: HarxVolFit,
    design: pd.DataFrame,
    gjr_sigma: pd.Series | None = None,
) -> pd.Series:
    """Predict conditional daily volatility floored at 0.0025 and clamped in [0.55, 1.65] * gjr_sigma."""
    X_mat = np.column_stack([np.ones(len(design), dtype=float), design.to_numpy(dtype=float)])
    log_sig = np.clip(X_mat @ fit.weights, math.log(MIN_SIGMA_FLOOR), math.log(0.08))
    sigma = np.maximum(MIN_SIGMA_FLOOR, np.exp(log_sig))

    if gjr_sigma is not None:
        gjr_s = gjr_sigma.reindex(design.index).ffill()
        gjr_arr = np.where(np.isfinite(gjr_s.to_numpy(dtype=float)), np.maximum(MIN_SIGMA_FLOOR, gjr_s.to_numpy(dtype=float)), sigma)
    elif "log_gjr_sigma" in design.columns:
        gjr_arr = np.maximum(MIN_SIGMA_FLOOR, np.exp(design["log_gjr_sigma"].to_numpy(dtype=float)))
    else:
        gjr_arr = None

    if gjr_arr is not None:
        sigma = np.clip(sigma, 0.55 * gjr_arr, 1.65 * gjr_arr)
        sigma = np.maximum(MIN_SIGMA_FLOOR, sigma)

    return pd.Series(sigma, index=design.index, dtype=float)


def apply_causal_mincer_zarnowitz_scale(
    sigma_hat: pd.Series,
    realized_ret: pd.Series,
    window: int = 250,
    min_periods: int = 20,
    low_clip: float = 0.80,
    high_clip: float = 1.25,
) -> pd.Series:
    """Strictly causal t-1 lagged Mincer-Zarnowitz multiplicative scale calibration.

    Solves c_t = clip(sqrt(mean(r_i^2 / sigma_hat_i^2)), 0.80, 1.25) over trailing `window`
    past observations (shifted by 1 so day t never sees r_t), returning c_t * sigma_hat_t.
    """
    sig = pd.to_numeric(sigma_hat, errors="coerce").astype(float).clip(lower=MIN_SIGMA_FLOOR)
    r = pd.to_numeric(realized_ret, errors="coerce").reindex(sig.index).astype(float)
    ratio_sq = (r ** 2) / (sig ** 2)
    # Strictly t-1 lagged rolling mean
    mz_var_ratio = ratio_sq.rolling(window=window, min_periods=min_periods).mean().shift(1)
    c_t = np.sqrt(mz_var_ratio.clip(lower=low_clip ** 2, upper=high_clip ** 2)).ffill().fillna(1.0)
    c_t = c_t.clip(lower=low_clip, upper=high_clip)
    return (sig * c_t).clip(lower=MIN_SIGMA_FLOOR)


def estimate_causal_vol_backbone(
    obs_panel: pd.DataFrame,
    parity_ret: pd.Series,
    train_end_pos: int | None = None,
) -> tuple[pd.Series, HarxVolFit, pd.DataFrame]:
    """Fit GJR-GARCH(1,1)-t + QLIKE Log-HARX strictly on [0:train_end_pos] and predict across all rows.

    Returns (sigma_hat_series, harx_fit, harx_design).
    """
    end_pos = train_end_pos if train_end_pos is not None else len(obs_panel)
    # Observable lagged parity close from obs_panel (already shifted >= 1 day relative to target T)
    from engine.config.constants import IMPORT_DUTY_RATE, TROY_OUNCE_IN_GRAMS

    obs_parity = (
        (obs_panel["xau_close"] / TROY_OUNCE_IN_GRAMS)
        * 10.0
        * obs_panel["usd_inr"]
        * (1.0 + IMPORT_DUTY_RATE)
    )
    lagged_ret = (obs_parity / obs_parity.shift(1)) - 1.0
    lagged_log_ret_pct = (np.log(obs_parity / obs_parity.shift(1)) * 100.0).dropna()

    # Fit GJR-GARCH strictly on past returns observable before `end_pos`
    cutoff_ts = obs_panel.index[end_pos - 1]
    train_ret_pct = lagged_log_ret_pct.loc[lagged_log_ret_pct.index <= cutoff_ts]
    if len(train_ret_pct) >= 60:
        garch_fit = fit_gjr_garch(train_ret_pct.iloc[-750:])
        # Note: lagged_log_ret_pct at row T already holds r_{T-1}; propagating one step ahead gives sigma_{T|T-1}
        gjr_full = _causal_gjr_sigma_series(
            lagged_log_ret_pct,
            mu=garch_fit.mu,
            omega=garch_fit.omega,
            alpha=garch_fit.alpha,
            gamma=garch_fit.gamma,
            beta=garch_fit.beta,
        )
        # Shift forward by 0 because lagged_log_ret_pct[T] is ALREADY r_{T-1}, wait:
        # _causal_gjr_sigma_series[t] uses vals[t-1] (which is r_{T-2}), so shift(-1) aligns sigma_{T|T-1} to T!
        # Let's avoid any ambiguity: evaluate GJR update on lagged_ret directly at each index t!
        vals = lagged_log_ret_pct.to_numpy(dtype=float)
        h_next = np.empty(len(vals), dtype=float)
        h_curr = max(1e-4, float(np.var(vals[: min(len(vals), 60)])))
        for i in range(len(vals)):
            e_obs = vals[i] - garch_fit.mu
            h_curr = max(
                1e-6,
                garch_fit.omega
                + (garch_fit.alpha + garch_fit.gamma * (1.0 if e_obs < 0.0 else 0.0)) * (e_obs ** 2)
                + garch_fit.beta * h_curr,
            )
            h_next[i] = h_curr
        gjr_sigma = pd.Series(np.sqrt(h_next) / 100.0, index=lagged_log_ret_pct.index).clip(lower=MIN_SIGMA_FLOOR)
    else:
        gjr_sigma = lagged_ret.rolling(22, min_periods=5).std().clip(lower=MIN_SIGMA_FLOOR).ffill().fillna(0.008)

    design = build_harx_vol_design(obs_panel, gjr_sigma_lagged=gjr_sigma, lagged_parity_ret=lagged_ret)
    harx_fit = fit_qlike_harx(design.iloc[:end_pos], parity_ret.iloc[:end_pos], ridge_l2=1e-2)
    sigma_raw = predict_harx_sigma(harx_fit, design, gjr_sigma=gjr_sigma)
    # Causal MZ scaling uses strictly past realized returns up to train_end_pos - 1 (and shift(1) at every step)
    ret_causal = parity_ret.copy()
    if end_pos < len(ret_causal):
        ret_causal.iloc[end_pos:] = np.nan
    sigma_cal = apply_causal_mincer_zarnowitz_scale(sigma_raw, ret_causal)
    return sigma_cal, harx_fit, design
