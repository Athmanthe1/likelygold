"""Rolling GJR-GARCH(1,1) + Joint Filtered Historical Simulation (FHS) model."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from arch import arch_model

from engine.config.constants import DEFAULT_LOCAL_SPREAD_INR_PER_10G
from engine.pricing import calculate_landed_price

# Empirical 24-hour UTC variance share profile for global spot gold (sums to 1.0).
# Reflects Asia (00-06 UTC), London AM/fix (07-11 UTC), NY/COMEX overlap (12-17 UTC),
# and late NY/Asia handoff (18-23 UTC).
DEFAULT_HOURLY_VARIANCE_WEIGHTS: tuple[float, ...] = (
    0.022, 0.020, 0.020, 0.022, 0.024, 0.028,  # 00-05 UTC
    0.036, 0.048, 0.055, 0.052, 0.048, 0.052,  # 06-11 UTC (London morning + IBJA windows)
    0.070, 0.085, 0.088, 0.080, 0.068, 0.050,  # 12-17 UTC (COMEX / US macro releases)
    0.038, 0.032, 0.028, 0.026, 0.024, 0.024,  # 18-23 UTC
)

QUANTILE_LEVELS: tuple[float, ...] = (0.05, 0.15, 0.50, 0.85, 0.95)
EXTENDED_QUANTILE_LEVELS: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.50, 0.80, 0.85, 0.90, 0.95)
EXTENDED_QUANTILE_NAMES: tuple[str, ...] = ("p05", "p10", "p15", "p20", "p50", "p80", "p85", "p90", "p95")


@dataclass(frozen=True)
class GarchFitResult:
    """Fitted GJR-GARCH(1,1) parameters and standardized residuals."""

    mu: float
    omega: float
    alpha: float
    gamma: float
    beta: float
    last_var: float
    last_resid: float
    std_resid: pd.Series
    cond_vol: pd.Series


@dataclass(frozen=True)
class GarchForecast:
    """Joint FHS forecast outputs for 1-day, day-by-day, and 7-day horizons."""

    quantiles_1d: dict[str, float]
    quantiles_7d: dict[str, float]
    cdf_1d: list[float]
    cdf_7d: list[float]
    cond_daily_vol_pct: float
    vol_regime_high: bool
    clock_lag_scale: float
    daily_quantiles_7d: tuple[dict[str, float], ...] = ()
    quantiles_1d_ext: dict[str, float] | None = None


def estimate_hourly_variance_weights(
    intraday_returns: pd.Series | None = None,
) -> np.ndarray:
    """Return normalized 24-hour UTC variance weights (sums to 1.0)."""
    if intraday_returns is None or intraday_returns.empty:
        arr = np.asarray(DEFAULT_HOURLY_VARIANCE_WEIGHTS, dtype=float)
        return arr / arr.sum()

    idx = pd.to_datetime(intraday_returns.index, utc=True)
    sq = (intraday_returns.astype(float) ** 2).groupby(idx.hour).mean()
    weights = np.asarray(DEFAULT_HOURLY_VARIANCE_WEIGHTS, dtype=float)
    for hour, val in sq.items():
        if 0 <= int(hour) < 24 and math.isfinite(float(val)) and float(val) > 0:
            weights[int(hour)] = float(val)
    return weights / weights.sum()


def compute_clock_lag_scale(
    current_utc_hour: float,
    next_ibja_utc_hour: float = 11.5,
    hourly_weights: Sequence[float] | None = None,
    min_scale: float = 0.35,
) -> float:
    """Scale 1-day variance to remaining unobserved UTC hours until next IBJA print."""
    weights = (
        np.asarray(hourly_weights, dtype=float)
        if hourly_weights is not None
        else np.asarray(DEFAULT_HOURLY_VARIANCE_WEIGHTS, dtype=float)
    )
    weights = weights / weights.sum()

    cur_h = int(math.floor(current_utc_hour)) % 24
    tgt_h = int(math.ceil(next_ibja_utc_hour)) % 24
    hours_ahead = (tgt_h - cur_h) % 24
    if hours_ahead == 0:
        hours_ahead = 24

    remaining_weight = sum(weights[(cur_h + step) % 24] for step in range(hours_ahead))
    scale = math.sqrt(max(0.0, remaining_weight))
    return float(max(min_scale, min(1.0, scale)))


def fit_gjr_garch(log_returns_pct: pd.Series) -> GarchFitResult:
    """Fit GJR-GARCH(1,1) on percentage log-returns (100 * ln(P_t/P_{t-1}))."""
    clean = log_returns_pct.dropna().astype(float)
    if len(clean) < 60:
        raise ValueError(f"Need at least 60 return observations for GARCH, got {len(clean)}")

    try:
        model = arch_model(
            clean,
            mean="Constant",
            vol="GARCH",
            p=1,
            o=1,
            q=1,
            dist="StudentsT",
            rescale=False,
        )
        res = model.fit(disp="off", show_warning=False)
        params = res.params

        mu = float(params.get("mu", clean.mean()))
        omega = float(max(1e-6, params.get("omega", 0.05)))
        alpha = float(max(0.0, params.get("alpha[1]", 0.05)))
        gamma = float(params.get("gamma[1]", 0.0))
        beta = float(max(0.0, params.get("beta[1]", 0.85)))

        # Ensure weak stationarity for multi-step path stability
        persistence = alpha + 0.5 * gamma + beta
        if persistence >= 0.995:
            shrink = 0.99 / persistence
            alpha *= shrink
            gamma *= shrink
            beta *= shrink

        cond_vol = pd.Series(res.conditional_volatility, index=clean.index).clip(lower=1e-4)
        std_resid = pd.Series(res.std_resid, index=clean.index).replace([np.inf, -np.inf], np.nan).dropna()
        last_var = float(cond_vol.iloc[-1] ** 2)
        last_resid = float(clean.iloc[-1] - mu)
        return GarchFitResult(
            mu=mu,
            omega=omega,
            alpha=alpha,
            gamma=gamma,
            beta=beta,
            last_var=last_var,
            last_resid=last_resid,
            std_resid=std_resid,
            cond_vol=cond_vol,
        )
    except Exception:
        # Robust EWMA fallback if optimizer fails on pathological window
        lam = 0.94
        mu = float(clean.mean())
        centered = clean - mu
        var_series = centered.pow(2).ewm(alpha=1.0 - lam, adjust=False).mean().clip(lower=1e-4)
        cond_vol = np.sqrt(var_series)
        std_resid = (centered / cond_vol).dropna()
        return GarchFitResult(
            mu=mu,
            omega=1e-4,
            alpha=1.0 - lam,
            gamma=0.0,
            beta=lam,
            last_var=float(var_series.iloc[-1]),
            last_resid=float(centered.iloc[-1]),
            std_resid=std_resid,
            cond_vol=cond_vol,
        )


def compute_mixture_fhs_probs(
    pool_size: int,
    half_life: float = 60.0,
    recency_weight: float = 0.75,
) -> np.ndarray:
    """75% exponential recency (half_life=60d) + 25% uniform full-history sampling weights."""
    if pool_size <= 0:
        return np.array([], dtype=float)
    if pool_size == 1:
        return np.array([1.0], dtype=float)
    ages = np.arange(pool_size - 1, -1, -1, dtype=float)
    exp_w = 0.5 ** (ages / max(1.0, float(half_life)))
    exp_p = exp_w / float(np.sum(exp_w))
    unif_p = np.full(pool_size, 1.0 / pool_size, dtype=float)
    w_rec = float(max(0.0, min(1.0, recency_weight)))
    probs = w_rec * exp_p + (1.0 - w_rec) * unif_p
    return probs / float(np.sum(probs))


def _simulate_fhs_paths(
    xau_fit: GarchFitResult,
    fx_fit: GarchFitResult,
    horizon: int,
    n_paths: int,
    rng: np.random.Generator,
    use_mixture_recency: bool = True,
    half_life: float = 60.0,
    recency_weight: float = 0.75,
) -> tuple[np.ndarray, np.ndarray]:
    """Run joint Filtered Historical Simulation preserving Gold-INR correlation."""
    common_idx = xau_fit.std_resid.index.intersection(fx_fit.std_resid.index)
    if len(common_idx) < 30:
        z_xau_pool = xau_fit.std_resid.to_numpy(dtype=float)
        z_fx_pool = fx_fit.std_resid.to_numpy(dtype=float)
        min_len = min(len(z_xau_pool), len(z_fx_pool))
        z_xau_pool = z_xau_pool[-min_len:]
        z_fx_pool = z_fx_pool[-min_len:]
    else:
        z_xau_pool = xau_fit.std_resid.loc[common_idx].to_numpy(dtype=float)
        z_fx_pool = fx_fit.std_resid.loc[common_idx].to_numpy(dtype=float)

    pool_size = len(z_xau_pool)
    probs = (
        compute_mixture_fhs_probs(pool_size, half_life=half_life, recency_weight=recency_weight)
        if use_mixture_recency and pool_size >= 30
        else None
    )
    h_xau = np.full(n_paths, xau_fit.last_var, dtype=float)
    h_fx = np.full(n_paths, fx_fit.last_var, dtype=float)
    e_xau = np.full(n_paths, xau_fit.last_resid, dtype=float)
    e_fx = np.full(n_paths, fx_fit.last_resid, dtype=float)

    cum_r_xau = np.zeros(n_paths, dtype=float)
    cum_r_fx = np.zeros(n_paths, dtype=float)

    for _ in range(horizon):
        h_xau = (
            xau_fit.omega
            + (xau_fit.alpha + xau_fit.gamma * (e_xau < 0.0)) * (e_xau ** 2)
            + xau_fit.beta * h_xau
        )
        h_fx = (
            fx_fit.omega
            + (fx_fit.alpha + fx_fit.gamma * (e_fx < 0.0)) * (e_fx ** 2)
            + fx_fit.beta * h_fx
        )
        h_xau = np.clip(h_xau, 1e-6, None)
        h_fx = np.clip(h_fx, 1e-6, None)

        if probs is not None:
            draw_idx = rng.choice(pool_size, size=n_paths, replace=True, p=probs)
        else:
            draw_idx = rng.integers(0, pool_size, size=n_paths)
        e_xau = np.sqrt(h_xau) * z_xau_pool[draw_idx]
        e_fx = np.sqrt(h_fx) * z_fx_pool[draw_idx]

        cum_r_xau += xau_fit.mu + e_xau
        cum_r_fx += fx_fit.mu + e_fx

    return cum_r_xau / 100.0, cum_r_fx / 100.0


def _simulate_fhs_daily_trajectory(
    xau_fit: GarchFitResult,
    fx_fit: GarchFitResult,
    horizon: int,
    n_paths: int,
    rng: np.random.Generator,
    use_mixture_recency: bool = True,
    half_life: float = 60.0,
    recency_weight: float = 0.75,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Run joint FHS and return cumulative log-returns at each step 1..horizon."""
    common_idx = xau_fit.std_resid.index.intersection(fx_fit.std_resid.index)
    if len(common_idx) < 30:
        z_xau_pool = xau_fit.std_resid.to_numpy(dtype=float)
        z_fx_pool = fx_fit.std_resid.to_numpy(dtype=float)
        min_len = min(len(z_xau_pool), len(z_fx_pool))
        z_xau_pool = z_xau_pool[-min_len:]
        z_fx_pool = z_fx_pool[-min_len:]
    else:
        z_xau_pool = xau_fit.std_resid.loc[common_idx].to_numpy(dtype=float)
        z_fx_pool = fx_fit.std_resid.loc[common_idx].to_numpy(dtype=float)

    pool_size = len(z_xau_pool)
    probs = (
        compute_mixture_fhs_probs(pool_size, half_life=half_life, recency_weight=recency_weight)
        if use_mixture_recency and pool_size >= 30
        else None
    )
    h_xau = np.full(n_paths, xau_fit.last_var, dtype=float)
    h_fx = np.full(n_paths, fx_fit.last_var, dtype=float)
    e_xau = np.full(n_paths, xau_fit.last_resid, dtype=float)
    e_fx = np.full(n_paths, fx_fit.last_resid, dtype=float)

    cum_r_xau = np.zeros(n_paths, dtype=float)
    cum_r_fx = np.zeros(n_paths, dtype=float)
    snapshots: list[tuple[np.ndarray, np.ndarray]] = []

    for _ in range(horizon):
        h_xau = (
            xau_fit.omega
            + (xau_fit.alpha + xau_fit.gamma * (e_xau < 0.0)) * (e_xau ** 2)
            + xau_fit.beta * h_xau
        )
        h_fx = (
            fx_fit.omega
            + (fx_fit.alpha + fx_fit.gamma * (e_fx < 0.0)) * (e_fx ** 2)
            + fx_fit.beta * h_fx
        )
        h_xau = np.clip(h_xau, 1e-6, None)
        h_fx = np.clip(h_fx, 1e-6, None)

        if probs is not None:
            draw_idx = rng.choice(pool_size, size=n_paths, replace=True, p=probs)
        else:
            draw_idx = rng.integers(0, pool_size, size=n_paths)
        e_xau = np.sqrt(h_xau) * z_xau_pool[draw_idx]
        e_fx = np.sqrt(h_fx) * z_fx_pool[draw_idx]

        cum_r_xau += xau_fit.mu + e_xau
        cum_r_fx += fx_fit.mu + e_fx
        snapshots.append((cum_r_xau.copy() / 100.0, cum_r_fx.copy() / 100.0))

    return snapshots


def _compute_parity_simple_returns(
    r_xau: np.ndarray,
    r_fx: np.ndarray,
    current_xau: float,
    current_fx: float,
    local_spread: float = DEFAULT_LOCAL_SPREAD_INR_PER_10G,
) -> np.ndarray:
    """Convert simulated Gold and FX log-returns into Indian 24K simple returns."""
    if abs(local_spread) < 1e-6:
        return np.expm1(r_xau + r_fx)

    base_price = calculate_landed_price(
        xau_usd=current_xau,
        usd_inr=current_fx,
        purity="24K",
        unit="10g",
        with_gst=False,
        local_spread=local_spread,
    )
    sim_xau = current_xau * np.exp(r_xau)
    sim_fx = current_fx * np.exp(r_fx)
    # Vectorized equivalent of calculate_landed_price for 24K 10g excl. GST
    from engine.config.constants import IMPORT_DUTY_RATE, TROY_OUNCE_IN_GRAMS

    sim_base_10g = (sim_xau / TROY_OUNCE_IN_GRAMS) * 10.0 * sim_fx
    sim_landed = sim_base_10g * (1.0 + IMPORT_DUTY_RATE) + local_spread
    return (sim_landed / base_price) - 1.0


def _summarize_returns(returns: np.ndarray) -> tuple[dict[str, float], list[float]]:
    q_vals = np.quantile(returns, QUANTILE_LEVELS)
    q_dict = {
        "p05": float(q_vals[0]),
        "p15": float(q_vals[1]),
        "p50": float(q_vals[2]),
        "p85": float(q_vals[3]),
        "p95": float(q_vals[4]),
    }
    probs = np.linspace(0.0, 1.0, 101)
    cdf_101 = [round(float(x), 6) for x in np.quantile(returns, probs)]
    return q_dict, cdf_101


def _summarize_returns_extended(returns: np.ndarray) -> dict[str, float]:
    q_vals = np.quantile(returns, EXTENDED_QUANTILE_LEVELS)
    return {name: float(val) for name, val in zip(EXTENDED_QUANTILE_NAMES, q_vals)}


def forecast_garch_fhs(
    xau_series: pd.Series,
    fx_series: pd.Series,
    n_paths: int = 10_000,
    lookback_days: int = 750,
    current_utc_hour: float | None = None,
    apply_clock_lag: bool = True,
    local_spread: float = DEFAULT_LOCAL_SPREAD_INR_PER_10G,
    seed: int = 42,
    use_mixture_recency: bool = True,
) -> GarchForecast:
    """Fit rolling GJR-GARCH(1,1) on XAU/USD & USD/INR and simulate 1d + 7d joint FHS."""
    df = pd.DataFrame({"xau": xau_series, "fx": fx_series}).dropna().sort_index()
    if lookback_days and len(df) > lookback_days:
        df = df.iloc[-lookback_days:]

    r_xau_pct = (np.log(df["xau"] / df["xau"].shift(1)) * 100.0).dropna()
    r_fx_pct = (np.log(df["fx"] / df["fx"].shift(1)) * 100.0).dropna()

    xau_fit = fit_gjr_garch(r_xau_pct)
    fx_fit = fit_gjr_garch(r_fx_pct)

    rng = np.random.default_rng(seed)
    current_xau = float(df["xau"].iloc[-1])
    current_fx = float(df["fx"].iloc[-1])

    r_xau_1d, r_fx_1d = _simulate_fhs_paths(
        xau_fit, fx_fit, horizon=1, n_paths=n_paths, rng=rng, use_mixture_recency=use_mixture_recency
    )
    ret_1d = _compute_parity_simple_returns(r_xau_1d, r_fx_1d, current_xau, current_fx, local_spread)

    clock_scale = 1.0
    if apply_clock_lag and current_utc_hour is not None:
        clock_scale = compute_clock_lag_scale(current_utc_hour)
        med_1d = float(np.median(ret_1d))
        ret_1d = med_1d + (ret_1d - med_1d) * clock_scale

    traj_7d = _simulate_fhs_daily_trajectory(
        xau_fit, fx_fit, horizon=7, n_paths=n_paths, rng=rng, use_mixture_recency=use_mixture_recency
    )
    daily_q_list: list[dict[str, float]] = []
    ret_7d = np.zeros(n_paths, dtype=float)
    for step_idx, (r_xau_step, r_fx_step) in enumerate(traj_7d):
        ret_step = _compute_parity_simple_returns(
            r_xau_step, r_fx_step, current_xau, current_fx, local_spread
        )
        if step_idx == 0 and apply_clock_lag and current_utc_hour is not None:
            med_s = float(np.median(ret_step))
            ret_step = med_s + (ret_step - med_s) * clock_scale
        q_step, _ = _summarize_returns(ret_step)
        daily_q_list.append(q_step)
        if step_idx == 6:
            ret_7d = ret_step

    q_1d, cdf_1d = _summarize_returns(ret_1d)
    q_1d_ext = _summarize_returns_extended(ret_1d)
    q_7d, cdf_7d = _summarize_returns(ret_7d)

    # Conditional parity daily vol estimate & regime classification
    common_idx = xau_fit.cond_vol.index.intersection(fx_fit.cond_vol.index)
    if len(common_idx) >= 30:
        corr = float(xau_fit.std_resid.loc[common_idx].corr(fx_fit.std_resid.loc[common_idx]))
        corr = corr if math.isfinite(corr) else 0.0
        v_xau = xau_fit.cond_vol.loc[common_idx]
        v_fx = fx_fit.cond_vol.loc[common_idx]
        parity_vol_hist = np.sqrt((v_xau ** 2) + (v_fx ** 2) + 2.0 * corr * v_xau * v_fx)
        curr_vol = float(parity_vol_hist.iloc[-1])
        vol_regime_high = curr_vol > float(np.quantile(parity_vol_hist.iloc[-252:], 0.75))
    else:
        curr_vol = float(np.sqrt(xau_fit.last_var + fx_fit.last_var))
        vol_regime_high = False

    return GarchForecast(
        quantiles_1d=q_1d,
        quantiles_7d=q_7d,
        cdf_1d=cdf_1d,
        cdf_7d=cdf_7d,
        cond_daily_vol_pct=round(curr_vol, 4),
        vol_regime_high=bool(vol_regime_high),
        clock_lag_scale=round(clock_scale, 4),
        daily_quantiles_7d=tuple(daily_q_list),
        quantiles_1d_ext=q_1d_ext,
    )
