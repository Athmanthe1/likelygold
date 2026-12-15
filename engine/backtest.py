"""Strict chronological walk-forward backtest comparing GARCH-FHS, LightGBM, and Hybrid+Conformal."""

from __future__ import annotations

import logging
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import yaml

from engine.conformal import AdaptiveConformalCalibrator, blend_quantiles
from engine.ingest import DEFAULT_CACHE_PATH, build_daily_panel, load_market_cache
from engine.model_garch import (
    _compute_parity_simple_returns,
    _simulate_fhs_paths,
    _summarize_returns,
    fit_gjr_garch,
)
from engine.model_lgbm import (
    QUANTILE_ALPHAS,
    QUANTILE_NAMES,
    build_features_and_targets,
    compute_duty_adjusted_parity_series,
    enforce_quantile_order,
    load_calendar,
)

import lightgbm as lgb

logger = logging.getLogger(__name__)

DEFAULT_OBJECTIVES_PATH = Path(__file__).resolve().parent / "config" / "objectives.yaml"


@dataclass(frozen=True)
class ModelMetrics:
    """Aggregated walk-forward evaluation metrics for a single model variant."""

    name: str
    n_days: int
    coverage_70: float
    coverage_90: float
    mean_width_70_inr: float
    mean_width_90_inr: float
    mae_inr: float
    winkler_70_inr: float
    winkler_90_inr: float
    winkler_avg_inr: float


def load_objectives(objectives_path: Path = DEFAULT_OBJECTIVES_PATH) -> dict[str, Any]:
    """Load quantitative pass/fail objectives from YAML."""
    with open(objectives_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def winkler_score(lower: float, upper: float, actual: float, alpha: float) -> float:
    """Compute interval Winkler Score (lower is better)."""
    width = upper - lower
    if actual < lower:
        return width + (2.0 / alpha) * (lower - actual)
    if actual > upper:
        return width + (2.0 / alpha) * (actual - upper)
    return width


def evaluate_predictions(
    name: str,
    records: list[dict[str, float]],
) -> ModelMetrics:
    """Compute coverage, rupee width, MAE, and Winkler scores from prediction records."""
    df = pd.DataFrame(records)
    n = len(df)
    if n == 0:
        raise ValueError(f"No prediction records to evaluate for {name}")

    cov_70 = float(((df["actual_inr"] >= df["p15_inr"]) & (df["actual_inr"] <= df["p85_inr"])).mean())
    cov_90 = float(((df["actual_inr"] >= df["p05_inr"]) & (df["actual_inr"] <= df["p95_inr"])).mean())
    width_70 = float((df["p85_inr"] - df["p15_inr"]).mean())
    width_90 = float((df["p95_inr"] - df["p05_inr"]).mean())
    mae = float((df["actual_inr"] - df["p50_inr"]).abs().mean())

    w70 = [
        winkler_score(r["p15_inr"], r["p85_inr"], r["actual_inr"], alpha=0.30)
        for r in records
    ]
    w90 = [
        winkler_score(r["p05_inr"], r["p95_inr"], r["actual_inr"], alpha=0.10)
        for r in records
    ]
    w70_mean = float(np.mean(w70))
    w90_mean = float(np.mean(w90))

    return ModelMetrics(
        name=name,
        n_days=n,
        coverage_70=cov_70,
        coverage_90=cov_90,
        mean_width_70_inr=width_70,
        mean_width_90_inr=width_90,
        mae_inr=mae,
        winkler_70_inr=w70_mean,
        winkler_90_inr=w90_mean,
        winkler_avg_inr=0.5 * (w70_mean + w90_mean),
    )


def _fit_lgbm_bundle(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
) -> dict[str, lgb.LGBMRegressor]:
    valid_mask = y_train.notna() & X_train.notna().any(axis=1)
    X_tr = X_train.loc[valid_mask]
    y_tr = y_train.loc[valid_mask]
    models: dict[str, lgb.LGBMRegressor] = {}
    for q_name, alpha in zip(QUANTILE_NAMES, QUANTILE_ALPHAS):
        m = lgb.LGBMRegressor(
            objective="quantile",
            alpha=float(alpha),
            n_estimators=100,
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
        m.fit(X_tr, y_tr)
        models[q_name] = m
    return models


def run_walk_forward_backtest(
    panel: pd.DataFrame,
    min_train_days: int = 500,
    eval_days: int = 450,
    retrain_every: int = 10,
    garch_weight: float = 0.65,
    eta_likely: float = 0.0010,
    eta_safe: float = 0.0015,
    drop_feature_cols: tuple[str, ...] | None = None,
    n_fhs_paths: int = 4000,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute strict chronological walk-forward validation across 3 model variants."""
    cal = load_calendar()
    X_all, y_1d, _ = build_features_and_targets(panel, calendar_data=cal, target_decision_hour_utc=6.5)
    if drop_feature_cols:
        cols_to_drop = [c for c in drop_feature_cols if c in X_all.columns]
        if cols_to_drop:
            X_all = X_all.drop(columns=cols_to_drop)
    parity = compute_duty_adjusted_parity_series(panel)

    # Align valid target rows where y_1d is finite
    valid_idx = y_1d.dropna().index
    X_all = X_all.loc[valid_idx]
    y_1d = y_1d.loc[valid_idx]
    parity = parity.loc[valid_idx]

    n_total = len(valid_idx)
    if n_total < min_train_days + 50:
        raise ValueError(
            f"Not enough history for walk-forward backtest: have {n_total}, need >= {min_train_days + 50}"
        )

    start_pos = max(min_train_days, n_total - eval_days)
    rng = np.random.default_rng(seed)

    records_garch: list[dict[str, float]] = []
    records_lgbm: list[dict[str, float]] = []
    records_hybrid: list[dict[str, float]] = []
    raw_steps: list[dict[str, Any]] = []

    calibrator = AdaptiveConformalCalibrator(
        eta_likely=eta_likely,
        eta_safe=eta_safe,
        event_widen_multiplier=1.10,
        event_extra_margin=0.0010,
    )

    lgbm_models: dict[str, lgb.LGBMRegressor] | None = None
    xau_fit = None
    fx_fit = None

    xau_series = panel.loc[valid_idx, "xau_close"].astype(float)
    fx_series = panel.loc[valid_idx, "usd_inr"].astype(float)
    r_xau_pct = np.log(xau_series / xau_series.shift(1)) * 100.0
    r_fx_pct = np.log(fx_series / fx_series.shift(1)) * 100.0

    for step_idx, pos in enumerate(range(start_pos, n_total)):
        # Strictly past history: indices [0 .. pos-1] -> zero look-ahead into date `pos`
        if step_idx % retrain_every == 0 or lgbm_models is None:
            lgbm_models = _fit_lgbm_bundle(
                X_all.iloc[:pos],
                y_1d.iloc[:pos],
                random_state=seed,
            )
            garch_start = max(1, pos - 750)
            xau_fit = fit_gjr_garch(r_xau_pct.iloc[garch_start:pos])
            fx_fit = fit_gjr_garch(r_fx_pct.iloc[garch_start:pos])

        # Advance conditional variance state using realized return from pos-1 (available before pos)
        if step_idx > 0 and xau_fit is not None and fx_fit is not None:
            # Update last_var / last_resid one step using strictly past return at pos-1
            prev_r_xau = float(r_xau_pct.iloc[pos - 1])
            prev_r_fx = float(r_fx_pct.iloc[pos - 1])
            if math.isfinite(prev_r_xau) and math.isfinite(prev_r_fx):
                new_e_xau = prev_r_xau - xau_fit.mu
                new_h_xau = max(
                    1e-6,
                    xau_fit.omega
                    + (xau_fit.alpha + xau_fit.gamma * (xau_fit.last_resid < 0.0)) * (xau_fit.last_resid ** 2)
                    + xau_fit.beta * xau_fit.last_var,
                )
                new_e_fx = prev_r_fx - fx_fit.mu
                new_h_fx = max(
                    1e-6,
                    fx_fit.omega
                    + (fx_fit.alpha + fx_fit.gamma * (fx_fit.last_resid < 0.0)) * (fx_fit.last_resid ** 2)
                    + fx_fit.beta * fx_fit.last_var,
                )
                xau_fit = type(xau_fit)(
                    mu=xau_fit.mu,
                    omega=xau_fit.omega,
                    alpha=xau_fit.alpha,
                    gamma=xau_fit.gamma,
                    beta=xau_fit.beta,
                    last_var=new_h_xau,
                    last_resid=new_e_xau,
                    std_resid=xau_fit.std_resid,
                    cond_vol=xau_fit.cond_vol,
                )
                fx_fit = type(fx_fit)(
                    mu=fx_fit.mu,
                    omega=fx_fit.omega,
                    alpha=fx_fit.alpha,
                    gamma=fx_fit.gamma,
                    beta=fx_fit.beta,
                    last_var=new_h_fx,
                    last_resid=new_e_fx,
                    std_resid=fx_fit.std_resid,
                    cond_vol=fx_fit.cond_vol,
                )

        prev_xau = float(xau_series.iloc[pos - 1])
        prev_fx = float(fx_series.iloc[pos - 1])
        prev_parity_inr = float(parity.iloc[pos - 1])
        actual_ret = float(y_1d.iloc[pos])
        actual_inr = prev_parity_inr * (1.0 + actual_ret)

        # (a) GARCH-FHS prediction
        r_x_sim, r_f_sim = _simulate_fhs_paths(
            xau_fit, fx_fit, horizon=1, n_paths=n_fhs_paths, rng=rng
        )
        ret_sim = _compute_parity_simple_returns(r_x_sim, r_f_sim, prev_xau, prev_fx)
        q_garch, _ = _summarize_returns(ret_sim)

        # (b) LightGBM prediction (X_all.iloc[[pos]] only contains <= pos-1 lagged features)
        X_row = X_all.iloc[[pos]]
        q_lgbm_raw = {
            q_name: float(lgbm_models[q_name].predict(X_row)[0])
            for q_name in QUANTILE_NAMES
        }
        q_lgbm = enforce_quantile_order(q_lgbm_raw)

        # (c) Blended Hybrid + Adaptive Conformal Calibration
        is_macro = bool(int(X_row["cal_macro_event"].iloc[0]) == 1)
        q_blend = blend_quantiles(q_garch, q_lgbm, garch_weight=garch_weight)
        q_hybrid = calibrator.apply(q_blend, is_macro_event=is_macro, horizon_days=1)

        def _to_inr_rec(q_dict: dict[str, float]) -> dict[str, float]:
            return {
                "p05_inr": prev_parity_inr * (1.0 + q_dict["p05"]),
                "p15_inr": prev_parity_inr * (1.0 + q_dict["p15"]),
                "p50_inr": prev_parity_inr * (1.0 + q_dict["p50"]),
                "p85_inr": prev_parity_inr * (1.0 + q_dict["p85"]),
                "p95_inr": prev_parity_inr * (1.0 + q_dict["p95"]),
                "actual_inr": actual_inr,
            }

        records_garch.append(_to_inr_rec(q_garch))
        records_lgbm.append(_to_inr_rec(q_lgbm))
        records_hybrid.append(_to_inr_rec(q_hybrid))
        raw_steps.append(
            {
                "q_garch": q_garch,
                "q_lgbm": q_lgbm,
                "is_macro": is_macro,
                "prev_parity_inr": prev_parity_inr,
                "actual_ret": actual_ret,
                "actual_inr": actual_inr,
            }
        )

        # Online conformal update AFTER observing `actual_ret`
        calibrator.update(actual_ret, q_hybrid)

    metrics_garch = evaluate_predictions("Baseline GJR-GARCH FHS", records_garch)
    metrics_lgbm = evaluate_predictions("LightGBM Quantile Reg", records_lgbm)
    metrics_hybrid = evaluate_predictions("Hybrid + Conformal", records_hybrid)

    objectives = load_objectives()
    cov_70_cfg = objectives["coverage_targets"]["likely_band"]
    cov_90_cfg = objectives["coverage_targets"]["safe_band"]
    mae_max = objectives["accuracy_targets"]["forecast_24h_mae_max_inr"]

    checks = {
        "likely_coverage_in_band": (
            cov_70_cfg["min_acceptable"] <= metrics_hybrid.coverage_70 <= cov_70_cfg["max_acceptable"]
        ),
        "safe_coverage_in_band": (
            cov_90_cfg["min_acceptable"] <= metrics_hybrid.coverage_90 <= cov_90_cfg["max_acceptable"]
        ),
        "beats_garch_winkler": metrics_hybrid.winkler_avg_inr <= metrics_garch.winkler_avg_inr,
        "mae_under_target": metrics_hybrid.mae_inr <= mae_max,
    }

    return {
        "eval_start": str(valid_idx[start_pos].date()),
        "eval_end": str(valid_idx[-1].date()),
        "n_days": metrics_hybrid.n_days,
        "models": [metrics_garch, metrics_lgbm, metrics_hybrid],
        "objectives": objectives,
        "checks": checks,
        "raw_steps": raw_steps,
    }


def format_backtest_table(result: dict[str, Any]) -> str:
    """Format walk-forward comparison table against objectives.yaml thresholds."""
    obj = result["objectives"]
    c70 = obj["coverage_targets"]["likely_band"]
    c90 = obj["coverage_targets"]["safe_band"]
    mae_max = obj["accuracy_targets"]["forecast_24h_mae_max_inr"]

    lines = [
        f"=== Walk-Forward Backtest ({result['eval_start']} to {result['eval_end']}, N={result['n_days']} days) ===",
        (
            f"{'Model Variant':<25} | {'70% Cov':>8} | {'90% Cov':>8} | "
            f"{'70% Width':>10} | {'90% Width':>10} | {'MAE (₹)':>9} | {'Winkler Avg':>11}"
        ),
        "-" * 98,
    ]
    for m in result["models"]:
        lines.append(
            f"{m.name:<25} | "
            f"{m.coverage_70 * 100:>7.2f}% | "
            f"{m.coverage_90 * 100:>7.2f}% | "
            f"₹{m.mean_width_70_inr:>8,.0f} | "
            f"₹{m.mean_width_90_inr:>8,.0f} | "
            f"₹{m.mae_inr:>7,.1f} | "
            f"₹{m.winkler_avg_inr:>9,.1f}"
        )

    lines.append("-" * 98)
    checks = result["checks"]
    lines.append(
        f"Thresholds (objectives.yaml): "
        f"70% Cov [{c70['min_acceptable']*100:.0f}%-{c70['max_acceptable']*100:.0f}%] "
        f"[{'PASS' if checks['likely_coverage_in_band'] else 'FAIL'}] | "
        f"90% Cov [{c90['min_acceptable']*100:.0f}%-{c90['max_acceptable']*100:.0f}%] "
        f"[{'PASS' if checks['safe_coverage_in_band'] else 'FAIL'}] | "
        f"Beats GARCH Winkler [{'PASS' if checks['beats_garch_winkler'] else 'FAIL'}] | "
        f"24h Forecast MAE <= ₹{mae_max:.0f} [{'PASS' if checks['mae_under_target'] else 'FAIL'}]"
    )
    return "\n".join(lines)


def main() -> None:
    cache_df = load_market_cache(DEFAULT_CACHE_PATH)
    panel = build_daily_panel(cache_df)
    result = run_walk_forward_backtest(panel)
    print(format_backtest_table(result))


if __name__ == "__main__":
    main()
