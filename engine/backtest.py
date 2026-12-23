"""Strict chronological Dual Backtest Gate (Gate A: 450d 24h ablation, Gate B: 60d hourly checkpoints)."""

from __future__ import annotations

import logging
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from engine.config.constants import IMPORT_DUTY_RATE, TROY_OUNCE_IN_GRAMS
from engine.conformal import (
    AdaptiveConformalCalibrator,
    BoundedAdditiveHpdCalibrator,
    CqrRwcCalibrator,
    blend_and_calibrate,
    blend_quantiles,
)
from engine.ingest import (
    DEFAULT_CACHE_PATH,
    DEFAULT_HOURLY_PROFILE_PATH,
    build_daily_panel,
    fetch_hourly_gc_bars,
    load_market_cache,
    load_or_sync_hourly_vol_profile,
)
from engine.model_garch import (
    EXTENDED_QUANTILE_NAMES,
    _compute_parity_simple_returns,
    _simulate_fhs_paths,
    _summarize_returns,
    _summarize_returns_extended,
    fit_gjr_garch,
)
from engine.model_lgbm import (
    EXTENDED_QUANTILE_ALPHAS,
    QUANTILE_ALPHAS,
    QUANTILE_NAMES,
    align_features_strictly_utc,
    blend_learner_quantiles,
    build_features_and_targets,
    compute_duty_adjusted_parity_series,
    compute_online_hedge_weights,
    enforce_quantile_order,
    fit_dual_quantile_learners,
    load_calendar,
    predict_dual_quantile_learners,
    quantiles_to_cdf_101,
)
from engine.model_vol import (
    MIN_SIGMA_FLOOR,
    apply_causal_mincer_zarnowitz_scale,
    build_harx_vol_design,
    fit_qlike_harx,
    predict_harx_sigma,
)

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
    calm_width_70_inr: float = 0.0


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
    calm_mask: list[bool] | None = None,
) -> ModelMetrics:
    """Compute coverage, rupee width, calm-day width, MAE, and Winkler scores."""
    df = pd.DataFrame(records)
    n = len(df)
    if n == 0:
        raise ValueError(f"No prediction records to evaluate for {name}")

    widths_70 = df["p85_inr"] - df["p15_inr"]
    widths_90 = df["p95_inr"] - df["p05_inr"]
    cov_70 = float(((df["actual_inr"] >= df["p15_inr"]) & (df["actual_inr"] <= df["p85_inr"])).mean())
    cov_90 = float(((df["actual_inr"] >= df["p05_inr"]) & (df["actual_inr"] <= df["p95_inr"])).mean())
    width_70 = float(widths_70.mean())
    width_90 = float(widths_90.mean())
    mae = float((df["actual_inr"] - df["p50_inr"]).abs().mean())

    if calm_mask is not None and len(calm_mask) == n and any(calm_mask):
        calm_width_70 = float(widths_70[pd.Series(calm_mask, index=df.index)].mean())
    else:
        calm_width_70 = width_70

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
        calm_width_70_inr=calm_width_70,
    )


def _fit_legacy_lgbm_bundle(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
) -> dict[str, lgb.LGBMRegressor]:
    """Fit unstandardized legacy v1 LightGBM quantile models (for baseline comparison)."""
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


def _advance_garch_state(fit_obj: Any, prev_ret_pct: float) -> Any:
    if not math.isfinite(prev_ret_pct):
        return fit_obj
    new_e = prev_ret_pct - fit_obj.mu
    new_h = max(
        1e-6,
        fit_obj.omega
        + (fit_obj.alpha + fit_obj.gamma * (fit_obj.last_resid < 0.0)) * (fit_obj.last_resid ** 2)
        + fit_obj.beta * fit_obj.last_var,
    )
    return type(fit_obj)(
        mu=fit_obj.mu,
        omega=fit_obj.omega,
        alpha=fit_obj.alpha,
        gamma=fit_obj.gamma,
        beta=fit_obj.beta,
        last_var=new_h,
        last_resid=new_e,
        std_resid=fit_obj.std_resid,
        cond_vol=fit_obj.cond_vol,
    )


def _to_inr_rec(prev_parity_inr: float, q_dict: dict[str, float], actual_inr: float) -> dict[str, float]:
    return {
        "p05_inr": prev_parity_inr * (1.0 + q_dict["p05"]),
        "p15_inr": prev_parity_inr * (1.0 + q_dict["p15"]),
        "p50_inr": prev_parity_inr * (1.0 + q_dict["p50"]),
        "p85_inr": prev_parity_inr * (1.0 + q_dict["p85"]),
        "p95_inr": prev_parity_inr * (1.0 + q_dict["p95"]),
        "actual_inr": actual_inr,
    }


def _collect_walk_forward_predictions(
    panel: pd.DataFrame,
    min_train_days: int = 500,
    eval_days: int = 450,
    retrain_every: int = 20,
    drop_feature_cols: tuple[str, ...] | None = None,
    n_fhs_paths: int = 4000,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate strict chronological out-of-sample predictions across all base learners & vol."""
    cal = load_calendar()
    X_all, y_1d, _ = build_features_and_targets(panel, calendar_data=cal, target_decision_hour_utc=6.5)
    if drop_feature_cols:
        cols_to_drop = [c for c in drop_feature_cols if c in X_all.columns]
        if cols_to_drop:
            X_all = X_all.drop(columns=cols_to_drop)

    clean_panel = panel.sort_index().copy()
    clean_panel.index = pd.to_datetime(clean_panel.index, utc=True)
    parity = compute_duty_adjusted_parity_series(clean_panel)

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

    xau_series = clean_panel.loc[valid_idx, "xau_close"].astype(float)
    fx_series = clean_panel.loc[valid_idx, "usd_inr"].astype(float)
    r_xau_pct = np.log(xau_series / xau_series.shift(1)) * 100.0
    r_fx_pct = np.log(fx_series / fx_series.shift(1)) * 100.0

    # Strictly causal lagged obs panel for HARX vol covariates
    obs_all = align_features_strictly_utc(clean_panel, target_decision_hour_utc=6.5).loc[valid_idx]
    obs_parity = (obs_all["xau_close"] / TROY_OUNCE_IN_GRAMS) * 10.0 * obs_all["usd_inr"] * (1.0 + IMPORT_DUTY_RATE)
    lagged_ret_s = ((obs_parity / obs_parity.shift(1)) - 1.0).fillna(0.0)
    lagged_log_ret_pct = (np.log(obs_parity / obs_parity.shift(1)) * 100.0).fillna(0.0)

    legacy_models: dict[str, lgb.LGBMRegressor] | None = None
    dual_bundle = None
    xau_fit = None
    fx_fit = None
    parity_garch_fit = None
    harx_fit = None
    sigma_series_cached: pd.Series | None = None

    # Also pre-populate a warm-up history buffer of sigma & learner predictions for Hedge
    steps: list[dict[str, Any]] = []

    for step_idx, pos in enumerate(range(start_pos, n_total)):
        if step_idx % retrain_every == 0 or dual_bundle is None:
            garch_start = max(1, pos - 750)
            xau_fit = fit_gjr_garch(r_xau_pct.iloc[garch_start:pos])
            fx_fit = fit_gjr_garch(r_fx_pct.iloc[garch_start:pos])

            # Fit causal GJR parity vol & QLIKE Log-HARX strictly on [0 .. pos-1]
            train_lag_ret = lagged_log_ret_pct.iloc[max(1, pos - 750) : pos]
            parity_garch_fit = fit_gjr_garch(train_lag_ret)

            vals = lagged_log_ret_pct.iloc[: pos + retrain_every + 5].to_numpy(dtype=float)
            h_arr = np.empty(len(vals), dtype=float)
            h_curr = max(1e-4, float(np.var(vals[: min(len(vals), 60)])))
            for i in range(len(vals)):
                e_obs = vals[i] - parity_garch_fit.mu
                h_curr = max(
                    1e-6,
                    parity_garch_fit.omega
                    + (parity_garch_fit.alpha + parity_garch_fit.gamma * (1.0 if e_obs < 0.0 else 0.0)) * (e_obs ** 2)
                    + parity_garch_fit.beta * h_curr,
                )
                h_arr[i] = h_curr
            gjr_sig_window = pd.Series(
                np.sqrt(h_arr) / 100.0,
                index=lagged_log_ret_pct.index[: len(vals)],
            ).clip(lower=MIN_SIGMA_FLOOR)

            design_window = build_harx_vol_design(
                obs_all.iloc[: len(vals)],
                gjr_sigma_lagged=gjr_sig_window,
                lagged_parity_ret=lagged_ret_s.iloc[: len(vals)],
            )
            harx_fit = fit_qlike_harx(design_window.iloc[:pos], y_1d.iloc[:pos], ridge_l2=1e-2)
            sigma_raw_window = predict_harx_sigma(harx_fit, design_window, gjr_sigma=gjr_sig_window)
            ret_causal = y_1d.iloc[: len(vals)].copy()
            if pos < len(ret_causal):
                ret_causal.iloc[pos:] = np.nan
            sigma_series_cached = apply_causal_mincer_zarnowitz_scale(sigma_raw_window, ret_causal)

            # Fit Legacy v1 raw LGBM & Standardized Dual Learners strictly on [0 .. pos-1]
            legacy_models = _fit_legacy_lgbm_bundle(X_all.iloc[:pos], y_1d.iloc[:pos], random_state=seed)
            dual_bundle = fit_dual_quantile_learners(
                X_all.iloc[:pos],
                y_1d.iloc[:pos],
                sigma_series_cached.iloc[:pos],
                alphas=EXTENDED_QUANTILE_ALPHAS,
                names=EXTENDED_QUANTILE_NAMES,
                random_state=seed,
            )

        if step_idx > 0 and xau_fit is not None and fx_fit is not None:
            xau_fit = _advance_garch_state(xau_fit, float(r_xau_pct.iloc[pos - 1]))
            fx_fit = _advance_garch_state(fx_fit, float(r_fx_pct.iloc[pos - 1]))

        prev_xau = float(xau_series.iloc[pos - 1])
        prev_fx = float(fx_series.iloc[pos - 1])
        prev_parity_inr = float(parity.iloc[pos - 1])
        actual_ret = float(y_1d.iloc[pos])
        actual_inr = prev_parity_inr * (1.0 + actual_ret)

        sigma_t = max(MIN_SIGMA_FLOOR, float(sigma_series_cached.iloc[pos]))
        # Causal calm-regime indicator: sigma_t <= 75th percentile of trailing 252 sigmas
        hist_sigs = sigma_series_cached.iloc[max(0, pos - 252) : pos]
        is_calm = True if len(hist_sigs) < 30 else (sigma_t <= float(np.quantile(hist_sigs, 0.75)))

        # (a) GJR-GARCH-t FHS
        r_x_sim, r_f_sim = _simulate_fhs_paths(xau_fit, fx_fit, horizon=1, n_paths=n_fhs_paths, rng=rng)
        ret_sim = _compute_parity_simple_returns(r_x_sim, r_f_sim, prev_xau, prev_fx)
        q_garch_5, _ = _summarize_returns(ret_sim)
        q_garch_9 = _summarize_returns_extended(ret_sim)

        # (b) Legacy v1 raw LGBM
        X_row = X_all.iloc[[pos]]
        q_legacy_lgbm = enforce_quantile_order(
            {q_name: float(legacy_models[q_name].predict(X_row)[0]) for q_name in QUANTILE_NAMES},
            keys=QUANTILE_NAMES,
        )

        # (c) Standardized Dual Learners (LGBM + QuantileRegressor) with monotone rearrangement
        lgbm_df, lin_df = predict_dual_quantile_learners(dual_bundle, X_row, sigma_t)
        q_std_lgbm = {c: float(lgbm_df[c].iloc[0]) for c in EXTENDED_QUANTILE_NAMES}
        q_lin_qr = {c: float(lin_df[c].iloc[0]) for c in EXTENDED_QUANTILE_NAMES}

        is_macro = bool(int(X_row["is_macro_event_day"].iloc[0]) == 1)

        steps.append(
            {
                "date": str(valid_idx[pos].date()),
                "prev_parity_inr": prev_parity_inr,
                "actual_ret": actual_ret,
                "actual_inr": actual_inr,
                "sigma_t": sigma_t,
                "is_calm": is_calm,
                "is_macro": is_macro,
                "q_garch_5": q_garch_5,
                "q_garch_9": q_garch_9,
                "q_legacy_lgbm": q_legacy_lgbm,
                "q_std_lgbm": q_std_lgbm,
                "q_lin_qr": q_lin_qr,
            }
        )

    return {
        "eval_start": str(valid_idx[start_pos].date()),
        "eval_end": str(valid_idx[-1].date()),
        "n_days": len(steps),
        "steps": steps,
    }


def _replay_hedge_weights_and_predictions(
    steps: list[dict[str, Any]],
    window: int = 60,
    eta: float = 0.6,
    min_weight: float = 0.10,
) -> list[tuple[float, float, float]]:
    """Compute causal trailing-60d Hedge weights (garch, lgbm, lin_qr) for each step."""
    weights_list: list[tuple[float, float, float]] = []
    hist_y: list[float] = []
    hist_sig: list[float] = []
    hist_g: dict[str, list[float]] = {k: [] for k in EXTENDED_QUANTILE_NAMES}
    hist_l: dict[str, list[float]] = {k: [] for k in EXTENDED_QUANTILE_NAMES}
    hist_q: dict[str, list[float]] = {k: [] for k in EXTENDED_QUANTILE_NAMES}

    for st in steps:
        if len(hist_y) >= 10:
            w = compute_online_hedge_weights(
                realized_returns=np.asarray(hist_y, dtype=float),
                sigma_values=np.asarray(hist_sig, dtype=float),
                learner_preds=[
                    {k: np.asarray(v, dtype=float) for k, v in hist_g.items()},
                    {k: np.asarray(v, dtype=float) for k, v in hist_l.items()},
                    {k: np.asarray(v, dtype=float) for k, v in hist_q.items()},
                ],
                window=window,
                eta=eta,
                min_weight=min_weight,
            )
            weights_list.append((float(w[0]), float(w[1]), float(w[2])))
        else:
            weights_list.append((0.34, 0.33, 0.33))

        hist_y.append(st["actual_ret"])
        hist_sig.append(st["sigma_t"])
        for k in EXTENDED_QUANTILE_NAMES:
            hist_g[k].append(st["q_garch_9"][k])
            hist_l[k].append(st["q_std_lgbm"][k])
            hist_q[k].append(st["q_lin_qr"][k])

    return weights_list


def run_gate_a_ablation(
    panel: pd.DataFrame,
    min_train_days: int = 500,
    eval_days: int = 450,
    retrain_every: int = 20,
    n_fhs_paths: int = 4000,
    seed: int = 42,
) -> dict[str, Any]:
    """Gate A: 450-day 24h 4-row Stage 1 ablation table."""
    wf = _collect_walk_forward_predictions(
        panel=panel,
        min_train_days=min_train_days,
        eval_days=eval_days,
        retrain_every=retrain_every,
        n_fhs_paths=n_fhs_paths,
        seed=seed,
    )
    steps = wf["steps"]
    calm_mask = [bool(st["is_calm"]) for st in steps]
    hedge_weights = _replay_hedge_weights_and_predictions(steps, window=60, eta=2.0, min_weight=0.10)

    # Row 1: Old Baseline (GJR-GARCH + raw LGBM + additive ACI)
    cal1 = AdaptiveConformalCalibrator(eta_likely=0.0008, eta_safe=0.0012, event_widen_multiplier=1.10, event_extra_margin=0.0010)
    rec1: list[dict[str, float]] = []
    for st in steps:
        q_b = blend_quantiles(st["q_garch_5"], st["q_legacy_lgbm"], garch_weight=0.35)
        q_c = cal1.apply(q_b, is_macro_event=st["is_macro"], horizon_days=1)
        rec1.append(_to_inr_rec(st["prev_parity_inr"], q_c, st["actual_inr"]))
        cal1.update(st["actual_ret"], q_c)
    m1 = evaluate_predictions("1) Old Baseline (GJR+rawLGBM+ACI)", rec1, calm_mask=calm_mask)

    # Row 2: Regularized + MZ-Calibrated Log-HARX + Dual-Learners + Online Hedge (New Row 4)
    cal2 = BoundedAdditiveHpdCalibrator(use_additive_guard=False, use_hpd=False)
    rec2: list[dict[str, float]] = []
    for st, w in zip(steps, hedge_weights):
        q_c, _ = blend_and_calibrate(
            st["q_garch_9"],
            st["q_std_lgbm"],
            calibrator=cal2,
            is_macro_event=st["is_macro"],
            horizon_days=1,
            lin_q=st["q_lin_qr"],
            learner_weights=w,
        )
        rec2.append(_to_inr_rec(st["prev_parity_inr"], q_c, st["actual_inr"]))
    m2 = evaluate_predictions("2) Reg+MZ HARX + Dual + Hedge", rec2, calm_mask=calm_mask)

    # Row 3: + Lightweight Bounded Additive Guard ([-0.0025, +0.0025], lambda=0.985, m=120)
    cal3 = BoundedAdditiveHpdCalibrator(use_additive_guard=True, use_hpd=False)
    rec3: list[dict[str, float]] = []
    for st, w in zip(steps, hedge_weights):
        q_base = blend_learner_quantiles(
            [st["q_garch_9"], st["q_std_lgbm"], st["q_lin_qr"]],
            w,
            names=EXTENDED_QUANTILE_NAMES,
        )
        pre_q = cal3.pre_guard_bounds(q_base, raw_cdf_101=quantiles_to_cdf_101(q_base))
        q_c, _ = blend_and_calibrate(
            st["q_garch_9"],
            st["q_std_lgbm"],
            calibrator=cal3,
            is_macro_event=st["is_macro"],
            horizon_days=1,
            lin_q=st["q_lin_qr"],
            learner_weights=w,
        )
        rec3.append(_to_inr_rec(st["prev_parity_inr"], q_c, st["actual_inr"]))
        cal3.update(st["actual_ret"], pre_q)
    m3 = evaluate_predictions("3) + Bounded Additive Guard", rec3, calm_mask=calm_mask)

    # Row 4: + Box-Constrained HPD (Production Candidate)
    cal4 = BoundedAdditiveHpdCalibrator(use_additive_guard=True, use_hpd=True)
    rec4: list[dict[str, float]] = []
    for st, w in zip(steps, hedge_weights):
        q_base = blend_learner_quantiles(
            [st["q_garch_9"], st["q_std_lgbm"], st["q_lin_qr"]],
            w,
            names=EXTENDED_QUANTILE_NAMES,
        )
        pre_q = cal4.pre_guard_bounds(q_base, raw_cdf_101=quantiles_to_cdf_101(q_base))
        q_c, _ = blend_and_calibrate(
            st["q_garch_9"],
            st["q_std_lgbm"],
            calibrator=cal4,
            is_macro_event=st["is_macro"],
            horizon_days=1,
            lin_q=st["q_lin_qr"],
            learner_weights=w,
        )
        rec4.append(_to_inr_rec(st["prev_parity_inr"], q_c, st["actual_inr"]))
        cal4.update(st["actual_ret"], pre_q)
    m4 = evaluate_predictions("4) + Box-Constrained HPD (Prod)", rec4, calm_mask=calm_mask)

    objectives = load_objectives()
    c70 = objectives["coverage_targets"]["likely_band"]
    c90 = objectives["coverage_targets"]["safe_band"]
    hpd_passes_cov = (
        c70["min_acceptable"] <= m4.coverage_70 <= c70["max_acceptable"]
        and c90["min_acceptable"] <= m4.coverage_90 <= c90["max_acceptable"]
    )
    keep_hpd = bool(hpd_passes_cov and (m4.winkler_avg_inr <= m3.winkler_avg_inr))

    winner_metrics = m4 if keep_hpd else m3
    checks = {
        "likely_coverage_in_band": c70["min_acceptable"] <= winner_metrics.coverage_70 <= c70["max_acceptable"],
        "safe_coverage_in_band": c90["min_acceptable"] <= winner_metrics.coverage_90 <= c90["max_acceptable"],
        "beats_old_baseline_winkler": winner_metrics.winkler_avg_inr < m1.winkler_avg_inr,
        "beats_prev_row4_8004": winner_metrics.winkler_avg_inr < 8004.1,
        "mae_under_target": winner_metrics.mae_inr <= objectives["accuracy_targets"]["forecast_24h_mae_max_inr"],
        "hpd_strictly_improves_winkler": m4.winkler_avg_inr < m3.winkler_avg_inr,
    }

    return {
        "eval_start": wf["eval_start"],
        "eval_end": wf["eval_end"],
        "n_days": wf["n_days"],
        "rows": [m1, m2, m3, m4],
        "keep_hpd": keep_hpd,
        "winner": winner_metrics,
        "objectives": objectives,
        "checks": checks,
        "steps": steps,
        "hedge_weights": hedge_weights,
        "winner_records": rec4 if keep_hpd else rec3,
    }


def run_gate_b_hourly_backtest(
    panel: pd.DataFrame,
    profile: dict[str, Any] | None = None,
    hourly_df: pd.DataFrame | None = None,
    base_24h_steps: list[dict[str, Any]] | None = None,
    base_24h_records: list[dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Gate B: 60-day Hourly Remaining-Horizon Backtest at 08:30, 12:30, 17:30, 22:30 IST."""
    prof = profile or load_or_sync_hourly_vol_profile(refresh=False)
    mults = prof["remaining_vol_multiplier_by_utc_hour"]

    if hourly_df is None:
        try:
            hourly_df = fetch_hourly_gc_bars(period="60d", interval="1h")
        except Exception:
            hourly_df = pd.DataFrame(columns=["timestamp", "close"])

    checkpoints = (
        ("08:30 IST", 3),   # 03:00 UTC
        ("12:30 IST", 7),   # 07:00 UTC
        ("17:30 IST", 12),  # 12:00 UTC
        ("22:30 IST", 17),  # 17:00 UTC
    )

    if hourly_df is None or hourly_df.empty or len(hourly_df) < 100:
        raise RuntimeError("Need 1h GC=F bars for Gate B hourly backtest")

    hdf = hourly_df.copy()
    hdf["timestamp"] = pd.to_datetime(hdf["timestamp"], utc=True)
    hdf = hdf.dropna(subset=["timestamp", "close"]).sort_values("timestamp").reset_index(drop=True)
    hdf["date"] = hdf["timestamp"].dt.normalize()
    hdf["hour"] = hdf["timestamp"].dt.hour

    # Map each date to USD/INR & daily base percentage band (fallback to trailing average if date precedes steps)
    clean_panel = panel.sort_index().copy()
    clean_panel.index = pd.to_datetime(clean_panel.index, utc=True)
    fx_series = clean_panel["usd_inr"].astype(float)

    band_by_date: dict[str, dict[str, float]] = {}
    if base_24h_steps and base_24h_records:
        for st, rec in zip(base_24h_steps, base_24h_records):
            anc = st["prev_parity_inr"]
            band_by_date[st["date"]] = {
                "p05": rec["p05_inr"] / anc - 1.0,
                "p15": rec["p15_inr"] / anc - 1.0,
                "p50": rec["p50_inr"] / anc - 1.0,
                "p85": rec["p85_inr"] / anc - 1.0,
                "p95": rec["p95_inr"] / anc - 1.0,
            }
    default_band = (
        band_by_date[sorted(band_by_date)[-1]]
        if band_by_date
        else {"p05": -0.015, "p15": -0.008, "p50": 0.0, "p85": 0.008, "p95": 0.015}
    )

    # Identify daily 11:00 UTC bar (closest hourly close to 11:30 UTC IBJA PM fix)
    fix_bars = (
        hdf[hdf["hour"].isin([11, 12])]
        .sort_values(["date", "hour"])
        .drop_duplicates(subset=["date"], keep="first")
        .set_index("date")["close"]
    )

    results: list[dict[str, Any]] = []
    for label, utc_hr in checkpoints:
        mult = float(mults[utc_hr])
        sub = hdf[hdf["hour"] == utc_hr]
        recs: list[dict[str, float]] = []

        for _, row in sub.iterrows():
            ts = row["timestamp"]
            xau_now = float(row["close"])
            if not math.isfinite(xau_now) or xau_now <= 0:
                continue

            # Target fix date: same UTC date if utc_hr < 11, else next weekday with a fix bar
            fix_date = ts.normalize() if utc_hr < 11 else (ts.normalize() + pd.Timedelta(days=1))
            for _ in range(4):
                if fix_date in fix_bars.index:
                    break
                fix_date += pd.Timedelta(days=1)
            if fix_date not in fix_bars.index:
                continue

            xau_fix = float(fix_bars.loc[fix_date])
            # Match latest USD/INR observable on or before ts.normalize()
            fx_avail = fx_series.loc[fx_series.index <= ts.normalize()]
            fx_val = float(fx_avail.iloc[-1]) if not fx_avail.empty else float(fx_series.iloc[-1])

            anchor_inr = (xau_now / TROY_OUNCE_IN_GRAMS) * 10.0 * fx_val * (1.0 + IMPORT_DUTY_RATE)
            actual_inr = (xau_fix / TROY_OUNCE_IN_GRAMS) * 10.0 * fx_val * (1.0 + IMPORT_DUTY_RATE)

            b_pct = band_by_date.get(str(fix_date.date()), default_band)
            med = b_pct["p50"]
            scaled = {
                "p05": med + (b_pct["p05"] - med) * mult,
                "p15": med + (b_pct["p15"] - med) * mult,
                "p50": med,
                "p85": med + (b_pct["p85"] - med) * mult,
                "p95": med + (b_pct["p95"] - med) * mult,
            }
            recs.append(_to_inr_rec(anchor_inr, scaled, actual_inr))

        if recs:
            m = evaluate_predictions(label, recs)
            results.append(
                {
                    "checkpoint_ist": label,
                    "utc_hour": utc_hr,
                    "multiplier": mult,
                    "n_obs": m.n_days,
                    "coverage_70": m.coverage_70,
                    "coverage_90": m.coverage_90,
                    "mean_width_70_inr": m.mean_width_70_inr,
                    "mean_width_90_inr": m.mean_width_90_inr,
                }
            )
    return {
        "profile_source": prof.get("source"),
        "checkpoints": results,
    }


def run_walk_forward_backtest(
    panel: pd.DataFrame,
    min_train_days: int = 500,
    eval_days: int = 450,
    retrain_every: int = 20,
    garch_weight: float = 0.35,
    eta_likely: float = 0.0008,
    eta_safe: float = 0.0012,
    drop_feature_cols: tuple[str, ...] | None = None,
    n_fhs_paths: int = 4000,
    seed: int = 42,
    use_hpd: bool = True,
) -> dict[str, Any]:
    """Chronological walk-forward backtest used by weekly_audit.py and tests."""
    wf = _collect_walk_forward_predictions(
        panel=panel,
        min_train_days=min_train_days,
        eval_days=eval_days,
        retrain_every=retrain_every,
        drop_feature_cols=drop_feature_cols,
        n_fhs_paths=n_fhs_paths,
        seed=seed,
    )
    steps = wf["steps"]
    calm_mask = [bool(st["is_calm"]) for st in steps]
    hedge_weights = _replay_hedge_weights_and_predictions(steps, window=60, eta=2.0, min_weight=0.10)

    records_garch: list[dict[str, float]] = []
    records_lgbm: list[dict[str, float]] = []
    records_hybrid: list[dict[str, float]] = []
    raw_steps: list[dict[str, Any]] = []

    calibrator = BoundedAdditiveHpdCalibrator(use_additive_guard=True, use_hpd=use_hpd)

    for st, w in zip(steps, hedge_weights):
        q_blend_base = blend_learner_quantiles(
            [st["q_garch_9"], st["q_std_lgbm"], st["q_lin_qr"]],
            w,
            names=EXTENDED_QUANTILE_NAMES,
        )
        pre_q = calibrator.pre_guard_bounds(q_blend_base, raw_cdf_101=quantiles_to_cdf_101(q_blend_base))
        q_hybrid, _ = blend_and_calibrate(
            st["q_garch_9"],
            st["q_std_lgbm"],
            calibrator=calibrator,
            is_macro_event=st["is_macro"],
            horizon_days=1,
            lin_q=st["q_lin_qr"],
            learner_weights=w,
        )

        records_garch.append(_to_inr_rec(st["prev_parity_inr"], st["q_garch_5"], st["actual_inr"]))
        records_lgbm.append(_to_inr_rec(st["prev_parity_inr"], st["q_std_lgbm"], st["actual_inr"]))
        records_hybrid.append(_to_inr_rec(st["prev_parity_inr"], q_hybrid, st["actual_inr"]))
        raw_steps.append(
            {
                "q_garch": st["q_garch_9"],
                "q_lgbm": st["q_std_lgbm"],
                "q_lin": st["q_lin_qr"],
                "weights": w,
                "sigma_t": st["sigma_t"],
                "is_macro": st["is_macro"],
                "is_calm": st["is_calm"],
                "prev_parity_inr": st["prev_parity_inr"],
                "actual_ret": st["actual_ret"],
                "actual_inr": st["actual_inr"],
            }
        )
        calibrator.update(st["actual_ret"], pre_q)

    metrics_garch = evaluate_predictions("Baseline GJR-GARCH FHS", records_garch, calm_mask=calm_mask)
    metrics_lgbm = evaluate_predictions("Std Dual-Learner Quantiles", records_lgbm, calm_mask=calm_mask)
    metrics_hybrid = evaluate_predictions("Stage 1 Prod (Hedge+Guard+HPD)", records_hybrid, calm_mask=calm_mask)

    objectives = load_objectives()
    cov_70_cfg = objectives["coverage_targets"]["likely_band"]
    cov_90_cfg = objectives["coverage_targets"]["safe_band"]
    mae_max = objectives["accuracy_targets"]["forecast_24h_mae_max_inr"]

    checks = {
        "likely_coverage_in_band": cov_70_cfg["min_acceptable"] <= metrics_hybrid.coverage_70 <= cov_70_cfg["max_acceptable"],
        "safe_coverage_in_band": cov_90_cfg["min_acceptable"] <= metrics_hybrid.coverage_90 <= cov_90_cfg["max_acceptable"],
        "beats_garch_winkler": metrics_hybrid.winkler_avg_inr <= metrics_garch.winkler_avg_inr,
        "mae_under_target": metrics_hybrid.mae_inr <= mae_max,
    }

    return {
        "eval_start": wf["eval_start"],
        "eval_end": wf["eval_end"],
        "n_days": metrics_hybrid.n_days,
        "models": [metrics_garch, metrics_lgbm, metrics_hybrid],
        "objectives": objectives,
        "checks": checks,
        "raw_steps": raw_steps,
    }


def format_gate_a_table(gate_a: dict[str, Any]) -> str:
    """Format Gate A 6-row cumulative ablation table."""
    lines = [
        f"=== Gate A: 450-Day 24h Walk-Forward Ablation ({gate_a['eval_start']} to {gate_a['eval_end']}, N={gate_a['n_days']}) ===",
        f"{'Variant':<34} {'70% Cov':>8} {'90% Cov':>8} {'70% W (₹)':>10} {'Calm 70% W':>11} {'90% W (₹)':>10} {'MAE (₹)':>9} {'Winkler Avg':>12}",
        "-" * 110,
    ]
    for m in gate_a["rows"]:
        lines.append(
            f"{m.name:<34} "
            f"{m.coverage_70 * 100:>7.1f}% "
            f"{m.coverage_90 * 100:>7.1f}% "
            f"{m.mean_width_70_inr:>10,.0f} "
            f"{m.calm_width_70_inr:>11,.0f} "
            f"{m.mean_width_90_inr:>10,.0f} "
            f"{m.mae_inr:>9,.0f} "
            f"{m.winkler_avg_inr:>12,.1f}"
        )
    lines.append("-" * 110)
    lines.append(
        f"HPD Gate Decision: keep_hpd={gate_a['keep_hpd']} | "
        f"Winner={gate_a['winner'].name} | Checks={gate_a['checks']}"
    )
    return "\n".join(lines)


def format_gate_b_table(gate_b: dict[str, Any]) -> str:
    """Format Gate B 4-checkpoint IST intraday backtest table."""
    lines = [
        f"=== Gate B: 60-Day Hourly Remaining-Horizon Backtest (source={gate_b['profile_source']}) ===",
        f"{'IST Check':<12} {'UTC Hr':>7} {'Mult':>7} {'N':>5} {'70% Cov':>9} {'90% Cov':>9} {'70% W (₹)':>11} {'90% W (₹)':>11}",
        "-" * 80,
    ]
    for cp in gate_b["checkpoints"]:
        lines.append(
            f"{cp['checkpoint_ist']:<12} "
            f"{cp['utc_hour']:>7d} "
            f"{cp['multiplier']:>7.4f} "
            f"{cp['n_obs']:>5d} "
            f"{cp['coverage_70'] * 100:>8.1f}% "
            f"{cp['coverage_90'] * 100:>8.1f}% "
            f"{cp['mean_width_70_inr']:>11,.0f} "
            f"{cp['mean_width_90_inr']:>11,.0f}"
        )
    return "\n".join(lines)


def format_backtest_table(result: dict[str, Any]) -> str:
    """Compatibility formatter for weekly_audit.py."""
    if "rows" in result:
        return format_gate_a_table(result)
    lines = [
        f"=== Walk-Forward Backtest ({result['eval_start']} to {result['eval_end']}, N={result['n_days']} days) ===",
        f"{'Model':<28} {'70% Cov':>8} {'90% Cov':>8} {'70% W(₹)':>10} {'90% W(₹)':>10} {'MAE(₹)':>9} {'Winkler Avg':>12}",
        "-" * 92,
    ]
    for m in result["models"]:
        lines.append(
            f"{m.name:<28} {m.coverage_70 * 100:>7.1f}% {m.coverage_90 * 100:>7.1f}% "
            f"{m.mean_width_70_inr:>10,.0f} {m.mean_width_90_inr:>10,.0f} "
            f"{m.mae_inr:>9,.0f} {m.winkler_avg_inr:>12,.1f}"
        )
    return "\n".join(lines)


def main() -> None:
    cache_df = load_market_cache(DEFAULT_CACHE_PATH)
    panel = build_daily_panel(cache_df)
    gate_a = run_gate_a_ablation(panel, eval_days=450, retrain_every=20)
    print(format_gate_a_table(gate_a))

    profile = load_or_sync_hourly_vol_profile(DEFAULT_HOURLY_PROFILE_PATH, refresh=True)
    gate_b = run_gate_b_hourly_backtest(
        panel=panel,
        profile=profile,
        base_24h_steps=gate_a["steps"],
        base_24h_records=gate_a["winner_records"],
    )
    print()
    print(format_gate_b_table(gate_b))


if __name__ == "__main__":
    main()
