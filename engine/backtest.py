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
    load_market_cache,
)
from engine.intraday_features import (
    build_hourly_fix_observations,
    load_or_calibrate_next_fix_profile,
    next_ibja_fix_for_utc_time,
    sync_intraday_features,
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
    coverage_50: float = 0.0
    mean_width_50_inr: float = 0.0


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

    if "core_low_inr" in df.columns and "core_high_inr" in df.columns:
        cov_50 = float(((df["actual_inr"] >= df["core_low_inr"]) & (df["actual_inr"] <= df["core_high_inr"])).mean())
        width_50 = float((df["core_high_inr"] - df["core_low_inr"]).mean())
    else:
        cov_50 = 0.0
        width_50 = 0.0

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
        coverage_50=cov_50,
        mean_width_50_inr=width_50,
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


def _to_inr_rec(
    prev_parity_inr: float,
    q_dict: dict[str, float],
    actual_inr: float,
    core_bounds: tuple[float, float] | None = None,
) -> dict[str, float]:
    rec = {
        "p05_inr": prev_parity_inr * (1.0 + q_dict["p05"]),
        "p15_inr": prev_parity_inr * (1.0 + q_dict["p15"]),
        "p50_inr": prev_parity_inr * (1.0 + q_dict["p50"]),
        "p85_inr": prev_parity_inr * (1.0 + q_dict["p85"]),
        "p95_inr": prev_parity_inr * (1.0 + q_dict["p95"]),
        "actual_inr": actual_inr,
    }
    if core_bounds is not None:
        rec["core_low_inr"] = prev_parity_inr * (1.0 + float(core_bounds[0]))
        rec["core_high_inr"] = prev_parity_inr * (1.0 + float(core_bounds[1]))
    elif "core_low" in q_dict and "core_high" in q_dict:
        rec["core_low_inr"] = prev_parity_inr * (1.0 + float(q_dict["core_low"]))
        rec["core_high_inr"] = prev_parity_inr * (1.0 + float(q_dict["core_high"]))
    return rec


def _collect_walk_forward_predictions(
    panel: pd.DataFrame,
    min_train_days: int = 500,
    eval_days: int = 450,
    retrain_every: int = 20,
    drop_feature_cols: tuple[str, ...] | None = None,
    n_fhs_paths: int = 4000,
    seed: int = 42,
    intraday_df: pd.DataFrame | None = None,
    use_har_rv_cj: bool = False,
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
                intraday_df=intraday_df,
                use_har_rv_cj=use_har_rv_cj,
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

        # (a) GJR-GARCH-t FHS: uniform baseline AND 75/25 mixture recency-weighted
        r_x_sim_unif, r_f_sim_unif = _simulate_fhs_paths(
            xau_fit,
            fx_fit,
            horizon=1,
            n_paths=n_fhs_paths,
            rng=rng,
            use_mixture_recency=False,
        )
        ret_sim_unif = _compute_parity_simple_returns(r_x_sim_unif, r_f_sim_unif, prev_xau, prev_fx)
        q_garch_5, _ = _summarize_returns(ret_sim_unif)
        q_garch_9_unif = _summarize_returns_extended(ret_sim_unif)

        r_x_sim_mix, r_f_sim_mix = _simulate_fhs_paths(
            xau_fit,
            fx_fit,
            horizon=1,
            n_paths=n_fhs_paths,
            rng=rng,
            use_mixture_recency=True,
        )
        ret_sim_mix = _compute_parity_simple_returns(r_x_sim_mix, r_f_sim_mix, prev_xau, prev_fx)
        q_garch_9 = _summarize_returns_extended(ret_sim_mix)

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
                "q_garch_9_unif": q_garch_9_unif,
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
    garch_key: str = "q_garch_9",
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
            hist_g[k].append(st[garch_key][k])
            hist_l[k].append(st["q_std_lgbm"][k])
            hist_q[k].append(st["q_lin_qr"][k])

    return weights_list


def _eval_calibrator_variant(
    name: str,
    steps: list[dict[str, Any]],
    hedge_weights: list[tuple[float, float, float]],
    garch_key: str,
    calibrator: BoundedAdditiveHpdCalibrator,
    calm_mask: list[bool],
) -> tuple[ModelMetrics, list[dict[str, float]]]:
    """Replay a BoundedAdditiveHpdCalibrator variant over walk-forward steps."""
    recs: list[dict[str, float]] = []
    for st, w in zip(steps, hedge_weights):
        q_base = blend_learner_quantiles(
            [st[garch_key], st["q_std_lgbm"], st["q_lin_qr"]],
            w,
            names=EXTENDED_QUANTILE_NAMES,
        )
        raw_cdf = quantiles_to_cdf_101(q_base)
        pre_q = calibrator.pre_guard_bounds(q_base, raw_cdf_101=raw_cdf)
        q_c, cdf_c = blend_and_calibrate(
            st[garch_key],
            st["q_std_lgbm"],
            calibrator=calibrator,
            is_macro_event=st["is_macro"],
            horizon_days=1,
            lin_q=st["q_lin_qr"],
            learner_weights=w,
        )
        core_bounds = calibrator.compute_core_50_bounds(q_c, raw_cdf_101=cdf_c)
        recs.append(_to_inr_rec(st["prev_parity_inr"], q_c, st["actual_inr"], core_bounds=core_bounds))
        calibrator.update(st["actual_ret"], pre_q, calibrated_quantiles=q_c)
    return evaluate_predictions(name, recs, calm_mask=calm_mask), recs


def run_gate_a_ablation(
    panel: pd.DataFrame,
    min_train_days: int = 500,
    eval_days: int = 450,
    retrain_every: int = 20,
    n_fhs_paths: int = 4000,
    seed: int = 42,
    intraday_df: pd.DataFrame | None = None,
    refresh_intraday: bool = False,
) -> dict[str, Any]:
    """Gate A: 450-day 24h Stage 2 cumulative ablation table."""
    if intraday_df is None:
        try:
            intraday_df = sync_intraday_features(refresh=refresh_intraday)
        except Exception as exc:
            logger.warning("Failed loading intraday 5m features (%s); skipping 5m HAR-RV-CJ", exc)
            intraday_df = pd.DataFrame()

    wf = _collect_walk_forward_predictions(
        panel=panel,
        min_train_days=min_train_days,
        eval_days=eval_days,
        retrain_every=retrain_every,
        n_fhs_paths=n_fhs_paths,
        seed=seed,
        intraday_df=None,
        use_har_rv_cj=False,
    )
    steps = wf["steps"]
    calm_mask = [bool(st["is_calm"]) for st in steps]
    hedge_unif = _replay_hedge_weights_and_predictions(
        steps, window=60, eta=2.0, min_weight=0.10, garch_key="q_garch_9_unif"
    )
    hedge_mix = _replay_hedge_weights_and_predictions(
        steps, window=60, eta=2.0, min_weight=0.10, garch_key="q_garch_9"
    )

    # Row 1: Stage 1 Prod Baseline (uniform FHS, un-deadbanded additive guard, raw HPD)
    cal1 = BoundedAdditiveHpdCalibrator(use_additive_guard=True, use_hpd=True, deadband=0.0)
    m1, rec1 = _eval_calibrator_variant(
        "1) Stage 1 Prod Baseline",
        steps,
        hedge_unif,
        "q_garch_9_unif",
        cal1,
        calm_mask,
    )

    # Row 2: + Independent Per-Band Deadband Guard (±1.5%) + Strict HPD Invariant
    cal2 = BoundedAdditiveHpdCalibrator(use_additive_guard=True, use_hpd=True, deadband=0.015)
    m2, rec2 = _eval_calibrator_variant(
        "2) + Deadband Guard + Strict HPD",
        steps,
        hedge_unif,
        "q_garch_9_unif",
        cal2,
        calm_mask,
    )

    # Row 3: + Mixture Recency-Weighted Joint FHS (75% recency half_life=60 + 25% uniform)
    cal3 = BoundedAdditiveHpdCalibrator(use_additive_guard=True, use_hpd=True, deadband=0.015)
    m3, rec3 = _eval_calibrator_variant(
        "3) + Mixture Joint FHS (75/25)",
        steps,
        hedge_mix,
        "q_garch_9",
        cal3,
        calm_mask,
    )

    # Check if Row 3 (Mixture Joint FHS) beats Row 2 cleanly before chaining Row 4
    base_for_row4_mix = bool(
        (0.47 <= m3.coverage_50 <= 0.53)
        and (0.67 <= m3.coverage_70 <= 0.73)
        and (0.87 <= m3.coverage_90 <= 0.93)
        and (
            (m3.winkler_avg_inr < m2.winkler_avg_inr)
            or (
                m3.winkler_avg_inr <= m2.winkler_avg_inr + 1.0
                and (m3.mean_width_70_inr <= m2.mean_width_70_inr or m3.calm_width_70_inr <= m2.calm_width_70_inr)
            )
        )
    )
    row4_garch_key = "q_garch_9" if base_for_row4_mix else "q_garch_9_unif"

    # Row 4: + 5m HAR-RV-CJ / Semi-Variance (only if sufficient 5m days overlap)
    eval_dates = {st["date"] for st in steps}
    n_5m_overlap = 0
    if intraday_df is not None and not intraday_df.empty and "date" in intraday_df.columns:
        i_dates = set(pd.to_datetime(intraday_df["date"], utc=True).dt.strftime("%Y-%m-%d"))
        n_5m_overlap = len(eval_dates.intersection(i_dates))

    har_rv_cj_status = "enabled" if n_5m_overlap >= 20 else f"fallback_insufficient_5m_days({n_5m_overlap})"
    if n_5m_overlap >= 20:
        wf_cj = _collect_walk_forward_predictions(
            panel=panel,
            min_train_days=min_train_days,
            eval_days=eval_days,
            retrain_every=retrain_every,
            n_fhs_paths=n_fhs_paths,
            seed=seed,
            intraday_df=intraday_df,
            use_har_rv_cj=True,
        )
        steps_cj = wf_cj["steps"]
        hedge_cj = _replay_hedge_weights_and_predictions(
            steps_cj, window=60, eta=2.0, min_weight=0.10, garch_key=row4_garch_key
        )
        cal4 = BoundedAdditiveHpdCalibrator(use_additive_guard=True, use_hpd=True, deadband=0.015)
        m4, rec4 = _eval_calibrator_variant(
            f"4) + 5m HAR-RV-CJ ({n_5m_overlap}d)",
            steps_cj,
            hedge_cj,
            row4_garch_key,
            cal4,
            [bool(st["is_calm"]) for st in steps_cj],
        )
    else:
        steps_cj = steps
        hedge_cj = hedge_mix
        rec4 = rec3
        m4 = ModelMetrics(
            name=f"4) + 5m HAR-RV-CJ (fallback:{n_5m_overlap}d)",
            n_days=m3.n_days,
            coverage_70=m3.coverage_70,
            coverage_90=m3.coverage_90,
            mean_width_70_inr=m3.mean_width_70_inr,
            mean_width_90_inr=m3.mean_width_90_inr,
            mae_inr=m3.mae_inr,
            winkler_70_inr=m3.winkler_70_inr,
            winkler_90_inr=m3.winkler_90_inr,
            winkler_avg_inr=m3.winkler_avg_inr,
            calm_width_70_inr=m3.calm_width_70_inr,
            coverage_50=m3.coverage_50,
            mean_width_50_inr=m3.mean_width_50_inr,
        )

    objectives = load_objectives()
    c70 = objectives["coverage_targets"]["likely_band"]
    c90 = objectives["coverage_targets"]["safe_band"]

    def _passes_cov(m: ModelMetrics) -> bool:
        return bool(
            (0.47 <= m.coverage_50 <= 0.53)
            and (c70["min_acceptable"] <= m.coverage_70 <= c70["max_acceptable"])
            and (c90["min_acceptable"] <= m.coverage_90 <= c90["max_acceptable"])
        )

    # Incremental gate selection: keep ONLY steps that improve or hold Winkler with tighter width & valid cov
    best_idx = 1  # 1-based index among [m1, m2, m3, m4]
    candidates: list[tuple[int, ModelMetrics, list[dict[str, float]], list[dict[str, Any]], list[tuple[float, float, float]]]] = [
        (1, m1, rec1, steps, hedge_unif),
        (2, m2, rec2, steps, hedge_unif),
        (3, m3, rec3, steps, hedge_mix),
        (4, m4, rec4, steps_cj, hedge_cj),
    ]
    winner_tuple = candidates[0]
    for cand in candidates[1:]:
        idx_c, m_c, _, _, _ = cand
        if idx_c == 4 and n_5m_overlap < 20:
            continue
        m_prev = winner_tuple[1]
        improved_or_tighter = (
            (m_c.winkler_avg_inr < m_prev.winkler_avg_inr)
            or (
                m_c.winkler_avg_inr <= m_prev.winkler_avg_inr + 1.0
                and (m_c.mean_width_70_inr <= m_prev.mean_width_70_inr or m_c.calm_width_70_inr <= m_prev.calm_width_70_inr)
            )
        )
        if _passes_cov(m_c) and improved_or_tighter:
            winner_tuple = cand
            best_idx = idx_c

    winner_metrics = winner_tuple[1]
    keep_mixture_fhs = bool(_passes_cov(m3) and (
        (m3.winkler_avg_inr < m2.winkler_avg_inr)
        or (
            m3.winkler_avg_inr <= m2.winkler_avg_inr + 1.0
            and (m3.mean_width_70_inr <= m2.mean_width_70_inr or m3.calm_width_70_inr <= m2.calm_width_70_inr)
        )
    ))
    keep_har_rv_cj = bool(best_idx == 4 and n_5m_overlap >= 20)

    checks = {
        "core_50_coverage_in_band": 0.47 <= winner_metrics.coverage_50 <= 0.53,
        "likely_coverage_in_band": c70["min_acceptable"] <= winner_metrics.coverage_70 <= c70["max_acceptable"],
        "safe_coverage_in_band": c90["min_acceptable"] <= winner_metrics.coverage_90 <= c90["max_acceptable"],
        "beats_or_matches_stage1_winkler": winner_metrics.winkler_avg_inr <= m1.winkler_avg_inr,
        "mae_under_target": winner_metrics.mae_inr <= objectives["accuracy_targets"]["forecast_24h_mae_max_inr"],
    }

    return {
        "eval_start": wf["eval_start"],
        "eval_end": wf["eval_end"],
        "n_days": wf["n_days"],
        "n_5m_overlap": n_5m_overlap,
        "har_rv_cj_status": har_rv_cj_status,
        "rows": [m1, m2, m3, m4],
        "keep_mixture_fhs": keep_mixture_fhs,
        "keep_har_rv_cj": keep_har_rv_cj,
        "keep_hpd": True,
        "winner": winner_metrics,
        "objectives": objectives,
        "checks": checks,
        "steps": winner_tuple[3],
        "hedge_weights": winner_tuple[4],
        "winner_records": winner_tuple[2],
    }


def _minute_interpolated_multiplier(mults: list[float], utc_hour: int, utc_minute: int) -> float:
    """Linearly interpolate multiplier across UTC hours without crossing 06/11 IBJA fix boundaries."""
    h = int(utc_hour) % 24
    m = max(0, min(59, int(utc_minute)))
    cur = float(mults[h])
    # Skip linear blend across 06:20 UTC (AM fix) and 11:20 UTC (PM fix) boundaries
    if m <= 0 or h in (6, 11):
        return cur
    nxt = float(mults[(h + 1) % 24])
    frac = m / 60.0
    return cur + (nxt - cur) * frac


def run_gate_b_hourly_backtest(
    panel: pd.DataFrame,
    profile: dict[str, Any] | None = None,
    xau_1h_df: pd.DataFrame | None = None,
    fx_1h_df: pd.DataFrame | None = None,
    base_24h_steps: list[dict[str, Any]] | None = None,
    base_24h_records: list[dict[str, float]] | None = None,
    refresh: bool = False,
) -> dict[str, Any]:
    """Gate B: Multi-year out-of-sample (N>=250d) Next-IBJA-Fix IST checkpoint backtest."""
    if profile is None or xau_1h_df is None or fx_1h_df is None:
        loaded_prof, loaded_xau, loaded_fx = load_or_calibrate_next_fix_profile(panel, refresh=refresh)
        prof = profile or loaded_prof
        xau_df = xau_1h_df if xau_1h_df is not None else loaded_xau
        fx_df = fx_1h_df if fx_1h_df is not None else loaded_fx
    else:
        prof = profile
        xau_df = xau_1h_df
        fx_df = fx_1h_df

    mults = prof["remaining_vol_multiplier_by_utc_hour"]

    checkpoints = (
        ("08:30 IST", 3, 0),    # 03:00 UTC -> AM_1200_IST
        ("10:30 IST", 5, 0),    # 05:00 UTC -> AM_1200_IST
        ("12:30 IST", 7, 0),    # 07:00 UTC -> PM_1700_IST
        ("14:30 IST", 9, 0),    # 09:00 UTC -> PM_1700_IST
        ("17:30 IST", 12, 0),   # 12:00 UTC -> AM_1200_IST
        ("22:30 IST", 17, 0),   # 17:00 UTC -> AM_1200_IST
        ("00:05 IST", 18, 35),  # 18:35 UTC -> AM_1200_IST
    )

    if xau_df is None or xau_df.empty or fx_df is None or fx_df.empty:
        raise RuntimeError("Need multi-year 1h GC=F and INR=X bars for Gate B Next-IBJA-Fix backtest")

    clean_panel = panel.sort_index().copy()
    clean_panel.index = pd.to_datetime(clean_panel.index, utc=True)
    parity_p = clean_panel["xau_close"].astype(float) * clean_panel["usd_inr"].astype(float)
    d_ret = np.log(parity_p / parity_p.shift(1))
    sigma_daily = d_ret.ewm(span=22, min_periods=10).std().shift(1).clip(lower=0.0025).bfill().fillna(0.011)

    obs_df = build_hourly_fix_observations(
        xau_df,
        fx_df,
        sigma_daily,
        hours=tuple(sorted({hr for _, hr, _ in checkpoints})),
    )
    if obs_df.empty:
        raise RuntimeError("No valid hourly fix observations constructed for Gate B")

    dates_sorted = sorted(obs_df["fix_date"].unique())
    split_dt = dates_sorted[len(dates_sorted) // 2]
    oos_df = obs_df[obs_df["fix_date"] >= split_dt].copy()

    band_by_date: dict[str, dict[str, float]] = {}
    if base_24h_steps and base_24h_records:
        for st, rec in zip(base_24h_steps, base_24h_records):
            anc = st["prev_parity_inr"]
            band_by_date[st["date"]] = {
                "p05": rec["p05_inr"] / anc - 1.0,
                "p15": rec["p15_inr"] / anc - 1.0,
                "core_low": rec.get("core_low_inr", 0.5 * (rec["p15_inr"] + rec["p50_inr"])) / anc - 1.0,
                "p50": rec["p50_inr"] / anc - 1.0,
                "core_high": rec.get("core_high_inr", 0.5 * (rec["p85_inr"] + rec["p50_inr"])) / anc - 1.0,
                "p85": rec["p85_inr"] / anc - 1.0,
                "p95": rec["p95_inr"] / anc - 1.0,
            }
    sorted_band_dates = sorted(band_by_date.keys())
    default_band = (
        band_by_date[sorted_band_dates[-1]]
        if sorted_band_dates
        else {"p05": -0.015, "p15": -0.008, "core_low": -0.005, "p50": 0.0, "core_high": 0.005, "p85": 0.008, "p95": 0.015}
    )

    def _lookup_band(fix_date_str: str) -> dict[str, float]:
        if fix_date_str in band_by_date:
            return band_by_date[fix_date_str]
        # Causal lookup of most recent prior trading day band
        prior = [d for d in sorted_band_dates if d <= fix_date_str]
        if prior:
            return band_by_date[prior[-1]]
        return default_band

    anchor_by_date = (
        (clean_panel["xau_close"].astype(float) / TROY_OUNCE_IN_GRAMS)
        * 10.0
        * clean_panel["usd_inr"].astype(float)
        * (1.0 + IMPORT_DUTY_RATE)
    )

    results: list[dict[str, Any]] = []
    for label, utc_hr, utc_min in checkpoints:
        mult = _minute_interpolated_multiplier(mults, utc_hr, utc_min)
        target_fix = next_ibja_fix_for_utc_time(utc_hr, utc_min)
        sub = oos_df[oos_df["utc_hour"] == utc_hr]
        recs: list[dict[str, float]] = []

        for _, row in sub.iterrows():
            fix_dt = pd.Timestamp(row["fix_date"])
            fix_str = str(fix_dt.date())
            avail_anc = anchor_by_date.loc[anchor_by_date.index <= fix_dt]
            anchor_inr = float(avail_anc.iloc[-1]) if not avail_anc.empty else float(anchor_by_date.iloc[-1])
            actual_inr = anchor_inr * math.exp(float(row["r_comb"]))

            b_pct = _lookup_band(fix_str)
            med = b_pct["p50"]
            scaled = {
                "p05": med + (b_pct["p05"] - med) * mult,
                "p15": med + (b_pct["p15"] - med) * mult,
                "p50": med,
                "p85": med + (b_pct["p85"] - med) * mult,
                "p95": med + (b_pct["p95"] - med) * mult,
            }
            core_scaled = (
                med + (b_pct["core_low"] - med) * mult,
                med + (b_pct["core_high"] - med) * mult,
            )
            recs.append(_to_inr_rec(anchor_inr, scaled, actual_inr, core_bounds=core_scaled))

        if recs:
            m = evaluate_predictions(label, recs)
            results.append(
                {
                    "checkpoint_ist": label,
                    "utc_hour": utc_hr,
                    "utc_minute": utc_min,
                    "target_fix": target_fix,
                    "multiplier": round(mult, 4),
                    "n_obs": m.n_days,
                    "coverage_50": m.coverage_50,
                    "coverage_70": m.coverage_70,
                    "coverage_90": m.coverage_90,
                    "mean_width_50_inr": m.mean_width_50_inr,
                    "mean_width_70_inr": m.mean_width_70_inr,
                    "mean_width_90_inr": m.mean_width_90_inr,
                }
            )

    all_checkpoints_pass = bool(results) and all(
        (0.66 <= cp["coverage_70"] <= 0.74)
        and (0.86 <= cp["coverage_90"] <= 0.94)
        and cp["n_obs"] >= 250
        for cp in results
    )

    return {
        "profile_source": prof.get("source"),
        "oos_start": str(pd.Timestamp(split_dt).date()),
        "oos_end": str(pd.Timestamp(dates_sorted[-1]).date()),
        "n_oos_days": int(oos_df["fix_date"].nunique()),
        "all_checkpoints_pass": all_checkpoints_pass,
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
        q_hybrid, cdf_hybrid = blend_and_calibrate(
            st["q_garch_9"],
            st["q_std_lgbm"],
            calibrator=calibrator,
            is_macro_event=st["is_macro"],
            horizon_days=1,
            lin_q=st["q_lin_qr"],
            learner_weights=w,
        )
        core_bounds = calibrator.compute_core_50_bounds(q_hybrid, raw_cdf_101=cdf_hybrid)

        records_garch.append(_to_inr_rec(st["prev_parity_inr"], st["q_garch_5"], st["actual_inr"]))
        records_lgbm.append(_to_inr_rec(st["prev_parity_inr"], st["q_std_lgbm"], st["actual_inr"]))
        records_hybrid.append(_to_inr_rec(st["prev_parity_inr"], q_hybrid, st["actual_inr"], core_bounds=core_bounds))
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
        calibrator.update(st["actual_ret"], pre_q, calibrated_quantiles=q_hybrid)

    metrics_garch = evaluate_predictions("Baseline GJR-GARCH FHS", records_garch, calm_mask=calm_mask)
    metrics_lgbm = evaluate_predictions("Std Dual-Learner Quantiles", records_lgbm, calm_mask=calm_mask)
    metrics_hybrid = evaluate_predictions("Stage 2 Prod (Hedge+Deadband+HPD)", records_hybrid, calm_mask=calm_mask)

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
    """Format Gate A cumulative ablation table including 50% Core metrics."""
    lines = [
        f"=== Gate A: 450-Day 24h Walk-Forward Ablation ({gate_a['eval_start']} to {gate_a['eval_end']}, N={gate_a['n_days']}, 5m={gate_a['n_5m_overlap']}d) ===",
        f"{'Variant':<34} {'50% Cov':>8} {'70% Cov':>8} {'90% Cov':>8} {'50% W(₹)':>9} {'70% W(₹)':>9} {'Calm 70%':>9} {'90% W(₹)':>9} {'MAE(₹)':>8} {'Winkler Avg':>12}",
        "-" * 130,
    ]
    for m in gate_a["rows"]:
        lines.append(
            f"{m.name:<34} "
            f"{m.coverage_50 * 100:>7.1f}% "
            f"{m.coverage_70 * 100:>7.1f}% "
            f"{m.coverage_90 * 100:>7.1f}% "
            f"{m.mean_width_50_inr:>9,.0f} "
            f"{m.mean_width_70_inr:>9,.0f} "
            f"{m.calm_width_70_inr:>9,.0f} "
            f"{m.mean_width_90_inr:>9,.0f} "
            f"{m.mae_inr:>8,.0f} "
            f"{m.winkler_avg_inr:>12,.1f}"
        )
    lines.append("-" * 130)
    lines.append(
        f"Stage 2 Gate: keep_mixture_fhs={gate_a['keep_mixture_fhs']} | keep_har_rv_cj={gate_a['keep_har_rv_cj']} ({gate_a['har_rv_cj_status']}) | "
        f"Winner={gate_a['winner'].name} | Checks={gate_a['checks']}"
    )
    return "\n".join(lines)


def format_gate_b_table(gate_b: dict[str, Any]) -> str:
    """Format Gate B 7-checkpoint multi-year IST intraday backtest table."""
    lines = [
        f"=== Gate B: Multi-Year OOS Next-IBJA-Fix Backtest ({gate_b['oos_start']} to {gate_b['oos_end']}, N_days={gate_b['n_oos_days']}, src={gate_b['profile_source']}) ===",
        f"{'IST Check':<10} {'Target Fix':<12} {'N':>4} {'Mult':>7} {'50% Cov':>8} {'70% Cov':>8} {'90% Cov':>8} {'50% Core(₹)':>12} {'70% Likely(₹)':>14} {'90% Safe(₹)':>12}",
        "-" * 116,
    ]
    for cp in gate_b["checkpoints"]:
        lines.append(
            f"{cp['checkpoint_ist']:<10} "
            f"{cp['target_fix']:<12} "
            f"{cp['n_obs']:>4d} "
            f"{cp['multiplier']:>7.4f} "
            f"{cp['coverage_50'] * 100:>7.1f}% "
            f"{cp['coverage_70'] * 100:>7.1f}% "
            f"{cp['coverage_90'] * 100:>7.1f}% "
            f"{cp['mean_width_50_inr']:>12,.0f} "
            f"{cp['mean_width_70_inr']:>14,.0f} "
            f"{cp['mean_width_90_inr']:>12,.0f}"
        )
    lines.append("-" * 116)
    lines.append(f"Gate B All 7 Checkpoints Pass ([66-74%], [86-94%], N>=250): {gate_b['all_checkpoints_pass']}")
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
    intraday_df = sync_intraday_features(refresh=True)
    gate_a = run_gate_a_ablation(panel, eval_days=450, retrain_every=20, intraday_df=intraday_df)
    print(format_gate_a_table(gate_a))

    profile, xau_1h, fx_1h = load_or_calibrate_next_fix_profile(panel, DEFAULT_HOURLY_PROFILE_PATH, refresh=True)
    gate_b = run_gate_b_hourly_backtest(
        panel=panel,
        profile=profile,
        xau_1h_df=xau_1h,
        fx_1h_df=fx_1h,
        base_24h_steps=gate_a["steps"],
        base_24h_records=gate_a["winner_records"],
    )
    print()
    print(format_gate_b_table(gate_b))


if __name__ == "__main__":
    main()
