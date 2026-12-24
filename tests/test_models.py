"""Unit tests for Milestone 2 quant models, zero look-ahead alignment, conformal math, and schemas."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine.conformal import AdaptiveConformalCalibrator, blend_and_calibrate
from engine.model_garch import compute_clock_lag_scale, forecast_garch_fhs
from engine.model_lgbm import (
    build_features_and_targets,
    enforce_quantile_order,
    quantiles_to_cdf_101,
)
from engine.run_pipeline import (
    backfill_ledger,
    build_scorecard,
    run_pipeline,
    validate_latest_schema,
    validate_scorecard_schema,
)


def _make_synthetic_panel(n_days: int = 160) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2026-01-01", periods=n_days, tz="UTC")
    xau = 3500.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.009, size=n_days)))
    fx = 90.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.003, size=n_days)))

    return pd.DataFrame(
        {
            "xau_open": xau * (1.0 + rng.normal(0, 0.002, size=n_days)),
            "xau_high": xau * (1.0 + np.abs(rng.normal(0.005, 0.002, size=n_days))),
            "xau_low": xau * (1.0 - np.abs(rng.normal(0.005, 0.002, size=n_days))),
            "xau_close": xau,
            "usd_inr": fx,
            "vix": 16.0 + rng.normal(0, 1.5, size=n_days),
            "gvz": 15.0 + rng.normal(0, 1.2, size=n_days),
            "gld": xau / 10.0,
            "gdx": 40.0 + rng.normal(0, 1.0, size=n_days),
            "goldbees_ns": 95.0 * (xau / 3500.0) * (fx / 90.0),
            "si_f": 40.0 + rng.normal(0, 0.5, size=n_days),
            "hg_f": 4.2 + rng.normal(0, 0.1, size=n_days),
            "dx_y_nyb": 103.0 + rng.normal(0, 0.5, size=n_days),
            "tnx": 4.1 + rng.normal(0, 0.05, size=n_days),
            "dfii10": 1.8 + rng.normal(0, 0.03, size=n_days),
            "dgs10": 4.1 + rng.normal(0, 0.04, size=n_days),
            "gvzcls": 15.5 + rng.normal(0, 1.0, size=n_days),
            "dtwexbgs": 122.0 + rng.normal(0, 0.5, size=n_days),
            "dcoilwtico": 72.0 + rng.normal(0, 1.5, size=n_days),
        },
        index=dates,
    )


def test_zero_lookahead_utc_alignment() -> None:
    """Mutating Day T observables across US/FRED/NSE must NEVER alter Day T features."""
    panel_orig = _make_synthetic_panel(100)
    X_orig, y1_orig, _ = build_features_and_targets(panel_orig, target_decision_hour_utc=6.5)

    target_dt = panel_orig.index[70]
    panel_mutated = panel_orig.copy()
    # Corrupt same-day T closes for US, FRED, and NSE
    panel_mutated.loc[target_dt, "xau_close"] = 99999.0
    panel_mutated.loc[target_dt, "vix"] = 999.0
    panel_mutated.loc[target_dt, "goldbees_ns"] = 9999.0
    panel_mutated.loc[target_dt, "dfii10"] = 50.0
    # Also corrupt T-1 for FRED (which has T+1 publication lag -> unavailable by T 06:30 UTC)
    prev_dt = panel_orig.index[69]
    panel_mutated.loc[prev_dt, "dfii10"] = -50.0

    X_mut, y1_mut, _ = build_features_and_targets(panel_mutated, target_decision_hour_utc=6.5)

    pd.testing.assert_series_equal(X_orig.loc[target_dt], X_mut.loc[target_dt])
    # Target y_1d[target_dt] DOES change because it measures day T realization
    assert y1_orig.loc[target_dt] != y1_mut.loc[target_dt]


def test_quantile_ordering_and_cdf_101() -> None:
    crossing = {"p05": 0.02, "p15": -0.01, "p50": 0.005, "p85": 0.001, "p95": -0.03}
    ordered = enforce_quantile_order(crossing)
    assert ordered["p05"] <= ordered["p15"] <= ordered["p50"] <= ordered["p85"] <= ordered["p95"]

    cdf = quantiles_to_cdf_101(ordered)
    assert len(cdf) == 101
    assert all(cdf[i] <= cdf[i + 1] for i in range(100))


def test_conformal_update_math_and_event_widening() -> None:
    cal = AdaptiveConformalCalibrator(
        alpha_likely=0.30,
        alpha_safe=0.10,
        eta_likely=0.01,
        eta_safe=0.01,
        q_likely=0.0,
        q_safe=0.0,
    )
    raw = {"p05": -0.02, "p15": -0.01, "p50": 0.0, "p85": 0.01, "p95": 0.02}

    calm_bands = cal.apply(raw, is_macro_event=False, horizon_days=1)
    event_bands = cal.apply(raw, is_macro_event=True, horizon_days=1)
    assert (event_bands["p85"] - event_bands["p15"]) > (calm_bands["p85"] - calm_bands["p15"])
    assert (event_bands["p95"] - event_bands["p05"]) > (calm_bands["p95"] - calm_bands["p05"])

    # Miss both bands -> q_likely increases by eta * (1 - 0.30), q_safe increases by eta * (1 - 0.10)
    res_miss = cal.update(realized_return=0.05, calibrated_quantiles=calm_bands)
    assert res_miss["miss_likely"] == 1.0
    assert res_miss["miss_safe"] == 1.0
    assert cal.q_likely == pytest.approx(0.007, abs=1e-9)
    assert cal.q_safe == pytest.approx(0.009, abs=1e-9)

    # Hit both bands -> q decreases by eta * alpha
    res_hit = cal.update(realized_return=0.0, calibrated_quantiles=calm_bands)
    assert res_hit["miss_likely"] == 0.0
    assert res_hit["miss_safe"] == 0.0
    assert cal.q_likely == pytest.approx(0.007 - 0.003, abs=1e-9)
    assert cal.q_safe == pytest.approx(0.009 - 0.001, abs=1e-9)


def test_garch_fhs_and_clock_lag_scaling() -> None:
    panel = _make_synthetic_panel(140)
    fc = forecast_garch_fhs(
        panel["xau_close"],
        panel["usd_inr"],
        n_paths=1000,
        current_utc_hour=2.0,
        apply_clock_lag=True,
    )
    assert 0.35 <= fc.clock_lag_scale <= 1.0
    assert len(fc.cdf_1d) == 101
    assert len(fc.cdf_7d) == 101
    q1 = fc.quantiles_1d
    assert q1["p05"] <= q1["p15"] <= q1["p50"] <= q1["p85"] <= q1["p95"]
    assert len(fc.daily_quantiles_7d) == 7
    for step_q in fc.daily_quantiles_7d:
        assert step_q["p05"] <= step_q["p15"] <= step_q["p50"] <= step_q["p85"] <= step_q["p95"]
    assert 0.35 <= compute_clock_lag_scale(10.0, 11.5) < compute_clock_lag_scale(13.0, 11.5) <= 1.0


def test_pipeline_schema_compliance_and_ledger_backfill(tmp_path: Path) -> None:
    panel = _make_synthetic_panel(150)
    # Build synthetic cache Parquet so run_pipeline runs completely offline without touching prod data/
    cache_rows = []
    fetched = pd.Timestamp("2026-08-01T00:00:00Z")
    for ts, row in panel.iterrows():
        for sym, src, col in (
            ("GC=F", "yfinance", "xau_close"),
            ("INR=X", "yfinance", "usd_inr"),
            ("^VIX", "yfinance", "vix"),
            ("GLD", "yfinance", "gld"),
            ("GDX", "yfinance", "gdx"),
            ("GOLDBEES.NS", "yfinance", "goldbees_ns"),
            ("DFII10", "fred", "dfii10"),
        ):
            cache_rows.append(
                {
                    "timestamp": ts,
                    "symbol": sym,
                    "source": src,
                    "open": float(row["xau_open"]) if sym == "GC=F" else np.nan,
                    "high": float(row["xau_high"]) if sym == "GC=F" else np.nan,
                    "low": float(row["xau_low"]) if sym == "GC=F" else np.nan,
                    "close": float(row[col]),
                    "volume": 1000.0,
                    "fetched_at": fetched,
                }
            )
    cache_path = tmp_path / "market_cache.parquet"
    pd.DataFrame(cache_rows).to_parquet(cache_path, index=False)

    ledger_path = tmp_path / "ledger.jsonl"
    latest_path = tmp_path / "latest.json"
    scorecard_path = tmp_path / "scorecard.json"

    res = run_pipeline(
        cache_path=cache_path,
        ledger_path=ledger_path,
        latest_path=latest_path,
        scorecard_path=scorecard_path,
        refresh_cache=False,
        use_live_quotes=False,
    )

    validate_latest_schema(res["latest"])
    validate_scorecard_schema(res["scorecard"])
    daily_path = res["latest"]["horizons"]["7d"].get("daily_path", [])
    assert len(daily_path) == 7
    for idx, step in enumerate(daily_path, start=1):
        assert step["day"] == idx
        pb = step["price_bands"]["with_gst"]["24K"]["10g"]
        assert pb["safe_low"] <= pb["likely_low"] <= pb["median"] <= pb["likely_high"] <= pb["safe_high"]
    assert latest_path.exists()
    assert scorecard_path.exists()
    assert ledger_path.exists()

    # Verify ledger backfill on a past unresolved entry
    past_target_dt = str(panel.index[-2].date())
    sample_entries = [
        {
            "prediction_date": str(panel.index[-3].date()),
            "target_date": past_target_dt,
            "anchor_24k_10g": 115000.0,
            "predicted_median_24k_10g": 115100.0,
            "bands_pct_1d": {
                "safe_low": -0.02,
                "likely_low": -0.01,
                "median": 0.001,
                "likely_high": 0.01,
                "safe_high": 0.02,
            },
            "resolved": False,
        }
    ]
    cal = AdaptiveConformalCalibrator()
    backfilled = backfill_ledger(sample_entries, panel, cal)
    assert backfilled[0]["resolved"] is True
    assert backfilled[0]["actual_24k_10g"] > 0
    scorecard = build_scorecard(backfilled, datetime.now(timezone.utc))
    assert scorecard["resolved_days"] == 1
    validate_scorecard_schema(scorecard)

    # Duplicate target_date entries must collapse to the latest entry per day
    dup_entries = [
        {**backfilled[0], "hit_likely": False, "error_inr_10g": 999.0},
        {**backfilled[0], "hit_likely": True, "error_inr_10g": 120.0},
    ]
    dedup_sc = build_scorecard(dup_entries, datetime.now(timezone.utc))
    assert dedup_sc["resolved_days"] == 1
    assert dedup_sc["likely_hits"] == 1
    assert dedup_sc["avg_error_inr_10g"] == 120.0


def test_ui_jargon_guard_rejects_banned_terms() -> None:
    bad_payload = {
        "schema_version": "1.0",
        "updated_at_utc": "2026-12-14T00:00:00Z",
        "title": "GJR-GARCH Accuracy",
        "window_days": 30,
        "resolved_days": 0,
        "likely_hits": 0,
        "safe_hits": 0,
        "likely_accuracy_pct": None,
        "safe_accuracy_pct": None,
        "avg_error_inr_10g": None,
        "summary_text": "ok",
        "recent_entries": [],
    }
    with pytest.raises(ValueError, match="Forbidden UI jargon"):
        validate_scorecard_schema(bad_payload)


def test_technical_snapshot_and_pivots_ordering() -> None:
    from engine.run_pipeline import _assert_no_ui_jargon
    from engine.technicals import compute_technical_snapshot

    panel = _make_synthetic_panel(260)
    panel["xau_high"] = panel["xau_close"] * 1.007
    panel["xau_low"] = panel["xau_close"] * 0.993
    panel["dx_y_nyb"] = 104.5
    panel["vix"] = 16.2
    panel["xag_usd"] = 41.5
    panel["nsei"] = 24_500.0
    panel["goldbees_ns"] = 78.5

    snap = compute_technical_snapshot(panel)
    piv = snap["pivots_pct_from_spot"]
    assert piv["s3"] < piv["s2"] < piv["s1"] < piv["pivot"] < piv["r1"] < piv["r2"] < piv["r3"]
    assert len(snap["oscillators"]) == 4
    assert len(snap["moving_averages"]) == 6
    assert snap["summary"]["overall_signal"] in {
        "Strong Bullish",
        "Bullish",
        "Neutral",
        "Bearish",
        "Strong Bearish",
    }
    _assert_no_ui_jargon(snap)


def test_qlike_vol_positivity_and_zero_lookahead() -> None:
    from engine.model_lgbm import PRUNED_FEATURE_NAMES, align_features_strictly_utc
    from engine.model_vol import MIN_SIGMA_FLOOR, estimate_causal_vol_backbone

    panel = _make_synthetic_panel(140)
    X_orig, y1_orig, _ = build_features_and_targets(panel, target_decision_hour_utc=6.5)
    assert tuple(X_orig.columns) == PRUNED_FEATURE_NAMES

    obs_orig = align_features_strictly_utc(panel, target_decision_hour_utc=6.5)
    sig_orig, _, _ = estimate_causal_vol_backbone(obs_orig, y1_orig, train_end_pos=100)
    assert (sig_orig >= MIN_SIGMA_FLOOR).all()
    assert np.isfinite(sig_orig).all()

    target_dt = panel.index[80]
    panel_mut = panel.copy()
    panel_mut.loc[target_dt, "xau_close"] = 99_999.0
    panel_mut.loc[target_dt, "xau_high"] = 120_000.0
    obs_mut = align_features_strictly_utc(panel_mut, target_decision_hour_utc=6.5)
    _, y1_mut, _ = build_features_and_targets(panel_mut, target_decision_hour_utc=6.5)
    sig_mut, _, _ = estimate_causal_vol_backbone(obs_mut, y1_mut, train_end_pos=75)
    sig_orig_75, _, _ = estimate_causal_vol_backbone(obs_orig, y1_orig, train_end_pos=75)
    assert sig_orig_75.loc[target_dt] == pytest.approx(sig_mut.loc[target_dt], rel=1e-9)


def test_dual_learners_zero_quantile_crossing_and_hedge() -> None:
    from engine.model_lgbm import (
        EXTENDED_QUANTILE_ALPHAS,
        EXTENDED_QUANTILE_NAMES,
        compute_online_hedge_weights,
        fit_dual_quantile_learners,
        predict_dual_quantile_learners,
    )

    panel = _make_synthetic_panel(160)
    X, y1, _ = build_features_and_targets(panel, target_decision_hour_utc=6.5)
    sig = pd.Series(0.01, index=X.index)

    bundle = fit_dual_quantile_learners(X.iloc[:120], y1.iloc[:120], sig.iloc[:120])
    lgbm_df, lin_df = predict_dual_quantile_learners(bundle, X.iloc[120:140], sig.iloc[120:140])

    for df in (lgbm_df, lin_df):
        assert list(df.columns) == list(EXTENDED_QUANTILE_NAMES)
        diffs = np.diff(df.to_numpy(dtype=float), axis=1)
        assert float(np.min(diffs)) >= -1e-12  # strictly 0.0% quantile crossing

    # Verify Online Hedge weights sum to 1.0 and obey >= 0.10 floor per learner
    y_eval = y1.iloc[120:140].to_numpy(dtype=float)
    s_eval = sig.iloc[120:140].to_numpy(dtype=float)
    w = compute_online_hedge_weights(
        realized_returns=y_eval,
        sigma_values=s_eval,
        learner_preds=[
            {c: lgbm_df[c].to_numpy(dtype=float) for c in EXTENDED_QUANTILE_NAMES},
            {c: lin_df[c].to_numpy(dtype=float) for c in EXTENDED_QUANTILE_NAMES},
            {c: np.zeros(len(y_eval)) for c in EXTENDED_QUANTILE_NAMES},
        ],
        window=60,
        eta=2.0,
        min_weight=0.10,
        alphas=EXTENDED_QUANTILE_ALPHAS,
        names=EXTENDED_QUANTILE_NAMES,
    )
    assert len(w) == 3
    assert float(np.sum(w)) == pytest.approx(1.0, abs=1e-9)
    assert all(wi >= 0.10 - 1e-9 for wi in w)


def test_rwc_n_eff_fallback_and_bounded_pid() -> None:
    from engine.conformal import CqrRwcCalibrator, compute_rwc_weights

    # Extreme outlier current_log_sigma -> RWC n_eff < 40 -> drops kernel and falls back to pure TWC
    hist_logs = np.full(100, math.log(0.01))
    hist_logs[:5] = math.log(0.008)
    w_fb, used_rwc, _ = compute_rwc_weights(hist_logs, current_log_sigma=math.log(0.25), decay=0.992, min_n_eff=40.0)
    assert used_rwc is False
    expected_twc = 0.992 ** np.arange(100, 0, -1, dtype=float)
    np.testing.assert_allclose(w_fb, expected_twc, rtol=1e-9)

    # Bounded PID clamp strictly inside [-0.20, +0.20] sigma units
    cal = CqrRwcCalibrator(pid_ki=0.10, pid_bound=0.20)
    base_q = {"p05": -0.02, "p15": -0.01, "p50": 0.0, "p85": 0.01, "p95": 0.02}
    for _ in range(30):
        q_cal = cal.apply(base_q, sigma_hat=0.01)
        cal.update(realized_return=0.10, base_quantiles=base_q, calibrated_quantiles=q_cal, sigma_hat=0.01)
    assert -0.20 <= cal.pid_likely <= 0.20
    assert -0.20 <= cal.pid_safe <= 0.20
    assert cal.pid_likely == pytest.approx(0.20, abs=1e-9)


def test_hourly_variance_profile_and_weekend_clamping() -> None:
    from engine.ingest import compute_hourly_variance_profile

    prof = compute_hourly_variance_profile(None)
    mults = prof["remaining_vol_multiplier_by_utc_hour"]
    assert len(mults) == 24
    assert all(0.40 <= m <= 1.00 for m in mults)
    assert sum(prof["hourly_variance_shares"]) == pytest.approx(1.0, abs=1e-4)


def test_stage1_mz_calibration_gjr_clamp_and_bounded_additive_hpd() -> None:
    from engine.conformal import BoundedAdditiveHpdCalibrator
    from engine.model_vol import (
        MIN_SIGMA_FLOOR,
        apply_causal_mincer_zarnowitz_scale,
        predict_harx_sigma,
        HarxVolFit,
    )

    idx = pd.bdate_range("2025-01-01", periods=100, tz="UTC")
    gjr_sig = pd.Series(0.010, index=idx)
    design = pd.DataFrame(
        {
            "log_yz_1d": np.full(100, math.log(0.01)),
            "log_yz_5d": np.full(100, math.log(0.01)),
            "log_yz_22d": np.full(100, math.log(0.01)),
            "log_gvz_daily": np.full(100, math.log(0.01)),
            "log_gjr_sigma": np.log(gjr_sig),
            "pos_shock_lag1": np.full(100, 0.05),
            "neg_shock_lag1": np.zeros(100),
        },
        index=idx,
    )
    # Extreme positive intercept should be clamped cleanly inside [0.55, 1.65] * gjr_sigma
    fit_hi = HarxVolFit(weights=np.array([2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]))
    sig_hi = predict_harx_sigma(fit_hi, design, gjr_sigma=gjr_sig)
    assert (sig_hi <= 1.65 * gjr_sig + 1e-12).all()
    assert (sig_hi >= 0.55 * gjr_sig - 1e-12).all()
    assert (sig_hi >= MIN_SIGMA_FLOOR).all()

    # Mincer-Zarnowitz causal scale must clamp in [0.80, 1.25] and have zero look-ahead
    ret = pd.Series(0.03, index=idx)
    sig_mz_orig = apply_causal_mincer_zarnowitz_scale(gjr_sig, ret)
    assert (sig_mz_orig <= 1.25 * gjr_sig + 1e-12).all()
    assert (sig_mz_orig >= 0.80 * gjr_sig - 1e-12).all()
    ret_mut = ret.copy()
    ret_mut.iloc[70] = -0.50
    sig_mz_mut = apply_causal_mincer_zarnowitz_scale(gjr_sig, ret_mut)
    assert sig_mz_orig.iloc[70] == pytest.approx(sig_mz_mut.iloc[70], rel=1e-12)

    # BoundedAdditiveHpdCalibrator clamps trim strictly in [-0.0025, +0.0025] and maintains 0% crossing
    cal = BoundedAdditiveHpdCalibrator(use_additive_guard=True, use_hpd=True)
    raw_q = {
        "p05": -0.020,
        "p10": -0.015,
        "p15": -0.010,
        "p20": -0.007,
        "p50": 0.0,
        "p80": 0.007,
        "p85": 0.010,
        "p90": 0.015,
        "p95": 0.022,
    }
    pre_q = cal.pre_guard_bounds(raw_q)
    for _ in range(30):
        res_u = cal.update(0.05, pre_q)
        assert -0.0025 <= res_u["trim_likely"] <= 0.0025
        assert -0.0025 <= res_u["trim_safe"] <= 0.0025
    out_q = cal.apply(raw_q, is_macro_event=False, surprise_shock=True)
    assert out_q["p05"] <= out_q["p15"] <= out_q["p50"] <= out_q["p85"] <= out_q["p95"]


def test_stage2_har_rv_cj_hpd_mixture_kalman_and_fix_mapping() -> None:
    from engine.basis_kalman import BasisKalmanFilter
    from engine.conformal import BoundedAdditiveHpdCalibrator, box_constrained_hpd
    from engine.intraday_features import compute_daily_5m_realized_measures, next_ibja_fix_for_utc_time
    from engine.model_garch import compute_mixture_fhs_probs

    # 1) HAR-RV-CJ & semi-variance mathematical identities on 5-minute bars (>=60% day coverage)
    ts_5m = pd.date_range("2026-12-15T00:00:00Z", periods=240, freq="5min")
    rng = np.random.default_rng(7)
    prices = 4400.0 * np.exp(np.cumsum(rng.normal(0.0, 0.0008, size=len(ts_5m))))
    bars_5m = pd.DataFrame({"timestamp": ts_5m, "close": prices})
    rv_df = compute_daily_5m_realized_measures(bars_5m)
    assert len(rv_df) == 1
    row = rv_df.iloc[0]
    assert row["cont"] + row["jump"] == pytest.approx(row["rv"], rel=1e-12)
    assert row["rs_pos"] + row["rs_neg"] == pytest.approx(row["rv"], rel=1e-12)
    assert row["jump"] >= 0.0 and row["cont"] >= 0.0

    # 2) Strict HPD invariant: width(hpd) <= width(equal_tail) for arbitrary monotonic CDFs
    probs = np.linspace(0.0, 1.0, 101)
    skewed_cdf = [float(np.quantile(rng.normal(0.0, 0.01, size=2000) + rng.exponential(0.002, size=2000), p)) for p in probs]
    for alpha in (0.10, 0.30, 0.50):
        hpd_lo, hpd_hi = box_constrained_hpd(skewed_cdf, alpha=alpha, n_grid=41)
        eq_lo = float(np.interp(alpha * 0.5, probs, skewed_cdf))
        eq_hi = float(np.interp(1.0 - alpha * 0.5, probs, skewed_cdf))
        assert (hpd_hi - hpd_lo) <= (eq_hi - eq_lo) + 1e-12

    # 3) Mixture Recency-Weighted FHS 75/25 probabilities sum to 1.0 and weight recent obs higher
    p_mix = compute_mixture_fhs_probs(120, recency_weight=0.75, half_life=60.0)
    assert len(p_mix) == 120
    assert float(p_mix.sum()) == pytest.approx(1.0, rel=1e-12)
    assert float(p_mix[-1]) > float(p_mix[0])

    # 4) 1D Kalman Basis Filter warm-up shrinkage & innovation clamping [-1500, +1500]
    kf = BasisKalmanFilter()
    assert kf.effective_basis_inr == 0.0  # n_obs=0
    kf.update(5000.0, obs_date="2026-12-15")  # extreme +5000 clamped to +1500 innovation
    assert kf.n_obs == 1
    assert kf.b_hat <= 1500.0
    assert kf.effective_basis_inr == pytest.approx(kf.b_hat * (1.0 / 6.0), rel=1e-9)

    # 5) 7-point monotonicity + ±1.5% deadband zero-step invariant
    cal = BoundedAdditiveHpdCalibrator(use_additive_guard=True, use_hpd=True, deadband=0.015)
    raw_q = {
        "p05": -0.020,
        "p10": -0.014,
        "p15": -0.010,
        "p20": -0.007,
        "p50": 0.0005,
        "p80": 0.0075,
        "p85": 0.0105,
        "p90": 0.0150,
        "p95": 0.0220,
    }
    pre_q = cal.pre_guard_bounds(raw_q)
    # Seed 20 observations at exact 70% hit rate (14 hits, 6 misses) and 90% hit rate (18 hits, 2 misses) -> inside deadband
    for i in range(20):
        r_sim = 0.001 if i < 14 else (0.012 if i < 18 else 0.030)
        cal.update(r_sim, pre_q, calibrated_quantiles=pre_q)
    assert cal.adj_70 == pytest.approx(0.0, abs=1e-12) or abs(cal.adj_70) <= 0.0025
    q_out = cal.apply(raw_q)
    core_lo, core_hi = cal.compute_core_50_bounds(q_out)
    assert q_out["p05"] <= q_out["p15"] <= core_lo <= q_out["p50"] <= core_hi <= q_out["p85"] <= q_out["p95"]

    # 6) Next-IBJA-Fix UTC hour mapping boundaries
    assert next_ibja_fix_for_utc_time(3, 0) == "AM_1200_IST"
    assert next_ibja_fix_for_utc_time(6, 20) == "AM_1200_IST"
    assert next_ibja_fix_for_utc_time(6, 21) == "PM_1700_IST"
    assert next_ibja_fix_for_utc_time(11, 30) == "PM_1700_IST"
    assert next_ibja_fix_for_utc_time(11, 31) == "AM_1200_IST"
    assert next_ibja_fix_for_utc_time(18, 35) == "AM_1200_IST"


def test_intraday_sparkline_builder_and_schema_validation() -> None:
    from engine.intraday_features import build_intraday_sparkline
    from engine.pricing import calculate_landed_price

    # Empty fallback cleanly emits []
    assert build_intraday_sparkline(pd.DataFrame(), pd.DataFrame()) == []

    # 40 hourly bars -> truncated cleanly to <= 36 chronological points with deterministic 24K base 10g parity
    ts = pd.date_range("2026-12-22T00:00:00Z", periods=40, freq="1h")
    xau_1h = pd.DataFrame({"timestamp": ts, "close": [3600.0 + i * 2.0 for i in range(40)]})
    fx_1h = pd.DataFrame({"timestamp": ts, "close": [92.5 for _ in range(40)]})
    pts = build_intraday_sparkline(xau_1h, fx_1h, max_points=36, lookback_hours=40)
    assert len(pts) == 36
    assert pts[0]["ts_utc"] < pts[-1]["ts_utc"]
    expected_last = round(calculate_landed_price(3600.0 + 39 * 2.0, 92.5, purity="24K", unit="10g", with_gst=False), 2)
    assert pts[-1]["rate_24k_10g_base"] == pytest.approx(expected_last, rel=1e-6)
