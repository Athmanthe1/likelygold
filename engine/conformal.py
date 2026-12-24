"""Conformal calibration: One-Sided Volatility-Scaled CQR-r (RWC/TWC + Bounded PID + HPD) & legacy ACI."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from engine.model_lgbm import (
    EXTENDED_QUANTILE_NAMES,
    QUANTILE_NAMES,
    enforce_quantile_order,
    quantiles_to_cdf_101,
)
from engine.model_vol import MIN_SIGMA_FLOOR


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Compute weighted empirical quantile in [0, 1] using midpoint CDF interpolation."""
    if len(values) == 0:
        return 0.0
    if len(values) == 1:
        return float(values[0])

    order = np.argsort(values)
    v_sorted = np.asarray(values[order], dtype=float)
    w_sorted = np.asarray(weights[order], dtype=float)
    w_sum = float(np.sum(w_sorted))
    if not math.isfinite(w_sum) or w_sum <= 0.0:
        return float(np.quantile(v_sorted, q))
    p = w_sorted / w_sum
    cum = np.cumsum(p)
    cum_mid = cum - 0.5 * p
    return float(np.interp(float(q), cum_mid, v_sorted))


def compute_rwc_weights(
    log_sigma_history: np.ndarray,
    current_log_sigma: float,
    decay: float = 0.992,
    min_n_eff: float = 40.0,
) -> tuple[np.ndarray, bool, float]:
    """Compute Regime- & Time-Weighted Conformal (RWC/TWC) weights with n_eff >= 40 fallback.

    Returns (weights, used_rwc_kernel, n_eff).
    """
    m = len(log_sigma_history)
    if m == 0:
        return np.array([], dtype=float), False, 0.0

    # Ages: oldest is m, newest is 1
    ages = np.arange(m, 0, -1, dtype=float)
    twc = decay ** ages

    if m < 15:
        n_eff_twc = float((np.sum(twc) ** 2) / max(1e-12, float(np.sum(twc ** 2))))
        return twc, False, n_eff_twc

    all_logs = np.append(log_sigma_history, float(current_log_sigma))
    mu = float(np.mean(all_logs))
    sd = max(1e-3, float(np.std(all_logs)))
    v_hist = (log_sigma_history - mu) / sd
    v_t = (float(current_log_sigma) - mu) / sd

    rwc = twc * np.exp(-0.5 * ((v_t - v_hist) ** 2))
    rwc_sum_sq = float(np.sum(rwc ** 2))
    n_eff = float((np.sum(rwc) ** 2) / max(1e-12, rwc_sum_sq)) if rwc_sum_sq > 0 else 0.0

    if n_eff < min_n_eff:
        n_eff_twc = float((np.sum(twc) ** 2) / max(1e-12, float(np.sum(twc ** 2))))
        return twc, False, n_eff_twc
    return rwc, True, n_eff


def hpd_interval_from_cdf(
    cdf_101: list[float] | np.ndarray,
    alpha: float,
    beta_low_frac: float = 0.30,
    beta_high_frac: float = 0.70,
    n_grid: int = 41,
) -> tuple[float, float, float]:
    """Box-constrained Highest Predictive Density (shortest interval) search on cdf_101.

    Searches continuously across beta in [beta_low_frac * alpha, beta_high_frac * alpha]
    using linear interpolation on cdf_101 (>= 41 grid steps) and enforces the strict
    mathematical invariant: hpd_width <= eq_width (never wider than equal-tailed).
    """
    arr = np.asarray(cdf_101, dtype=float)
    probs = np.linspace(0.0, 1.0, len(arr))
    eq_lo = float(np.interp(alpha / 2.0, probs, arr))
    eq_hi = float(np.interp(1.0 - alpha / 2.0, probs, arr))
    eq_width = eq_hi - eq_lo

    b_lo = max(0.005, beta_low_frac * alpha)
    b_hi = min(alpha - 0.005, beta_high_frac * alpha)
    betas = np.linspace(b_lo, b_hi, max(41, int(n_grid)))

    best_width = eq_width
    best_lo = eq_lo
    best_hi = eq_hi
    best_beta = alpha / 2.0

    for b in betas:
        lo = float(np.interp(float(b), probs, arr))
        hi = float(np.interp(float(1.0 - alpha + b), probs, arr))
        width = hi - lo
        if width < best_width:
            best_width = width
            best_lo = lo
            best_hi = hi
            best_beta = float(b)

    # Strict mathematical invariant: HPD can NEVER increase width
    if best_width >= eq_width:
        return eq_lo, eq_hi, alpha / 2.0
    return best_lo, best_hi, best_beta


def box_constrained_hpd(
    cdf_101: list[float] | np.ndarray,
    alpha: float,
    beta_low_frac: float = 0.30,
    beta_high_frac: float = 0.70,
    n_grid: int = 41,
) -> tuple[float, float]:
    """Convenience wrapper returning (lo, hi) obeying strict width <= equal_tail invariant."""
    lo, hi, _ = hpd_interval_from_cdf(
        cdf_101,
        alpha=alpha,
        beta_low_frac=beta_low_frac,
        beta_high_frac=beta_high_frac,
        n_grid=n_grid,
    )
    return lo, hi


@dataclass
class CqrRwcCalibrator:
    """One-Sided Volatility-Scaled CQR-r with RWC/TWC weighting, Bounded PID trim, and optional HPD."""

    alpha_likely: float = 0.30
    alpha_safe: float = 0.10
    window_m: int = 250
    time_decay: float = 0.992
    min_n_eff: float = 40.0
    pid_ki: float = 0.015
    pid_bound: float = 0.20
    pid_likely: float = 0.0
    pid_safe: float = 0.0
    event_widen_multiplier: float = 1.10
    event_extra_margin: float = 0.0010
    use_hpd: bool = False

    scores_lo_likely: list[float] = field(default_factory=list)
    scores_hi_likely: list[float] = field(default_factory=list)
    scores_lo_safe: list[float] = field(default_factory=list)
    scores_hi_safe: list[float] = field(default_factory=list)
    log_sigmas: list[float] = field(default_factory=list)
    last_n_eff: float = 0.0
    last_used_rwc: bool = False

    def _tail_quantiles(self, current_sigma: float) -> tuple[float, float, float, float]:
        if len(self.scores_lo_likely) < 20:
            return 0.0, 0.0, 0.0, 0.0

        cur_log_sig = math.log(max(MIN_SIGMA_FLOOR, float(current_sigma)))
        log_hist = np.asarray(self.log_sigmas[-self.window_m :], dtype=float)
        weights, used_rwc, n_eff = compute_rwc_weights(
            log_hist, cur_log_sig, decay=self.time_decay, min_n_eff=self.min_n_eff
        )
        self.last_used_rwc = used_rwc
        self.last_n_eff = n_eff

        # One-sided level 1 - alpha/2 per tail -> combined miscoverage alpha
        q_lvl_likely = 1.0 - (self.alpha_likely / 2.0)
        q_lvl_safe = 1.0 - (self.alpha_safe / 2.0)

        s_lo_l = np.asarray(self.scores_lo_likely[-self.window_m :], dtype=float)
        s_hi_l = np.asarray(self.scores_hi_likely[-self.window_m :], dtype=float)
        s_lo_s = np.asarray(self.scores_lo_safe[-self.window_m :], dtype=float)
        s_hi_s = np.asarray(self.scores_hi_safe[-self.window_m :], dtype=float)

        q_lo_l = float(np.clip(_weighted_quantile(s_lo_l, weights, q_lvl_likely), -1.5, 2.5))
        q_hi_l = float(np.clip(_weighted_quantile(s_hi_l, weights, q_lvl_likely), -1.5, 2.5))
        q_lo_s = float(np.clip(_weighted_quantile(s_lo_s, weights, q_lvl_safe), -1.5, 3.0))
        q_hi_s = float(np.clip(_weighted_quantile(s_hi_s, weights, q_lvl_safe), -1.5, 3.0))
        return q_lo_l, q_hi_l, q_lo_s, q_hi_s

    def apply(
        self,
        raw_quantiles: dict[str, float],
        sigma_hat: float = 0.008,
        is_macro_event: bool = False,
        horizon_days: int = 1,
        raw_cdf_101: list[float] | None = None,
    ) -> dict[str, float]:
        """Apply one-sided sigma-scaled CQR-r + bounded PID (+ optional HPD) to raw quantiles."""
        ordered_keys = tuple(k for k in EXTENDED_QUANTILE_NAMES if k in raw_quantiles) or QUANTILE_NAMES
        q = enforce_quantile_order(raw_quantiles, keys=ordered_keys)
        sig = max(MIN_SIGMA_FLOOR, float(sigma_hat))
        scale = (horizon_days ** 0.5) if horizon_days > 1 else 1.0

        med = q["p50"]
        base_likely_lo, base_likely_hi = q["p15"], q["p85"]
        base_safe_lo, base_safe_hi = q["p05"], q["p95"]

        if self.use_hpd:
            cdf_src = raw_cdf_101 if raw_cdf_101 is not None else quantiles_to_cdf_101(q)
            hpd_l_lo, hpd_l_hi, _ = hpd_interval_from_cdf(cdf_src, self.alpha_likely)
            hpd_s_lo, hpd_s_hi, _ = hpd_interval_from_cdf(cdf_src, self.alpha_safe)
            base_likely_lo, base_likely_hi = hpd_l_lo, hpd_l_hi
            base_safe_lo, base_safe_hi = hpd_s_lo, hpd_s_hi

        q_lo_l, q_hi_l, q_lo_s, q_hi_s = self._tail_quantiles(sig)
        pid_l = float(np.clip(self.pid_likely, -self.pid_bound, self.pid_bound))
        pid_s = float(np.clip(self.pid_safe, -self.pid_bound, self.pid_bound))

        likely_lo = base_likely_lo - (q_lo_l + pid_l) * sig * scale
        likely_hi = base_likely_hi + (q_hi_l + pid_l) * sig * scale
        safe_lo = base_safe_lo - (q_lo_s + pid_s) * sig * scale
        safe_hi = base_safe_hi + (q_hi_s + pid_s) * sig * scale

        if is_macro_event:
            extra = self.event_extra_margin * scale
            likely_lo = med - (med - likely_lo) * self.event_widen_multiplier - extra
            likely_hi = med + (likely_hi - med) * self.event_widen_multiplier + extra
            safe_lo = med - (med - safe_lo) * self.event_widen_multiplier - extra
            safe_hi = med + (safe_hi - med) * self.event_widen_multiplier + extra

        min_half_likely = 0.0015 * scale
        likely_lo = min(likely_lo, med - min_half_likely)
        likely_hi = max(likely_hi, med + min_half_likely)
        safe_lo = min(safe_lo, likely_lo - 0.0010 * scale)
        safe_hi = max(safe_hi, likely_hi + 0.0010 * scale)

        return enforce_quantile_order(
            {
                "p05": safe_lo,
                "p15": likely_lo,
                "p50": med,
                "p85": likely_hi,
                "p95": safe_hi,
            },
            keys=QUANTILE_NAMES,
        )

    def update(
        self,
        realized_return: float,
        base_quantiles: dict[str, float],
        calibrated_quantiles: dict[str, float],
        sigma_hat: float,
    ) -> dict[str, float]:
        """Record one-sided normalized conformity scores and update bounded PID state."""
        sig = max(MIN_SIGMA_FLOOR, float(sigma_hat))
        r = float(realized_return)

        s_lo_l = (float(base_quantiles["p15"]) - r) / sig
        s_hi_l = (r - float(base_quantiles["p85"])) / sig
        s_lo_s = (float(base_quantiles["p05"]) - r) / sig
        s_hi_s = (r - float(base_quantiles["p95"])) / sig

        self.scores_lo_likely.append(s_lo_l)
        self.scores_hi_likely.append(s_hi_l)
        self.scores_lo_safe.append(s_lo_s)
        self.scores_hi_safe.append(s_hi_s)
        self.log_sigmas.append(math.log(sig))

        # Keep trailing buffer bounded to window_m
        if len(self.log_sigmas) > self.window_m:
            self.scores_lo_likely = self.scores_lo_likely[-self.window_m :]
            self.scores_hi_likely = self.scores_hi_likely[-self.window_m :]
            self.scores_lo_safe = self.scores_lo_safe[-self.window_m :]
            self.scores_hi_safe = self.scores_hi_safe[-self.window_m :]
            self.log_sigmas = self.log_sigmas[-self.window_m :]

        miss_likely = (
            1.0
            if (r < calibrated_quantiles["p15"] or r > calibrated_quantiles["p85"])
            else 0.0
        )
        miss_safe = (
            1.0
            if (r < calibrated_quantiles["p05"] or r > calibrated_quantiles["p95"])
            else 0.0
        )

        self.pid_likely = float(
            np.clip(
                self.pid_likely + self.pid_ki * (miss_likely - self.alpha_likely),
                -self.pid_bound,
                self.pid_bound,
            )
        )
        self.pid_safe = float(
            np.clip(
                self.pid_safe + self.pid_ki * (miss_safe - self.alpha_safe),
                -self.pid_bound,
                self.pid_bound,
            )
        )

        return {
            "miss_likely": miss_likely,
            "miss_safe": miss_safe,
            "pid_likely": self.pid_likely,
            "pid_safe": self.pid_safe,
        }


@dataclass
class AdaptiveConformalCalibrator:
    """Legacy online ACI tracker preserved for backward compatibility and existing tests."""

    alpha_likely: float = 0.30
    alpha_safe: float = 0.10
    eta_likely: float = 0.0025
    eta_safe: float = 0.0035
    q_likely: float = 0.0
    q_safe: float = 0.0
    min_q: float = -0.015
    max_q: float = 0.040
    event_widen_multiplier: float = 1.15
    event_extra_margin: float = 0.0015

    def apply(
        self,
        raw_quantiles: dict[str, float],
        is_macro_event: bool = False,
        horizon_days: int = 1,
    ) -> dict[str, float]:
        """Calibrate raw quantiles into conformalized, nested, event-aware bands."""
        q = enforce_quantile_order(raw_quantiles, keys=QUANTILE_NAMES)
        scale = (horizon_days ** 0.5) if horizon_days > 1 else 1.0

        med = q["p50"]
        likely_lo = q["p15"] - self.q_likely * scale
        likely_hi = q["p85"] + self.q_likely * scale
        safe_lo = q["p05"] - self.q_safe * scale
        safe_hi = q["p95"] + self.q_safe * scale

        if is_macro_event:
            extra = self.event_extra_margin * scale
            likely_lo = med - (med - likely_lo) * self.event_widen_multiplier - extra
            likely_hi = med + (likely_hi - med) * self.event_widen_multiplier + extra
            safe_lo = med - (med - safe_lo) * self.event_widen_multiplier - extra
            safe_hi = med + (safe_hi - med) * self.event_widen_multiplier + extra

        min_half_likely = 0.0015 * scale
        likely_lo = min(likely_lo, med - min_half_likely)
        likely_hi = max(likely_hi, med + min_half_likely)

        safe_lo = min(safe_lo, likely_lo - 0.0010 * scale)
        safe_hi = max(safe_hi, likely_hi + 0.0010 * scale)

        return enforce_quantile_order(
            {
                "p05": safe_lo,
                "p15": likely_lo,
                "p50": med,
                "p85": likely_hi,
                "p95": safe_hi,
            },
            keys=QUANTILE_NAMES,
        )

    def update(self, realized_return: float, calibrated_quantiles: dict[str, float]) -> dict[str, float]:
        """Update conformal margins online from a realized return observation."""
        miss_likely = (
            1.0
            if (realized_return < calibrated_quantiles["p15"] or realized_return > calibrated_quantiles["p85"])
            else 0.0
        )
        miss_safe = (
            1.0
            if (realized_return < calibrated_quantiles["p05"] or realized_return > calibrated_quantiles["p95"])
            else 0.0
        )

        self.q_likely = float(
            max(self.min_q, min(self.max_q, self.q_likely + self.eta_likely * (miss_likely - self.alpha_likely)))
        )
        self.q_safe = float(
            max(self.min_q, min(self.max_q, self.q_safe + self.eta_safe * (miss_safe - self.alpha_safe)))
        )

        return {
            "miss_likely": miss_likely,
            "miss_safe": miss_safe,
            "q_likely": self.q_likely,
            "q_safe": self.q_safe,
        }


@dataclass
class BoundedAdditiveHpdCalibrator:
    """Online Hedge + Box-Constrained HPD + Independent Per-Band Deadband Guard.

    Maintains independent adjustments (adj_70, adj_90) clamped strictly in [-0.0025, +0.0025]
    with a ±1.5% coverage deadband around nominal targets (70% -> [68.5%, 71.5%],
    90% -> [88.5%, 91.5%]) so well-calibrated bands are never bloated.
    """

    alpha_likely: float = 0.30
    alpha_safe: float = 0.10
    alpha_core: float = 0.50
    window_m: int = 120
    ew_lambda: float = 0.985
    trim_bound: float = 0.0025
    deadband: float = 0.015
    step_gain: float = 0.0015
    use_additive_guard: bool = True
    use_hpd: bool = True
    event_widen_multiplier: float = 1.10
    event_extra_margin: float = 0.0010

    adj_70: float = 0.0
    adj_90: float = 0.0
    miss_70_hist: list[float] = field(default_factory=list)
    miss_90_hist: list[float] = field(default_factory=list)
    residuals_likely: list[float] = field(default_factory=list)
    residuals_safe: list[float] = field(default_factory=list)
    last_trim_likely: float = 0.0
    last_trim_safe: float = 0.0

    def _compute_bounded_trims(self) -> tuple[float, float]:
        if not self.use_additive_guard:
            return 0.0, 0.0
        trim_l = float(np.clip(self.adj_70, -self.trim_bound, self.trim_bound))
        trim_s = float(np.clip(self.adj_90, -self.trim_bound, self.trim_bound))
        return trim_l, trim_s

    def pre_guard_bounds(
        self,
        raw_quantiles: dict[str, float],
        raw_cdf_101: list[float] | None = None,
    ) -> dict[str, float]:
        """Compute HPD-adjusted (or equal-tailed) base bounds prior to additive deadband guard."""
        ordered_keys = tuple(k for k in EXTENDED_QUANTILE_NAMES if k in raw_quantiles) or QUANTILE_NAMES
        q = enforce_quantile_order(raw_quantiles, keys=ordered_keys)
        med = q["p50"]
        likely_lo, likely_hi = q["p15"], q["p85"]
        safe_lo, safe_hi = q["p05"], q["p95"]

        if self.use_hpd:
            cdf_src = raw_cdf_101 if raw_cdf_101 is not None else quantiles_to_cdf_101(q)
            likely_lo, likely_hi = box_constrained_hpd(cdf_src, self.alpha_likely)
            safe_lo, safe_hi = box_constrained_hpd(cdf_src, self.alpha_safe)

        return enforce_quantile_order(
            {
                "p05": safe_lo,
                "p15": likely_lo,
                "p50": med,
                "p85": likely_hi,
                "p95": safe_hi,
            },
            keys=QUANTILE_NAMES,
        )

    def compute_core_50_bounds(
        self,
        calibrated_5pt: dict[str, float],
        raw_cdf_101: list[float] | None = None,
    ) -> tuple[float, float]:
        """Compute 50% Core Target [core_low, core_high] bounded monotonically inside Likely Range."""
        cdf_src = raw_cdf_101 if raw_cdf_101 is not None else quantiles_to_cdf_101(calibrated_5pt)
        c_lo, c_hi = box_constrained_hpd(cdf_src, self.alpha_core)
        med = float(calibrated_5pt["p50"])
        l_lo = float(calibrated_5pt["p15"])
        l_hi = float(calibrated_5pt["p85"])
        core_lo = max(l_lo, min(med, c_lo))
        core_hi = min(l_hi, max(med, c_hi))
        if core_lo > med:
            core_lo = med
        if core_hi < med:
            core_hi = med
        return float(core_lo), float(core_hi)

    def apply(
        self,
        raw_quantiles: dict[str, float],
        is_macro_event: bool = False,
        surprise_shock: bool = False,
        horizon_days: int = 1,
        raw_cdf_101: list[float] | None = None,
    ) -> dict[str, float]:
        """Apply strict HPD + independent per-band deadband guard + macro/shock widening."""
        base = self.pre_guard_bounds(raw_quantiles, raw_cdf_101=raw_cdf_101)
        scale = (horizon_days ** 0.5) if horizon_days > 1 else 1.0
        trim_l, trim_s = self._compute_bounded_trims()
        self.last_trim_likely = trim_l
        self.last_trim_safe = trim_s

        med = base["p50"]
        likely_lo = base["p15"] - trim_l * scale
        likely_hi = base["p85"] + trim_l * scale
        safe_lo = base["p05"] - trim_s * scale
        safe_hi = base["p95"] + trim_s * scale

        if is_macro_event or surprise_shock:
            extra = self.event_extra_margin * scale
            likely_lo = med - (med - likely_lo) * self.event_widen_multiplier - extra
            likely_hi = med + (likely_hi - med) * self.event_widen_multiplier + extra
            safe_lo = med - (med - safe_lo) * self.event_widen_multiplier - extra
            safe_hi = med + (safe_hi - med) * self.event_widen_multiplier + extra

        min_half_likely = 0.0015 * scale
        likely_lo = min(likely_lo, med - min_half_likely)
        likely_hi = max(likely_hi, med + min_half_likely)
        safe_lo = min(safe_lo, likely_lo - 0.0010 * scale)
        safe_hi = max(safe_hi, likely_hi + 0.0010 * scale)

        return enforce_quantile_order(
            {
                "p05": safe_lo,
                "p15": likely_lo,
                "p50": med,
                "p85": likely_hi,
                "p95": safe_hi,
            },
            keys=QUANTILE_NAMES,
        )

    def _ew_coverage(self, miss_hist: list[float]) -> float | None:
        if len(miss_hist) < 15:
            return None
        arr = np.asarray(miss_hist[-self.window_m :], dtype=float)
        ages = np.arange(len(arr), 0, -1, dtype=float)
        w = self.ew_lambda ** ages
        miss_rate = float(np.sum(w * arr) / np.sum(w))
        return 1.0 - miss_rate

    def update(
        self,
        realized_return: float,
        pre_guard_quantiles: dict[str, float],
        calibrated_quantiles: dict[str, float] | None = None,
    ) -> dict[str, float]:
        """Update independent adj_70 / adj_90 with ±1.5% coverage deadband."""
        r = float(realized_return)
        q_eval = calibrated_quantiles or pre_guard_quantiles

        miss_70 = 1.0 if (r < q_eval["p15"] or r > q_eval["p85"]) else 0.0
        miss_90 = 1.0 if (r < q_eval["p05"] or r > q_eval["p95"]) else 0.0
        self.miss_70_hist.append(miss_70)
        self.miss_90_hist.append(miss_90)
        if len(self.miss_70_hist) > self.window_m:
            self.miss_70_hist = self.miss_70_hist[-self.window_m :]
            self.miss_90_hist = self.miss_90_hist[-self.window_m :]

        res_l = max(float(pre_guard_quantiles["p15"]) - r, r - float(pre_guard_quantiles["p85"]))
        res_s = max(float(pre_guard_quantiles["p05"]) - r, r - float(pre_guard_quantiles["p95"]))
        self.residuals_likely.append(res_l)
        self.residuals_safe.append(res_s)
        if len(self.residuals_likely) > self.window_m:
            self.residuals_likely = self.residuals_likely[-self.window_m :]
            self.residuals_safe = self.residuals_safe[-self.window_m :]

        cov_70 = self._ew_coverage(self.miss_70_hist)
        cov_90 = self._ew_coverage(self.miss_90_hist)
        target_70 = 1.0 - self.alpha_likely
        target_90 = 1.0 - self.alpha_safe

        if self.use_additive_guard:
            # Deadband ±1.5%: step is strictly 0 while trailing 120d EW coverage sits inside deadband
            if cov_70 is not None and abs(cov_70 - target_70) > self.deadband:
                self.adj_70 = float(
                    np.clip(
                        self.adj_70 + self.step_gain * (target_70 - cov_70),
                        -self.trim_bound,
                        self.trim_bound,
                    )
                )
            if cov_90 is not None and abs(cov_90 - target_90) > self.deadband:
                self.adj_90 = float(
                    np.clip(
                        self.adj_90 + self.step_gain * (target_90 - cov_90),
                        -self.trim_bound,
                        self.trim_bound,
                    )
                )

        trim_l, trim_s = self._compute_bounded_trims()
        return {
            "residual_likely": res_l,
            "residual_safe": res_s,
            "trim_likely": trim_l,
            "trim_safe": trim_s,
            "cov_70_ew": cov_70 if cov_70 is not None else target_70,
            "cov_90_ew": cov_90 if cov_90 is not None else target_90,
        }


def blend_quantiles(
    garch_q: dict[str, float],
    lgbm_q: dict[str, float],
    garch_weight: float = 0.50,
) -> dict[str, float]:
    """Blend GARCH-FHS and LightGBM quantile predictions smoothly."""
    w_g = float(max(0.0, min(1.0, garch_weight)))
    w_l = 1.0 - w_g
    blended = {
        k: w_g * float(garch_q[k]) + w_l * float(lgbm_q[k])
        for k in ("p05", "p15", "p50", "p85", "p95")
    }
    return enforce_quantile_order(blended, keys=QUANTILE_NAMES)


def blend_and_calibrate(
    garch_q: dict[str, float],
    lgbm_q: dict[str, float],
    calibrator: AdaptiveConformalCalibrator | CqrRwcCalibrator | BoundedAdditiveHpdCalibrator,
    is_macro_event: bool = False,
    surprise_shock: bool = False,
    horizon_days: int = 1,
    garch_weight: float = 0.50,
    sigma_hat: float = 0.008,
    lin_q: dict[str, float] | None = None,
    learner_weights: tuple[float, float, float] | None = None,
) -> tuple[dict[str, float], list[float]]:
    """Blend ensemble quantiles, apply conformal calibration, and emit 101-pt CDF."""
    if lin_q is not None and learner_weights is not None:
        w = np.asarray(learner_weights, dtype=float)
        w = w / float(np.sum(w))
        keys = tuple(
            k for k in EXTENDED_QUANTILE_NAMES
            if k in garch_q and k in lgbm_q and k in lin_q
        ) or QUANTILE_NAMES
        blended_ext = enforce_quantile_order(
            {
                k: float(w[0] * garch_q[k] + w[1] * lgbm_q[k] + w[2] * lin_q[k])
                for k in keys
            },
            keys=keys,
        )
        raw_cdf = quantiles_to_cdf_101(blended_ext)
        if isinstance(calibrator, BoundedAdditiveHpdCalibrator):
            calibrated = calibrator.apply(
                blended_ext,
                is_macro_event=is_macro_event,
                surprise_shock=surprise_shock,
                horizon_days=horizon_days,
                raw_cdf_101=raw_cdf,
            )
        elif isinstance(calibrator, CqrRwcCalibrator):
            calibrated = calibrator.apply(
                blended_ext,
                sigma_hat=sigma_hat,
                is_macro_event=is_macro_event,
                horizon_days=horizon_days,
                raw_cdf_101=raw_cdf,
            )
        else:
            calibrated = calibrator.apply(
                blended_ext,
                is_macro_event=is_macro_event,
                horizon_days=horizon_days,
            )
        # Preserve interior quantiles for 101-pt CDF shape while keeping calibrated 5-pt bands exact
        cdf_101 = _calibrate_cdf_101(raw_cdf, blended_ext, calibrated)
        return calibrated, cdf_101

    blended = blend_quantiles(garch_q, lgbm_q, garch_weight=garch_weight)
    if isinstance(calibrator, BoundedAdditiveHpdCalibrator):
        calibrated = calibrator.apply(
            blended,
            is_macro_event=is_macro_event,
            surprise_shock=surprise_shock,
            horizon_days=horizon_days,
        )
    elif isinstance(calibrator, CqrRwcCalibrator):
        calibrated = calibrator.apply(
            blended,
            sigma_hat=sigma_hat,
            is_macro_event=is_macro_event,
            horizon_days=horizon_days,
        )
    else:
        calibrated = calibrator.apply(
            blended,
            is_macro_event=is_macro_event,
            horizon_days=horizon_days,
        )
    cdf_101 = quantiles_to_cdf_101(calibrated)
    return calibrated, cdf_101


def _calibrate_cdf_101(
    raw_cdf: list[float],
    raw_q: dict[str, float],
    cal_q: dict[str, float],
) -> list[float]:
    """Smoothly remap raw 101-pt CDF endpoints/shoulders so its quantiles match calibrated bands."""
    if len(raw_cdf) != 101:
        return quantiles_to_cdf_101(cal_q)
    # Piece-wise linear warp across anchor knots [0.05, 0.15, 0.50, 0.85, 0.95]
    raw_pts = np.array([raw_q["p05"], raw_q["p15"], raw_q["p50"], raw_q["p85"], raw_q["p95"]], dtype=float)
    cal_pts = np.array([cal_q["p05"], cal_q["p15"], cal_q["p50"], cal_q["p85"], cal_q["p95"]], dtype=float)
    # Ensure strictly increasing source knots for clean interpolation
    for i in range(1, len(raw_pts)):
        if raw_pts[i] <= raw_pts[i - 1]:
            raw_pts[i] = raw_pts[i - 1] + 1e-6

    lo_slope = (cal_pts[1] - cal_pts[0]) / max(1e-6, raw_pts[1] - raw_pts[0])
    hi_slope = (cal_pts[4] - cal_pts[3]) / max(1e-6, raw_pts[4] - raw_pts[3])

    out: list[float] = []
    for val in raw_cdf:
        if val <= raw_pts[0]:
            mapped = cal_pts[0] + lo_slope * (val - raw_pts[0])
        elif val >= raw_pts[-1]:
            mapped = cal_pts[-1] + hi_slope * (val - raw_pts[-1])
        else:
            mapped = float(np.interp(val, raw_pts, cal_pts))
        out.append(round(float(mapped), 6))

    # Guarantee non-decreasing monotonicity
    for i in range(1, len(out)):
        if out[i] < out[i - 1]:
            out[i] = out[i - 1]
    return out
