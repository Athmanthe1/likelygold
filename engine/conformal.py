"""Adaptive Conformal Calibration controller with macro-event widening."""

from __future__ import annotations

from dataclasses import dataclass

from engine.model_lgbm import enforce_quantile_order, quantiles_to_cdf_101


@dataclass
class AdaptiveConformalCalibrator:
    """Online Adaptive Conformal Inference (ACI) tracker for 70% and 90% bands.

    Updates additive margin `q_t` after each realized outcome:
        q_{t+1} = clip(q_t + eta * (err_t - alpha), min_q, max_q)
    where `err_t = 1` if actual return fell outside the predicted band, else `0`.
    """

    alpha_likely: float = 0.30  # 70% target coverage
    alpha_safe: float = 0.10    # 90% target coverage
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
        q = enforce_quantile_order(raw_quantiles)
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

        # Prevent band inversion (e.g. if q_t is negative on calm streaks)
        min_half_likely = 0.0015 * scale
        likely_lo = min(likely_lo, med - min_half_likely)
        likely_hi = max(likely_hi, med + min_half_likely)

        # Guarantee strict nesting: safe_lo <= likely_lo <= med <= likely_hi <= safe_hi
        safe_lo = min(safe_lo, likely_lo - 0.0010 * scale)
        safe_hi = max(safe_hi, likely_hi + 0.0010 * scale)

        return enforce_quantile_order(
            {
                "p05": safe_lo,
                "p15": likely_lo,
                "p50": med,
                "p85": likely_hi,
                "p95": safe_hi,
            }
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
    return enforce_quantile_order(blended)


def blend_and_calibrate(
    garch_q: dict[str, float],
    lgbm_q: dict[str, float],
    calibrator: AdaptiveConformalCalibrator,
    is_macro_event: bool = False,
    horizon_days: int = 1,
    garch_weight: float = 0.50,
) -> tuple[dict[str, float], list[float]]:
    """Blend GARCH + LightGBM quantiles, apply conformal calibration, and emit 101-pt CDF."""
    blended = blend_quantiles(garch_q, lgbm_q, garch_weight=garch_weight)
    calibrated = calibrator.apply(
        blended,
        is_macro_event=is_macro_event,
        horizon_days=horizon_days,
    )
    cdf_101 = quantiles_to_cdf_101(calibrated)
    return calibrated, cdf_101
