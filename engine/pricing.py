"""Deterministic landed-cost Indian gold pricing and purity conversions."""

from __future__ import annotations

import math

from engine.config.constants import (
    DEFAULT_LOCAL_SPREAD_INR_PER_10G,
    GRAMS_PER_UNIT,
    GST_RATE,
    IMPORT_DUTY_RATE,
    PURITY_FACTORS,
    TROY_OUNCE_IN_GRAMS,
)


def _validate_positive(value: float, name: str) -> float:
    """Validate that a numeric input is finite and strictly positive."""
    num = float(value)
    if not math.isfinite(num) or num <= 0:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    return num


def calculate_base_10g_24k(xau_usd: float, usd_inr: float) -> float:
    """Compute raw international 24K 10g gold parity in INR before duty and taxes."""
    spot = _validate_positive(xau_usd, "xau_usd")
    fx = _validate_positive(usd_inr, "usd_inr")
    return (spot / TROY_OUNCE_IN_GRAMS) * 10.0 * fx


def calculate_landed_price(
    xau_usd: float,
    usd_inr: float,
    purity: str = "24K",
    unit: str = "10g",
    with_gst: bool = True,
    local_spread: float = DEFAULT_LOCAL_SPREAD_INR_PER_10G,
    import_duty_rate: float = IMPORT_DUTY_RATE,
    gst_rate: float = GST_RATE,
) -> float:
    """Convert (XAU/USD, USD/INR, local_spread) into Indian INR gold price.

    Args:
        xau_usd: Spot gold price in USD per troy ounce.
        usd_inr: USD to INR exchange rate.
        purity: One of '24K', '22K', '18K'.
        unit: One of '10g', '1g'.
        with_gst: Whether to apply 3% GST.
        local_spread: Domestic bullion premium/discount in INR per 10g 24K before GST.
        import_duty_rate: Customs duty + AIDC fraction (default 0.15).
        gst_rate: GST fraction (default 0.03).

    Returns:
        Calculated price in INR.
    """
    purity_key = purity.upper()
    if purity_key not in PURITY_FACTORS:
        raise ValueError(
            f"Unsupported purity {purity!r}; expected one of {tuple(PURITY_FACTORS)}"
        )

    unit_key = unit.lower()
    if unit_key not in GRAMS_PER_UNIT:
        raise ValueError(
            f"Unsupported unit {unit!r}; expected one of {tuple(GRAMS_PER_UNIT)}"
        )

    spread = float(local_spread)
    if not math.isfinite(spread):
        raise ValueError(f"local_spread must be finite, got {local_spread!r}")

    duty = float(import_duty_rate)
    if not math.isfinite(duty) or duty < 0:
        raise ValueError(f"import_duty_rate must be non-negative, got {import_duty_rate!r}")

    gst = float(gst_rate)
    if not math.isfinite(gst) or gst < 0:
        raise ValueError(f"gst_rate must be non-negative, got {gst_rate!r}")

    base_10g = calculate_base_10g_24k(xau_usd, usd_inr)
    pre_gst_10g_24k = base_10g * (1.0 + duty) + spread

    purity_scaled_10g = pre_gst_10g_24k * PURITY_FACTORS[purity_key]
    unit_scaled = purity_scaled_10g * (GRAMS_PER_UNIT[unit_key] / 10.0)

    if with_gst:
        return unit_scaled * (1.0 + gst)
    return unit_scaled


def calculate_rate_table(
    xau_usd: float,
    usd_inr: float,
    local_spread: float = DEFAULT_LOCAL_SPREAD_INR_PER_10G,
    decimals: int = 2,
) -> dict[str, dict[str, dict[str, float]]]:
    """Return full rate table for 24K/22K/18K across 10g/1g and GST toggles."""
    table: dict[str, dict[str, dict[str, float]]] = {}
    for gst_label, with_gst in (("with_gst", True), ("without_gst", False)):
        table[gst_label] = {}
        for purity in PURITY_FACTORS:
            table[gst_label][purity] = {}
            for unit in GRAMS_PER_UNIT:
                price = calculate_landed_price(
                    xau_usd=xau_usd,
                    usd_inr=usd_inr,
                    purity=purity,
                    unit=unit,
                    with_gst=with_gst,
                    local_spread=local_spread,
                )
                table[gst_label][purity][unit] = round(price, decimals)
    return table
