"""Unit tests for deterministic Indian gold pricing and purity math."""

import math
import pytest

from engine.config.constants import GST_RATE, IMPORT_DUTY_RATE, PURITY_FACTORS, TROY_OUNCE_IN_GRAMS
from engine.pricing import calculate_base_10g_24k, calculate_landed_price, calculate_rate_table


def test_base_10g_24k_formula() -> None:
    xau_usd = 2700.0
    usd_inr = 85.0
    expected = (2700.0 / TROY_OUNCE_IN_GRAMS) * 10.0 * 85.0
    assert calculate_base_10g_24k(xau_usd, usd_inr) == pytest.approx(expected, rel=1e-9)


def test_landed_24k_with_and_without_gst_and_spread() -> None:
    xau_usd = 2650.0
    usd_inr = 84.5
    spread = 1200.0

    base_10g = (xau_usd / TROY_OUNCE_IN_GRAMS) * 10.0 * usd_inr
    expected_without_gst = base_10g * (1.0 + IMPORT_DUTY_RATE) + spread
    expected_with_gst = expected_without_gst * (1.0 + GST_RATE)

    got_without_gst = calculate_landed_price(
        xau_usd=xau_usd,
        usd_inr=usd_inr,
        purity="24K",
        unit="10g",
        with_gst=False,
        local_spread=spread,
    )
    got_with_gst = calculate_landed_price(
        xau_usd=xau_usd,
        usd_inr=usd_inr,
        purity="24K",
        unit="10g",
        with_gst=True,
        local_spread=spread,
    )

    assert got_without_gst == pytest.approx(expected_without_gst, rel=1e-9)
    assert got_with_gst == pytest.approx(expected_with_gst, rel=1e-9)
    assert got_with_gst == pytest.approx(got_without_gst * 1.03, rel=1e-9)


@pytest.mark.parametrize("purity", ["24K", "22K", "18K"])
@pytest.mark.parametrize("with_gst", [True, False])
def test_purity_and_unit_scaling(purity: str, with_gst: bool) -> None:
    p_24k_10g = calculate_landed_price(2600.0, 85.0, purity="24K", unit="10g", with_gst=with_gst)
    p_purity_10g = calculate_landed_price(2600.0, 85.0, purity=purity, unit="10g", with_gst=with_gst)
    p_purity_1g = calculate_landed_price(2600.0, 85.0, purity=purity, unit="1g", with_gst=with_gst)

    assert p_purity_10g == pytest.approx(p_24k_10g * PURITY_FACTORS[purity], rel=1e-9)
    assert p_purity_1g == pytest.approx(p_purity_10g / 10.0, rel=1e-9)


def test_calculate_rate_table_structure() -> None:
    table = calculate_rate_table(xau_usd=2700.0, usd_inr=86.0, local_spread=500.0)
    assert set(table.keys()) == {"with_gst", "without_gst"}
    for gst_key in ("with_gst", "without_gst"):
        assert set(table[gst_key].keys()) == {"24K", "22K", "18K"}
        for purity in ("24K", "22K", "18K"):
            assert set(table[gst_key][purity].keys()) == {"10g", "1g"}
            assert table[gst_key][purity]["10g"] > table[gst_key][purity]["1g"] > 0

    assert table["with_gst"]["24K"]["10g"] > table["without_gst"]["24K"]["10g"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"xau_usd": 0.0, "usd_inr": 85.0},
        {"xau_usd": -100.0, "usd_inr": 85.0},
        {"xau_usd": math.nan, "usd_inr": 85.0},
        {"xau_usd": 2600.0, "usd_inr": 0.0},
        {"xau_usd": 2600.0, "usd_inr": 85.0, "purity": "14K"},
        {"xau_usd": 2600.0, "usd_inr": 85.0, "unit": "5g"},
        {"xau_usd": 2600.0, "usd_inr": 85.0, "local_spread": math.inf},
        {"xau_usd": 2600.0, "usd_inr": 85.0, "import_duty_rate": -0.01},
        {"xau_usd": 2600.0, "usd_inr": 85.0, "gst_rate": -0.03},
    ],
)
def test_invalid_inputs_raise_value_error(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        calculate_landed_price(**kwargs)
