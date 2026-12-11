"""Unit tests for duration, convexity, DV01, Taylor error, and callable effective risk."""

from datetime import date

import numpy as np
import pytest

from bond_engine.config import BOND_PRESETS, DayCountConvention
from bond_engine.core.bond import Bond
from bond_engine.pricing.callable import analyze_callable_bond, solve_oas
from bond_engine.pricing.risk import compute_risk_metrics, generate_shock_profile


@pytest.mark.parametrize("maturity_years", [3, 5, 10, 20])
def test_zero_coupon_macaulay_duration_invariant(maturity_years: int) -> None:
    """For a zero-coupon bond of maturity T, Macaulay Duration == T within 1e-9."""
    settle = date(2026, 12, 11)
    mat = date(2026 + maturity_years, 12, 11)
    zcb = Bond(
        face_value=100.0,
        coupon_rate=0.0,
        settlement_date=settle,
        maturity_date=mat,
        frequency=0,
        day_count=DayCountConvention.THIRTY_360,
    )
    metrics = compute_risk_metrics(zcb, ytm=0.0705)
    assert metrics.macaulay_duration == pytest.approx(float(maturity_years), abs=1e-9)
    assert metrics.modified_duration == pytest.approx(
        maturity_years / (1.0 + 0.0705 / 2.0), abs=1e-9
    )


@pytest.mark.parametrize(
    "preset_name",
    [
        "7.18% GOI 2033",
        "7.30% GOI 2053",
        "5Y Zero-Coupon STRIPS",
        "4.25% UST 2Y",
        "4.375% UST 10Y",
        "4.625% UST 30Y",
    ],
)
def test_analytical_vs_numerical_duration_and_convexity(preset_name: str) -> None:
    """Analytical Modified Duration, Convexity & DV01 match central differences."""
    bond = Bond.from_preset(preset_name)
    ytm = BOND_PRESETS[preset_name].default_ytm
    metrics = compute_risk_metrics(bond, ytm)

    assert metrics.modified_duration == pytest.approx(
        metrics.modified_duration_numerical, rel=1e-5, abs=1e-5
    )
    assert metrics.convexity == pytest.approx(
        metrics.convexity_numerical, rel=1e-5, abs=1e-5
    )
    assert metrics.dv01_analytical == pytest.approx(metrics.dv01_numerical, abs=1e-6)

    # Verify PV weight table sums
    assert metrics.cashflow_table["pv_weight"].sum() == pytest.approx(1.0, abs=1e-12)
    assert metrics.cashflow_table["duration_contribution"].sum() == pytest.approx(
        metrics.macaulay_duration, abs=1e-12
    )


def test_taylor_shock_profile_convexity_gain() -> None:
    """Duration + Convexity quadratic approximation beats Duration-Only across +/- 300 bps."""
    bond = Bond.from_preset("7.30% GOI 2053")
    df = generate_shock_profile(bond, ytm=0.0732, min_bps=-300, max_bps=300, step_bps=50)

    zero_row = df[df["shock_bps"] == 0].iloc[0]
    assert zero_row["duration_only_error"] == pytest.approx(0.0, abs=1e-12)
    assert zero_row["duration_convexity_error"] == pytest.approx(0.0, abs=1e-12)

    non_zero = df[df["shock_bps"] != 0]
    assert np.all(non_zero["convexity_gain"] > 0.0)
    assert np.all(
        np.abs(non_zero["duration_convexity_error"]) < np.abs(non_zero["duration_only_error"])
    )


def test_callable_bond_price_ceiling_and_negative_convexity() -> None:
    """Callable bond <= option-free price and exhibits negative convexity when deep ITM."""
    callable_bond = Bond.from_preset("8.25% Corporate Callable 2032")

    # High yield (out-of-the-money call) and low yield (in-the-money call)
    for y_val in [0.045, 0.065, 0.0825, 0.105]:
        res = analyze_callable_bond(callable_bond, yield_rate=y_val, volatility=0.15)
        assert res.callable_dirty_price <= res.option_free_dirty_price + 1e-12
        assert res.embedded_option_value >= 0.0

    # Deep in-the-money call (yield well below 8.25% coupon) exhibits negative convexity
    itm_res = analyze_callable_bond(callable_bond, yield_rate=0.050, volatility=0.15)
    assert itm_res.effective_convexity < 0.0
    assert itm_res.effective_duration < itm_res.option_free_effective_duration

    # Option-free bond tree effective duration matches analytical modified duration
    bullet = Bond.from_preset("7.18% GOI 2033")
    free_res = analyze_callable_bond(bullet, yield_rate=0.0712, volatility=0.15, bump_bps=10.0)
    analytical = compute_risk_metrics(bullet, 0.0712)
    assert free_res.effective_duration == pytest.approx(analytical.modified_duration, abs=1e-3)
    assert free_res.embedded_option_value == pytest.approx(0.0, abs=1e-12)

    # OAS round-trip check
    target_px = itm_res.callable_clean_price
    solved_spread = solve_oas(callable_bond, target_px, base_yield=0.045, volatility=0.15)
    assert solved_spread == pytest.approx(0.005, abs=1e-5)
