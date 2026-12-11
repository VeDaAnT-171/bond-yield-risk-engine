"""Unit tests for yield-curve bootstrapping, forward rates, Z-spread, and KRDs."""

from datetime import date

import numpy as np
import pytest

from bond_engine.config import (
    DEFAULT_KRD_TENORS,
    DayCountConvention,
    MarketCurvePreset,
)
from bond_engine.core.bond import Bond
from bond_engine.pricing.curve import YieldCurve, compute_tent_weights


@pytest.mark.parametrize(
    "preset",
    [MarketCurvePreset.INDIA_GSEC, MarketCurvePreset.US_TREASURY],
)
@pytest.mark.parametrize("interp", ["linear", "cubic"])
def test_bootstrapped_curve_reprices_par_bonds_to_100(
    preset: MarketCurvePreset,
    interp: str,
) -> None:
    """Every par bond at input tenors must reprice to exact par (100.0) on bootstrapped spots."""
    curve = YieldCurve.from_preset(preset, interpolation=interp)  # type: ignore[arg-type]
    settle = date(2026, 12, 11)

    for tenor_yrs, par_y in zip(curve.tenors, curve.par_yields, strict=True):
        mat = (
            date(2027, 6, 11)
            if tenor_yrs == 0.5
            else date(2026 + int(tenor_yrs), 12, 11)
        )
        par_bond = Bond(
            face_value=100.0,
            coupon_rate=float(par_y),
            settlement_date=settle,
            maturity_date=mat,
            frequency=2,
            day_count=DayCountConvention.THIRTY_360,
        )
        px = curve.dirty_price(par_bond)
        assert px == pytest.approx(100.0, abs=1e-9)

    df_curve = curve.to_dataframe()
    assert np.all(np.diff(df_curve["discount_factor"]) < 0.0)
    # Upward-sloping par curve implies zero > par and forward > zero inside curve domain
    assert df_curve["zero_rate"].iloc[-1] > df_curve["par_yield"].iloc[-1]
    assert df_curve["forward_6m"].iloc[-2] > df_curve["zero_rate"].iloc[-2]
    assert curve.forward_rate(20.0, 30.0) > curve.zero_rate(20.0)


def test_z_spread_round_trip() -> None:
    """Z-spread solver recovers exact constant spread over the bootstrapped spot curve."""
    curve = YieldCurve.from_preset(MarketCurvePreset.INDIA_GSEC)
    bond = Bond.from_preset("7.18% GOI 2033")
    true_spread = 0.0085  # +85 bps
    clean_px = curve.clean_price(bond, z_spread=true_spread)
    solved_spread = curve.solve_z_spread(bond, clean_px, price_type="clean")
    assert solved_spread == pytest.approx(true_spread, abs=1e-9)


def test_tent_weights_partition_of_unity() -> None:
    """Triangular tent functions must sum to 1.0 identically across all cash-flow times."""
    times = np.linspace(0.25, 35.0, 70)
    weights = compute_tent_weights(times, np.asarray(DEFAULT_KRD_TENORS))
    assert np.allclose(weights.sum(axis=0), 1.0, atol=1e-12)


@pytest.mark.parametrize(
    "preset_name,curve_preset",
    [
        ("7.18% GOI 2033", MarketCurvePreset.INDIA_GSEC),
        ("7.30% GOI 2053", MarketCurvePreset.INDIA_GSEC),
        ("5Y Zero-Coupon STRIPS", MarketCurvePreset.INDIA_GSEC),
        ("4.25% UST 2Y", MarketCurvePreset.US_TREASURY),
        ("4.375% UST 10Y", MarketCurvePreset.US_TREASURY),
        ("4.625% UST 30Y", MarketCurvePreset.US_TREASURY),
    ],
)
def test_sum_of_krds_equals_effective_duration_invariant(
    preset_name: str,
    curve_preset: MarketCurvePreset,
) -> None:
    """Sum of Key Rate Durations must match parallel-shift Effective Duration within 1e-3."""
    curve = YieldCurve.from_preset(curve_preset)
    bond = Bond.from_preset(preset_name)
    report = curve.key_rate_durations(bond)
    assert report.sum_krds == pytest.approx(report.effective_duration_parallel, abs=1e-3)


def test_curve_twist_scenario_repricing() -> None:
    """Verify non-parallel twist repricing moves long bonds oppositely under bear steepener."""
    curve = YieldCurve.from_preset(MarketCurvePreset.US_TREASURY)
    ust_30y = Bond.from_preset("4.625% UST 30Y")
    res = curve.scenario_reprice(
        ust_30y,
        {1.0: -50.0, 5.0: 0.0, 10.0: 25.0, 30.0: 75.0},
    )
    assert res["pnl"] < 0.0
    assert res["shocked_dirty_price"] < res["base_dirty_price"]
