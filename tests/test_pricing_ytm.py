"""Unit tests for analytical bond pricing and custom Newton-Raphson / Brent YTM solver."""

from datetime import date

import pytest

from bond_engine.config import BOND_PRESETS, DayCountConvention
from bond_engine.core.bond import Bond
from bond_engine.pricing.ytm import BondPricer, clean_price, dirty_price, solve_ytm


@pytest.mark.parametrize(
    "convention,frequency,face_value,coupon",
    [
        (DayCountConvention.THIRTY_360, 2, 100.0, 0.0718),
        (DayCountConvention.THIRTY_360, 1, 1000.0, 0.0650),
        (DayCountConvention.ACT_ACT_ICMA, 2, 100.0, 0.04375),
        (DayCountConvention.ACT_ACT_ICMA, 4, 1000.0, 0.0520),
    ],
)
def test_par_bond_ytm_equals_coupon_invariant(
    convention: DayCountConvention,
    frequency: int,
    face_value: float,
    coupon: float,
) -> None:
    """When clean_price == face_value on a coupon date, solved YTM == coupon_rate."""
    bond = Bond(
        face_value=face_value,
        coupon_rate=coupon,
        settlement_date=date(2026, 12, 15),
        maturity_date=date(2036, 12, 15),
        frequency=frequency,
        day_count=convention,
    )
    res = solve_ytm(bond, face_value, price_type="clean")
    assert res.accrued_interest == pytest.approx(0.0, abs=1e-12)
    assert res.ytm == pytest.approx(coupon, abs=1e-9)
    assert res.dirty_price == pytest.approx(face_value, abs=1e-9)


@pytest.mark.parametrize(
    "preset_name",
    [
        "7.18% GOI 2033",
        "7.10% GOI 2034",
        "7.30% GOI 2053",
        "5Y Zero-Coupon STRIPS",
        "4.25% UST 2Y",
        "4.375% UST 10Y",
        "4.625% UST 30Y",
    ],
)
@pytest.mark.parametrize("price_multiplier", [0.82, 1.00, 1.18])
def test_price_ytm_price_round_trip_invariant(
    preset_name: str,
    price_multiplier: float,
) -> None:
    """Round-trip Price -> solve_ytm -> Price must match within 1e-10 across regimes."""
    bond = Bond.from_preset(preset_name)
    target_clean = bond.face_value * price_multiplier
    solved = solve_ytm(bond, target_clean, price_type="clean")
    repriced_clean = clean_price(bond, solved.ytm)
    repriced_dirty = dirty_price(bond, solved.ytm)

    assert repriced_clean == pytest.approx(target_clean, abs=1e-10)
    assert repriced_dirty == pytest.approx(target_clean + solved.accrued_interest, abs=1e-10)
    assert len(solved.convergence_trace) >= 1


def test_newton_raphson_convergence_and_brent_fallback() -> None:
    """Verify Newton convergence trace and Brent fallback for negative-yield quotes."""
    pricer = BondPricer(Bond.from_preset("7.18% GOI 2033"))

    # Off-par bond should converge quickly via analytical Newton-Raphson
    res = pricer.solve_ytm(94.50, price_type="clean")
    assert res.solver_method == "newton_raphson"
    assert 1 <= res.iterations <= 10
    assert abs(res.convergence_trace[-1][2]) < 1e-10

    # Extreme premium quote above undiscounted coupons -> negative yield
    zcb = Bond.from_preset("5Y Zero-Coupon STRIPS")
    neg_yield_res = solve_ytm(zcb, 105.0, price_type="clean")
    assert neg_yield_res.ytm < 0.0
    assert clean_price(zcb, neg_yield_res.ytm) == pytest.approx(105.0, abs=1e-10)

    # Current yield sanity check for coupon bond
    preset_bond = Bond.from_preset("4.375% UST 10Y")
    p_res = BondPricer(preset_bond).price(BOND_PRESETS["4.375% UST 10Y"].default_ytm)
    assert p_res.current_yield == pytest.approx(
        preset_bond.annual_coupon / p_res.clean_price, abs=1e-12
    )
