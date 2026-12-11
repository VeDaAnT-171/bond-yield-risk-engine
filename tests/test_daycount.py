"""Unit tests for day-count conventions and backward coupon schedule generation."""

from datetime import date

import numpy as np
import pytest

from bond_engine.config import DayCountConvention
from bond_engine.core.bond import Bond
from bond_engine.core.daycount import thirty_360_days, year_fraction
from bond_engine.core.schedule import accrued_interest, generate_cashflow_schedule


def test_thirty_360_bond_basis_rules() -> None:
    """Verify ISDA 30/360 Bond Basis clamping and exact regular period fractions."""
    # Exact 6-month semi-annual period
    assert thirty_360_days(date(2026, 2, 14), date(2026, 8, 14)) == 180
    assert year_fraction(date(2026, 2, 14), date(2026, 8, 14), DayCountConvention.THIRTY_360) == 0.5

    # d1 == 31 -> 30 and d2 == 31 -> 30
    assert thirty_360_days(date(2026, 1, 31), date(2026, 7, 31)) == 180
    assert thirty_360_days(date(2026, 1, 31), date(2026, 3, 31)) == 60

    # d1 == 30 and d2 == 31 -> d2 clamped to 30 (30 days)
    assert thirty_360_days(date(2026, 6, 30), date(2026, 7, 31)) == 30

    # d1 == 29 (< 30) and d2 == 31 -> d2 remains 31 (32 days)
    assert thirty_360_days(date(2026, 6, 29), date(2026, 7, 31)) == 32

    # Full year
    assert year_fraction(date(2026, 8, 14), date(2027, 8, 14), DayCountConvention.THIRTY_360) == 1.0


def test_act_act_icma_exact_periods() -> None:
    """Verify ACT/ACT (ICMA) yields exact 1/m for full periods regardless of calendar days."""
    # 181-day semi-annual period vs 184-day semi-annual period both equal exactly 0.5
    p1 = year_fraction(
        date(2026, 2, 15),
        date(2026, 8, 15),
        DayCountConvention.ACT_ACT_ICMA,
        ref_start=date(2026, 2, 15),
        ref_end=date(2026, 8, 15),
        frequency=2,
    )
    p2 = year_fraction(
        date(2026, 8, 15),
        date(2027, 2, 15),
        DayCountConvention.ACT_ACT_ICMA,
        ref_start=date(2026, 8, 15),
        ref_end=date(2027, 2, 15),
        frequency=2,
    )
    assert p1 == pytest.approx(0.5, abs=1e-12)
    assert p2 == pytest.approx(0.5, abs=1e-12)

    # Sub-period accrual inside a 183-day semi-annual period
    sub = year_fraction(
        date(2026, 6, 15),
        date(2026, 9, 15),
        DayCountConvention.ACT_ACT_ICMA,
        ref_start=date(2026, 6, 15),
        ref_end=date(2026, 12, 15),
        frequency=2,
    )
    assert sub == pytest.approx(92.0 / (2.0 * 183.0), abs=1e-12)

    # Multi-period leap year check: 2024-01-15 to 2025-01-15 == 1.0
    leap_yr = year_fraction(
        date(2024, 1, 15),
        date(2025, 1, 15),
        DayCountConvention.ACT_ACT_ICMA,
        frequency=2,
    )
    assert leap_yr == pytest.approx(1.0, abs=1e-12)


def test_act_365_and_act_360() -> None:
    """Verify ACT/365 and ACT/360 day-count fractions including leap year."""
    start = date(2024, 1, 1)
    end = date(2025, 1, 1)  # 366 actual days (2024 is leap year)
    assert year_fraction(start, end, DayCountConvention.ACT_365) == pytest.approx(366.0 / 365.0)
    assert year_fraction(start, end, DayCountConvention.ACT_360) == pytest.approx(366.0 / 360.0)
    assert year_fraction(start, start, DayCountConvention.ACT_365) == 0.0


def test_daycount_validation_errors() -> None:
    """Ensure end_date < start_date raises clear ValueError."""
    with pytest.raises(ValueError, match="cannot precede"):
        year_fraction(date(2026, 5, 1), date(2026, 4, 1), DayCountConvention.ACT_365)


def test_schedule_and_accrued_interest() -> None:
    """Verify backward schedule generation, zero AI on coupon date, and positive mid-period AI."""
    bond_on_cpn = Bond(
        face_value=100.0,
        coupon_rate=0.08,
        settlement_date=date(2026, 8, 14),
        maturity_date=date(2028, 8, 14),
        frequency=2,
        day_count=DayCountConvention.THIRTY_360,
    )
    sched = generate_cashflow_schedule(bond_on_cpn)
    assert len(sched.payment_dates) == 4
    assert sched.accrued_interest == pytest.approx(0.0, abs=1e-12)
    assert np.allclose(sched.times, [0.5, 1.0, 1.5, 2.0], atol=1e-12)
    assert np.allclose(sched.cash_flows, [4.0, 4.0, 4.0, 104.0], atol=1e-12)

    # Halfway between coupon dates (90 days of 180-day 30/360 period)
    bond_mid = bond_on_cpn.with_updates(settlement_date=date(2026, 11, 14))
    assert accrued_interest(bond_mid) == pytest.approx(2.0, abs=1e-12)

    # Zero-coupon bond has zero AI and single principal cash flow
    zcb = Bond.from_preset("5Y Zero-Coupon STRIPS")
    z_sched = generate_cashflow_schedule(zcb)
    assert z_sched.accrued_interest == 0.0
    assert len(z_sched.cash_flows) == 1
    assert z_sched.times[0] == pytest.approx(5.0, abs=1e-12)
