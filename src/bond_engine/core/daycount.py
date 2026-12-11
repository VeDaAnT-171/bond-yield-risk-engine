"""Institutional day-count convention calculations and date-stepping helpers."""

from __future__ import annotations

import calendar
from datetime import date

from bond_engine.config import DayCountConvention


def is_end_of_month(d: date) -> bool:
    """Return ``True`` if ``d`` is the last calendar day of its month."""
    return d.day == calendar.monthrange(d.year, d.month)[1]


def add_months(anchor: date, months: int, preserve_eom: bool = False) -> date:
    """Shift a date by an integer number of months while clamping day-of-month.

    Parameters
    ----------
    anchor : datetime.date
        Reference anchor date (e.g., maturity date).
    months : int
        Signed month offset to add.
    preserve_eom : bool, optional
        When ``True`` and ``anchor`` falls on the last day of its month, the
        returned date is snapped to the last day of the target month.

    Returns
    -------
    datetime.date
        Shifted calendar date.
    """
    total_months = (anchor.year * 12 + (anchor.month - 1)) + months
    target_year, zero_based_month = divmod(total_months, 12)
    target_month = zero_based_month + 1
    last_day = calendar.monthrange(target_year, target_month)[1]
    target_day = (
        last_day if preserve_eom and is_end_of_month(anchor) else min(anchor.day, last_day)
    )
    return date(target_year, target_month, target_day)


def thirty_360_days(start_date: date, end_date: date) -> int:
    """Compute day count between two dates under 30/360 (Bond Basis).

    Follows ISDA 2006 Section 4.16(f) / 30/360 Bond Basis:
    - If ``d1 == 31``, set ``d1 = 30``.
    - If ``d2 == 31`` and ``d1 == 30``, set ``d2 = 30``.

    Parameters
    ----------
    start_date : datetime.date
        Start of accrual period.
    end_date : datetime.date
        End of accrual period.

    Returns
    -------
    int
        Number of 30/360 days between ``start_date`` and ``end_date``.
    """
    if end_date < start_date:
        raise ValueError(f"end_date ({end_date}) must be >= start_date ({start_date}).")

    d1 = start_date.day
    d2 = end_date.day
    if d1 == 31:
        d1 = 30
    if d2 == 31 and d1 == 30:
        d2 = 30

    return (
        360 * (end_date.year - start_date.year)
        + 30 * (end_date.month - start_date.month)
        + (d2 - d1)
    )


def _act_act_icma_fraction(
    start_date: date,
    end_date: date,
    frequency: int,
    ref_start: date | None = None,
    ref_end: date | None = None,
) -> float:
    """Compute ACT/ACT (ICMA) year fraction across one or more notional periods."""
    if frequency not in {1, 2, 4}:
        raise ValueError(
            f"ACT/ACT (ICMA) requires coupon frequency in {{1, 2, 4}}, got {frequency}."
        )

    if ref_start is not None and ref_end is not None:
        if ref_end <= ref_start:
            raise ValueError("ref_end must be strictly after ref_start for ACT/ACT (ICMA).")
        if start_date >= ref_start and end_date <= ref_end:
            period_days = (ref_end - ref_start).days
            return (end_date - start_date).days / (frequency * period_days)

    # Multi-period or unanchored ICMA calculation using regular notional periods
    months_step = 12 // frequency
    preserve_eom = is_end_of_month(start_date)
    total_periods = 0.0
    k = 0
    cur_ref_start = start_date
    while cur_ref_start < end_date:
        k += 1
        cur_ref_end = add_months(start_date, k * months_step, preserve_eom=preserve_eom)
        sub_start = max(start_date, cur_ref_start)
        sub_end = min(end_date, cur_ref_end)
        if sub_end > sub_start:
            denom = (cur_ref_end - cur_ref_start).days
            total_periods += (sub_end - sub_start).days / denom
        cur_ref_start = cur_ref_end
    return total_periods / frequency


def year_fraction(
    start_date: date,
    end_date: date,
    convention: DayCountConvention | str,
    *,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: int = 2,
) -> float:
    """Calculate the exact accrual year fraction between two dates.

    Parameters
    ----------
    start_date : datetime.date
        Accrual start date.
    end_date : datetime.date
        Accrual end date (must be on or after ``start_date``).
    convention : DayCountConvention | str
        Day-count convention: ``30/360``, ``ACT/ACT (ICMA)``, ``ACT/365``, or
        ``ACT/360``.
    ref_start : datetime.date | None, optional
        Reference coupon period start date (used by ``ACT/ACT (ICMA)``).
    ref_end : datetime.date | None, optional
        Reference coupon period end date (used by ``ACT/ACT (ICMA)``).
    frequency : int, optional
        Coupon payment frequency per year (default ``2``). For zero-coupon
        bonds (``frequency == 0``), ICMA defaults to semi-annual reference
        periods (``2``).

    Returns
    -------
    float
        Year fraction in years.
    """
    if end_date < start_date:
        raise ValueError(f"end_date ({end_date}) cannot precede start_date ({start_date}).")
    if end_date == start_date:
        return 0.0

    conv = DayCountConvention(convention)
    if conv == DayCountConvention.THIRTY_360:
        return thirty_360_days(start_date, end_date) / 360.0
    if conv == DayCountConvention.ACT_365:
        return (end_date - start_date).days / 365.0
    if conv == DayCountConvention.ACT_360:
        return (end_date - start_date).days / 360.0
    if conv == DayCountConvention.ACT_ACT_ICMA:
        eff_freq = 2 if frequency == 0 else frequency
        return _act_act_icma_fraction(
            start_date,
            end_date,
            frequency=eff_freq,
            ref_start=ref_start,
            ref_end=ref_end,
        )
    raise ValueError(f"Unsupported day-count convention: {convention!r}")
