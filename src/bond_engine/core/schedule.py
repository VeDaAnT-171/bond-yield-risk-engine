"""Exact backward coupon scheduling, fractional periods, and accrued interest."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from bond_engine.config import DayCountConvention
from bond_engine.core.bond import Bond
from bond_engine.core.daycount import add_months, is_end_of_month, year_fraction


@dataclass(frozen=True)
class CashFlowSchedule:
    """Structured schedule of future bond cash flows from settlement to maturity.

    Attributes
    ----------
    payment_dates : tuple[datetime.date, ...]
        Chronological future cash-flow dates strictly after ``settlement_date``.
    times : numpy.ndarray
        Exact fractional times (in years) from ``settlement_date`` to each payment.
    cash_flows : numpy.ndarray
        Undiscounted cash-flow amounts (coupon + principal at maturity).
    accrued_interest : float
        Interest accrued from ``prev_coupon_date`` to ``settlement_date``.
    prev_coupon_date : datetime.date
        Most recent coupon date on or before ``settlement_date`` (or
        ``settlement_date`` for zero-coupon bonds).
    next_coupon_date : datetime.date
        First future payment date strictly after ``settlement_date``.
    """

    payment_dates: tuple[date, ...]
    times: np.ndarray
    cash_flows: np.ndarray
    accrued_interest: float
    prev_coupon_date: date
    next_coupon_date: date

    def to_dataframe(self) -> pd.DataFrame:
        """Convert cash-flow dates, times, and amounts into a DataFrame."""
        return pd.DataFrame(
            {
                "payment_date": list(self.payment_dates),
                "time_years": self.times,
                "cash_flow": self.cash_flows,
            }
        )


def generate_cashflow_schedule(bond: Bond) -> CashFlowSchedule:
    """Generate the exact backward-stepped cash-flow schedule for a bond.

    Parameters
    ----------
    bond : Bond
        Bond specification with settlement date, maturity date, frequency, and
        day-count convention.

    Returns
    -------
    CashFlowSchedule
        Future payment dates, year fractions ``t_i``, cash flows ``CF_i``,
        accrued interest, and bounding coupon dates.
    """
    if bond.frequency == 0:
        if bond.day_count == DayCountConvention.ACT_ACT_ICMA:
            # Backward-aligned notional semi-annual periods from maturity
            t_mat = _icma_zero_coupon_time(bond.settlement_date, bond.maturity_date)
        else:
            t_mat = year_fraction(
                bond.settlement_date,
                bond.maturity_date,
                bond.day_count,
                frequency=bond.compounding_frequency,
            )
        return CashFlowSchedule(
            payment_dates=(bond.maturity_date,),
            times=np.array([t_mat], dtype=np.float64),
            cash_flows=np.array([bond.face_value], dtype=np.float64),
            accrued_interest=0.0,
            prev_coupon_date=bond.settlement_date,
            next_coupon_date=bond.maturity_date,
        )

    months_step = 12 // bond.frequency
    preserve_eom = is_end_of_month(bond.maturity_date)

    backward_dates: list[date] = []
    step_idx = 0
    while True:
        candidate = add_months(
            bond.maturity_date,
            -step_idx * months_step,
            preserve_eom=preserve_eom,
        )
        if candidate <= bond.settlement_date:
            prev_coupon_date = candidate
            break
        backward_dates.append(candidate)
        step_idx += 1

    future_dates = tuple(reversed(backward_dates))
    next_coupon_date = future_dates[0]

    coupon_amount = bond.face_value * bond.coupon_rate / bond.frequency
    n_flows = len(future_dates)
    cash_flows = np.full(n_flows, coupon_amount, dtype=np.float64)
    cash_flows[-1] += bond.face_value

    if bond.day_count == DayCountConvention.ACT_ACT_ICMA:
        period_days = (next_coupon_date - prev_coupon_date).days
        remaining_days = (next_coupon_date - bond.settlement_date).days
        first_period_frac = remaining_days / period_days
        indices = np.arange(n_flows, dtype=np.float64)
        times = (first_period_frac + indices) / float(bond.frequency)
    else:
        times = np.array(
            [
                year_fraction(
                    bond.settlement_date,
                    pay_date,
                    bond.day_count,
                    frequency=bond.frequency,
                )
                for pay_date in future_dates
            ],
            dtype=np.float64,
        )

    accrual_start = (
        max(prev_coupon_date, bond.issue_date)
        if bond.issue_date is not None
        else prev_coupon_date
    )
    if bond.settlement_date <= accrual_start:
        ai = 0.0
    else:
        accrual_yf = year_fraction(
            accrual_start,
            bond.settlement_date,
            bond.day_count,
            ref_start=prev_coupon_date,
            ref_end=next_coupon_date,
            frequency=bond.frequency,
        )
        ai = float(bond.face_value * bond.coupon_rate * accrual_yf)

    return CashFlowSchedule(
        payment_dates=future_dates,
        times=times,
        cash_flows=cash_flows,
        accrued_interest=ai,
        prev_coupon_date=prev_coupon_date,
        next_coupon_date=next_coupon_date,
    )


def _icma_zero_coupon_time(settlement_date: date, maturity_date: date) -> float:
    """Compute ACT/ACT (ICMA) fractional years to maturity on semi-annual grid."""
    preserve_eom = is_end_of_month(maturity_date)
    step = 0
    prev_ref = maturity_date
    next_ref = maturity_date
    while True:
        step += 1
        candidate = add_months(maturity_date, -6 * step, preserve_eom=preserve_eom)
        if candidate <= settlement_date:
            prev_ref = candidate
            break
        next_ref = candidate

    if step == 1:
        next_ref = maturity_date
        full_periods = 0
    else:
        full_periods = step - 1

    period_days = (next_ref - prev_ref).days
    remaining_days = (next_ref - settlement_date).days
    w = remaining_days / period_days
    return (w + full_periods) / 2.0


def accrued_interest(bond: Bond) -> float:
    """Return the accrued interest for ``bond`` on its ``settlement_date``."""
    return generate_cashflow_schedule(bond).accrued_interest
