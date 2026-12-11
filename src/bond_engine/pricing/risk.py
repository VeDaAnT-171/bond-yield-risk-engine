"""Duration, convexity, DV01, PV weight decomposition, and Taylor error engine."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from bond_engine.core.bond import Bond
from bond_engine.core.schedule import generate_cashflow_schedule
from bond_engine.pricing.ytm import dirty_price_derivative, dirty_price_from_schedule


@dataclass(frozen=True)
class BondRiskMetrics:
    """Comprehensive interest-rate risk metrics for a fixed-income security.

    Attributes
    ----------
    ytm : float
        Yield to maturity at which sensitivities are evaluated.
    dirty_price : float
        Full dirty price at ``ytm``.
    clean_price : float
        Clean price at ``ytm``.
    accrued_interest : float
        Accrued interest on settlement date.
    macaulay_duration : float
        PV-weighted average time to cash flows (years).
    modified_duration : float
        Percentage price sensitivity ``D_Mac / (1 + y / m)``.
    convexity : float
        Analytical second-order yield sensitivity.
    dv01_analytical : float
        Dollar/Rupee value of +1 bp shift from analytical ``-dP/dy * 1e-4``.
    dv01_numerical : float
        Central finite-difference DV01 via ``(P(y-1bp) - P(y+1bp)) / 2``.
    modified_duration_numerical : float
        Central finite-difference Modified Duration (validation cross-check).
    convexity_numerical : float
        Central finite-difference Convexity (validation cross-check).
    cashflow_table : pandas.DataFrame
        Cash-flow PV weight and Macaulay duration contribution table.
    """

    ytm: float
    dirty_price: float
    clean_price: float
    accrued_interest: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01_analytical: float
    dv01_numerical: float
    modified_duration_numerical: float
    convexity_numerical: float
    cashflow_table: pd.DataFrame


def compute_risk_metrics(
    bond: Bond,
    ytm: float,
    *,
    bump_size: float | None = None,
) -> BondRiskMetrics:
    """Compute analytical and finite-difference duration, convexity, and DV01.

    Parameters
    ----------
    bond : Bond
        Fixed-income bond instrument.
    ytm : float
        Annualized yield to maturity (decimal).
    bump_size : float | None, optional
        Optional shared yield bump size in decimals for duration and convexity
        numerical cross-checks. When ``None`` (default), uses optimal float64
        central-difference step sizes (``1e-5`` for duration, ``3e-5`` for
        convexity) while ``dv01_numerical`` always uses a ``1e-4`` (1 bp) shift.

    Returns
    -------
    BondRiskMetrics
        Full sensitivity report including Cash-Flow PV Weight Table.
    """
    schedule = generate_cashflow_schedule(bond)
    m = bond.compounding_frequency
    base = 1.0 + ytm / m
    if base <= 0.0:
        raise ValueError(f"Invalid yield {ytm:.6f} for compounding frequency {m}.")

    discount_factors = base ** (-m * schedule.times)
    pvs = schedule.cash_flows * discount_factors
    dirty = float(np.sum(pvs))
    clean = dirty - schedule.accrued_interest

    pv_weights = pvs / dirty
    duration_contributions = schedule.times * pv_weights
    mac_dur = float(np.sum(duration_contributions))
    mod_dur = mac_dur / base

    convexity = float(
        np.sum(schedule.times * (schedule.times + 1.0 / m) * pvs)
        / (dirty * (base**2))
    )

    dp_dy = dirty_price_derivative(schedule, ytm, m)
    dv01_analytical = float(-dp_dy * 1e-4)

    # Central finite-difference cross-checks
    h_dur = 1e-5 if bump_size is None else bump_size
    h_conv = 2e-5 if bump_size is None else bump_size

    p_up_dur = dirty_price_from_schedule(schedule, ytm + h_dur, m)
    p_dn_dur = dirty_price_from_schedule(schedule, ytm - h_dur, m)
    mod_dur_num = float((p_dn_dur - p_up_dur) / (2.0 * dirty * h_dur))

    p_up_conv = dirty_price_from_schedule(schedule, ytm + h_conv, m)
    p_dn_conv = dirty_price_from_schedule(schedule, ytm - h_conv, m)
    conv_num = float((p_up_conv + p_dn_conv - 2.0 * dirty) / (dirty * (h_conv**2)))

    p_up_1bp = dirty_price_from_schedule(schedule, ytm + 1e-4, m)
    p_dn_1bp = dirty_price_from_schedule(schedule, ytm - 1e-4, m)
    dv01_numerical = float(0.5 * (p_dn_1bp - p_up_1bp))

    cf_table = pd.DataFrame(
        {
            "payment_date": list(schedule.payment_dates),
            "time_years": schedule.times,
            "cash_flow": schedule.cash_flows,
            "discount_factor": discount_factors,
            "pv": pvs,
            "pv_weight": pv_weights,
            "duration_contribution": duration_contributions,
        }
    )

    return BondRiskMetrics(
        ytm=float(ytm),
        dirty_price=dirty,
        clean_price=float(clean),
        accrued_interest=float(schedule.accrued_interest),
        macaulay_duration=mac_dur,
        modified_duration=float(mod_dur),
        convexity=convexity,
        dv01_analytical=dv01_analytical,
        dv01_numerical=dv01_numerical,
        modified_duration_numerical=mod_dur_num,
        convexity_numerical=conv_num,
        cashflow_table=cf_table,
    )


def generate_shock_profile(
    bond: Bond,
    ytm: float,
    *,
    min_bps: int = -300,
    max_bps: int = 300,
    step_bps: int = 25,
) -> pd.DataFrame:
    """Compute exact vs. Taylor duration and convexity shock P&L across yield shifts.

    Parameters
    ----------
    bond : Bond
        Target bond instrument.
    ytm : float
        Base yield to maturity (decimal).
    min_bps : int, optional
        Minimum parallel shift in basis points (default ``-300``).
    max_bps : int, optional
        Maximum parallel shift in basis points (default ``300``).
    step_bps : int, optional
        Step increment in basis points (default ``25``).

    Returns
    -------
    pandas.DataFrame
        Shock grid comparing exact repricing against Duration-Only and
        Duration + Convexity approximations, including Convexity Gain and errors.
    """
    if step_bps <= 0:
        raise ValueError("step_bps must be strictly positive.")
    if max_bps < min_bps:
        raise ValueError("max_bps must be >= min_bps.")

    metrics = compute_risk_metrics(bond, ytm)
    schedule = generate_cashflow_schedule(bond)
    m = bond.compounding_frequency
    p0 = metrics.dirty_price
    ai = metrics.accrued_interest
    d_mod = metrics.modified_duration
    conv = metrics.convexity

    shock_bps_arr = np.arange(min_bps, max_bps + 1, step_bps, dtype=np.int64)
    dy_arr = shock_bps_arr.astype(np.float64) * 1e-4

    # Filter or verify valid base (1 + (y + dy)/m) > 0
    shocked_ytms = ytm + dy_arr
    if np.any(1.0 + shocked_ytms / m <= 0.0):
        raise ValueError(
            "Yield shock grid produces invalid negative compounding base (1 + y/m <= 0)."
        )

    # Vectorized exact repricing across all shocks
    bases = (1.0 + shocked_ytms[:, None] / m) ** (-m * schedule.times[None, :])
    exact_dirty = bases @ schedule.cash_flows
    exact_clean = exact_dirty - ai

    dur_only_dirty = p0 * (1.0 - d_mod * dy_arr)
    dur_conv_dirty = p0 * (1.0 - d_mod * dy_arr + 0.5 * conv * (dy_arr**2))
    convexity_gain = dur_conv_dirty - dur_only_dirty

    return pd.DataFrame(
        {
            "shock_bps": shock_bps_arr,
            "shock_pct": dy_arr * 100.0,
            "shocked_ytm": shocked_ytms,
            "exact_dirty_price": exact_dirty,
            "exact_clean_price": exact_clean,
            "exact_pnl": exact_dirty - p0,
            "exact_pct_change": (exact_dirty - p0) / p0,
            "duration_only_price": dur_only_dirty,
            "duration_convexity_price": dur_conv_dirty,
            "convexity_gain": convexity_gain,
            "duration_only_error": dur_only_dirty - exact_dirty,
            "duration_convexity_error": dur_conv_dirty - exact_dirty,
        }
    )
