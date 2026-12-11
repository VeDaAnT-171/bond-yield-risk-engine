"""Bullet vs. Barbell strategy lab and Horizon Return / Immunization engine."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from bond_engine.core.bond import Bond
from bond_engine.core.schedule import generate_cashflow_schedule
from bond_engine.portfolio.analytics import BondPortfolio, PortfolioPosition
from bond_engine.pricing.risk import compute_risk_metrics


@dataclass(frozen=True)
class BulletBarbellComparison:
    """Duration-matched Bullet vs. Barbell portfolio comparison and stress results."""

    bullet_portfolio: BondPortfolio
    barbell_portfolio: BondPortfolio
    weight_short: float
    weight_long: float
    bullet_duration: float
    barbell_duration: float
    bullet_convexity: float
    barbell_convexity: float
    convexity_advantage: float
    bullet_ytm: float
    barbell_ytm: float
    yield_giveup_bps: float
    parallel_stress_df: pd.DataFrame
    curve_scenarios_df: pd.DataFrame


@dataclass(frozen=True)
class ImmunizationProfile:
    """Horizon return decomposition across parallel yield shocks."""

    bond_name: str
    initial_ytm: float
    initial_dirty_price: float
    macaulay_duration: float
    horizon_years: float
    single_horizon_df: pd.DataFrame
    multi_horizon_df: pd.DataFrame


def build_duration_matched_barbell(
    short_bond: Bond,
    short_ytm: float,
    bullet_bond: Bond,
    bullet_ytm: float,
    long_bond: Bond,
    long_ytm: float,
    *,
    target_market_value: float = 100.0,
    parallel_range_bps: tuple[int, int, int] = (-200, 200, 25),
) -> BulletBarbellComparison:
    """Construct a duration-matched 2-leg Barbell and stress-test against a Bullet.

    Solves market-value weights ``w_short`` and ``w_long = 1 - w_short`` such
    that ``w_short * D_short + w_long * D_long == D_bullet``.
    """
    if target_market_value <= 0.0:
        raise ValueError("target_market_value must be strictly positive.")

    m_short = compute_risk_metrics(short_bond, short_ytm)
    m_bullet = compute_risk_metrics(bullet_bond, bullet_ytm)
    m_long = compute_risk_metrics(long_bond, long_ytm)

    d_s = m_short.modified_duration
    d_b = m_bullet.modified_duration
    d_l = m_long.modified_duration

    if not (d_s < d_b < d_l):
        raise ValueError(
            f"Modified durations must satisfy D_short ({d_s:.3f}) < "
            f"D_bullet ({d_b:.3f}) < D_long ({d_l:.3f})."
        )

    w_short = (d_l - d_b) / (d_l - d_s)
    w_long = 1.0 - w_short

    bullet_notional = target_market_value * bullet_bond.face_value / m_bullet.dirty_price
    short_notional = w_short * target_market_value * short_bond.face_value / m_short.dirty_price
    long_notional = w_long * target_market_value * long_bond.face_value / m_long.dirty_price

    bullet_port = BondPortfolio(
        [PortfolioPosition(bond=bullet_bond, notional=bullet_notional, ytm=bullet_ytm)]
    )
    barbell_port = BondPortfolio(
        [
            PortfolioPosition(bond=short_bond, notional=short_notional, ytm=short_ytm),
            PortfolioPosition(bond=long_bond, notional=long_notional, ytm=long_ytm),
        ]
    )

    b_sum = bullet_port.summary
    bb_sum = barbell_port.summary

    min_bps, max_bps, step_bps = parallel_range_bps
    shocks = np.arange(min_bps, max_bps + 1, step_bps, dtype=np.int64)
    parallel_rows: list[dict[str, float]] = []
    for bps in shocks:
        mv_b = bullet_port.reprice_parallel(float(bps))
        mv_bb = barbell_port.reprice_parallel(float(bps))
        pnl_b = mv_b - b_sum.total_market_value
        pnl_bb = mv_bb - bb_sum.total_market_value
        parallel_rows.append(
            {
                "shock_bps": float(bps),
                "bullet_mv": mv_b,
                "barbell_mv": mv_bb,
                "bullet_pnl": pnl_b,
                "barbell_pnl": pnl_bb,
                "barbell_advantage": pnl_bb - pnl_b,
                "bullet_return_pct": 100.0 * pnl_b / b_sum.total_market_value,
                "barbell_return_pct": 100.0 * pnl_bb / bb_sum.total_market_value,
            }
        )

    t_s = float(generate_cashflow_schedule(short_bond).times[-1])
    t_m = float(generate_cashflow_schedule(bullet_bond).times[-1])
    t_l = float(generate_cashflow_schedule(long_bond).times[-1])

    scenario_defs: list[tuple[str, dict[float, float]]] = [
        ("Parallel -100 bps", {t_s: -100.0, t_m: -100.0, t_l: -100.0}),
        ("Parallel +100 bps", {t_s: 100.0, t_m: 100.0, t_l: 100.0}),
        ("Parallel -200 bps", {t_s: -200.0, t_m: -200.0, t_l: -200.0}),
        ("Parallel +200 bps", {t_s: 200.0, t_m: 200.0, t_l: 200.0}),
        ("Bull Steepener (-75 / -25 / +25)", {t_s: -75.0, t_m: -25.0, t_l: 25.0}),
        ("Bear Steepener (0 / +50 / +100)", {t_s: 0.0, t_m: 50.0, t_l: 100.0}),
        ("Bull Flattener (0 / -50 / -100)", {t_s: 0.0, t_m: -50.0, t_l: -100.0}),
        ("Bear Flattener (+75 / +25 / -25)", {t_s: 75.0, t_m: 25.0, t_l: -25.0}),
    ]
    scenario_rows: list[dict[str, object]] = []
    for label, shifts in scenario_defs:
        mv_b = bullet_port.reprice_with_tenor_shifts(shifts)
        mv_bb = barbell_port.reprice_with_tenor_shifts(shifts)
        pnl_b = mv_b - b_sum.total_market_value
        pnl_bb = mv_bb - bb_sum.total_market_value
        scenario_rows.append(
            {
                "scenario": label,
                "bullet_pnl": pnl_b,
                "barbell_pnl": pnl_bb,
                "barbell_advantage": pnl_bb - pnl_b,
                "bullet_return_pct": 100.0 * pnl_b / b_sum.total_market_value,
                "barbell_return_pct": 100.0 * pnl_bb / bb_sum.total_market_value,
            }
        )

    return BulletBarbellComparison(
        bullet_portfolio=bullet_port,
        barbell_portfolio=barbell_port,
        weight_short=float(w_short),
        weight_long=float(w_long),
        bullet_duration=b_sum.modified_duration,
        barbell_duration=bb_sum.modified_duration,
        bullet_convexity=b_sum.convexity,
        barbell_convexity=bb_sum.convexity,
        convexity_advantage=float(bb_sum.convexity - b_sum.convexity),
        bullet_ytm=b_sum.mv_weighted_ytm,
        barbell_ytm=bb_sum.mv_weighted_ytm,
        yield_giveup_bps=float((bb_sum.mv_weighted_ytm - b_sum.mv_weighted_ytm) * 1e4),
        parallel_stress_df=pd.DataFrame(parallel_rows),
        curve_scenarios_df=pd.DataFrame(scenario_rows),
    )


def _evaluate_horizon_row(
    times: np.ndarray,
    cash_flows: np.ndarray,
    m: int,
    p0: float,
    initial_ytm: float,
    horizon_years: float,
    shock_bps: float,
) -> dict[str, float]:
    """Compute horizon price, reinvested coupons, and annualized return for one shock."""
    dy = shock_bps * 1e-4
    y_new = initial_ytm + dy
    if 1.0 + y_new / m <= 0.0:
        raise ValueError(f"Shocked yield {y_new:.6f} violates 1 + y/m > 0.")

    past_mask = times <= horizon_years + 1e-12
    future_mask = ~past_mask

    if np.any(past_mask):
        fv_coupons = float(
            np.sum(
                cash_flows[past_mask]
                * ((1.0 + y_new / m) ** (m * (horizon_years - times[past_mask])))
            )
        )
    else:
        fv_coupons = 0.0

    if np.any(future_mask):
        horizon_price = float(
            np.sum(
                cash_flows[future_mask]
                * ((1.0 + y_new / m) ** (-m * (times[future_mask] - horizon_years)))
            )
        )
    else:
        horizon_price = 0.0

    total_value = horizon_price + fv_coupons
    ann_return = float(m * ((total_value / p0) ** (1.0 / (m * horizon_years)) - 1.0))

    return {
        "shock_bps": float(shock_bps),
        "new_ytm_pct": y_new * 100.0,
        "horizon_price": horizon_price,
        "reinvested_coupons": fv_coupons,
        "total_horizon_value": total_value,
        "annualized_return": ann_return,
        "annualized_return_pct": ann_return * 100.0,
        "excess_return_bps": (ann_return - initial_ytm) * 1e4,
    }


def analyze_immunization(
    bond: Bond,
    initial_ytm: float,
    horizon_years: float,
    *,
    min_bps: int = -200,
    max_bps: int = 200,
    step_bps: int = 25,
) -> ImmunizationProfile:
    """Decompose holding-period value into Price at Horizon + Reinvested Coupons.

    Demonstrates the classical Redington / Fisher-Weil immunization property:
    when ``horizon_years == D_Mac``, price risk and reinvestment risk offset to
    first order, locking in an annualized return >= ``initial_ytm`` across rate shifts.
    """
    schedule = generate_cashflow_schedule(bond)
    t_max = float(schedule.times[-1])
    if horizon_years <= 0.0 or horizon_years > t_max + 1e-9:
        raise ValueError(
            f"horizon_years ({horizon_years}) must lie in (0, {t_max:.4f}]."
        )

    metrics = compute_risk_metrics(bond, initial_ytm)
    m = bond.compounding_frequency
    p0 = metrics.dirty_price
    d_mac = metrics.macaulay_duration

    shocks = np.arange(min_bps, max_bps + 1, step_bps, dtype=np.int64)
    single_rows = [
        _evaluate_horizon_row(
            schedule.times,
            schedule.cash_flows,
            m,
            p0,
            initial_ytm,
            horizon_years,
            float(bps),
        )
        for bps in shocks
    ]

    # Compare Short (Price Risk), Immunized (H = D_Mac), Long (Reinvestment Risk)
    h_short = max(0.5, round(0.45 * d_mac, 2))
    h_long = min(t_max, round(max(d_mac + 0.5, 1.55 * d_mac), 2))
    horizon_candidates: list[tuple[str, float]] = [
        (f"Short Horizon ({h_short:.2f}Y < D_Mac)", h_short),
        (f"Immunized Horizon (H = D_Mac = {d_mac:.2f}Y)", d_mac),
    ]
    if h_long > d_mac + 0.15:
        horizon_candidates.append((f"Long Horizon ({h_long:.2f}Y > D_Mac)", h_long))
    if (
        abs(horizon_years - d_mac) > 0.1
        and abs(horizon_years - h_short) > 0.1
        and abs(horizon_years - h_long) > 0.1
    ):
        horizon_candidates.append((f"Selected Horizon ({horizon_years:.2f}Y)", horizon_years))

    multi_rows: list[dict[str, object]] = []
    for label, h_val in horizon_candidates:
        for bps in shocks:
            row = _evaluate_horizon_row(
                schedule.times,
                schedule.cash_flows,
                m,
                p0,
                initial_ytm,
                h_val,
                float(bps),
            )
            multi_rows.append(
                {
                    "horizon_label": label,
                    "horizon_years": h_val,
                    **row,
                }
            )

    return ImmunizationProfile(
        bond_name=bond.name,
        initial_ytm=float(initial_ytm),
        initial_dirty_price=float(p0),
        macaulay_duration=float(d_mac),
        horizon_years=float(horizon_years),
        single_horizon_df=pd.DataFrame(single_rows),
        multi_horizon_df=pd.DataFrame(multi_rows),
    )
