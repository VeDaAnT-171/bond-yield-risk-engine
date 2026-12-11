"""Unit tests for portfolio analytics, DV01-neutral hedging, Barbell vs Bullet, and immunization."""

import numpy as np
import pytest

from bond_engine.core.bond import Bond
from bond_engine.portfolio.analytics import BondPortfolio, PortfolioPosition
from bond_engine.portfolio.strategies import (
    analyze_immunization,
    build_duration_matched_barbell,
)
from bond_engine.pricing.risk import compute_risk_metrics


def test_portfolio_aggregation_and_dv01_neutral_hedge_invariant() -> None:
    """DV01-neutral hedge reduces net DV01 to ~0 and cancels 1bp parallel shift P&L."""
    gsec_33 = Bond.from_preset("7.18% GOI 2033")
    gsec_53 = Bond.from_preset("7.30% GOI 2053")
    strips_5y = Bond.from_preset("5Y Zero-Coupon STRIPS")

    portfolio = BondPortfolio(
        [
            PortfolioPosition(bond=gsec_33, notional=1_000_000.0, ytm=0.0712),
            PortfolioPosition(bond=gsec_53, notional=500_000.0, ytm=0.0732),
            PortfolioPosition(bond=strips_5y, notional=750_000.0, ytm=0.0705),
        ]
    )

    summary = portfolio.summary
    assert summary.total_market_value > 0.0
    assert summary.total_dv01 > 0.0
    assert summary.modified_duration == pytest.approx(
        summary.total_dv01 / (summary.total_market_value * 1e-4), rel=1e-6
    )

    hedge_bond = Bond.from_preset("7.10% GOI 2034")
    hedge = portfolio.compute_dv01_hedge(hedge_bond, hedge_ytm=0.0715)

    assert hedge.hedge_notional < 0.0  # Short hedge against long portfolio
    assert hedge.hedged_residual_dv01 == pytest.approx(0.0, abs=1e-10)

    # Check +/- 1 bp shock residual is virtually zero relative to unhedged P&L
    row_plus_1bp = hedge.stress_test_df[hedge.stress_test_df["shock_bps"] == 1.0].iloc[0]
    assert abs(row_plus_1bp["hedged_net_pnl"]) < 1e-3 * abs(row_plus_1bp["unhedged_pnl"])


def test_barbell_vs_bullet_convexity_and_parallel_outperformance() -> None:
    """Duration-matched Barbell must match Bullet duration and have strictly higher convexity."""
    ust_2y = Bond.from_preset("4.25% UST 2Y")
    ust_10y = Bond.from_preset("4.375% UST 10Y")
    ust_30y = Bond.from_preset("4.625% UST 30Y")

    comp = build_duration_matched_barbell(
        short_bond=ust_2y,
        short_ytm=0.0425,
        bullet_bond=ust_10y,
        bullet_ytm=0.04375,
        long_bond=ust_30y,
        long_ytm=0.04625,
        target_market_value=1_000_000.0,
    )

    assert 0.0 < comp.weight_short < 1.0
    assert comp.weight_short + comp.weight_long == pytest.approx(1.0, abs=1e-12)
    assert comp.barbell_duration == pytest.approx(comp.bullet_duration, abs=1e-9)
    assert comp.barbell_convexity > comp.bullet_convexity
    assert comp.convexity_advantage > 0.0

    # Under large parallel shifts (+/- 200 bps), Barbell strictly outperforms Bullet
    stress = comp.parallel_stress_df
    extreme_shocks = stress[stress["shock_bps"].isin([-200.0, -100.0, 100.0, 200.0])]
    assert np.all(extreme_shocks["barbell_advantage"] > 0.0)


def test_immunization_locks_in_initial_ytm_at_macaulay_duration() -> None:
    """At horizon H == D_Mac, price risk and reinvestment risk offset to lock in >= initial YTM."""
    bond = Bond.from_preset("7.18% GOI 2033")
    initial_ytm = 0.0718
    d_mac = compute_risk_metrics(bond, initial_ytm).macaulay_duration

    profile = analyze_immunization(
        bond,
        initial_ytm=initial_ytm,
        horizon_years=d_mac,
        min_bps=-200,
        max_bps=200,
        step_bps=50,
    )

    df = profile.single_horizon_df
    assert np.all(df["annualized_return"] >= initial_ytm - 1e-9)

    # Short horizon (H < D_Mac) suffers when rates rise (+200 bps): price risk dominates
    short_prof = analyze_immunization(bond, initial_ytm, horizon_years=1.5)
    row_up_short = short_prof.single_horizon_df[
        short_prof.single_horizon_df["shock_bps"] == 200.0
    ].iloc[0]
    assert row_up_short["annualized_return"] < initial_ytm

    # Long horizon (H > D_Mac) suffers when rates fall (-200 bps): reinvestment risk dominates
    long_prof = analyze_immunization(bond, initial_ytm, horizon_years=6.5)
    row_dn_long = long_prof.single_horizon_df[
        long_prof.single_horizon_df["shock_bps"] == -200.0
    ].iloc[0]
    assert row_dn_long["annualized_return"] < initial_ytm
