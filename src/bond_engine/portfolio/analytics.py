"""Multi-bond portfolio risk aggregation and DV01-neutral hedging."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from bond_engine.core.bond import Bond
from bond_engine.core.schedule import generate_cashflow_schedule
from bond_engine.pricing.risk import compute_risk_metrics
from bond_engine.pricing.ytm import dirty_price, solve_ytm


@dataclass(frozen=True)
class PortfolioPosition:
    """Single bond holding inside a fixed-income portfolio.

    Attributes
    ----------
    bond : Bond
        Fixed-income instrument.
    notional : float
        Face value held (positive for long, negative for short).
    ytm : float | None, optional
        Known yield to maturity (decimal). Provide either ``ytm`` or ``clean_price``.
    clean_price : float | None, optional
        Market clean price per ``bond.face_value``. Solved to YTM if ``ytm`` is omitted.
    """

    bond: Bond
    notional: float
    ytm: float | None = None
    clean_price: float | None = None

    def __post_init__(self) -> None:
        if self.ytm is None and self.clean_price is None:
            raise ValueError(
                f"Position for {self.bond.name!r} requires either ytm or clean_price."
            )

    def resolved_ytm(self) -> float:
        """Return explicit YTM or solve it from clean price."""
        if self.ytm is not None:
            return float(self.ytm)
        assert self.clean_price is not None
        return solve_ytm(self.bond, self.clean_price, price_type="clean").ytm


@dataclass(frozen=True)
class PortfolioSummary:
    """Aggregate market value, yield, duration, convexity, and DV01 metrics."""

    total_notional: float
    total_market_value: float
    total_dv01: float
    mv_weighted_ytm: float
    dv01_weighted_ytm: float
    macaulay_duration: float
    modified_duration: float
    convexity: float


@dataclass(frozen=True)
class HedgeResult:
    """DV01-neutral hedge sizing and stress-test residual analysis."""

    hedge_bond_name: str
    hedge_ytm: float
    hedge_notional: float
    hedge_market_value: float
    hedge_dv01_contribution: float
    unhedged_dv01: float
    hedged_residual_dv01: float
    unhedged_modified_duration: float
    hedged_net_convexity: float
    stress_test_df: pd.DataFrame


class BondPortfolio:
    """Multi-bond fixed-income portfolio analytics and hedging engine."""

    def __init__(self, positions: Sequence[PortfolioPosition]) -> None:
        if not positions:
            raise ValueError("BondPortfolio requires at least one PortfolioPosition.")
        self.positions: tuple[PortfolioPosition, ...] = tuple(positions)
        self._position_rows, self._summary = self._evaluate()

    def _evaluate(self) -> tuple[pd.DataFrame, PortfolioSummary]:
        rows: list[dict[str, object]] = []
        tot_notional = 0.0
        tot_mv = 0.0
        tot_dv01 = 0.0
        weighted_ytm_mv = 0.0
        weighted_ytm_dv01 = 0.0
        weighted_mac = 0.0
        weighted_mod = 0.0
        weighted_conv = 0.0

        for pos in self.positions:
            y_val = pos.resolved_ytm()
            metrics = compute_risk_metrics(pos.bond, y_val)
            scale = pos.notional / pos.bond.face_value
            mv = scale * metrics.dirty_price
            dv01 = scale * metrics.dv01_analytical

            tot_notional += pos.notional
            tot_mv += mv
            tot_dv01 += dv01
            weighted_ytm_mv += mv * y_val
            weighted_ytm_dv01 += dv01 * y_val
            weighted_mac += mv * metrics.macaulay_duration
            weighted_mod += mv * metrics.modified_duration
            weighted_conv += mv * metrics.convexity

            rows.append(
                {
                    "name": pos.bond.name,
                    "currency": pos.bond.currency,
                    "notional": pos.notional,
                    "ytm": y_val,
                    "clean_price": metrics.clean_price,
                    "dirty_price": metrics.dirty_price,
                    "market_value": mv,
                    "macaulay_duration": metrics.macaulay_duration,
                    "modified_duration": metrics.modified_duration,
                    "convexity": metrics.convexity,
                    "dv01": dv01,
                }
            )

        df = pd.DataFrame(rows)
        if abs(tot_mv) > 1e-12:
            df["mv_weight"] = df["market_value"] / tot_mv
            mv_ytm = weighted_ytm_mv / tot_mv
            mac_dur = weighted_mac / tot_mv
            mod_dur = weighted_mod / tot_mv
            conv = weighted_conv / tot_mv
        else:
            df["mv_weight"] = 0.0
            mv_ytm = 0.0
            mac_dur = 0.0
            mod_dur = 0.0
            conv = 0.0

        dv01_ytm = weighted_ytm_dv01 / tot_dv01 if abs(tot_dv01) > 1e-12 else mv_ytm

        summary = PortfolioSummary(
            total_notional=float(tot_notional),
            total_market_value=float(tot_mv),
            total_dv01=float(tot_dv01),
            mv_weighted_ytm=float(mv_ytm),
            dv01_weighted_ytm=float(dv01_ytm),
            macaulay_duration=float(mac_dur),
            modified_duration=float(mod_dur),
            convexity=float(conv),
        )
        return df, summary

    @property
    def summary(self) -> PortfolioSummary:
        """Return aggregate portfolio risk metrics."""
        return self._summary

    @property
    def positions_table(self) -> pd.DataFrame:
        """Return per-holding breakdown DataFrame."""
        return self._position_rows.copy()

    def reprice_parallel(self, yield_shift_bps: float) -> float:
        """Reprice the full portfolio under a parallel yield shift in basis points."""
        dy = yield_shift_bps * 1e-4
        total_mv = 0.0
        for pos in self.positions:
            y_val = pos.resolved_ytm()
            scale = pos.notional / pos.bond.face_value
            total_mv += scale * dirty_price(pos.bond, y_val + dy)
        return float(total_mv)

    def reprice_with_tenor_shifts(self, tenor_shifts_bps: dict[float, float]) -> float:
        """Reprice portfolio by interpolating yield shocks at each bond's maturity."""
        if not tenor_shifts_bps:
            raise ValueError("tenor_shifts_bps cannot be empty.")
        sorted_tenors = np.array(sorted(tenor_shifts_bps.keys()), dtype=np.float64)
        sorted_dy = np.array(
            [tenor_shifts_bps[t] * 1e-4 for t in sorted_tenors], dtype=np.float64
        )
        total_mv = 0.0
        for pos in self.positions:
            y_val = pos.resolved_ytm()
            sched = generate_cashflow_schedule(pos.bond)
            mat_years = float(sched.times[-1])
            dy = float(np.interp(mat_years, sorted_tenors, sorted_dy))
            scale = pos.notional / pos.bond.face_value
            total_mv += scale * dirty_price(pos.bond, y_val + dy)
        return float(total_mv)

    def compute_dv01_hedge(
        self,
        hedge_bond: Bond,
        hedge_ytm: float,
        *,
        stress_shocks_bps: tuple[int, ...] = (-100, -50, -25, -1, 0, 1, 25, 50, 100),
    ) -> HedgeResult:
        """Size a DV01-neutral hedge position in ``hedge_bond`` and stress test.

        Parameters
        ----------
        hedge_bond : Bond
            Hedging instrument (e.g., 10Y benchmark G-Sec or Treasury).
        hedge_ytm : float
            Yield to maturity of the hedging instrument.
        stress_shocks_bps : tuple[int, ...], optional
            Parallel yield shifts (bps) for residual P&L verification.

        Returns
        -------
        HedgeResult
            Exact hedge notional, residual DV01, and parallel stress comparison.
        """
        hedge_metrics = compute_risk_metrics(hedge_bond, hedge_ytm)
        hedge_dv01_per_notional = hedge_metrics.dv01_analytical / hedge_bond.face_value
        if abs(hedge_dv01_per_notional) < 1e-14:
            raise ValueError("Hedging instrument has near-zero DV01; cannot hedge.")

        unhedged_dv01 = self._summary.total_dv01
        hedge_notional = -unhedged_dv01 / hedge_dv01_per_notional
        hedge_scale = hedge_notional / hedge_bond.face_value
        hedge_mv = hedge_scale * hedge_metrics.dirty_price
        hedge_dv01_contrib = hedge_notional * hedge_dv01_per_notional
        residual_dv01 = unhedged_dv01 + hedge_dv01_contrib

        base_mv = self._summary.total_market_value
        net_conv = (
            (base_mv * self._summary.convexity + hedge_mv * hedge_metrics.convexity) / base_mv
            if abs(base_mv) > 1e-12
            else 0.0
        )

        stress_rows: list[dict[str, float]] = []
        for bps in stress_shocks_bps:
            dy = bps * 1e-4
            port_pnl = self.reprice_parallel(float(bps)) - base_mv
            hedge_pnl = hedge_scale * dirty_price(hedge_bond, hedge_ytm + dy) - hedge_mv
            net_pnl = port_pnl + hedge_pnl
            stress_rows.append(
                {
                    "shock_bps": float(bps),
                    "unhedged_pnl": float(port_pnl),
                    "hedge_pnl": float(hedge_pnl),
                    "hedged_net_pnl": float(net_pnl),
                }
            )

        return HedgeResult(
            hedge_bond_name=hedge_bond.name,
            hedge_ytm=float(hedge_ytm),
            hedge_notional=float(hedge_notional),
            hedge_market_value=float(hedge_mv),
            hedge_dv01_contribution=float(hedge_dv01_contrib),
            unhedged_dv01=float(unhedged_dv01),
            hedged_residual_dv01=float(residual_dv01),
            unhedged_modified_duration=self._summary.modified_duration,
            hedged_net_convexity=float(net_conv),
            stress_test_df=pd.DataFrame(stress_rows),
        )
