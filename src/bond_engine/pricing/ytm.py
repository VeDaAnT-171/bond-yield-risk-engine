"""Analytical bond pricing and custom Newton-Raphson / Brent YTM solver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy.optimize import brentq

from bond_engine.core.bond import Bond
from bond_engine.core.schedule import CashFlowSchedule, generate_cashflow_schedule

if TYPE_CHECKING:
    import pandas as pd

    from bond_engine.pricing.risk import BondRiskMetrics


@dataclass(frozen=True)
class BondPricingResult:
    """Structured output from bond valuation or YTM root-finding.

    Attributes
    ----------
    ytm : float
        Annualized yield to maturity (decimal).
    current_yield : float
        Annual coupon divided by clean price (``0.0`` for zero-coupon bonds).
    clean_price : float
        Flat / quoted price excluding accrued interest.
    dirty_price : float
        Full settlement price including accrued interest.
    accrued_interest : float
        Interest accrued from last coupon date to settlement date.
    iterations : int
        Number of solver iterations executed (``0`` for direct pricing).
    convergence_trace : list[tuple[int, float, float]]
        Sequence of ``(iteration, ytm_estimate, dirty_price_error)`` tuples.
    solver_method : str
        Method used (``"direct"``, ``"newton_raphson"``, or ``"brentq"``).
    """

    ytm: float
    current_yield: float
    clean_price: float
    dirty_price: float
    accrued_interest: float
    iterations: int
    convergence_trace: list[tuple[int, float, float]]
    solver_method: str = "direct"


def dirty_price_from_schedule(
    schedule: CashFlowSchedule,
    ytm: float,
    compounding_frequency: int,
) -> float:
    """Discount a cash-flow schedule at yield ``ytm`` with compounding ``m``.

    Computes:
    ``P_dirty(y) = sum_i CF_i / (1 + y / m) ** (m * t_i)``.
    """
    m = compounding_frequency
    base = 1.0 + ytm / m
    if base <= 0.0:
        raise ValueError(
            f"Yield {ytm:.6f} is invalid for compounding frequency {m}: 1 + y/m <= 0."
        )
    discount_factors = base ** (-m * schedule.times)
    return float(np.sum(schedule.cash_flows * discount_factors))


def dirty_price_derivative(
    schedule: CashFlowSchedule,
    ytm: float,
    compounding_frequency: int,
) -> float:
    """Return exact analytical derivative ``dP_dirty / dy``."""
    m = compounding_frequency
    base = 1.0 + ytm / m
    if base <= 0.0:
        raise ValueError(
            f"Yield {ytm:.6f} is invalid for compounding frequency {m}: 1 + y/m <= 0."
        )
    return float(
        -np.sum(
            schedule.times * schedule.cash_flows * (base ** (-m * schedule.times - 1.0))
        )
    )


def dirty_price(bond: Bond, ytm: float) -> float:
    """Compute dirty (full) bond price for a given yield to maturity."""
    schedule = generate_cashflow_schedule(bond)
    return dirty_price_from_schedule(schedule, ytm, bond.compounding_frequency)


def clean_price(bond: Bond, ytm: float) -> float:
    """Compute clean (flat) bond price for a given yield to maturity."""
    schedule = generate_cashflow_schedule(bond)
    dirty = dirty_price_from_schedule(schedule, ytm, bond.compounding_frequency)
    return dirty - schedule.accrued_interest


def price_bond(bond: Bond, ytm: float) -> BondPricingResult:
    """Price a bond from a known yield to maturity and return full metrics."""
    schedule = generate_cashflow_schedule(bond)
    dirty = dirty_price_from_schedule(schedule, ytm, bond.compounding_frequency)
    clean = dirty - schedule.accrued_interest
    curr_yield = bond.annual_coupon / clean if clean > 0.0 else 0.0
    return BondPricingResult(
        ytm=float(ytm),
        current_yield=float(curr_yield),
        clean_price=float(clean),
        dirty_price=float(dirty),
        accrued_interest=float(schedule.accrued_interest),
        iterations=0,
        convergence_trace=[(0, float(ytm), 0.0)],
        solver_method="direct",
    )


def solve_ytm(
    bond: Bond,
    price: float,
    *,
    price_type: Literal["clean", "dirty"] = "clean",
    tol: float = 1e-10,
    max_iter: int = 50,
    initial_guess: float | None = None,
) -> BondPricingResult:
    """Solve yield to maturity from a bond's market price.

    Uses custom analytical Newton-Raphson as primary solver and falls back to
    ``scipy.optimize.brentq`` for extreme prices or negative yields where
    Newton steps diverge or leave the valid compounding domain.

    Parameters
    ----------
    bond : Bond
        Target bond instrument.
    price : float
        Observed market price (clean or dirty depending on ``price_type``).
    price_type : {"clean", "dirty"}, optional
        Interpretation of ``price`` (default ``"clean"``).
    tol : float, optional
        Absolute dirty-price error convergence tolerance (default ``1e-10``).
    max_iter : int, optional
        Maximum Newton-Raphson iterations before Brent fallback (default ``50``).
    initial_guess : float | None, optional
        Optional starting YTM estimate.

    Returns
    -------
    BondPricingResult
        Solved YTM, current yield, clean/dirty prices, accrued interest, and
        full convergence trace.
    """
    if price_type not in {"clean", "dirty"}:
        raise ValueError(f"price_type must be 'clean' or 'dirty', got {price_type!r}.")
    if price <= 0.0:
        raise ValueError(f"Bond price must be strictly positive, got {price}.")

    schedule = generate_cashflow_schedule(bond)
    ai = schedule.accrued_interest
    target_dirty = float(price + ai) if price_type == "clean" else float(price)
    if target_dirty <= 0.0:
        raise ValueError(f"Target dirty price must be positive, got {target_dirty}.")

    m = bond.compounding_frequency
    total_cf = float(np.sum(schedule.cash_flows))

    if initial_guess is not None:
        y_k = float(initial_guess)
    elif bond.is_zero_coupon:
        t_mat = float(schedule.times[0])
        y_k = m * ((bond.face_value / target_dirty) ** (1.0 / (m * t_mat)) - 1.0)
    else:
        t_mat = float(schedule.times[-1])
        approx_clean = target_dirty - ai
        denom = max(0.5 * (bond.face_value + approx_clean), 1e-6)
        y_k = (
            bond.annual_coupon + (bond.face_value - approx_clean) / max(t_mat, 1e-4)
        ) / denom

    y_k = float(np.clip(y_k, -m + 0.05, 5.0))

    p_k = dirty_price_from_schedule(schedule, y_k, m)
    err_k = p_k - target_dirty
    trace: list[tuple[int, float, float]] = [(0, y_k, float(err_k))]

    converged = abs(err_k) < tol
    iterations = 0
    solver_method = "newton_raphson"

    if not converged:
        for k in range(1, max_iter + 1):
            dp_dy = dirty_price_derivative(schedule, y_k, m)
            if not np.isfinite(dp_dy) or abs(dp_dy) < 1e-14:
                break

            y_next = y_k - err_k / dp_dy
            if (
                not np.isfinite(y_next)
                or y_next <= -m + 1e-6
                or abs(y_next - y_k) > 2.0
            ):
                break

            p_next = dirty_price_from_schedule(schedule, y_next, m)
            err_next = p_next - target_dirty
            trace.append((k, float(y_next), float(err_next)))
            y_k = float(y_next)
            err_k = float(err_next)
            iterations = k

            if abs(err_k) < tol:
                converged = True
                break

    if not converged:
        # Safety fallback via Brent's method for extreme / deeply distressed / negative-yield quotes
        def obj(y_val: float) -> float:
            return dirty_price_from_schedule(schedule, y_val, m) - target_dirty

        low = -m + 1e-5
        while obj(low) < 0.0 and low > -m + 1e-10:
            low = -m + 0.1 * (low + m)

        high = max(2.0, y_k + 1.0)
        while obj(high) > 0.0 and high < 200.0:
            high *= 2.0

        if obj(low) * obj(high) > 0.0:
            raise ValueError(
                f"Failed to bracket YTM for target dirty price {target_dirty:.6f} "
                f"(undiscounted cash flows = {total_cf:.6f})."
            )

        y_root, result_info = brentq(obj, low, high, xtol=1e-13, rtol=1e-13, full_output=True)
        y_k = float(y_root)
        err_k = float(obj(y_k))
        solver_method = "brentq"
        iterations = len(trace) - 1 + int(result_info.iterations)
        trace.append((len(trace), y_k, err_k))

    solved_dirty = dirty_price_from_schedule(schedule, y_k, m)
    solved_clean = solved_dirty - ai
    curr_yield = bond.annual_coupon / solved_clean if solved_clean > 0.0 else 0.0

    return BondPricingResult(
        ytm=y_k,
        current_yield=float(curr_yield),
        clean_price=float(solved_clean),
        dirty_price=float(solved_dirty),
        accrued_interest=float(ai),
        iterations=iterations,
        convergence_trace=trace,
        solver_method=solver_method,
    )


class BondPricer:
    """High-level facade for pricing, YTM root-finding, and risk analytics."""

    def __init__(self, bond: Bond | None = None) -> None:
        self.bond = bond

    def _resolve_bond(self, bond: Bond | None) -> Bond:
        target = bond if bond is not None else self.bond
        if target is None:
            raise ValueError("A Bond instance must be supplied either at init or method call.")
        return target

    def dirty_price(self, ytm: float, bond: Bond | None = None) -> float:
        """Compute dirty price for the bound or supplied bond."""
        return dirty_price(self._resolve_bond(bond), ytm)

    def clean_price(self, ytm: float, bond: Bond | None = None) -> float:
        """Compute clean price for the bound or supplied bond."""
        return clean_price(self._resolve_bond(bond), ytm)

    def price(self, ytm: float, bond: Bond | None = None) -> BondPricingResult:
        """Return complete pricing metrics for a given YTM."""
        return price_bond(self._resolve_bond(bond), ytm)

    def solve_ytm(
        self,
        price: float,
        *,
        price_type: Literal["clean", "dirty"] = "clean",
        bond: Bond | None = None,
        tol: float = 1e-10,
        max_iter: int = 50,
    ) -> BondPricingResult:
        """Solve YTM from a market clean or dirty price."""
        return solve_ytm(
            self._resolve_bond(bond),
            price,
            price_type=price_type,
            tol=tol,
            max_iter=max_iter,
        )

    def risk_metrics(self, ytm: float, bond: Bond | None = None) -> BondRiskMetrics:
        """Compute full analytical & numerical risk metrics at ``ytm``."""
        from bond_engine.pricing.risk import compute_risk_metrics

        return compute_risk_metrics(self._resolve_bond(bond), ytm)

    def shock_profile(
        self,
        ytm: float,
        *,
        min_bps: int = -300,
        max_bps: int = 300,
        step_bps: int = 25,
        bond: Bond | None = None,
    ) -> pd.DataFrame:
        """Generate exact vs. Duration/Convexity Taylor shock table."""
        from bond_engine.pricing.risk import generate_shock_profile

        return generate_shock_profile(
            self._resolve_bond(bond),
            ytm,
            min_bps=min_bps,
            max_bps=max_bps,
            step_bps=step_bps,
        )
