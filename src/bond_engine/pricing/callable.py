"""Binomial short-rate tree (BDT) for callable bond pricing, OAS, and effective risk."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from bond_engine.core.bond import Bond
from bond_engine.core.daycount import year_fraction
from bond_engine.core.schedule import generate_cashflow_schedule


@dataclass(frozen=True)
class CallableBondResult:
    """Valuation and effective risk metrics for a callable (or option-free) bond.

    Attributes
    ----------
    yield_rate : float
        Flat discount yield (or base rate + OAS) used to calibrate the tree.
    volatility : float
        Annualized short-rate log-normal volatility ``sigma``.
    callable_dirty_price : float
        Model dirty price respecting the embedded call schedule.
    callable_clean_price : float
        Model clean price (``callable_dirty_price - accrued_interest``).
    option_free_dirty_price : float
        Dirty price of the identical bond without the call option.
    option_free_clean_price : float
        Clean price of the option-free bond.
    embedded_option_value : float
        Call option value (``option_free_dirty_price - callable_dirty_price``).
    accrued_interest : float
        Accrued interest on settlement date.
    effective_duration : float
        Effective duration computed via parallel curve shifts.
    effective_convexity : float
        Effective convexity computed via parallel curve shifts.
    option_free_effective_duration : float
        Effective duration of the option-free benchmark on the same tree.
    option_free_effective_convexity : float
        Effective convexity of the option-free benchmark on the same tree.
    """

    yield_rate: float
    volatility: float
    callable_dirty_price: float
    callable_clean_price: float
    option_free_dirty_price: float
    option_free_clean_price: float
    embedded_option_value: float
    accrued_interest: float
    effective_duration: float
    effective_convexity: float
    option_free_effective_duration: float
    option_free_effective_convexity: float


def _discount_factor_flat(t: float, yield_rate: float, m: int) -> float:
    """Compute exact periodic discount factor ``(1 + y/m)^(-m * t)``."""
    base = 1.0 + yield_rate / m
    if base <= 0.0:
        raise ValueError(f"Invalid yield_rate {yield_rate:.6f} for compounding {m}.")
    return float(base ** (-m * t))


def _calibrate_bdt_tree(
    u_times: np.ndarray,
    dt: float,
    yield_rate: float,
    compounding_freq: int,
    volatility: float,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Calibrate a recombining BDT short-rate tree via Arrow-Debreu induction.

    Returns
    -------
    tuple[numpy.ndarray, list[numpy.ndarray]]
        ``(p_mkt, step_discounts)`` where ``step_discounts[i]`` is the array
        of 1-step discount factors ``exp(-r_{i,j} * dt)`` at step ``i``.
    """
    n_steps = len(u_times) - 1
    p_mkt = np.array(
        [_discount_factor_flat(float(t), yield_rate, compounding_freq) for t in u_times],
        dtype=np.float64,
    )
    rel_p = p_mkt / p_mkt[0]

    step_discounts: list[np.ndarray] = []
    q_state = np.array([1.0], dtype=np.float64)
    sqrt_dt = float(np.sqrt(dt))

    for i in range(n_steps):
        target_p = float(rel_p[i + 1])
        q_sum = float(np.sum(q_state))
        j_idx = np.arange(i + 1, dtype=np.float64)
        spread = (2.0 * j_idx - float(i)) * volatility * sqrt_dt

        # Check if implied forward rate over [u_i, u_{i+1}] is positive
        if target_p >= q_sum or volatility <= 1e-12:
            # Deterministic or negative-rate Ho-Lee fallback for exact fit
            r_center = -np.log(max(target_p / q_sum, 1e-12)) / dt
            if volatility <= 1e-12 or target_p >= q_sum:
                sigma_n = max(abs(yield_rate), 0.03) * volatility
                rates = r_center + (2.0 * j_idx - float(i)) * sigma_n * sqrt_dt
                if volatility > 1e-12:
                    # Shift center so sum(Q * exp(-rates * dt)) == target_p
                    def norm_obj(
                        shift: float,
                        q_arr: np.ndarray = q_state,
                        r_arr: np.ndarray = rates,
                        tgt: float = target_p,
                    ) -> float:
                        return float(np.sum(q_arr * np.exp(-(r_arr + shift) * dt)) - tgt)

                    delta_shift = brentq(norm_obj, -1.0, 1.0, xtol=1e-13)
                    rates = rates + float(delta_shift)
                disc_i = np.exp(-rates * dt)
            else:
                disc_i = np.full(i + 1, target_p / q_sum, dtype=np.float64)
        else:
            exp_factors = np.exp(spread)
            alpha = -np.log(target_p / q_sum) / dt
            alpha = max(alpha, 1e-8)

            # Fast damped Newton-Raphson for Arrow-Debreu fit
            converged = False
            for _ in range(25):
                d_vals = np.exp(-alpha * exp_factors * dt)
                g_val = float(np.sum(q_state * d_vals) - target_p)
                if abs(g_val) < 1e-14:
                    converged = True
                    break
                dg_dalpha = float(-dt * np.sum(q_state * exp_factors * d_vals))
                if abs(dg_dalpha) < 1e-18:
                    break
                alpha_new = alpha - g_val / dg_dalpha
                if alpha_new <= 0.0 or not np.isfinite(alpha_new):
                    alpha_new = 0.5 * alpha
                alpha = alpha_new

            if not converged:
                def bdt_obj(
                    a: float,
                    q_arr: np.ndarray = q_state,
                    exp_arr: np.ndarray = exp_factors,
                    tgt: float = target_p,
                ) -> float:
                    return float(np.sum(q_arr * np.exp(-a * exp_arr * dt)) - tgt)

                low_a, high_a = 1e-10, max(1.0, alpha * 4.0)
                while bdt_obj(high_a) > 0.0 and high_a < 100.0:
                    high_a *= 2.0
                alpha = float(brentq(bdt_obj, low_a, high_a, xtol=1e-13))

            disc_i = np.exp(-alpha * exp_factors * dt)

        step_discounts.append(disc_i)

        # Propagate Arrow-Debreu state prices to step i + 1 (p = 0.5)
        q_next = np.zeros(i + 2, dtype=np.float64)
        weighted = 0.5 * q_state * disc_i
        q_next[:-1] += weighted
        q_next[1:] += weighted
        q_state = q_next

    return p_mkt, step_discounts


def _accrued_interest_at_tree_time(
    u_t: float,
    times: np.ndarray,
    coupon_amount: float,
    ai_settlement: float,
    compounding_freq: int,
) -> float:
    """Compute accrued interest along the tree timeline for clean call capping."""
    if coupon_amount <= 0.0:
        return 0.0
    # Zero accrued on coupon payment dates
    if np.any(np.abs(times - u_t) < 1e-8):
        return 0.0
    if u_t < times[0]:
        if times[0] <= 1e-12:
            return ai_settlement
        frac = np.clip(u_t / float(times[0]), 0.0, 1.0)
        return float(ai_settlement + (coupon_amount - ai_settlement) * frac)

    idx = int(np.searchsorted(times, u_t, side="right")) - 1
    prev_t = float(times[idx])
    next_t = float(times[idx + 1]) if idx + 1 < len(times) else prev_t + 1.0 / compounding_freq
    period_len = max(next_t - prev_t, 1e-8)
    elapsed_frac = np.clip((u_t - prev_t) / period_len, 0.0, 1.0)
    return float(coupon_amount * elapsed_frac)


def price_bond_on_tree(
    bond: Bond,
    yield_rate: float,
    *,
    volatility: float = 0.15,
    steps_per_period: int = 8,
) -> tuple[float, float, float]:
    """Price both callable and option-free versions of ``bond`` on a BDT tree.

    Parameters
    ----------
    bond : Bond
        Bond specification (callable or option-free).
    yield_rate : float
        Flat annualized yield used for discount curve calibration.
    volatility : float, optional
        Log-normal short-rate volatility ``sigma`` (default ``0.15`` = 15%).
    steps_per_period : int, optional
        Lattice sub-steps per coupon period (default ``8``).

    Returns
    -------
    tuple[float, float, float]
        ``(callable_dirty_price, option_free_dirty_price, accrued_interest)``.
    """
    if volatility < 0.0:
        raise ValueError(f"volatility cannot be negative, got {volatility}.")
    if steps_per_period < 1:
        raise ValueError(f"steps_per_period must be >= 1, got {steps_per_period}.")

    schedule = generate_cashflow_schedule(bond)
    m = bond.compounding_frequency
    times = schedule.times
    cash_flows = schedule.cash_flows
    ai_0 = schedule.accrued_interest

    if bond.is_zero_coupon:
        t_mat = float(times[0])
        n_steps = max(24, int(round(t_mat * 12)))
        dt = t_mat / n_steps
        u_times = np.linspace(0.0, t_mat, n_steps + 1, dtype=np.float64)
        cf_map = np.zeros(n_steps + 1, dtype=np.float64)
        cf_map[-1] = float(cash_flows[0])
        delta_0 = 0.0
    else:
        dt = 1.0 / (m * steps_per_period)
        n_stub = int(np.floor(float(times[0]) / dt + 1e-9))
        delta_0 = max(0.0, float(times[0]) - n_stub * dt)
        if delta_0 < 1e-9:
            delta_0 = 0.0
        n_steps = n_stub + (len(times) - 1) * steps_per_period
        u_times = delta_0 + np.arange(n_steps + 1, dtype=np.float64) * dt
        cf_map = np.zeros(n_steps + 1, dtype=np.float64)
        for t_cf, cf_val in zip(times, cash_flows, strict=True):
            step_idx = int(np.clip(round((float(t_cf) - delta_0) / dt), 0, n_steps))
            df_exact = _discount_factor_flat(float(t_cf), yield_rate, m)
            df_grid = _discount_factor_flat(float(u_times[step_idx]), yield_rate, m)
            cf_map[step_idx] += float(cf_val) * (df_exact / df_grid)

    p_mkt, step_discounts = _calibrate_bdt_tree(
        u_times=u_times,
        dt=dt,
        yield_rate=yield_rate,
        compounding_freq=m,
        volatility=volatility,
    )

    # Determine first call time in years from settlement
    if bond.is_callable:
        assert bond.first_call_date is not None and bond.call_price is not None
        if bond.first_call_date <= bond.settlement_date:
            t_call = 0.0
        else:
            t_call = year_fraction(
                bond.settlement_date,
                bond.first_call_date,
                bond.day_count,
                frequency=m,
            )
    else:
        t_call = float("inf")

    coupon_amount = 0.0 if bond.is_zero_coupon else bond.face_value * bond.coupon_rate / m

    # Backward induction for option-free and callable simultaneously
    val_opt_free = np.full(n_steps + 1, cf_map[n_steps], dtype=np.float64)
    val_callable = np.full(n_steps + 1, cf_map[n_steps], dtype=np.float64)

    for i in range(n_steps - 1, -1, -1):
        disc_i = step_discounts[i]
        cont_free = disc_i * 0.5 * (val_opt_free[:-1] + val_opt_free[1:])
        cont_call = disc_i * 0.5 * (val_callable[:-1] + val_callable[1:])

        u_i = float(u_times[i])
        if bond.is_callable and u_i >= t_call - 1e-9:
            assert bond.call_price is not None
            ai_i = _accrued_interest_at_tree_time(u_i, times, coupon_amount, ai_0, m)
            dirty_call_cap = bond.call_price + ai_i
            ex_call = np.minimum(cont_call, dirty_call_cap)
        else:
            ex_call = cont_call

        val_opt_free = cont_free + cf_map[i]
        val_callable = ex_call + cf_map[i]

    # Discount across tiny deterministic initial offset delta_0 if present
    p_free_0 = float(val_opt_free[0]) * float(p_mkt[0])
    p_call_0 = float(val_callable[0]) * float(p_mkt[0])

    if bond.is_callable and t_call <= 0.0:
        assert bond.call_price is not None
        p_call_0 = min(p_call_0, bond.call_price + ai_0)

    return p_call_0, p_free_0, float(ai_0)


def analyze_callable_bond(
    bond: Bond,
    yield_rate: float,
    *,
    volatility: float = 0.15,
    bump_bps: float = 25.0,
    steps_per_period: int = 8,
) -> CallableBondResult:
    """Compute callable price, option value, Effective Duration & Effective Convexity.

    Parameters
    ----------
    bond : Bond
        Target bond (callable or option-free).
    yield_rate : float
        Flat annualized yield rate (decimal).
    volatility : float, optional
        Annualized short-rate volatility ``sigma`` (default ``0.15``).
    bump_bps : float, optional
        Parallel yield shift in basis points for effective duration/convexity
        (default ``25.0`` bps).
    steps_per_period : int, optional
        Binomial tree steps per coupon period (default ``8``).

    Returns
    -------
    CallableBondResult
        Full callable pricing, option value, and effective risk summary.
    """
    if bump_bps <= 0.0:
        raise ValueError(f"bump_bps must be positive, got {bump_bps}.")
    dy = bump_bps * 1e-4

    p_call_0, p_free_0, ai_0 = price_bond_on_tree(
        bond, yield_rate, volatility=volatility, steps_per_period=steps_per_period
    )
    p_call_up, p_free_up, _ = price_bond_on_tree(
        bond, yield_rate + dy, volatility=volatility, steps_per_period=steps_per_period
    )
    p_call_dn, p_free_dn, _ = price_bond_on_tree(
        bond, yield_rate - dy, volatility=volatility, steps_per_period=steps_per_period
    )

    eff_dur = (p_call_dn - p_call_up) / (2.0 * p_call_0 * dy)
    eff_conv = (p_call_up + p_call_dn - 2.0 * p_call_0) / (p_call_0 * (dy**2))

    free_eff_dur = (p_free_dn - p_free_up) / (2.0 * p_free_0 * dy)
    free_eff_conv = (p_free_up + p_free_dn - 2.0 * p_free_0) / (p_free_0 * (dy**2))

    return CallableBondResult(
        yield_rate=float(yield_rate),
        volatility=float(volatility),
        callable_dirty_price=float(p_call_0),
        callable_clean_price=float(p_call_0 - ai_0),
        option_free_dirty_price=float(p_free_0),
        option_free_clean_price=float(p_free_0 - ai_0),
        embedded_option_value=float(max(0.0, p_free_0 - p_call_0)),
        accrued_interest=float(ai_0),
        effective_duration=float(eff_dur),
        effective_convexity=float(eff_conv),
        option_free_effective_duration=float(free_eff_dur),
        option_free_effective_convexity=float(free_eff_conv),
    )


def solve_oas(
    bond: Bond,
    market_price: float,
    base_yield: float,
    *,
    volatility: float = 0.15,
    price_type: Literal["clean", "dirty"] = "clean",
    steps_per_period: int = 8,
) -> float:
    """Solve Option-Adjusted Spread (OAS) over ``base_yield`` for a callable bond."""
    schedule = generate_cashflow_schedule(bond)
    target_dirty = (
        market_price + schedule.accrued_interest
        if price_type == "clean"
        else market_price
    )

    def obj(spread: float) -> float:
        p_call, _, _ = price_bond_on_tree(
            bond,
            base_yield + spread,
            volatility=volatility,
            steps_per_period=steps_per_period,
        )
        return p_call - target_dirty

    low = -0.20
    high = 0.50
    m = bond.compounding_frequency
    low = max(low, -m + 0.01 - base_yield)
    while obj(low) < 0.0 and low > -m + 0.005 - base_yield:
        low -= 0.10
    while obj(high) > 0.0 and high < 5.0:
        high *= 2.0

    return float(brentq(obj, low, high, xtol=1e-10))


def callable_price_yield_curve(
    bond: Bond,
    yield_grid: np.ndarray,
    *,
    volatility: float = 0.15,
    bump_bps: float = 25.0,
    steps_per_period: int = 8,
) -> pd.DataFrame:
    """Evaluate callable vs. option-free prices and effective risk over a yield grid."""
    rows: list[dict[str, float]] = []
    for y_val in np.asarray(yield_grid, dtype=np.float64):
        res = analyze_callable_bond(
            bond,
            float(y_val),
            volatility=volatility,
            bump_bps=bump_bps,
            steps_per_period=steps_per_period,
        )
        rows.append(
            {
                "yield_rate": res.yield_rate,
                "yield_pct": res.yield_rate * 100.0,
                "callable_dirty_price": res.callable_dirty_price,
                "callable_clean_price": res.callable_clean_price,
                "option_free_dirty_price": res.option_free_dirty_price,
                "option_free_clean_price": res.option_free_clean_price,
                "embedded_option_value": res.embedded_option_value,
                "effective_duration": res.effective_duration,
                "effective_convexity": res.effective_convexity,
                "option_free_duration": res.option_free_effective_duration,
                "option_free_convexity": res.option_free_effective_convexity,
            }
        )
    return pd.DataFrame(rows)
