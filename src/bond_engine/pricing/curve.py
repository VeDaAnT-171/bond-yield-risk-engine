"""Par-to-zero bootstrapping, forward curves, Z-spread solver, and Key Rate Durations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from bond_engine.config import (
    DEFAULT_KRD_TENORS,
    MarketCurvePreset,
    get_par_curve_data,
)
from bond_engine.core.bond import Bond
from bond_engine.core.schedule import generate_cashflow_schedule


@dataclass(frozen=True)
class KeyRateDurationReport:
    """Key Rate Duration decomposition and parallel-shift consistency check.

    Attributes
    ----------
    key_tenors : numpy.ndarray
        Key rate pillars in years (e.g., ``[1, 2, 5, 10, 20, 30]``).
    krds : numpy.ndarray
        Key rate duration at each key tenor.
    sum_krds : float
        Sum of all key rate durations.
    effective_duration_parallel : float
        Parallel zero-curve bump effective duration (validation invariant).
    base_dirty_price : float
        Dirty price on the unshifted zero curve.
    base_clean_price : float
        Clean price on the unshifted zero curve.
    """

    key_tenors: np.ndarray
    krds: np.ndarray
    sum_krds: float
    effective_duration_parallel: float
    base_dirty_price: float
    base_clean_price: float

    def to_dataframe(self) -> pd.DataFrame:
        """Return tabular breakdown of KRDs by tenor."""
        labels = [
            f"{int(t)}Y" if t >= 1 else f"{int(t * 12)}M"
            for t in self.key_tenors
        ]
        return pd.DataFrame(
            {
                "tenor_years": self.key_tenors,
                "tenor_label": labels,
                "krd": self.krds,
                "share_pct": (
                    100.0 * self.krds / self.sum_krds
                    if abs(self.sum_krds) > 1e-12
                    else np.zeros_like(self.krds)
                ),
            }
        )


def compute_tent_weights(
    times: np.ndarray,
    key_tenors: np.ndarray,
) -> np.ndarray:
    """Build triangular tent basis matrix ``Phi`` of shape ``(len(key_tenors), len(times))``.

    The leftmost tent stays flat at ``1.0`` for ``t <= K_0`` and the rightmost tent
    stays flat at ``1.0`` for ``t >= K_{-1}`` so that ``sum_k Phi[k, i] == 1.0``
    identically for every cash-flow time ``t_i >= 0``.
    """
    t = np.asarray(times, dtype=np.float64)
    k_arr = np.sort(np.asarray(key_tenors, dtype=np.float64))
    n_keys = len(k_arr)
    weights = np.zeros((n_keys, len(t)), dtype=np.float64)

    if n_keys == 1:
        weights[0, :] = 1.0
        return weights

    for idx, k_val in enumerate(k_arr):
        if idx == 0:
            k_right = k_arr[1]
            w = np.where(
                t <= k_val,
                1.0,
                np.where(t < k_right, (k_right - t) / (k_right - k_val), 0.0),
            )
        elif idx == n_keys - 1:
            k_left = k_arr[idx - 1]
            w = np.where(
                t >= k_val,
                1.0,
                np.where(t > k_left, (t - k_left) / (k_val - k_left), 0.0),
            )
        else:
            k_left = k_arr[idx - 1]
            k_right = k_arr[idx + 1]
            left_slope = np.where(
                (t > k_left) & (t <= k_val), (t - k_left) / (k_val - k_left), 0.0
            )
            right_slope = np.where(
                (t > k_val) & (t < k_right), (k_right - t) / (k_right - k_val), 0.0
            )
            w = left_slope + right_slope
        weights[idx, :] = w

    return weights


class YieldCurve:
    """Bootstrapped sovereign yield curve supporting spot/forward rates, Z-spread, and KRDs.

    Parameters
    ----------
    tenors : array-like
        Par-curve tenors in years (strictly increasing and positive).
    par_yields : array-like
        Annualized par yields (decimals) corresponding to ``tenors``.
    interpolation : {"linear", "cubic"}, optional
        Interpolation scheme for par-curve pre-grid and zero-curve queries
        (default ``"cubic"``).
    compounding_freq : int, optional
        Periodic compounding frequency for par and spot rates (default ``2``).
    """

    def __init__(
        self,
        tenors: np.ndarray | list[float] | tuple[float, ...],
        par_yields: np.ndarray | list[float] | tuple[float, ...],
        *,
        interpolation: Literal["linear", "cubic"] = "cubic",
        compounding_freq: int = 2,
    ) -> None:
        self.tenors = np.asarray(tenors, dtype=np.float64)
        self.par_yields = np.asarray(par_yields, dtype=np.float64)
        if self.tenors.ndim != 1 or len(self.tenors) < 2:
            raise ValueError("tenors must be a 1D sequence with at least 2 points.")
        if self.tenors.shape != self.par_yields.shape:
            raise ValueError("tenors and par_yields must have identical shapes.")
        if np.any(self.tenors <= 0.0) or np.any(np.diff(self.tenors) <= 0.0):
            raise ValueError("tenors must be strictly positive and strictly increasing.")
        if interpolation not in {"linear", "cubic"}:
            raise ValueError(f"interpolation must be 'linear' or 'cubic', got {interpolation!r}.")
        if compounding_freq not in {1, 2, 4}:
            raise ValueError(f"compounding_freq must be in {{1, 2, 4}}, got {compounding_freq}.")

        self.interpolation = interpolation
        self.compounding_freq = compounding_freq
        (
            self.grid_tenors,
            self.grid_par_yields,
            self.grid_zero_rates,
            self.grid_discount_factors,
        ) = self._bootstrap_par_to_zero()
        self._zero_spline = (
            CubicSpline(self.grid_tenors, self.grid_zero_rates, bc_type="natural")
            if self.interpolation == "cubic" and len(self.grid_tenors) >= 4
            else None
        )

    @classmethod
    def from_preset(
        cls,
        preset: MarketCurvePreset | str,
        *,
        interpolation: Literal["linear", "cubic"] = "cubic",
        compounding_freq: int = 2,
    ) -> YieldCurve:
        """Construct a bootstrapped ``YieldCurve`` from a built-in sovereign curve preset."""
        tenors, par_yields = get_par_curve_data(preset)
        return cls(
            tenors=tenors,
            par_yields=par_yields,
            interpolation=interpolation,
            compounding_freq=compounding_freq,
        )

    def _interpolate_par(self, query_tenors: np.ndarray) -> np.ndarray:
        """Interpolate par yields onto uniform bootstrap steps."""
        if self.interpolation == "cubic" and len(self.tenors) >= 4:
            cs = CubicSpline(self.tenors, self.par_yields, bc_type="natural")
            clipped = np.clip(query_tenors, self.tenors[0], self.tenors[-1])
            return np.asarray(cs(clipped), dtype=np.float64)
        return np.asarray(
            np.interp(query_tenors, self.tenors, self.par_yields), dtype=np.float64
        )

    def _bootstrap_par_to_zero(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Bootstrap exact discount factors and zero rates on uniform ``1/m`` grid."""
        m = self.compounding_freq
        max_t = float(self.tenors[-1])
        n_steps = int(round(max_t * m))
        grid_t = np.arange(1, n_steps + 1, dtype=np.float64) / float(m)
        grid_par = self._interpolate_par(grid_t)

        dfs = np.zeros(n_steps, dtype=np.float64)
        cum_df = 0.0
        for idx in range(n_steps):
            c_period = grid_par[idx] / float(m)
            df_i = (1.0 - c_period * cum_df) / (1.0 + c_period)
            if df_i <= 0.0:
                raise ValueError(
                    f"Non-positive discount factor ({df_i:.6f}) at tenor {grid_t[idx]}Y."
                )
            dfs[idx] = df_i
            cum_df += df_i

        zeros = float(m) * (dfs ** (-1.0 / (float(m) * grid_t)) - 1.0)
        return grid_t, grid_par, zeros, dfs

    def par_rate(self, t: float | np.ndarray) -> np.ndarray | float:
        """Evaluate interpolated par yield at tenor(s) ``t``."""
        scalar = np.ndim(t) == 0
        t_arr = np.atleast_1d(np.asarray(t, dtype=np.float64))
        vals = self._interpolate_par(t_arr)
        return float(vals[0]) if scalar else vals

    def zero_rate(self, t: float | np.ndarray) -> np.ndarray | float:
        """Evaluate bootstrapped periodic zero/spot rate ``z(t)`` at tenor(s) ``t``."""
        scalar = np.ndim(t) == 0
        t_arr = np.atleast_1d(np.asarray(t, dtype=np.float64))
        if np.any(t_arr < 0.0):
            raise ValueError("Tenor t must be non-negative.")

        clipped = np.clip(t_arr, self.grid_tenors[0], self.grid_tenors[-1])
        if self._zero_spline is not None:
            vals = np.asarray(self._zero_spline(clipped), dtype=np.float64)
        else:
            vals = np.asarray(
                np.interp(clipped, self.grid_tenors, self.grid_zero_rates),
                dtype=np.float64,
            )
        return float(vals[0]) if scalar else vals

    def discount_factor(
        self,
        t: float | np.ndarray,
        *,
        spread: float = 0.0,
        rate_shifts: np.ndarray | float = 0.0,
    ) -> np.ndarray | float:
        """Compute discount factor ``(1 + (z(t) + spread + shift)/m)^(-m * t)``."""
        scalar = np.ndim(t) == 0
        t_arr = np.atleast_1d(np.asarray(t, dtype=np.float64))
        z_arr = np.atleast_1d(np.asarray(self.zero_rate(t_arr), dtype=np.float64))
        m = float(self.compounding_freq)
        eff_rates = z_arr + spread + rate_shifts
        if np.any(1.0 + eff_rates / m <= 0.0):
            raise ValueError("Discounting rate leads to non-positive (1 + r/m).")
        dfs = np.where(t_arr == 0.0, 1.0, (1.0 + eff_rates / m) ** (-m * t_arr))
        return float(dfs[0]) if scalar else dfs

    def forward_rate(self, t1: float, t2: float) -> float:
        """Compute periodic implied forward rate ``f(t1, t2)`` between ``t1`` and ``t2``."""
        if t1 < 0.0 or t2 <= t1:
            raise ValueError(f"Require 0 <= t1 < t2, got t1={t1}, t2={t2}.")
        df1 = float(self.discount_factor(t1))
        df2 = float(self.discount_factor(t2))
        m = float(self.compounding_freq)
        dt = t2 - t1
        return float(m * ((df1 / df2) ** (1.0 / (m * dt)) - 1.0))

    def instantaneous_forward_rate(self, t: float | np.ndarray) -> np.ndarray | float:
        """Compute instantaneous forward rate ``-d ln DF(t) / dt`` via central difference."""
        scalar = np.ndim(t) == 0
        t_arr = np.atleast_1d(np.asarray(t, dtype=np.float64))
        h = 1e-4
        out = np.empty_like(t_arr)
        for idx, t_val in enumerate(t_arr):
            if t_val <= h:
                df_a = float(self.discount_factor(0.0))
                df_b = float(self.discount_factor(h))
                out[idx] = -(np.log(df_b) - np.log(df_a)) / h
            else:
                df_plus = float(self.discount_factor(t_val + h))
                df_minus = float(self.discount_factor(t_val - h))
                out[idx] = -(np.log(df_plus) - np.log(df_minus)) / (2.0 * h)
        return float(out[0]) if scalar else out

    def to_dataframe(self, tenors: np.ndarray | None = None) -> pd.DataFrame:
        """Export Par, Zero Spot, Periodic Forward, and Instantaneous Forward curves."""
        query = (
            self.tenors
            if tenors is None
            else np.asarray(tenors, dtype=np.float64)
        )
        par_vals = np.atleast_1d(np.asarray(self.par_rate(query), dtype=np.float64))
        zero_vals = np.atleast_1d(np.asarray(self.zero_rate(query), dtype=np.float64))
        inst_fwd = np.atleast_1d(
            np.asarray(self.instantaneous_forward_rate(query), dtype=np.float64)
        )
        dfs = np.atleast_1d(np.asarray(self.discount_factor(query), dtype=np.float64))

        # 6M forward starting at each tenor t -> f(t, t + 0.5)
        fwd_6m = np.array([self.forward_rate(float(t), float(t) + 0.5) for t in query])
        return pd.DataFrame(
            {
                "tenor_years": query,
                "par_yield": par_vals,
                "zero_rate": zero_vals,
                "forward_6m": fwd_6m,
                "instantaneous_forward": inst_fwd,
                "discount_factor": dfs,
            }
        )

    def dirty_price(
        self,
        bond: Bond,
        *,
        z_spread: float = 0.0,
        rate_shifts: np.ndarray | float = 0.0,
    ) -> float:
        """Price a bond on this zero curve plus optional Z-spread or tenor shifts."""
        schedule = generate_cashflow_schedule(bond)
        dfs = np.asarray(
            self.discount_factor(
                schedule.times,
                spread=z_spread,
                rate_shifts=rate_shifts,
            ),
            dtype=np.float64,
        )
        return float(np.sum(schedule.cash_flows * dfs))

    def clean_price(
        self,
        bond: Bond,
        *,
        z_spread: float = 0.0,
        rate_shifts: np.ndarray | float = 0.0,
    ) -> float:
        """Compute clean bond price on this zero curve."""
        schedule = generate_cashflow_schedule(bond)
        dirty = self.dirty_price(bond, z_spread=z_spread, rate_shifts=rate_shifts)
        return float(dirty - schedule.accrued_interest)

    def solve_z_spread(
        self,
        bond: Bond,
        target_price: float,
        *,
        price_type: Literal["clean", "dirty"] = "clean",
        tol: float = 1e-10,
        max_iter: int = 50,
    ) -> float:
        """Solve constant Z-spread ``s`` over the zero curve to match ``target_price``."""
        if price_type not in {"clean", "dirty"}:
            raise ValueError(f"price_type must be 'clean' or 'dirty', got {price_type!r}.")
        schedule = generate_cashflow_schedule(bond)
        target_dirty = (
            target_price + schedule.accrued_interest
            if price_type == "clean"
            else target_price
        )
        if target_dirty <= 0.0:
            raise ValueError("Target dirty price must be positive.")

        m = float(self.compounding_freq)
        z_vec = np.atleast_1d(
            np.asarray(self.zero_rate(schedule.times), dtype=np.float64)
        )

        def price_and_deriv(s_val: float) -> tuple[float, float]:
            bases = 1.0 + (z_vec + s_val) / m
            if np.any(bases <= 0.0):
                raise ValueError("Spread makes discounting base <= 0.")
            dfs = bases ** (-m * schedule.times)
            p_val = float(np.sum(schedule.cash_flows * dfs))
            dp_ds = float(
                -np.sum(
                    schedule.times * schedule.cash_flows * (bases ** (-m * schedule.times - 1.0))
                )
            )
            return p_val, dp_ds

        s_k = 0.0
        for _ in range(max_iter):
            p_k, dp_ds = price_and_deriv(s_k)
            err = p_k - target_dirty
            if abs(err) < tol:
                return float(s_k)
            if abs(dp_ds) < 1e-14:
                break
            s_next = s_k - err / dp_ds
            if np.any(1.0 + (z_vec + s_next) / m <= 1e-6) or abs(s_next - s_k) > 1.0:
                break
            s_k = float(s_next)

        min_valid_s = float(-np.min(z_vec) - m + 1e-4)

        def obj(s_val: float) -> float:
            bases = 1.0 + (z_vec + s_val) / m
            pv = float(np.sum(schedule.cash_flows * (bases ** (-m * schedule.times))))
            return pv - target_dirty

        low = max(min_valid_s, -0.50)
        while obj(low) < 0.0 and low > min_valid_s:
            low = 0.5 * (low + min_valid_s)
        high = 0.50
        while obj(high) > 0.0 and high < 20.0:
            high *= 2.0

        return float(brentq(obj, low, high, xtol=1e-13, rtol=1e-13))

    def key_rate_durations(
        self,
        bond: Bond,
        *,
        key_tenors: tuple[float, ...] | list[float] | np.ndarray = DEFAULT_KRD_TENORS,
        z_spread: float = 0.0,
        bump_bps: float = 1.0,
    ) -> KeyRateDurationReport:
        """Compute Key Rate Durations via triangular tent shifts on the zero curve.

        Parameters
        ----------
        bond : Bond
            Target bond instrument.
        key_tenors : array-like, optional
            Key pillars in years (default ``(1, 2, 5, 10, 20, 30)``).
        z_spread : float, optional
            Optional constant Z-spread over zero curve (default ``0.0``).
        bump_bps : float, optional
            Shift amplitude in basis points (default ``1.0`` bp).

        Returns
        -------
        KeyRateDurationReport
            Individual KRDs, sum of KRDs, and parallel Effective Duration check.
        """
        schedule = generate_cashflow_schedule(bond)
        k_arr = np.sort(np.asarray(key_tenors, dtype=np.float64))
        dy = bump_bps * 1e-4

        p0_dirty = self.dirty_price(bond, z_spread=z_spread)
        p0_clean = p0_dirty - schedule.accrued_interest

        # Parallel shift Effective Duration on the zero curve
        p_par_up = self.dirty_price(bond, z_spread=z_spread + dy)
        p_par_dn = self.dirty_price(bond, z_spread=z_spread - dy)
        eff_dur_parallel = (p_par_dn - p_par_up) / (2.0 * p0_dirty * dy)

        tent_matrix = compute_tent_weights(schedule.times, k_arr)
        krds = np.zeros(len(k_arr), dtype=np.float64)
        for idx in range(len(k_arr)):
            shift_vec = dy * tent_matrix[idx]
            p_up = self.dirty_price(bond, z_spread=z_spread, rate_shifts=shift_vec)
            p_dn = self.dirty_price(bond, z_spread=z_spread, rate_shifts=-shift_vec)
            krds[idx] = (p_dn - p_up) / (2.0 * p0_dirty * dy)

        return KeyRateDurationReport(
            key_tenors=k_arr,
            krds=krds,
            sum_krds=float(np.sum(krds)),
            effective_duration_parallel=float(eff_dur_parallel),
            base_dirty_price=float(p0_dirty),
            base_clean_price=float(p0_clean),
        )

    def scenario_reprice(
        self,
        bond: Bond,
        tenor_shifts_bps: dict[float, float],
        *,
        z_spread: float = 0.0,
    ) -> dict[str, float]:
        """Reprice a bond under an arbitrary non-parallel curve twist scenario.

        Parameters
        ----------
        bond : Bond
            Target bond instrument.
        tenor_shifts_bps : dict[float, float]
            Mapping from key tenor (years) to yield shift in basis points.
        z_spread : float, optional
            Base Z-spread on the curve.

        Returns
        -------
        dict[str, float]
            Base price, shocked price, P&L amount, and percentage return.
        """
        if not tenor_shifts_bps:
            raise ValueError("tenor_shifts_bps cannot be empty.")

        sorted_tenors = np.array(sorted(tenor_shifts_bps.keys()), dtype=np.float64)
        sorted_shifts = np.array(
            [tenor_shifts_bps[t] * 1e-4 for t in sorted_tenors], dtype=np.float64
        )
        schedule = generate_cashflow_schedule(bond)
        cf_shifts = np.interp(schedule.times, sorted_tenors, sorted_shifts)

        p_base = self.dirty_price(bond, z_spread=z_spread)
        p_shocked = self.dirty_price(bond, z_spread=z_spread, rate_shifts=cf_shifts)
        pnl = p_shocked - p_base
        return {
            "base_dirty_price": float(p_base),
            "shocked_dirty_price": float(p_shocked),
            "pnl": float(pnl),
            "pct_change": float(pnl / p_base),
        }
