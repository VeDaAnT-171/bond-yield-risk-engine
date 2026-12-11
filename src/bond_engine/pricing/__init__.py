"""Pricing, YTM root-finding, risk sensitivities, callable trees, and yield curves."""

from bond_engine.pricing.callable import (
    CallableBondResult,
    analyze_callable_bond,
    callable_price_yield_curve,
    price_bond_on_tree,
    solve_oas,
)
from bond_engine.pricing.curve import (
    KeyRateDurationReport,
    YieldCurve,
    compute_tent_weights,
)
from bond_engine.pricing.risk import (
    BondRiskMetrics,
    compute_risk_metrics,
    generate_shock_profile,
)
from bond_engine.pricing.ytm import (
    BondPricer,
    BondPricingResult,
    clean_price,
    dirty_price,
    price_bond,
    solve_ytm,
)

__all__ = [
    "BondPricer",
    "BondPricingResult",
    "BondRiskMetrics",
    "CallableBondResult",
    "KeyRateDurationReport",
    "YieldCurve",
    "analyze_callable_bond",
    "callable_price_yield_curve",
    "clean_price",
    "compute_risk_metrics",
    "compute_tent_weights",
    "dirty_price",
    "generate_shock_profile",
    "price_bond",
    "price_bond_on_tree",
    "solve_oas",
    "solve_ytm",
]
