"""Configuration enums, benchmark bond presets, and default sovereign par yield curves."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import StrEnum

import numpy as np


class DayCountConvention(StrEnum):
    """Supported institutional day-count conventions."""

    THIRTY_360 = "30/360"
    ACT_ACT_ICMA = "ACT/ACT (ICMA)"
    ACT_365 = "ACT/365"
    ACT_360 = "ACT/360"


class MarketCurvePreset(StrEnum):
    """Built-in sovereign par yield curve presets."""

    INDIA_GSEC = "Indian G-Sec Sovereign Curve"
    US_TREASURY = "US Treasury Curve"


DEFAULT_SETTLEMENT_DATE = date(2026, 12, 11)

STANDARD_CURVE_TENORS: tuple[float, ...] = (
    0.5,
    1.0,
    2.0,
    3.0,
    5.0,
    7.0,
    10.0,
    15.0,
    20.0,
    30.0,
)

DEFAULT_KRD_TENORS: tuple[float, ...] = (1.0, 2.0, 5.0, 10.0, 20.0, 30.0)

# Realistic semi-annual par yields (decimals) across STANDARD_CURVE_TENORS
INDIA_GSEC_PAR_YIELDS: tuple[float, ...] = (
    0.0660,  # 0.5Y
    0.0672,  # 1Y
    0.0685,  # 2Y
    0.0695,  # 3Y
    0.0705,  # 5Y
    0.0712,  # 7Y
    0.0718,  # 10Y
    0.0725,  # 15Y
    0.0728,  # 20Y
    0.0732,  # 30Y
)

US_TREASURY_PAR_YIELDS: tuple[float, ...] = (
    0.0420,   # 0.5Y
    0.0422,   # 1Y
    0.0425,   # 2Y
    0.0428,   # 3Y
    0.0432,   # 5Y
    0.0435,   # 7Y
    0.04375,  # 10Y
    0.0450,   # 15Y
    0.0460,   # 20Y
    0.04625,  # 30Y
)


@dataclass(frozen=True)
class BondPreset:
    """Immutable specification for a preset benchmark bond.

    Attributes
    ----------
    name : str
        Human-readable instrument identifier.
    market : str
        Market classification (``"Indian G-Sec"`` or ``"US Treasury"``).
    currency : str
        Display currency symbol (``"₹"`` or ``"$"``).
    face_value : float
        Par / face redemption value.
    coupon_rate : float
        Annual coupon rate as a decimal (e.g., ``0.0718`` for 7.18%).
    settlement_date : date
        Default valuation / settlement date.
    maturity_date : date
        Final principal redemption date.
    frequency : int
        Coupon payments per year (``0``, ``1``, ``2``, or ``4``).
    day_count : DayCountConvention
        Accrual and discounting day-count convention.
    default_ytm : float
        Representative market yield for initial display.
    call_price : float | None
        Optional clean call price (same scale as ``face_value``).
    first_call_date : date | None
        Optional earliest call exercise date.
    """

    name: str
    market: str
    currency: str
    face_value: float
    coupon_rate: float
    settlement_date: date
    maturity_date: date
    frequency: int
    day_count: DayCountConvention
    default_ytm: float
    call_price: float | None = None
    first_call_date: date | None = None


BOND_PRESETS: dict[str, BondPreset] = {
    "7.18% GOI 2033": BondPreset(
        name="7.18% GOI 2033",
        market="Indian G-Sec",
        currency="₹",
        face_value=100.0,
        coupon_rate=0.0718,
        settlement_date=DEFAULT_SETTLEMENT_DATE,
        maturity_date=date(2033, 8, 14),
        frequency=2,
        day_count=DayCountConvention.THIRTY_360,
        default_ytm=0.0712,
    ),
    "7.10% GOI 2034": BondPreset(
        name="7.10% GOI 2034",
        market="Indian G-Sec",
        currency="₹",
        face_value=100.0,
        coupon_rate=0.0710,
        settlement_date=DEFAULT_SETTLEMENT_DATE,
        maturity_date=date(2034, 4, 8),
        frequency=2,
        day_count=DayCountConvention.THIRTY_360,
        default_ytm=0.0715,
    ),
    "7.30% GOI 2053": BondPreset(
        name="7.30% GOI 2053",
        market="Indian G-Sec",
        currency="₹",
        face_value=100.0,
        coupon_rate=0.0730,
        settlement_date=DEFAULT_SETTLEMENT_DATE,
        maturity_date=date(2053, 6, 19),
        frequency=2,
        day_count=DayCountConvention.THIRTY_360,
        default_ytm=0.0732,
    ),
    "5Y Zero-Coupon STRIPS": BondPreset(
        name="5Y Zero-Coupon STRIPS",
        market="Indian G-Sec",
        currency="₹",
        face_value=100.0,
        coupon_rate=0.0,
        settlement_date=DEFAULT_SETTLEMENT_DATE,
        maturity_date=date(2031, 12, 11),
        frequency=0,
        day_count=DayCountConvention.THIRTY_360,
        default_ytm=0.0705,
    ),
    "8.25% Corporate Callable 2032": BondPreset(
        name="8.25% Corporate Callable 2032",
        market="Indian G-Sec",
        currency="₹",
        face_value=100.0,
        coupon_rate=0.0825,
        settlement_date=DEFAULT_SETTLEMENT_DATE,
        maturity_date=date(2032, 12, 11),
        frequency=2,
        day_count=DayCountConvention.THIRTY_360,
        default_ytm=0.0760,
        call_price=100.0,
        first_call_date=date(2029, 12, 11),
    ),
    "4.25% UST 2Y": BondPreset(
        name="4.25% UST 2Y",
        market="US Treasury",
        currency="$",
        face_value=100.0,
        coupon_rate=0.0425,
        settlement_date=DEFAULT_SETTLEMENT_DATE,
        maturity_date=date(2028, 12, 11),
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        default_ytm=0.0425,
    ),
    "4.375% UST 10Y": BondPreset(
        name="4.375% UST 10Y",
        market="US Treasury",
        currency="$",
        face_value=100.0,
        coupon_rate=0.04375,
        settlement_date=DEFAULT_SETTLEMENT_DATE,
        maturity_date=date(2036, 12, 11),
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        default_ytm=0.04375,
    ),
    "4.625% UST 30Y": BondPreset(
        name="4.625% UST 30Y",
        market="US Treasury",
        currency="$",
        face_value=100.0,
        coupon_rate=0.04625,
        settlement_date=DEFAULT_SETTLEMENT_DATE,
        maturity_date=date(2056, 12, 11),
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        default_ytm=0.04625,
    ),
}


def get_par_curve_data(
    preset: MarketCurvePreset | str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return tenors and par yields as NumPy float64 arrays for a curve preset.

    Parameters
    ----------
    preset : MarketCurvePreset | str
        Market curve identifier (``MarketCurvePreset.INDIA_GSEC`` or
        ``MarketCurvePreset.US_TREASURY``).

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        ``(tenors, par_yields)`` arrays of shape ``(10,)``.
    """
    resolved = MarketCurvePreset(preset)
    tenors = np.asarray(STANDARD_CURVE_TENORS, dtype=np.float64)
    if resolved == MarketCurvePreset.INDIA_GSEC:
        yields = np.asarray(INDIA_GSEC_PAR_YIELDS, dtype=np.float64)
    else:
        yields = np.asarray(US_TREASURY_PAR_YIELDS, dtype=np.float64)
    return tenors, yields
