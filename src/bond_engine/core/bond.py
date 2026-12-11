"""Immutable Bond instrument representation and preset constructor."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date

from bond_engine.config import BOND_PRESETS, BondPreset, DayCountConvention


@dataclass(frozen=True)
class Bond:
    """Immutable fixed-income bond specification.

    Supports fixed-coupon bonds, zero-coupon bonds (``frequency=0``), and
    callable bonds with an optional clean call price and first call date.

    Attributes
    ----------
    face_value : float
        Principal redemption amount at maturity (typically ``100.0`` or ``1000.0``).
    coupon_rate : float
        Annual coupon rate expressed as a decimal (e.g., ``0.0718`` for 7.18%).
    maturity_date : datetime.date
        Final maturity / principal repayment date.
    settlement_date : datetime.date
        Valuation / settlement date.
    frequency : int
        Annual coupon payment frequency: ``0`` (zero-coupon), ``1`` (annual),
        ``2`` (semi-annual), or ``4`` (quarterly).
    day_count : DayCountConvention
        Accrual and discounting day-count convention.
    currency : str
        Currency symbol for reporting and visualization (e.g., ``"₹"`` or ``"$"``).
    name : str
        Instrument label or ticker.
    call_price : float | None
        Optional clean call price on the same scale as ``face_value``.
    first_call_date : datetime.date | None
        Optional earliest date on which the issuer may call the bond.
    issue_date : datetime.date | None
        Optional original issue date for short first-coupon accrual bounding.
    """

    face_value: float = 100.0
    coupon_rate: float = 0.0
    maturity_date: date = date(2033, 8, 14)
    settlement_date: date = date(2026, 12, 11)
    frequency: int = 2
    day_count: DayCountConvention = DayCountConvention.THIRTY_360
    currency: str = "₹"
    name: str = "Custom Bond"
    call_price: float | None = None
    first_call_date: date | None = None
    issue_date: date | None = None

    def __post_init__(self) -> None:
        if self.face_value <= 0.0:
            raise ValueError(f"face_value must be strictly positive, got {self.face_value}.")
        if self.coupon_rate < 0.0:
            raise ValueError(f"coupon_rate cannot be negative, got {self.coupon_rate}.")
        if self.frequency not in {0, 1, 2, 4}:
            raise ValueError(
                f"frequency must be in {{0, 1, 2, 4}}, got {self.frequency}."
            )
        if self.frequency == 0 and abs(self.coupon_rate) > 1e-12:
            raise ValueError(
                "Zero-coupon bond (frequency=0) must have coupon_rate == 0.0."
            )
        if self.maturity_date <= self.settlement_date:
            raise ValueError(
                f"maturity_date ({self.maturity_date}) must be strictly after "
                f"settlement_date ({self.settlement_date})."
            )
        if self.issue_date is not None and self.settlement_date < self.issue_date:
            raise ValueError(
                f"settlement_date ({self.settlement_date}) cannot precede "
                f"issue_date ({self.issue_date})."
            )
        if not isinstance(self.day_count, DayCountConvention):
            object.__setattr__(self, "day_count", DayCountConvention(self.day_count))
        if self.call_price is not None and self.call_price <= 0.0:
            raise ValueError(f"call_price must be strictly positive, got {self.call_price}.")
        if self.first_call_date is not None and self.first_call_date > self.maturity_date:
            raise ValueError(
                f"first_call_date ({self.first_call_date}) cannot be after "
                f"maturity_date ({self.maturity_date})."
            )
        if (self.call_price is None) ^ (self.first_call_date is None):
            raise ValueError(
                "Both call_price and first_call_date must be provided together for callable bonds."
            )

    @property
    def is_zero_coupon(self) -> bool:
        """Return ``True`` if the bond pays no periodic coupons."""
        return self.frequency == 0 or abs(self.coupon_rate) <= 1e-12

    @property
    def is_callable(self) -> bool:
        """Return ``True`` if the bond carries an embedded issuer call option."""
        return self.call_price is not None and self.first_call_date is not None

    @property
    def compounding_frequency(self) -> int:
        """Return effective yield compounding frequency (semi-annual ``2`` for zeros)."""
        return 2 if self.frequency == 0 else self.frequency

    @property
    def annual_coupon(self) -> float:
        """Return annual cash coupon amount."""
        return self.face_value * self.coupon_rate

    def with_updates(self, **changes: object) -> Bond:
        """Return a new ``Bond`` instance with specified fields updated."""
        return replace(self, **changes)

    @classmethod
    def from_preset(
        cls,
        preset_name: str,
        *,
        face_value: float | None = None,
        settlement_date: date | None = None,
    ) -> Bond:
        """Construct a ``Bond`` from a named benchmark preset in ``config.BOND_PRESETS``.

        Parameters
        ----------
        preset_name : str
            Key in ``BOND_PRESETS`` (e.g., ``"7.18% GOI 2033"`` or ``"4.375% UST 10Y"``).
        face_value : float | None, optional
            Override default face value (e.g., ``1000.0``). If provided for a
            callable preset, ``call_price`` is scaled proportionally.
        settlement_date : datetime.date | None, optional
            Override default valuation date.

        Returns
        -------
        Bond
            Constructed immutable bond instance.
        """
        if preset_name not in BOND_PRESETS:
            available = ", ".join(BOND_PRESETS.keys())
            raise KeyError(f"Unknown bond preset {preset_name!r}. Available: {available}")

        preset: BondPreset = BOND_PRESETS[preset_name]
        target_face = preset.face_value if face_value is None else float(face_value)
        scale = target_face / preset.face_value
        call_px = preset.call_price * scale if preset.call_price is not None else None
        return cls(
            face_value=target_face,
            coupon_rate=preset.coupon_rate,
            maturity_date=preset.maturity_date,
            settlement_date=settlement_date or preset.settlement_date,
            frequency=preset.frequency,
            day_count=preset.day_count,
            currency=preset.currency,
            name=preset.name,
            call_price=call_px,
            first_call_date=preset.first_call_date,
        )
