"""Complex fixed-income term-sheet specifications and validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal

from ..core.types import (
    BusinessDayConvention,
    CalendarName,
    DayCountConvention,
    Frequency,
    InstrumentKind,
    ONE,
    StubRule,
    ZERO,
)


@dataclass(frozen=True)
class CouponStep:
    """Coupon rate effective on or after `effective_date`."""

    effective_date: date
    coupon_rate: Decimal  # Annualized decimal rate (e.g. 0.0825 for 8.25%)


@dataclass(frozen=True)
class AmortizationStep:
    """Scheduled principal repayment on or after `payment_date` as fraction of initial notional."""

    payment_date: date
    principal_fraction: Decimal  # e.g., Decimal("0.25") repays 25% of initial notional


@dataclass(frozen=True)
class EmbeddedOptionStep:
    """Call or put exercise event on `exercise_date` at `strike_per_100` clean/dirty strike."""

    exercise_date: date
    strike_per_100: Decimal
    is_call: bool = True


@dataclass(frozen=True)
class FloatingSpec:
    """Floating-rate note convention details."""

    index_name: str = "SOFR"
    spread_bps: Decimal = ZERO
    cap_rate: Decimal | None = None
    floor_rate: Decimal | None = None
    fixing_lag_days: int = 2
    known_fixings: tuple[tuple[date, Decimal], ...] = field(default_factory=tuple)

    def lookup_fixing(self, fixing_date: date) -> Decimal | None:
        for d, r in self.known_fixings:
            if d == fixing_date:
                return r
        return None


@dataclass(frozen=True)
class BondSpec:
    """Immutable, strictly validated term-sheet for fixed-income instruments."""

    bond_id: str
    issue_date: date
    maturity_date: date
    coupon_rate: Decimal
    notional: Decimal = Decimal("100")
    frequency: Frequency = Frequency.SEMI_ANNUAL
    day_count: DayCountConvention = DayCountConvention.ACT_ACT_ICMA
    instrument_kind: InstrumentKind = InstrumentKind.FIXED_BULLET
    dated_date: date | None = None
    first_coupon_date: date | None = None
    penultimate_coupon_date: date | None = None
    accrual_bdc: BusinessDayConvention = BusinessDayConvention.UNADJUSTED
    payment_bdc: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    calendar: CalendarName = CalendarName.WEEKEND_ONLY
    stub_rule: StubRule = StubRule.BACKWARD_SHORT
    end_of_month: bool = True
    settlement_days: int = 1
    ex_dividend_days: int = 0
    redemption_price_per_100: Decimal = Decimal("100")
    coupon_steps: tuple[CouponStep, ...] = field(default_factory=tuple)
    amortization_schedule: tuple[AmortizationStep, ...] = field(default_factory=tuple)
    uniform_amortizing_periods: int = 0  # If > 0 and schedule empty, amortizes evenly over final N periods
    floating_spec: FloatingSpec | None = None
    call_schedule: tuple[EmbeddedOptionStep, ...] = field(default_factory=tuple)
    put_schedule: tuple[EmbeddedOptionStep, ...] = field(default_factory=tuple)
    discount_curve_id: str = "BASE"
    credit_spread_bps: Decimal = ZERO

    def __post_init__(self) -> None:
        eff_dated = self.dated_date or self.issue_date
        if self.maturity_date <= eff_dated:
            raise ValueError(
                f"Bond {self.bond_id}: maturity_date ({self.maturity_date}) must be after dated_date ({eff_dated})."
            )
        if self.notional <= ZERO:
            raise ValueError(f"Bond {self.bond_id}: notional must be positive, got {self.notional}.")
        if self.redemption_price_per_100 <= ZERO:
            raise ValueError(f"Bond {self.bond_id}: redemption_price_per_100 must be positive.")
        if self.settlement_days < 0:
            raise ValueError(f"Bond {self.bond_id}: settlement_days cannot be negative.")
        if self.ex_dividend_days < 0:
            raise ValueError(f"Bond {self.bond_id}: ex_dividend_days cannot be negative.")
        if self.instrument_kind == InstrumentKind.ZERO_COUPON and self.frequency != Frequency.ZERO:
            raise ValueError(f"Bond {self.bond_id}: ZERO_COUPON bond requires Frequency.ZERO.")
        if self.instrument_kind != InstrumentKind.ZERO_COUPON and self.frequency == Frequency.ZERO:
            raise ValueError(f"Bond {self.bond_id}: Frequency.ZERO is only valid for ZERO_COUPON bonds.")
        if self.instrument_kind == InstrumentKind.FLOATING_RATE and self.floating_spec is None:
            raise ValueError(f"Bond {self.bond_id}: FLOATING_RATE instrument requires floating_spec.")
        if self.first_coupon_date is not None:
            if not (eff_dated < self.first_coupon_date <= self.maturity_date):
                raise ValueError(f"Bond {self.bond_id}: first_coupon_date out of bounds.")
        if self.penultimate_coupon_date is not None:
            if not (eff_dated <= self.penultimate_coupon_date < self.maturity_date):
                raise ValueError(f"Bond {self.bond_id}: penultimate_coupon_date out of bounds.")
        if self.amortization_schedule:
            total_frac = sum((s.principal_fraction for s in self.amortization_schedule), ZERO)
            if total_frac > ONE + Decimal("1e-12"):
                raise ValueError(
                    f"Bond {self.bond_id}: amortization fractions sum to {total_frac} (> 1)."
                )

    @property
    def effective_dated_date(self) -> date:
        return self.dated_date if self.dated_date is not None else self.issue_date
