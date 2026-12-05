"""Core precision contexts, enumerations, and immutable domain primitives."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Context, Decimal, ROUND_HALF_EVEN
from enum import Enum


# Deterministic 50-digit IEEE/decimal oracle context with banker's rounding.
DECIMAL_PRECISION = 50
ORACLE_CTX = Context(prec=DECIMAL_PRECISION, rounding=ROUND_HALF_EVEN)
CENT_QUANT = Decimal("0.01")
PRICE_QUANT = Decimal("0.00000001")  # 8-decimal institutional clean-price precision
ZERO = Decimal("0")
ONE = Decimal("1")
HUNDRED = Decimal("100")


def to_dec(value: Decimal | int | float | str) -> Decimal:
    """Convert numeric values deterministically into Decimal."""
    if isinstance(value, Decimal):
        return value
    if isinstance(value, (int, str)):
        return Decimal(value)
    # Convert float via repr/str to avoid binary float noise when user passes literals.
    return Decimal(str(value))


def dec_exp(x: Decimal) -> Decimal:
    """High-precision exponential under ORACLE_CTX."""
    return ORACLE_CTX.exp(x)


def dec_ln(x: Decimal) -> Decimal:
    """High-precision natural logarithm under ORACLE_CTX."""
    return ORACLE_CTX.ln(x)


def dec_pow(base: Decimal, exp: Decimal) -> Decimal:
    """High-precision power base**exp under ORACLE_CTX."""
    if base == ZERO:
        return ZERO if exp > ZERO else ONE
    return ORACLE_CTX.power(base, exp)


def quantize_price(value: Decimal, quantum: Decimal = PRICE_QUANT) -> Decimal:
    """Quantize output price deterministically using ROUND_HALF_EVEN."""
    return value.quantize(quantum, rounding=ROUND_HALF_EVEN)


class DayCountConvention(str, Enum):
    ACT_360 = "ACT/360"
    ACT_365_FIXED = "ACT/365F"
    ACT_365_L = "ACT/365L"
    ACT_ACT_ISDA = "ACT/ACT_ISDA"
    ACT_ACT_ICMA = "ACT/ACT_ICMA"
    THIRTY_360_US = "30/360_US"
    THIRTY_E_360 = "30E/360"
    THIRTY_E_360_ISDA = "30E/360_ISDA"


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"


class CalendarName(str, Enum):
    WEEKEND_ONLY = "WEEKEND_ONLY"
    IN_MUMBAI = "IN_MUMBAI"
    US_FED = "US_FED"
    TARGET2 = "TARGET2"


class Frequency(int, Enum):
    ZERO = 0
    ANNUAL = 1
    SEMI_ANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12

    @property
    def months_per_period(self) -> int:
        if self == Frequency.ZERO:
            return 0
        return 12 // int(self.value)


class StubRule(str, Enum):
    BACKWARD_SHORT = "BACKWARD_SHORT"
    BACKWARD_LONG = "BACKWARD_LONG"
    FORWARD_SHORT = "FORWARD_SHORT"
    FORWARD_LONG = "FORWARD_LONG"


class InstrumentKind(str, Enum):
    FIXED_BULLET = "FIXED_BULLET"
    ZERO_COUPON = "ZERO_COUPON"
    FLOATING_RATE = "FLOATING_RATE"
    AMORTIZING = "AMORTIZING"
    STEP_UP = "STEP_UP"
    CALLABLE = "CALLABLE"
    PUTTABLE = "PUTTABLE"


class CompoundingConvention(str, Enum):
    CONTINUOUS = "CONTINUOUS"
    PERIODIC = "PERIODIC"
    ANNUAL = "ANNUAL"
    SIMPLE = "SIMPLE"


class CurveInterpolation(str, Enum):
    LOG_LINEAR_DF = "LOG_LINEAR_DF"
    PCHIP_ZERO = "PCHIP_ZERO"
    LINEAR_ZERO = "LINEAR_ZERO"
    NELSON_SIEGEL_SVENSSON = "NELSON_SIEGEL_SVENSSON"


@dataclass(frozen=True)
class ValuationResult:
    """Deterministic pricing & risk output for a single bond."""

    bond_id: str
    dirty_price: Decimal
    clean_price: Decimal
    accrued_interest: Decimal
    dirty_price_par100: Decimal
    clean_price_par100: Decimal
    accrued_par100: Decimal
    ytm: Decimal | None
    z_spread_bps: Decimal | None
    oas_bps: Decimal | None
    macaulay_duration: Decimal
    modified_duration: Decimal
    effective_duration: Decimal | None
    convexity: Decimal
    dv01_per_100: Decimal
    key_rate_durations: dict[str, Decimal]
    is_ex_dividend: bool
    cashflow_count: int
