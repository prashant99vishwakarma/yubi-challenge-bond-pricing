"""Market data sanity checks and static no-arbitrage validators."""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class CurveValidationReport:
    """Result of market curve validation."""

    curve_id: str
    is_valid: bool
    has_negative_forwards: bool
    min_forward_rate: float
    max_discount_factor: float
    errors: tuple[str, ...]
    warnings: tuple[str, ...]


def validate_curve_nodes(
    curve_id: str,
    tenors: tuple[Decimal, ...],
    discount_factors: tuple[Decimal, ...],
    allow_negative_rates: bool = False,
) -> CurveValidationReport:
    """Validate strictly increasing tenors, positive bounded discount factors, and forward monotonicity."""
    errors: list[str] = []
    warnings: list[str] = []

    if len(tenors) != len(discount_factors):
        errors.append("Tenors and discount_factors length mismatch.")
    if len(tenors) == 0:
        errors.append("Curve must contain at least one node.")

    max_df = 0.0
    min_fwd = float("inf")
    has_neg_fwd = False

    prev_t: Decimal | None = None
    prev_df: Decimal | None = None
    for t, df in zip(tenors, discount_factors):
        t_f = float(t)
        df_f = float(df)
        if not (math.isfinite(t_f) and math.isfinite(df_f)):
            errors.append(f"Non-finite node encountered: t={t}, df={df}.")
            continue
        if t <= Decimal("0"):
            errors.append(f"Tenor must be strictly positive, got {t}.")
        if df <= Decimal("0"):
            errors.append(f"Discount factor must be strictly positive, got {df} at t={t}.")
        if prev_t is not None and t <= prev_t:
            errors.append(f"Tenors must be strictly increasing: {prev_t} >= {t}.")
        max_df = max(max_df, df_f)
        if not allow_negative_rates and df > Decimal("1"):
            errors.append(f"Discount factor > 1.0 ({df}) at t={t} violates positive-rate bound.")

        if prev_t is not None and prev_df is not None and t > prev_t and df > 0 and prev_df > 0:
            fwd = math.log(float(prev_df / df)) / float(t - prev_t)
            min_fwd = min(min_fwd, fwd)
            if fwd < -1e-12:
                has_neg_fwd = True
                msg = f"Implied negative forward rate {fwd:.6f} between t={prev_t} and t={t}."
                if allow_negative_rates:
                    warnings.append(msg)
                else:
                    errors.append(msg)
        elif prev_t is None and t > 0 and df > 0:
            fwd0 = -math.log(df_f) / t_f
            min_fwd = min(min_fwd, fwd0)
            if fwd0 < -1e-12:
                has_neg_fwd = True
                if not allow_negative_rates:
                    errors.append(f"Implied negative spot rate {fwd0:.6f} at t={t}.")

        prev_t = t
        prev_df = df

    if min_fwd == float("inf"):
        min_fwd = 0.0

    return CurveValidationReport(
        curve_id=curve_id,
        is_valid=len(errors) == 0,
        has_negative_forwards=has_neg_fwd,
        min_forward_rate=min_fwd,
        max_discount_factor=max_df,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )
