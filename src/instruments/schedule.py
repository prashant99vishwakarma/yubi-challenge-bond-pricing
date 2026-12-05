"""Deterministic cash-flow schedule builder supporting stubs, EOM, FRNs, steps, and amortization."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from ..core.calendar import HolidayCalendar, add_months, is_end_of_month
from ..core.daycount import year_fraction
from ..core.types import (
    Frequency,
    HUNDRED,
    InstrumentKind,
    ORACLE_CTX,
    ONE,
    StubRule,
    ZERO,
)
from .termsheet import BondSpec


@dataclass(frozen=True)
class CashFlowEvent:
    """Single deterministic coupon/principal cash-flow leg."""

    period_index: int
    unadjusted_start: date
    unadjusted_end: date
    accrual_start: date
    accrual_end: date
    payment_date: date
    ref_start: date
    ref_end: date
    day_count_fraction: Decimal
    coupon_rate: Decimal
    notional_start: Decimal
    coupon_amount: Decimal
    principal_amount: Decimal
    total_amount: Decimal
    is_stub: bool
    is_final: bool


@dataclass(frozen=True)
class CashFlowSchedule:
    """Complete itemized cash-flow schedule and settlement accrued state."""

    bond_id: str
    events: tuple[CashFlowEvent, ...]
    calendar: HolidayCalendar

    def accrued_interest(
        self,
        settlement_date: date,
        bond: BondSpec,
    ) -> tuple[Decimal, bool, CashFlowEvent | None]:
        """Compute exact accrued interest and ex-dividend flag at `settlement_date`.

        Returns (accrued_amount, is_ex_dividend, active_event).
        """
        if bond.instrument_kind == InstrumentKind.ZERO_COUPON or not self.events:
            return ZERO, False, None

        if settlement_date <= self.events[0].accrual_start or settlement_date >= self.events[-1].accrual_end:
            return ZERO, False, None

        active_event: CashFlowEvent | None = None
        for ev in self.events:
            if ev.accrual_start <= settlement_date < ev.accrual_end:
                active_event = ev
                break

        if active_event is None:
            return ZERO, False, None

        # Ex-dividend check: if settlement_date is strictly inside the ex-div window
        # before the coupon's payment/accrual end date, seller retains the coupon.
        is_ex_div = False
        if bond.ex_dividend_days > 0:
            ex_div_cutoff = self.calendar.calendar_days_subtract_business_days(
                active_event.payment_date, bond.ex_dividend_days
            )
            if settlement_date >= ex_div_cutoff:
                is_ex_div = True

        # Compute accrued fraction using exact convention + reference dates.
        alpha_accrued = year_fraction(
            active_event.accrual_start,
            settlement_date,
            bond.day_count,
            ref_start=active_event.ref_start,
            ref_end=active_event.ref_end,
            freq=bond.frequency,
            termination_date=bond.maturity_date,
            is_last_period=active_event.is_final,
        )

        if is_ex_div:
            # Negative accrued interest preserves Clean + Accrued == Dirty when next coupon is excluded.
            alpha_remaining = ORACLE_CTX.subtract(active_event.day_count_fraction, alpha_accrued)
            neg_accrued = -ORACLE_CTX.multiply(
                ORACLE_CTX.multiply(active_event.notional_start, active_event.coupon_rate),
                alpha_remaining,
            )
            return neg_accrued, True, active_event

        accrued = ORACLE_CTX.multiply(
            ORACLE_CTX.multiply(active_event.notional_start, active_event.coupon_rate),
            alpha_accrued,
        )
        return accrued, False, active_event


def _generate_unadjusted_dates(bond: BondSpec) -> list[tuple[date, date, date, date, bool]]:
    """Generate list of (unadj_start, unadj_end, ref_start, ref_end, is_stub)."""
    dated = bond.effective_dated_date
    maturity = bond.maturity_date

    if bond.frequency == Frequency.ZERO:
        return [(dated, maturity, dated, maturity, False)]

    months = bond.frequency.months_per_period
    preserve_eom = bond.end_of_month and (is_end_of_month(maturity) or is_end_of_month(dated))

    # Build unadjusted boundary dates.
    if bond.stub_rule in (StubRule.BACKWARD_SHORT, StubRule.BACKWARD_LONG):
        anchor_end = bond.penultimate_coupon_date if bond.penultimate_coupon_date is not None else maturity
        anchor_start = bond.first_coupon_date if bond.first_coupon_date is not None else dated

        dates_rev: list[date] = []
        if bond.penultimate_coupon_date is not None:
            dates_rev.append(maturity)
        cur = anchor_end
        dates_rev.append(cur)
        idx = 1
        while True:
            nxt = add_months(anchor_end, -months * idx, preserve_eom=preserve_eom)
            if nxt <= anchor_start:
                break
            dates_rev.append(nxt)
            idx += 1

        if bond.stub_rule == StubRule.BACKWARD_LONG and len(dates_rev) >= 2 and dates_rev[-1] != dated:
            # Merge initial short stub into long first coupon period (unless explicit first_coupon_date).
            if bond.first_coupon_date is None and len(dates_rev) >= 2:
                dates_rev.pop()
        if dates_rev[-1] != dated:
            dates_rev.append(dated)
        dates = list(reversed(dates_rev))
    else:
        # FORWARD_SHORT / FORWARD_LONG
        anchor_start = bond.first_coupon_date if bond.first_coupon_date is not None else dated
        anchor_end = bond.penultimate_coupon_date if bond.penultimate_coupon_date is not None else maturity

        dates = []
        if bond.first_coupon_date is not None:
            dates.append(dated)
        cur = anchor_start
        dates.append(cur)
        idx = 1
        while True:
            nxt = add_months(anchor_start, months * idx, preserve_eom=preserve_eom)
            if nxt >= anchor_end:
                break
            dates.append(nxt)
            idx += 1

        if bond.stub_rule == StubRule.FORWARD_LONG and len(dates) >= 2 and dates[-1] != maturity:
            if bond.penultimate_coupon_date is None:
                dates.pop()
        if dates[-1] != maturity:
            dates.append(maturity)

    # Deduplicate while preserving strict order.
    deduped: list[date] = []
    for d in dates:
        if not deduped or d > deduped[-1]:
            deduped.append(d)

    periods: list[tuple[date, date, date, date, bool]] = []
    n = len(deduped) - 1
    for i in range(n):
        u_start = deduped[i]
        u_end = deduped[i + 1]
        # Determine whether period is regular vs stub by checking step back/forward.
        expected_end = add_months(u_start, months, preserve_eom=preserve_eom)
        expected_start = add_months(u_end, -months, preserve_eom=preserve_eom)
        is_stub = (u_end != expected_end) and (u_start != expected_start)

        if not is_stub:
            ref_start, ref_end = u_start, u_end
        elif i == 0:
            # First stub: reference period rolls backward from u_end (quasi-coupon end).
            ref_end = u_end
            ref_start = add_months(u_end, -months, preserve_eom=preserve_eom)
            # If long stub, quasi-periods start at u_start and roll backward inside daycount.py
            if u_start < ref_start:
                ref_start = u_start
        else:
            # Last stub: reference period rolls forward from u_start.
            ref_start = u_start
            ref_end = add_months(u_start, months, preserve_eom=preserve_eom)
            if u_end > ref_end:
                ref_end = u_end

        periods.append((u_start, u_end, ref_start, ref_end, is_stub))

    return periods


def _resolve_step_coupon(bond: BondSpec, accrual_start: date) -> Decimal:
    if not bond.coupon_steps:
        return bond.coupon_rate
    rate = bond.coupon_rate
    for step in sorted(bond.coupon_steps, key=lambda s: s.effective_date):
        if step.effective_date <= accrual_start:
            rate = step.coupon_rate
        else:
            break
    return rate


def build_schedule(
    bond: BondSpec,
    forward_rate_lookup=None,
    valuation_date: date | None = None,
) -> CashFlowSchedule:
    """Build deterministic cash-flow schedule for a BondSpec.

    Args:
        bond: Immutable term-sheet specification.
        forward_rate_lookup: Optional callable(fixing_date, acc_start, acc_end, alpha) -> Decimal
            used to project unknown floating coupons.
        valuation_date: Reference date to distinguish historical fixings vs projected forwards.
    """
    cal = HolidayCalendar(bond.calendar)
    raw_periods = _generate_unadjusted_dates(bond)
    total_periods = len(raw_periods)

    # Precompute amortization principal amounts mapped to period index.
    amort_by_idx: dict[int, Decimal] = {}
    if bond.amortization_schedule:
        remaining = bond.notional
        sorted_amort = sorted(bond.amortization_schedule, key=lambda s: s.payment_date)
        # Assign each amortization step to the first period whose unadj_end >= step.payment_date.
        for step in sorted_amort:
            amt = ORACLE_CTX.multiply(bond.notional, step.principal_fraction)
            placed = False
            for idx, (_, u_end, _, _, _) in enumerate(raw_periods):
                if u_end >= step.payment_date:
                    amort_by_idx[idx] = ORACLE_CTX.add(amort_by_idx.get(idx, ZERO), amt)
                    placed = True
                    break
            if not placed:
                last_idx = total_periods - 1
                amort_by_idx[last_idx] = ORACLE_CTX.add(amort_by_idx.get(last_idx, ZERO), amt)
    elif bond.uniform_amortizing_periods > 0:
        n_amort = min(bond.uniform_amortizing_periods, total_periods)
        start_idx = total_periods - n_amort
        per_period = ORACLE_CTX.divide(bond.notional, Decimal(n_amort))
        running = ZERO
        for idx in range(start_idx, total_periods):
            if idx == total_periods - 1:
                amort_by_idx[idx] = ORACLE_CTX.subtract(bond.notional, running)
            else:
                amort_by_idx[idx] = per_period
                running = ORACLE_CTX.add(running, per_period)

    redemption_multiplier = ORACLE_CTX.divide(bond.redemption_price_per_100, HUNDRED)
    notional_rem = bond.notional
    events: list[CashFlowEvent] = []

    for idx, (u_start, u_end, ref_start, ref_end, is_stub) in enumerate(raw_periods):
        is_final = idx == (total_periods - 1)
        acc_start = cal.adjust(u_start, bond.accrual_bdc)
        acc_end = cal.adjust(u_end, bond.accrual_bdc)
        pay_date = cal.adjust(u_end, bond.payment_bdc)

        alpha = year_fraction(
            acc_start,
            acc_end,
            bond.day_count,
            ref_start=ref_start,
            ref_end=ref_end,
            freq=bond.frequency,
            termination_date=bond.maturity_date,
            is_last_period=is_final,
        )

        # Determine period coupon rate.
        if bond.instrument_kind == InstrumentKind.ZERO_COUPON:
            c_rate = ZERO
        elif bond.instrument_kind == InstrumentKind.FLOATING_RATE and bond.floating_spec is not None:
            fspec = bond.floating_spec
            fixing_date = cal.shift_business_days(acc_start, -fspec.fixing_lag_days)
            known = fspec.lookup_fixing(fixing_date)
            if known is not None:
                index_rate = known
            elif forward_rate_lookup is not None:
                index_rate = forward_rate_lookup(fixing_date, acc_start, acc_end, alpha)
            else:
                index_rate = bond.coupon_rate
            spread_dec = ORACLE_CTX.divide(fspec.spread_bps, Decimal("10000"))
            c_rate = ORACLE_CTX.add(index_rate, spread_dec)
            if fspec.floor_rate is not None and c_rate < fspec.floor_rate:
                c_rate = fspec.floor_rate
            if fspec.cap_rate is not None and c_rate > fspec.cap_rate:
                c_rate = fspec.cap_rate
        else:
            c_rate = _resolve_step_coupon(bond, u_start)

        coupon_amt = ORACLE_CTX.multiply(ORACLE_CTX.multiply(notional_rem, c_rate), alpha)

        if is_final:
            # Final leg redeems all remaining notional scaled by redemption_price / 100.
            principal_amt = ORACLE_CTX.multiply(notional_rem, redemption_multiplier)
            next_notional = ZERO
        else:
            scheduled_prin = min(amort_by_idx.get(idx, ZERO), notional_rem)
            principal_amt = scheduled_prin
            next_notional = ORACLE_CTX.subtract(notional_rem, scheduled_prin)

        total_amt = ORACLE_CTX.add(coupon_amt, principal_amt)
        events.append(
            CashFlowEvent(
                period_index=idx,
                unadjusted_start=u_start,
                unadjusted_end=u_end,
                accrual_start=acc_start,
                accrual_end=acc_end,
                payment_date=pay_date,
                ref_start=ref_start,
                ref_end=ref_end,
                day_count_fraction=alpha,
                coupon_rate=c_rate,
                notional_start=notional_rem,
                coupon_amount=coupon_amt,
                principal_amount=principal_amt,
                total_amount=total_amt,
                is_stub=is_stub,
                is_final=is_final,
            )
        )
        notional_rem = next_notional

    return CashFlowSchedule(bond_id=bond.bond_id, events=tuple(events), calendar=cal)
