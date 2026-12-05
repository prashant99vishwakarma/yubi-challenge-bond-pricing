"""Industry-standard day-count fraction implementations using 50-digit Decimal arithmetic."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

from .calendar import add_months, is_end_of_month, is_leap_year
from .types import DayCountConvention, Frequency, ORACLE_CTX, ONE, ZERO


def _feb29_in_range(start: date, end: date) -> bool:
    """Return True if Feb 29 occurs strictly after start and on/before end."""
    for year in range(start.year, end.year + 1):
        if is_leap_year(year):
            feb29 = date(year, 2, 29)
            if start < feb29 <= end:
                return True
    return False


def _act_act_isda(start: date, end: date) -> Decimal:
    if start == end:
        return ZERO
    total = ZERO
    cur = start
    while cur.year < end.year:
        year_end = date(cur.year + 1, 1, 1)
        days_in_slice = Decimal((year_end - cur).days)
        denom = Decimal(366 if is_leap_year(cur.year) else 365)
        total = ORACLE_CTX.add(total, ORACLE_CTX.divide(days_in_slice, denom))
        cur = year_end
    days_rem = Decimal((end - cur).days)
    denom = Decimal(366 if is_leap_year(cur.year) else 365)
    return ORACLE_CTX.add(total, ORACLE_CTX.divide(days_rem, denom))


def _act_act_icma(
    start: date,
    end: date,
    ref_start: date | None,
    ref_end: date | None,
    freq: Frequency,
    is_last_period: bool = False,
) -> Decimal:
    """ICMA Rule 251 Actual/Actual supporting regular, short-stub, and long-stub periods."""
    if start == end:
        return ZERO
    if freq == Frequency.ZERO:
        return _act_act_isda(start, end)

    r_start = ref_start if ref_start is not None else start
    r_end = ref_end if ref_end is not None else end
    freq_dec = Decimal(int(freq.value))
    months = freq.months_per_period

    # Regular or short stub: reference period is a single quasi-coupon period.
    # For long stubs (r_end - r_start spans > 1 quasi-period), split into quasi-coupon periods.
    expected_approx_days = 366 / int(freq.value) + 12
    if (r_end - r_start).days <= expected_approx_days and r_start <= start and end <= r_end:
        denom = ORACLE_CTX.multiply(freq_dec, Decimal((r_end - r_start).days))
        return ORACLE_CTX.divide(Decimal((end - start).days), denom)

    # Quasi-coupon construction per ICMA Rule 251:
    # Step forward from r_start if last period, else backward from r_end.
    quasi_periods: list[tuple[date, date]] = []
    if is_last_period:
        cur = r_start
        while cur < end:
            nxt = add_months(cur, months, preserve_eom=is_end_of_month(r_start))
            quasi_periods.append((cur, nxt))
            cur = nxt
    else:
        cur = r_end
        while cur > start:
            prev = add_months(cur, -months, preserve_eom=is_end_of_month(r_end))
            quasi_periods.append((prev, cur))
            cur = prev
        quasi_periods.reverse()

    total = ZERO
    for q_start, q_end in quasi_periods:
        ov_start = max(start, q_start)
        ov_end = min(end, q_end)
        if ov_end > ov_start:
            ov_days = Decimal((ov_end - ov_start).days)
            q_days = Decimal((q_end - q_start).days)
            denom = ORACLE_CTX.multiply(freq_dec, q_days)
            total = ORACLE_CTX.add(total, ORACLE_CTX.divide(ov_days, denom))
    return total


def _thirty_360_us(start: date, end: date) -> Decimal:
    y1, m1, d1 = start.year, start.month, start.day
    y2, m2, d2 = end.year, end.month, end.day

    start_is_feb_eom = start.month == 2 and is_end_of_month(start)
    end_is_feb_eom = end.month == 2 and is_end_of_month(end)

    if start_is_feb_eom and end_is_feb_eom:
        d2 = 30
    if start_is_feb_eom:
        d1 = 30
    if d2 == 31 and d1 >= 30:
        d2 = 30
    if d1 == 31:
        d1 = 30

    num = Decimal(360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1))
    return ORACLE_CTX.divide(num, Decimal(360))


def _thirty_e_360(start: date, end: date) -> Decimal:
    d1 = 30 if start.day == 31 else start.day
    d2 = 30 if end.day == 31 else end.day
    num = Decimal(360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1))
    return ORACLE_CTX.divide(num, Decimal(360))


def _thirty_e_360_isda(start: date, end: date, termination_date: date | None) -> Decimal:
    d1 = 30 if (start.day == 31 or (start.month == 2 and is_end_of_month(start))) else start.day
    is_end_feb_eom = end.month == 2 and is_end_of_month(end) and (termination_date is None or end != termination_date)
    d2 = 30 if (end.day == 31 or is_end_feb_eom) else end.day
    num = Decimal(360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1))
    return ORACLE_CTX.divide(num, Decimal(360))


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention,
    ref_start: date | None = None,
    ref_end: date | None = None,
    freq: Frequency = Frequency.SEMI_ANNUAL,
    termination_date: date | None = None,
    is_last_period: bool = False,
) -> Decimal:
    """Compute exact day-count fraction alpha(start, end) in 50-digit Decimal arithmetic."""
    if end < start:
        return ORACLE_CTX.minus(
            year_fraction(
                end,
                start,
                convention,
                ref_start=ref_start,
                ref_end=ref_end,
                freq=freq,
                termination_date=termination_date,
                is_last_period=is_last_period,
            )
        )
    if start == end:
        return ZERO

    actual_days = Decimal((end - start).days)

    if convention == DayCountConvention.ACT_360:
        return ORACLE_CTX.divide(actual_days, Decimal(360))

    if convention == DayCountConvention.ACT_365_FIXED:
        return ORACLE_CTX.divide(actual_days, Decimal(365))

    if convention == DayCountConvention.ACT_365_L:
        if freq == Frequency.ANNUAL or ref_end is None:
            denom = Decimal(366 if _feb29_in_range(start, end) else 365)
        else:
            denom = Decimal(366 if is_leap_year(ref_end.year) else 365)
        return ORACLE_CTX.divide(actual_days, denom)

    if convention == DayCountConvention.ACT_ACT_ISDA:
        return _act_act_isda(start, end)

    if convention == DayCountConvention.ACT_ACT_ICMA:
        return _act_act_icma(
            start,
            end,
            ref_start=ref_start,
            ref_end=ref_end,
            freq=freq,
            is_last_period=is_last_period,
        )

    if convention == DayCountConvention.THIRTY_360_US:
        return _thirty_360_us(start, end)

    if convention == DayCountConvention.THIRTY_E_360:
        return _thirty_e_360(start, end)

    if convention == DayCountConvention.THIRTY_E_360_ISDA:
        return _thirty_e_360_isda(start, end, termination_date=termination_date)

    raise ValueError(f"Unsupported DayCountConvention: {convention}")
