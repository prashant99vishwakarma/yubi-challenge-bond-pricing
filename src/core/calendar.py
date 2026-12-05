"""Holiday calendars, business-day conventions, and EOM date arithmetic."""

from __future__ import annotations

import calendar as pycal
from dataclasses import dataclass, field
from datetime import date, timedelta
from functools import lru_cache

from .types import BusinessDayConvention, CalendarName


def is_leap_year(year: int) -> bool:
    return pycal.isleap(year)


def days_in_month(year: int, month: int) -> int:
    return pycal.monthrange(year, month)[1]


def is_end_of_month(d: date) -> bool:
    return d.day == days_in_month(d.year, d.month)


def add_months(d: date, months: int, preserve_eom: bool = True) -> date:
    """Shift date by `months` (positive or negative), optionally preserving EOM."""
    source_eom = preserve_eom and is_end_of_month(d)
    total_months = (d.year * 12 + (d.month - 1)) + months
    target_year, zero_month = divmod(total_months, 12)
    target_month = zero_month + 1
    max_day = days_in_month(target_year, target_month)
    target_day = max_day if source_eom else min(d.day, max_day)
    return date(target_year, target_month, target_day)


@lru_cache(maxsize=64)
def _easter_sunday(year: int) -> date:
    """Anonymous Gregorian Easter algorithm (exact for any Gregorian year)."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _us_observed(d: date) -> date:
    if d.weekday() == 5:  # Saturday -> Friday
        return d - timedelta(days=1)
    if d.weekday() == 6:  # Sunday -> Monday
        return d + timedelta(days=1)
    return d


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """Return n-th (1-indexed) occurrence of weekday (0=Mon..6=Sun) in month."""
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    last_day = days_in_month(year, month)
    last = date(year, month, last_day)
    offset = (last.weekday() - weekday) % 7
    return last - timedelta(days=offset)


@lru_cache(maxsize=256)
def _generated_holidays(name: CalendarName, year: int) -> frozenset[date]:
    if name == CalendarName.WEEKEND_ONLY:
        return frozenset()

    easter = _easter_sunday(year)
    good_friday = easter - timedelta(days=2)
    easter_monday = easter + timedelta(days=1)

    if name == CalendarName.IN_MUMBAI:
        # Core fixed Indian Debt/Money Market (FIMMDA/RBI) holidays + Good Friday.
        return frozenset(
            {
                date(year, 1, 26),   # Republic Day
                good_friday,         # Good Friday
                date(year, 5, 1),    # Maharashtra Day
                date(year, 8, 15),   # Independence Day
                date(year, 10, 2),   # Mahatma Gandhi Jayanti
                date(year, 12, 25),  # Christmas Day
            }
        )

    if name == CalendarName.US_FED:
        return frozenset(
            {
                _us_observed(date(year, 1, 1)),          # New Year's Day
                _nth_weekday(year, 1, 0, 3),             # MLK Jr. Day (3rd Mon Jan)
                _nth_weekday(year, 2, 0, 3),             # Washington's Birthday (3rd Mon Feb)
                _last_weekday(year, 5, 0),               # Memorial Day (last Mon May)
                _us_observed(date(year, 6, 19)),         # Juneteenth
                _us_observed(date(year, 7, 4)),          # Independence Day
                _nth_weekday(year, 9, 0, 1),             # Labor Day (1st Mon Sep)
                _nth_weekday(year, 10, 0, 2),            # Columbus Day (2nd Mon Oct)
                _us_observed(date(year, 11, 11)),        # Veterans Day
                _nth_weekday(year, 11, 3, 4),            # Thanksgiving (4th Thu Nov)
                _us_observed(date(year, 12, 25)),        # Christmas Day
            }
        )

    if name == CalendarName.TARGET2:
        return frozenset(
            {
                date(year, 1, 1),    # New Year's Day
                good_friday,         # Good Friday
                easter_monday,       # Easter Monday
                date(year, 5, 1),    # Labour Day
                date(year, 12, 25),  # Christmas Day
                date(year, 12, 26),  # Boxing Day
            }
        )

    return frozenset()


@dataclass(frozen=True)
class HolidayCalendar:
    """Deterministic business-day calendar supporting built-in and custom holidays."""

    name: CalendarName = CalendarName.WEEKEND_ONLY
    extra_holidays: frozenset[date] = field(default_factory=frozenset)

    def is_holiday(self, d: date) -> bool:
        if d in self.extra_holidays:
            return True
        return d in _generated_holidays(self.name, d.year)

    def is_business_day(self, d: date) -> bool:
        if d.weekday() >= 5:
            return False
        return not self.is_holiday(d)

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        """Apply ISDA business-day convention to a date."""
        if convention == BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d

        if convention == BusinessDayConvention.FOLLOWING:
            cur = d + timedelta(days=1)
            while not self.is_business_day(cur):
                cur += timedelta(days=1)
            return cur

        if convention == BusinessDayConvention.PRECEDING:
            cur = d - timedelta(days=1)
            while not self.is_business_day(cur):
                cur -= timedelta(days=1)
            return cur

        if convention == BusinessDayConvention.MODIFIED_FOLLOWING:
            cur = self.adjust(d, BusinessDayConvention.FOLLOWING)
            if cur.month != d.month:
                return self.adjust(d, BusinessDayConvention.PRECEDING)
            return cur

        if convention == BusinessDayConvention.MODIFIED_PRECEDING:
            cur = self.adjust(d, BusinessDayConvention.PRECEDING)
            if cur.month != d.month:
                return self.adjust(d, BusinessDayConvention.FOLLOWING)
            return cur

        raise ValueError(f"Unsupported BusinessDayConvention: {convention}")

    def shift_business_days(self, d: date, business_days: int) -> date:
        """Advance or rewind by an exact count of business days."""
        if business_days == 0:
            return self.adjust(d, BusinessDayConvention.FOLLOWING)
        step = 1 if business_days > 0 else -1
        remaining = abs(business_days)
        cur = d
        while remaining > 0:
            cur += timedelta(days=step)
            if self.is_business_day(cur):
                remaining -= 1
        return cur

    def calendar_days_subtract_business_days(self, d: date, business_days: int) -> date:
        """Move backward by `business_days` (convenience for ex-dividend / fixing lag)."""
        return self.shift_business_days(d, -abs(business_days))
