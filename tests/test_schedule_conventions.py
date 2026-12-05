"""Tests for calendars, business-day adjustments, EOM, stubs, ex-dividend, FRN, step-up, and amortization."""

from datetime import date
from decimal import Decimal
import unittest

from src.core.calendar import HolidayCalendar
from src.core.types import (
    BusinessDayConvention,
    CalendarName,
    DayCountConvention,
    Frequency,
    InstrumentKind,
    StubRule,
)
from src.instruments.schedule import build_schedule
from src.instruments.termsheet import AmortizationStep, BondSpec, CouponStep, FloatingSpec


class TestScheduleConventions(unittest.TestCase):
    def test_modified_following_month_boundary_rollback(self) -> None:
        cal = HolidayCalendar(CalendarName.WEEKEND_ONLY)
        # 2026-10-31 is Saturday; Following is 2026-11-02 (next month), so Modified Following rolls back to Fri 2026-10-30
        sat_eom = date(2026, 10, 31)
        self.assertEqual(cal.adjust(sat_eom, BusinessDayConvention.FOLLOWING), date(2026, 11, 2))
        self.assertEqual(cal.adjust(sat_eom, BusinessDayConvention.MODIFIED_FOLLOWING), date(2026, 10, 30))

    def test_indian_holiday_calendar_republic_day(self) -> None:
        cal = HolidayCalendar(CalendarName.IN_MUMBAI)
        # 2026-01-26 is Monday (Republic Day) -> adjusted FOLLOWING to Tuesday 2026-01-27
        rep_day = date(2026, 1, 26)
        self.assertFalse(cal.is_business_day(rep_day))
        self.assertEqual(cal.adjust(rep_day, BusinessDayConvention.FOLLOWING), date(2026, 1, 27))

    def test_eom_preservation_across_leap_february(self) -> None:
        bond = BondSpec(
            bond_id="EOM-TEST",
            issue_date=date(2024, 2, 29),
            maturity_date=date(2026, 2, 28),
            coupon_rate=Decimal("0.06"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.THIRTY_360_US,
            end_of_month=True,
        )
        sched = build_schedule(bond)
        ends = [ev.unadjusted_end for ev in sched.events]
        self.assertEqual(
            ends,
            [date(2024, 8, 31), date(2025, 2, 28), date(2025, 8, 31), date(2026, 2, 28)],
        )

    def test_short_vs_long_first_stub(self) -> None:
        common = dict(
            issue_date=date(2024, 4, 15),
            maturity_date=date(2026, 6, 15),
            coupon_rate=Decimal("0.08"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_ACT_ICMA,
        )
        short_b = BondSpec(bond_id="SHORT", stub_rule=StubRule.BACKWARD_SHORT, **common)
        long_b = BondSpec(bond_id="LONG", stub_rule=StubRule.BACKWARD_LONG, **common)

        s_short = build_schedule(short_b)
        s_long = build_schedule(long_b)
        self.assertEqual(len(s_short.events), 5)
        self.assertEqual(len(s_long.events), 4)
        self.assertTrue(s_short.events[0].is_stub)
        self.assertTrue(s_long.events[0].is_stub)
        self.assertEqual(s_short.events[0].unadjusted_end, date(2024, 6, 15))
        self.assertEqual(s_long.events[0].unadjusted_end, date(2024, 12, 15))

    def test_ex_dividend_negative_accrued(self) -> None:
        bond = BondSpec(
            bond_id="EXDIV",
            issue_date=date(2025, 1, 15),
            maturity_date=date(2027, 1, 15),
            coupon_rate=Decimal("0.07"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_365_FIXED,
            ex_dividend_days=7,
            calendar=CalendarName.WEEKEND_ONLY,
        )
        sched = build_schedule(bond)
        # 2026-07-15 is a Wednesday; 2 business days prior is inside 7-business-day ex-div window
        acc, is_ex, _ = sched.accrued_interest(date(2026, 7, 13), bond)
        self.assertTrue(is_ex)
        self.assertLess(acc, Decimal("0"))

        # Far before ex-div window -> positive accrued
        acc_cum, is_ex_cum, _ = sched.accrued_interest(date(2026, 5, 15), bond)
        self.assertFalse(is_ex_cum)
        self.assertGreater(acc_cum, Decimal("0"))

    def test_amortizing_principal_conservation_and_step_up_frn(self) -> None:
        amort_bond = BondSpec(
            bond_id="AMORT",
            instrument_kind=InstrumentKind.AMORTIZING,
            issue_date=date(2025, 1, 15),
            maturity_date=date(2027, 1, 15),
            coupon_rate=Decimal("0.08"),
            notional=Decimal("1000"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_365_FIXED,
            amortization_schedule=(
                AmortizationStep(date(2026, 1, 15), Decimal("0.25")),
                AmortizationStep(date(2026, 7, 15), Decimal("0.25")),
            ),
        )
        sched = build_schedule(amort_bond)
        total_prin = sum((ev.principal_amount for ev in sched.events), Decimal("0"))
        self.assertEqual(total_prin, Decimal("1000"))
        # Coupons after amortization should be strictly smaller than initial coupon
        self.assertLess(sched.events[-1].coupon_amount, sched.events[0].coupon_amount)

        # FRN cap/floor enforcement
        frn = BondSpec(
            bond_id="FRN",
            instrument_kind=InstrumentKind.FLOATING_RATE,
            issue_date=date(2025, 1, 15),
            maturity_date=date(2026, 1, 15),
            coupon_rate=Decimal("0.06"),
            frequency=Frequency.QUARTERLY,
            day_count=DayCountConvention.ACT_360,
            floating_spec=FloatingSpec(
                spread_bps=Decimal("150"),
                floor_rate=Decimal("0.055"),
                cap_rate=Decimal("0.080"),
            ),
        )
        frn_sched = build_schedule(frn, forward_rate_lookup=lambda *_: Decimal("0.09"))
        for ev in frn_sched.events:
            self.assertEqual(ev.coupon_rate, Decimal("0.080"))

        # Step-up coupon check
        step_b = BondSpec(
            bond_id="STEP",
            instrument_kind=InstrumentKind.STEP_UP,
            issue_date=date(2025, 1, 15),
            maturity_date=date(2027, 1, 15),
            coupon_rate=Decimal("0.06"),
            frequency=Frequency.ANNUAL,
            day_count=DayCountConvention.THIRTY_E_360,
            coupon_steps=(CouponStep(date(2026, 1, 15), Decimal("0.09")),),
        )
        s_step = build_schedule(step_b)
        self.assertEqual(s_step.events[0].coupon_rate, Decimal("0.06"))
        self.assertEqual(s_step.events[1].coupon_rate, Decimal("0.09"))


if __name__ == "__main__":
    unittest.main()
