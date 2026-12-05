"""Invariant & edge-case tests for day-count conventions."""

from datetime import date
from decimal import Decimal, localcontext
import unittest

from src.core.daycount import year_fraction
from src.core.types import DayCountConvention, Frequency, ORACLE_CTX


class TestDayCountInvariants(unittest.TestCase):
    def test_zero_identity_and_antisymmetry(self) -> None:
        d1 = date(2024, 2, 29)
        d2 = date(2025, 3, 15)
        with localcontext(ORACLE_CTX):
            for dc in DayCountConvention:
                self.assertEqual(year_fraction(d1, d1, dc), Decimal("0"))
                fwd = year_fraction(d1, d2, dc, ref_start=date(2024, 2, 29), ref_end=date(2024, 8, 29))
                rev = year_fraction(d2, d1, dc, ref_start=date(2024, 2, 29), ref_end=date(2024, 8, 29))
                self.assertGreater(fwd, Decimal("0"))
                self.assertEqual(fwd, -rev)

    def test_additive_conventions_partition_invariance(self) -> None:
        d1 = date(2023, 11, 15)
        d2 = date(2024, 2, 29)
        d3 = date(2025, 1, 10)
        additive = (
            DayCountConvention.ACT_360,
            DayCountConvention.ACT_365_FIXED,
            DayCountConvention.ACT_ACT_ISDA,
            DayCountConvention.THIRTY_E_360,
        )
        with localcontext(ORACLE_CTX):
            for dc in additive:
                left = year_fraction(d1, d2, dc) + year_fraction(d2, d3, dc)
                whole = year_fraction(d1, d3, dc)
                self.assertLess(abs(left - whole), Decimal("1e-45"), f"Additivity failed for {dc}")

    def test_act_act_isda_leap_split(self) -> None:
        # 2024 is leap (366), 2025 is non-leap (365)
        d1 = date(2024, 12, 31)
        d2 = date(2025, 1, 2)
        with localcontext(ORACLE_CTX):
            expected = Decimal(1) / Decimal(366) + Decimal(1) / Decimal(365)
            actual = year_fraction(d1, d2, DayCountConvention.ACT_ACT_ISDA)
            self.assertLess(abs(actual - expected), Decimal("1e-45"))

    def test_act_act_icma_regular_and_long_stub(self) -> None:
        # Regular semi-annual period equals exact 0.5
        s = date(2024, 6, 15)
        e = date(2024, 12, 15)
        reg = year_fraction(s, e, DayCountConvention.ACT_ACT_ICMA, ref_start=s, ref_end=e, freq=Frequency.SEMI_ANNUAL)
        self.assertEqual(reg, Decimal("0.5"))

        # Long first stub: 2024-03-15 to 2024-12-15 (9 months, quasi-coupon 2023-12-15..2024-06-15 and 2024-06-15..2024-12-15)
        long_s = date(2024, 3, 15)
        long_e = date(2024, 12, 15)
        long_alpha = year_fraction(
            long_s, long_e, DayCountConvention.ACT_ACT_ICMA,
            ref_start=long_s, ref_end=long_e, freq=Frequency.SEMI_ANNUAL, is_last_period=False,
        )
        # Should be strictly between 0.5 and 1.0 (around 0.75)
        self.assertGreater(long_alpha, Decimal("0.70"))
        self.assertLess(long_alpha, Decimal("0.80"))

    def test_thirty_360_us_february_eom(self) -> None:
        # Feb 28 (non-leap) to Feb 29 (leap) -> both Feb EOM => d1=30, d2=30 => exact 1.0
        alpha = year_fraction(date(2023, 2, 28), date(2024, 2, 29), DayCountConvention.THIRTY_360_US)
        self.assertEqual(alpha, Decimal("1"))

        # Jan 31 to Mar 31 -> 60/360 = 1/6
        with localcontext(ORACLE_CTX):
            alpha2 = year_fraction(date(2025, 1, 31), date(2025, 3, 31), DayCountConvention.THIRTY_360_US)
            self.assertLess(abs(alpha2 - Decimal(1) / Decimal(6)), Decimal("1e-45"))


if __name__ == "__main__":
    unittest.main()
