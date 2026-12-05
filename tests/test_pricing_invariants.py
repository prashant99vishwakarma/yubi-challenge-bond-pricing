"""Invariant tests for exact Decimal pricer, YTM/Z-spread solvers, determinism, and Batch SOA parity."""

from datetime import date
from decimal import Decimal
import unittest
import numpy as np

from src.benchmarks.runner import build_sample_curve, generate_synthetic_portfolio
from src.core.types import (
    BusinessDayConvention,
    CompoundingConvention,
    CurveInterpolation,
    DayCountConvention,
    Frequency,
    InstrumentKind,
)
from src.instruments.schedule import build_schedule
from src.instruments.termsheet import BondSpec
from src.market.curves import YieldCurve
from src.pricing.batch_engine import compile_portfolio, price_compiled_batch
from src.pricing.exact_pricer import price_bond_exact, price_from_ytm, solve_ytm


class TestPricingInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.val_date = date(2026, 6, 15)
        self.curve = build_sample_curve(self.val_date)

    def test_clean_plus_accrued_equals_dirty_across_ex_div_and_regular(self) -> None:
        for ex_days in (0, 10):
            bond = BondSpec(
                bond_id=f"EX-{ex_days}",
                issue_date=date(2024, 7, 1),
                maturity_date=date(2030, 7, 1),
                coupon_rate=Decimal("0.075"),
                notional=Decimal("1000"),
                frequency=Frequency.SEMI_ANNUAL,
                day_count=DayCountConvention.ACT_ACT_ICMA,
                ex_dividend_days=ex_days,
                settlement_days=1,
            )
            res = price_bond_exact(bond, self.curve, compute_krd=False)
            self.assertLess(abs((res.clean_price + res.accrued_interest) - res.dirty_price), Decimal("1e-7"))
            self.assertLess(
                abs((res.clean_price_par100 + res.accrued_par100) - res.dirty_price_par100),
                Decimal("1e-7"),
            )

    def test_par_bond_identity(self) -> None:
        # On issue date, a regular semi-annual bond with coupon == flat semi-annual curve yield prices to 100.000000
        flat_rate = Decimal("0.0700")
        issue = date(2026, 6, 15)
        flat_curve = YieldCurve.from_zero_rates(
            "FLAT_7PCT",
            issue,
            [(0.5, flat_rate), (1.0, flat_rate), (5.0, flat_rate), (10.0, flat_rate)],
            day_count=DayCountConvention.THIRTY_E_360,
            compounding=CompoundingConvention.PERIODIC,
            interpolation=CurveInterpolation.LINEAR_ZERO,
        )
        par_bond = BondSpec(
            bond_id="PAR-7PCT",
            issue_date=issue,
            maturity_date=date(2031, 6, 15),
            coupon_rate=flat_rate,
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.THIRTY_E_360,
            payment_bdc=BusinessDayConvention.UNADJUSTED,
            settlement_days=0,
        )
        res = price_bond_exact(par_bond, flat_curve, settlement_date=issue, compute_krd=False)
        self.assertLess(abs(res.clean_price_par100 - Decimal("100")), Decimal("1e-6"))
        self.assertIsNotNone(res.ytm)
        self.assertLess(abs(res.ytm - flat_rate), Decimal("1e-6"))

    def test_ytm_roundtrip_and_convexity_monotonicity(self) -> None:
        bonds = generate_synthetic_portfolio(30, self.val_date)
        for bond in bonds:
            sched = build_schedule(bond)
            res = price_bond_exact(bond, self.curve, compute_krd=False)
            self.assertIsNotNone(res.ytm, f"YTM failed to converge for {bond.bond_id}")
            assert res.ytm is not None
            repriced = price_from_ytm(bond, sched, date(2026, 6, 16), res.ytm)
            # Settlement date may vary by calendar; re-check using exact bond calendar
            from src.core.calendar import HolidayCalendar
            settle = HolidayCalendar(bond.calendar).shift_business_days(self.val_date, bond.settlement_days)
            repriced = price_from_ytm(bond, sched, settle, res.ytm)
            self.assertLess(abs(repriced - res.dirty_price), Decimal("1e-6"))

            # Price-yield strict inverse monotonicity & positive convexity for option-free bonds
            p_up = price_from_ytm(bond, sched, settle, res.ytm + Decimal("0.01"))
            p_dn = price_from_ytm(bond, sched, settle, res.ytm - Decimal("0.01"))
            self.assertLess(p_up, res.dirty_price)
            self.assertGreater(p_dn, res.dirty_price)
            # Positive convexity: midpoint average > center price
            self.assertGreater((p_up + p_dn) / Decimal("2"), res.dirty_price)

    def test_negative_yield_edge_case_solver(self) -> None:
        bond = BondSpec(
            bond_id="NEG-YLD",
            issue_date=date(2025, 6, 15),
            maturity_date=date(2030, 6, 15),
            coupon_rate=Decimal("0.01"),
            frequency=Frequency.ANNUAL,
            day_count=DayCountConvention.ACT_ACT_ICMA,
            settlement_days=0,
        )
        sched = build_schedule(bond)
        target_p = price_from_ytm(bond, sched, self.val_date, Decimal("-0.015"))
        solved = solve_ytm(bond, sched, self.val_date, target_p)
        self.assertIsNotNone(solved)
        assert solved is not None
        self.assertLess(abs(solved - Decimal("-0.015")), Decimal("1e-12"))

    def test_batch_soa_vs_decimal_oracle_parity_and_determinism(self) -> None:
        bonds = generate_synthetic_portfolio(120, self.val_date)
        compiled = compile_portfolio(bonds, self.curve)
        batch_1 = price_compiled_batch(compiled, self.curve, solve_ytm=True)
        batch_2 = price_compiled_batch(compiled, self.curve, solve_ytm=True)

        # Bit-for-bit determinism
        self.assertTrue(np.array_equal(batch_1.dirty_prices, batch_2.dirty_prices))
        self.assertTrue(np.array_equal(batch_1.ytms, batch_2.ytms))

        # Parity vs 50-digit Decimal oracle
        for i, bond in enumerate(bonds):
            exact = price_bond_exact(bond, self.curve, compute_krd=False)
            self.assertLess(
                abs(float(exact.dirty_price_par100) - float(batch_1.dirty_prices_par100[i])),
                1e-7,
                f"Batch parity drift on {bond.bond_id}",
            )
            self.assertIsNotNone(exact.ytm)
            assert exact.ytm is not None
            self.assertLess(abs(float(exact.ytm) - float(batch_1.ytms[i])), 1e-8)
            self.assertLess(abs(float(exact.modified_duration) - float(batch_1.modified_durations[i])), 1e-5)


if __name__ == "__main__":
    unittest.main()
