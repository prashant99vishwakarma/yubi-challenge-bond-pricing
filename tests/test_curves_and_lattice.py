"""Invariant tests for yield curve validation, bootstrapping, PCHIP/NSS, KRDs, and binomial lattice."""

from datetime import date
from decimal import Decimal
import unittest
import numpy as np

from src.core.types import BusinessDayConvention, CurveInterpolation, DayCountConvention, Frequency, InstrumentKind
from src.instruments.schedule import build_schedule
from src.instruments.termsheet import BondSpec, EmbeddedOptionStep
from src.market.curves import YieldCurve, bootstrap_par_curve, fit_nss_curve
from src.pricing.exact_pricer import price_bond_exact
from src.pricing.lattice import price_callable_puttable_lattice, solve_oas_bps


class TestCurvesAndLattice(unittest.TestCase):
    def setUp(self) -> None:
        self.val_date = date(2026, 6, 15)

    def test_curve_validation_rejects_arbitrage_and_bad_nodes(self) -> None:
        # Crossed / non-monotonic discount factors imply negative forward rate arbitrage
        arb_curve = YieldCurve.from_discount_factors(
            "ARB",
            self.val_date,
            [(1.0, "0.94"), (2.0, "0.96")],
            allow_negative_rates=False,
        )
        rep = arb_curve.validate()
        self.assertFalse(rep.is_valid)
        self.assertTrue(rep.has_negative_forwards)

        valid_curve = YieldCurve.from_zero_rates(
            "CLEAN",
            self.val_date,
            [(0.5, "0.06"), (1.0, "0.065"), (5.0, "0.072"), (10.0, "0.075")],
        )
        self.assertTrue(valid_curve.validate().is_valid)

    def test_par_bootstrap_reprices_par_bonds(self) -> None:
        par_quotes = [(0.5, 0.060), (1.0, 0.063), (2.0, 0.066), (5.0, 0.070), (10.0, 0.074)]
        curve = bootstrap_par_curve("PAR_BOOT", self.val_date, par_quotes, frequency=2)
        self.assertTrue(curve.validate().is_valid)

        # Reprice a 5Y semi-annual par bond with 7.0% coupon on exact 0.5Y grid
        bond_5y = BondSpec(
            bond_id="PAR-5Y",
            issue_date=self.val_date,
            maturity_date=date(2031, 6, 15),
            coupon_rate=Decimal("0.070"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.THIRTY_E_360,
            payment_bdc=BusinessDayConvention.UNADJUSTED,
            settlement_days=0,
        )
        # Re-build curve with THIRTY_E_360 daycount so coupon times align exactly with 0.5*k
        curve_30 = bootstrap_par_curve(
            "PAR_BOOT_30", self.val_date, par_quotes, frequency=2, day_count=DayCountConvention.THIRTY_E_360
        )
        res = price_bond_exact(bond_5y, curve_30, settlement_date=self.val_date, compute_krd=False)
        self.assertLess(abs(res.clean_price_par100 - Decimal("100")), Decimal("1e-6"))

    def test_pchip_monotonicity_and_nss_fit(self) -> None:
        tenors = [0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0]
        rates = [0.055, 0.058, 0.062, 0.065, 0.069, 0.071, 0.073, 0.075]
        pchip = YieldCurve.from_zero_rates(
            "PCHIP", self.val_date, list(zip(tenors, rates)), interpolation=CurveInterpolation.PCHIP_ZERO
        )
        # Sample dense grid and confirm monotone non-decreasing zero rates
        samples = [pchip.zero_rate_dec(Decimal(f"{t:.2f}")) for t in np.linspace(0.5, 20.0, 80)]
        for a, b in zip(samples, samples[1:]):
            self.assertLessEqual(a, b + Decimal("1e-12"))

        nss = fit_nss_curve("NSS_FIT", self.val_date, tenors, rates)
        for t, r in zip(tenors, rates):
            err_bps = abs(float(nss.zero_rate_dec(Decimal(str(t)))) - r) * 10000.0
            self.assertLess(err_bps, 5.0)

    def test_key_rate_durations_sum_to_effective_duration(self) -> None:
        curve = YieldCurve.from_zero_rates(
            "BASE",
            self.val_date,
            [(0.5, "0.06"), (1.0, "0.062"), (2.0, "0.065"), (5.0, "0.07"), (10.0, "0.074"), (20.0, "0.076"), (30.0, "0.077")],
            interpolation=CurveInterpolation.LINEAR_ZERO,
        )
        bond = BondSpec(
            bond_id="KRD-10Y",
            issue_date=date(2025, 6, 15),
            maturity_date=date(2035, 6, 15),
            coupon_rate=Decimal("0.0725"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_ACT_ICMA,
            settlement_days=1,
        )
        res = price_bond_exact(bond, curve, compute_krd=True)
        self.assertIsNotNone(res.effective_duration)
        assert res.effective_duration is not None
        krd_sum = sum(res.key_rate_durations.values(), Decimal("0"))
        self.assertLess(abs(krd_sum - res.effective_duration), Decimal("0.02"))

    def test_callable_and_puttable_lattice_bounds_and_zero_vol_convergence(self) -> None:
        curve = YieldCurve.from_zero_rates(
            "LAT_CURVE",
            self.val_date,
            [(0.5, "0.06"), (2.0, "0.065"), (5.0, "0.07"), (10.0, "0.072")],
        )
        common = dict(
            issue_date=date(2024, 6, 15),
            maturity_date=date(2031, 6, 15),
            coupon_rate=Decimal("0.085"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_365_FIXED,
            settlement_days=1,
        )
        straight = BondSpec(bond_id="STRAIGHT", instrument_kind=InstrumentKind.FIXED_BULLET, **common)
        callable_b = BondSpec(
            bond_id="CALLABLE",
            instrument_kind=InstrumentKind.CALLABLE,
            call_schedule=(
                EmbeddedOptionStep(date(2028, 6, 15), Decimal("100.0"), is_call=True),
                EmbeddedOptionStep(date(2029, 6, 15), Decimal("100.0"), is_call=True),
            ),
            **common,
        )
        puttable_b = BondSpec(
            bond_id="PUTTABLE",
            instrument_kind=InstrumentKind.PUTTABLE,
            put_schedule=(
                EmbeddedOptionStep(date(2028, 6, 15), Decimal("100.0"), is_call=False),
                EmbeddedOptionStep(date(2029, 6, 15), Decimal("100.0"), is_call=False),
            ),
            **common,
        )

        p_str = price_bond_exact(straight, curve, compute_krd=False)
        p_call = price_bond_exact(callable_b, curve, compute_krd=False)
        p_put = price_bond_exact(puttable_b, curve, compute_krd=False)

        # Fundamental embedded-option inequalities
        self.assertLessEqual(p_call.dirty_price_par100, p_str.dirty_price_par100)
        self.assertGreaterEqual(p_put.dirty_price_par100, p_str.dirty_price_par100)

        # Zero-vol straight lattice matches exact curve PV closely
        sched_str = build_schedule(straight)
        p_lat_zero, _ = price_callable_puttable_lattice(
            straight, sched_str, curve, date(2026, 6, 16), volatility=1e-6, steps_per_year=36
        )
        self.assertLess(abs(p_lat_zero - p_str.dirty_price), Decimal("0.05"))

        # OAS roundtrip
        sched_call = build_schedule(callable_b)
        target_p, _ = price_callable_puttable_lattice(
            callable_b, sched_call, curve, date(2026, 6, 16), volatility=0.012, oas_bps=85.0
        )
        solved_oas = solve_oas_bps(callable_b, sched_call, curve, date(2026, 6, 16), target_p, volatility=0.012)
        self.assertLess(abs(float(solved_oas) - 85.0), 1e-2)


if __name__ == "__main__":
    unittest.main()
