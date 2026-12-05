"""Invariant tests for price elasticity of demand, primary auction clearing, and execution slippage."""

from datetime import date
from decimal import Decimal
import unittest

from src.core.types import DayCountConvention, Frequency
from src.elasticity.demand import (
    InvestorBid,
    IsoelasticDemandCurve,
    LogitYieldDemandCurve,
    clear_primary_issuance,
    compute_execution_slippage,
)
from src.instruments.termsheet import BondSpec


class TestElasticityInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.settle = date(2026, 6, 16)
        self.bond = BondSpec(
            bond_id="ISSUE-2033",
            issue_date=date(2026, 6, 16),
            maturity_date=date(2033, 6, 16),
            coupon_rate=Decimal("0.0725"),
            notional=Decimal("100"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_ACT_ICMA,
            settlement_days=0,
        )

    def test_analytical_vs_finite_difference_elasticity_parity(self) -> None:
        logit = LogitYieldDemandCurve(
            q_max=Decimal("1000"),
            y_mid=Decimal("0.0730"),
            beta=Decimal("250"),
        )
        ytm = Decimal("0.0725")
        m_center = logit.metrics_at_ytm(self.bond, self.settle, ytm)

        # Law of demand invariants
        self.assertLess(m_center.price_elasticity, Decimal("0"))
        self.assertGreater(m_center.yield_semi_elasticity, Decimal("0"))

        # Duration-coupled chain-rule identity: eps_P = -yield_semi / D_mod
        expected_eps = -m_center.yield_semi_elasticity / m_center.modified_duration
        self.assertLess(abs(m_center.price_elasticity - expected_eps), Decimal("1e-8"))

        # Central finite-difference verification of (dQ/dP)*(P/Q)
        dy = Decimal("0.00001")
        m_up = logit.metrics_at_ytm(self.bond, self.settle, ytm + dy)
        m_dn = logit.metrics_at_ytm(self.bond, self.settle, ytm - dy)
        fd_dq_dp = (m_up.quantity - m_dn.quantity) / (m_up.price_per_100 - m_dn.price_per_100)
        fd_eps = fd_dq_dp * (m_center.price_per_100 / m_center.quantity)
        self.assertLess(abs(fd_eps - m_center.price_elasticity), Decimal("1e-3"))

        # Isoelastic exactness check
        iso = IsoelasticDemandCurve(
            ref_price=Decimal("100"), ref_quantity=Decimal("500"), elasticity=Decimal("-2.5")
        )
        iso_m = iso.metrics_at_ytm(self.bond, self.settle, Decimal("0.0750"))
        self.assertEqual(iso_m.price_elasticity, Decimal("-2.5"))
        self.assertEqual(iso_m.regime, "ELASTIC")

    def test_primary_auction_clearing_and_size_monotonicity(self) -> None:
        bids = [
            InvestorBid("B1", Decimal("100"), limit_yield=Decimal("0.0700")),
            InvestorBid("B2", Decimal("150"), limit_yield=Decimal("0.0715")),
            InvestorBid("B3", Decimal("150"), limit_yield=Decimal("0.0715")),  # Tie at marginal yield
            InvestorBid("B4", Decimal("200"), limit_yield=Decimal("0.0730")),
            InvestorBid("B5", Decimal("200"), limit_yield=Decimal("0.0750")),
        ]

        res_small = clear_primary_issuance(self.bond, self.settle, bids, Decimal("250"), auction_type="UNIFORM")
        res_large = clear_primary_issuance(self.bond, self.settle, bids, Decimal("500"), auction_type="UNIFORM")
        res_disc = clear_primary_issuance(self.bond, self.settle, bids, Decimal("500"), auction_type="DISCRIMINATORY")

        # Conservation of allocation
        self.assertEqual(res_small.allocated_size, Decimal("250"))
        self.assertEqual(
            sum((a.allocated_quantity for a in res_small.allocations), Decimal("0")),
            Decimal("250"),
        )
        # Pro-rata tie check on B2 and B3 (equal requests at identical yield => equal allocations of 75 each)
        alloc_map = {a.bidder_id: a.allocated_quantity for a in res_small.allocations}
        self.assertEqual(alloc_map["B2"], Decimal("75"))
        self.assertEqual(alloc_map["B3"], Decimal("75"))

        # Larger issue size -> non-increasing clearing price & non-decreasing clearing yield
        self.assertLessEqual(res_large.clearing_clean_price_per_100, res_small.clearing_clean_price_per_100)
        self.assertGreaterEqual(res_large.clearing_ytm, res_small.clearing_ytm)

        # Discriminatory proceeds >= Uniform proceeds
        self.assertGreaterEqual(res_disc.total_gross_proceeds, res_large.total_gross_proceeds)

    def test_execution_slippage_bounds(self) -> None:
        bids = [
            InvestorBid("TOP", Decimal("100"), limit_price_per_100=Decimal("101.20")),
            InvestorBid("MID", Decimal("150"), limit_price_per_100=Decimal("100.50")),
            InvestorBid("BOT", Decimal("250"), limit_price_per_100=Decimal("99.40")),
        ]
        slip_small = compute_execution_slippage(self.bond, self.settle, bids, Decimal("80"))
        slip_large = compute_execution_slippage(self.bond, self.settle, bids, Decimal("300"))

        self.assertEqual(slip_small.vwap_price_per_100, Decimal("101.20"))
        self.assertLess(slip_large.vwap_price_per_100, slip_large.top_price_per_100)
        self.assertGreater(slip_large.yield_impact_bps, Decimal("0"))
        self.assertLess(slip_large.local_arc_elasticity, Decimal("0"))


if __name__ == "__main__":
    unittest.main()
