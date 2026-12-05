"""Fixed-income demand elasticity modeling, primary auction clearing, and price-impact analytics."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
import math
from typing import Literal

from ..core.types import ORACLE_CTX, ONE, ZERO, to_dec
from ..instruments.schedule import CashFlowSchedule, build_schedule
from ..instruments.termsheet import BondSpec
from ..pricing.exact_pricer import price_from_ytm, solve_ytm


@dataclass(frozen=True)
class InvestorBid:
    """Single investor demand bid in either price or yield space."""

    bidder_id: str
    quantity: Decimal
    limit_price_per_100: Decimal | None = None
    limit_yield: Decimal | None = None

    def __post_init__(self) -> None:
        if self.quantity <= ZERO:
            raise ValueError(f"Bid {self.bidder_id}: quantity must be positive.")
        if (self.limit_price_per_100 is None) == (self.limit_yield is None):
            raise ValueError(
                f"Bid {self.bidder_id}: specify exactly one of limit_price_per_100 or limit_yield."
            )


@dataclass(frozen=True)
class ResolvedBid:
    """Bid resolved onto exact clean/dirty price and YTM coordinates."""

    bidder_id: str
    quantity: Decimal
    clean_price_per_100: Decimal
    dirty_price_per_100: Decimal
    ytm: Decimal


@dataclass(frozen=True)
class ElasticityMetrics:
    """Point/arc price elasticity and duration-coupled yield elasticity diagnostics."""

    price_per_100: Decimal
    ytm: Decimal
    quantity: Decimal
    price_elasticity: Decimal          # (dQ / dP) * (P / Q)  [<= 0 under Law of Demand]
    yield_semi_elasticity: Decimal     # (dQ / dy) / Q         [>= 0 under Law of Demand]
    yield_elasticity: Decimal          # (dQ / dy) * (y / Q)
    modified_duration: Decimal
    regime: Literal["ELASTIC", "UNIT_ELASTIC", "INELASTIC"]


@dataclass(frozen=True)
class BidAllocation:
    bidder_id: str
    requested_quantity: Decimal
    allocated_quantity: Decimal
    fill_ratio: Decimal
    limit_clean_price_per_100: Decimal
    execution_clean_price_per_100: Decimal


@dataclass(frozen=True)
class AuctionClearingResult:
    """Deterministic market-clearing output for primary bond issuance / block auction."""

    auction_type: Literal["UNIFORM", "DISCRIMINATORY"]
    target_issue_size: Decimal
    allocated_size: Decimal
    total_demand: Decimal
    bid_to_cover: Decimal
    clearing_clean_price_per_100: Decimal
    clearing_dirty_price_per_100: Decimal
    clearing_ytm: Decimal
    total_gross_proceeds: Decimal
    marginal_price_elasticity: Decimal
    allocations: tuple[BidAllocation, ...]


@dataclass(frozen=True)
class SlippageEstimate:
    """Liquidity price-impact / slippage estimate for executing `trade_size` against a demand book."""

    trade_size: Decimal
    top_price_per_100: Decimal
    vwap_price_per_100: Decimal
    marginal_price_per_100: Decimal
    price_impact_pct: Decimal
    yield_impact_bps: Decimal
    local_arc_elasticity: Decimal


def _bond_price_and_duration_at_ytm(
    bond: BondSpec,
    schedule: CashFlowSchedule,
    settlement_date: date,
    ytm: Decimal,
) -> tuple[Decimal, Decimal, Decimal]:
    """Return (clean_price_100, dirty_price_100, modified_duration) at YTM."""
    accrued, _, _ = schedule.accrued_interest(settlement_date, bond)
    scale = Decimal("100") / bond.notional
    dirty_100 = price_from_ytm(bond, schedule, settlement_date, ytm) * scale
    acc_100 = accrued * scale
    clean_100 = dirty_100 - acc_100

    # Central finite difference for exact modified duration on dirty price at ytm
    dy = Decimal("0.00001")
    d_up = price_from_ytm(bond, schedule, settlement_date, ytm + dy) * scale
    d_dn = price_from_ytm(bond, schedule, settlement_date, ytm - dy) * scale
    mod_dur = (d_dn - d_up) / (Decimal("2") * dirty_100 * dy)
    return clean_100, dirty_100, mod_dur


def resolve_bids(
    bond: BondSpec,
    settlement_date: date,
    bids: list[InvestorBid],
    schedule: CashFlowSchedule | None = None,
) -> list[ResolvedBid]:
    """Convert heterogeneous price/yield investor bids onto exact bond pricing coordinates."""
    sched = schedule if schedule is not None else build_schedule(bond)
    accrued, _, _ = sched.accrued_interest(settlement_date, bond)
    scale = Decimal("100") / bond.notional
    acc_100 = accrued * scale

    resolved: list[ResolvedBid] = []
    for bid in bids:
        if bid.limit_yield is not None:
            dirty_100 = price_from_ytm(bond, sched, settlement_date, bid.limit_yield) * scale
            clean_100 = dirty_100 - acc_100
            ytm = bid.limit_yield
        else:
            assert bid.limit_price_per_100 is not None
            clean_100 = bid.limit_price_per_100
            dirty_100 = clean_100 + acc_100
            dirty_raw = dirty_100 / scale
            solved = solve_ytm(bond, sched, settlement_date, dirty_raw)
            if solved is None:
                raise ValueError(f"Could not solve YTM for bid {bid.bidder_id} at price {clean_100}.")
            ytm = solved
        resolved.append(
            ResolvedBid(
                bidder_id=bid.bidder_id,
                quantity=bid.quantity,
                clean_price_per_100=clean_100,
                dirty_price_per_100=dirty_100,
                ytm=ytm,
            )
        )
    # Deterministic descending sort by clean price (then bidder_id tie-breaker)
    resolved.sort(key=lambda b: (-b.clean_price_per_100, b.bidder_id))
    return resolved


def arc_price_elasticity(p1: Decimal, q1: Decimal, p2: Decimal, q2: Decimal) -> Decimal:
    """Midpoint arc price elasticity of demand: ((Q2-Q1)/Q_avg) / ((P2-P1)/P_avg)."""
    if p1 == p2 or (q1 + q2) == ZERO or (p1 + p2) == ZERO:
        return ZERO
    dq_rel = (q2 - q1) / ((q1 + q2) / Decimal("2"))
    dp_rel = (p2 - p1) / ((p1 + p2) / Decimal("2"))
    return ORACLE_CTX.divide(dq_rel, dp_rel)


class IsoelasticDemandCurve:
    """Constant price elasticity demand: Q(P) = Q0 * (P / P0)^epsilon (with epsilon < 0)."""

    def __init__(self, ref_price: Decimal, ref_quantity: Decimal, elasticity: Decimal) -> None:
        if ref_price <= ZERO or ref_quantity <= ZERO:
            raise ValueError("Reference price and quantity must be positive.")
        if elasticity >= ZERO:
            raise ValueError("Law of demand requires elasticity < 0.")
        self.ref_price = ref_price
        self.ref_quantity = ref_quantity
        self.elasticity = elasticity

    def quantity_at_price(self, price_per_100: Decimal) -> Decimal:
        ratio = float(price_per_100 / self.ref_price)
        q = float(self.ref_quantity) * (ratio ** float(self.elasticity))
        return to_dec(f"{q:.12f}")

    def metrics_at_ytm(
        self,
        bond: BondSpec,
        settlement_date: date,
        ytm: Decimal,
        schedule: CashFlowSchedule | None = None,
    ) -> ElasticityMetrics:
        sched = schedule if schedule is not None else build_schedule(bond)
        clean_100, dirty_100, mod_dur = _bond_price_and_duration_at_ytm(bond, sched, settlement_date, ytm)
        q = self.quantity_at_price(dirty_100)
        # Coupling identity: dQ/dy = (dQ/dP)*(dP/dy) => (dQ/dy)/Q = -epsilon * D_mod
        yield_semi = -self.elasticity * mod_dur
        yield_el = yield_semi * ytm
        abs_e = abs(self.elasticity)
        regime: Literal["ELASTIC", "UNIT_ELASTIC", "INELASTIC"] = (
            "UNIT_ELASTIC" if abs(abs_e - ONE) < Decimal("1e-6")
            else ("ELASTIC" if abs_e > ONE else "INELASTIC")
        )
        return ElasticityMetrics(
            price_per_100=dirty_100,
            ytm=ytm,
            quantity=q,
            price_elasticity=self.elasticity,
            yield_semi_elasticity=yield_semi,
            yield_elasticity=yield_el,
            modified_duration=mod_dur,
            regime=regime,
        )


class LogitYieldDemandCurve:
    """Institutional S-curve demand in yield space: Q(y) = Q_max / (1 + exp(-beta * (y - y_mid))).

    Higher yields attract exponentially higher institutional subscription up to Q_max,
    inducing duration-coupled nonlinear price elasticity eps(P) = -beta * (1 - Q/Q_max) / D_mod(y).
    """

    def __init__(self, q_max: Decimal, y_mid: Decimal, beta: Decimal) -> None:
        if q_max <= ZERO or beta <= ZERO:
            raise ValueError("q_max and beta must be strictly positive (Law of Demand: dQ/dy > 0).")
        self.q_max = q_max
        self.y_mid = y_mid
        self.beta = beta

    def quantity_at_ytm(self, ytm: Decimal) -> Decimal:
        exponent = float(-self.beta * (ytm - self.y_mid))
        # Numerically stable logistic
        if exponent > 60.0:
            val = float(self.q_max) * math.exp(-exponent)
        elif exponent < -60.0:
            val = float(self.q_max)
        else:
            val = float(self.q_max) / (1.0 + math.exp(exponent))
        return to_dec(f"{val:.12f}")

    def metrics_at_ytm(
        self,
        bond: BondSpec,
        settlement_date: date,
        ytm: Decimal,
        schedule: CashFlowSchedule | None = None,
    ) -> ElasticityMetrics:
        sched = schedule if schedule is not None else build_schedule(bond)
        _, dirty_100, mod_dur = _bond_price_and_duration_at_ytm(bond, sched, settlement_date, ytm)
        q = self.quantity_at_ytm(ytm)
        frac_unfilled = ONE - (q / self.q_max)
        yield_semi = self.beta * frac_unfilled
        yield_el = yield_semi * ytm
        # Exact chain-rule price elasticity: (dQ/dP)*(P/Q) = ((dQ/dy)/Q) / ((dP/dy)/P) = -yield_semi / D_mod
        price_el = -yield_semi / mod_dur if mod_dur > ZERO else ZERO
        abs_e = abs(price_el)
        regime: Literal["ELASTIC", "UNIT_ELASTIC", "INELASTIC"] = (
            "UNIT_ELASTIC" if abs(abs_e - ONE) < Decimal("1e-6")
            else ("ELASTIC" if abs_e > ONE else "INELASTIC")
        )
        return ElasticityMetrics(
            price_per_100=dirty_100,
            ytm=ytm,
            quantity=q,
            price_elasticity=price_el,
            yield_semi_elasticity=yield_semi,
            yield_elasticity=yield_el,
            modified_duration=mod_dur,
            regime=regime,
        )

    def clear_target_size(
        self,
        bond: BondSpec,
        settlement_date: date,
        target_size: Decimal,
        schedule: CashFlowSchedule | None = None,
    ) -> tuple[Decimal, Decimal, ElasticityMetrics]:
        """Solve exact clearing (ytm, dirty_price_100, elasticity_metrics) where Q(y) = target_size."""
        if target_size <= ZERO or target_size >= self.q_max:
            raise ValueError(f"target_size ({target_size}) must satisfy 0 < target_size < q_max ({self.q_max}).")
        ratio = float((self.q_max - target_size) / target_size)
        y_clear = self.y_mid - to_dec(f"{math.log(ratio):.12f}") / self.beta
        metrics = self.metrics_at_ytm(bond, settlement_date, y_clear, schedule=schedule)
        return y_clear, metrics.price_per_100, metrics


def clear_primary_issuance(
    bond: BondSpec,
    settlement_date: date,
    bids: list[InvestorBid],
    target_issue_size: Decimal,
    auction_type: Literal["UNIFORM", "DISCRIMINATORY"] = "UNIFORM",
    reserve_clean_price_per_100: Decimal | None = None,
) -> AuctionClearingResult:
    """Clear a primary bond auction deterministically with pro-rata marginal tie-breaking."""
    if target_issue_size <= ZERO:
        raise ValueError("target_issue_size must be positive.")

    sched = build_schedule(bond)
    resolved = resolve_bids(bond, settlement_date, bids, schedule=sched)
    if reserve_clean_price_per_100 is not None:
        eligible = [b for b in resolved if b.clean_price_per_100 >= reserve_clean_price_per_100]
    else:
        eligible = resolved

    if not eligible:
        raise ValueError("No eligible bids meet reserve price.")

    total_demand = sum((b.quantity for b in eligible), ZERO)
    bid_to_cover = ORACLE_CTX.divide(total_demand, target_issue_size)

    # Group eligible bids by identical clean_price_per_100 descending for exact pro-rata tie-breaking.
    price_levels: list[tuple[Decimal, list[ResolvedBid]]] = []
    for b in eligible:
        if price_levels and price_levels[-1][0] == b.clean_price_per_100:
            price_levels[-1][1].append(b)
        else:
            price_levels.append((b.clean_price_per_100, [b]))

    remaining = target_issue_size
    clearing_bid = eligible[-1]
    alloc_map: dict[str, Decimal] = {}

    for _, group in price_levels:
        group_qty = sum((b.quantity for b in group), ZERO)
        if remaining <= ZERO:
            for b in group:
                alloc_map[b.bidder_id] = ZERO
        elif group_qty <= remaining:
            for b in group:
                alloc_map[b.bidder_id] = b.quantity
            remaining -= group_qty
            clearing_bid = group[0]
        else:
            # Marginal price level: pro-rata allocation preserving sum == remaining
            fill_ratio = ORACLE_CTX.divide(remaining, group_qty)
            for idx, b in enumerate(group):
                if idx == len(group) - 1:
                    allocated_so_far = sum((alloc_map[x.bidder_id] for x in group[:-1]), ZERO)
                    alloc_map[b.bidder_id] = remaining - allocated_so_far
                else:
                    alloc_map[b.bidder_id] = b.quantity * fill_ratio
            clearing_bid = group[0]
            remaining = ZERO

    allocated_size = target_issue_size - remaining
    allocations: list[BidAllocation] = []
    total_proceeds = ZERO

    for b in eligible:
        alloc_q = alloc_map.get(b.bidder_id, ZERO)
        exec_clean = (
            clearing_bid.clean_price_per_100
            if auction_type == "UNIFORM"
            else b.clean_price_per_100
        )
        exec_dirty = (
            clearing_bid.dirty_price_per_100
            if auction_type == "UNIFORM"
            else b.dirty_price_per_100
        )
        total_proceeds += alloc_q * (exec_dirty / Decimal("100"))
        allocations.append(
            BidAllocation(
                bidder_id=b.bidder_id,
                requested_quantity=b.quantity,
                allocated_quantity=alloc_q,
                fill_ratio=ORACLE_CTX.divide(alloc_q, b.quantity),
                limit_clean_price_per_100=b.clean_price_per_100,
                execution_clean_price_per_100=exec_clean,
            )
        )

    # Estimate marginal arc price elasticity around the clearing price level
    marginal_el = ZERO
    if len(price_levels) >= 2:
        cum_q = ZERO
        cum_points: list[tuple[Decimal, Decimal]] = []
        for p_lvl, grp in price_levels:
            cum_q += sum((b.quantity for b in grp), ZERO)
            cum_points.append((p_lvl, cum_q))
        # Find clearing level index
        clr_idx = next(
            (i for i, (p_lvl, _) in enumerate(cum_points) if p_lvl == clearing_bid.clean_price_per_100),
            len(cum_points) - 1,
        )
        i0 = max(0, clr_idx - 1)
        i1 = min(len(cum_points) - 1, i0 + 1)
        if i1 > i0:
            marginal_el = arc_price_elasticity(
                cum_points[i0][0], cum_points[i0][1],
                cum_points[i1][0], cum_points[i1][1],
            )

    return AuctionClearingResult(
        auction_type=auction_type,
        target_issue_size=target_issue_size,
        allocated_size=allocated_size,
        total_demand=total_demand,
        bid_to_cover=bid_to_cover,
        clearing_clean_price_per_100=clearing_bid.clean_price_per_100,
        clearing_dirty_price_per_100=clearing_bid.dirty_price_per_100,
        clearing_ytm=clearing_bid.ytm,
        total_gross_proceeds=total_proceeds,
        marginal_price_elasticity=marginal_el,
        allocations=tuple(allocations),
    )


def compute_execution_slippage(
    bond: BondSpec,
    settlement_date: date,
    bids: list[InvestorBid],
    trade_size: Decimal,
) -> SlippageEstimate:
    """Compute VWAP execution price and yield slippage for filling `trade_size` into an elastic bid book."""
    if trade_size <= ZERO:
        raise ValueError("trade_size must be positive.")

    sched = build_schedule(bond)
    resolved = resolve_bids(bond, settlement_date, bids, schedule=sched)
    total_avail = sum((b.quantity for b in resolved), ZERO)
    if trade_size > total_avail:
        raise ValueError(f"Insufficient book depth: trade_size {trade_size} > available {total_avail}.")

    top_bid = resolved[0]
    rem = trade_size
    weighted_sum = ZERO
    marginal_bid = top_bid

    for b in resolved:
        take = min(rem, b.quantity)
        if take > ZERO:
            weighted_sum += take * b.clean_price_per_100
            marginal_bid = b
            rem -= take
        if rem <= ZERO:
            break

    vwap = ORACLE_CTX.divide(weighted_sum, trade_size)
    price_impact_pct = ((vwap - top_bid.clean_price_per_100) / top_bid.clean_price_per_100) * Decimal("100")

    # Solve YTM at VWAP
    accrued, _, _ = sched.accrued_interest(settlement_date, bond)
    scale = Decimal("100") / bond.notional
    vwap_dirty_raw = (vwap + accrued * scale) / scale
    vwap_ytm = solve_ytm(bond, sched, settlement_date, vwap_dirty_raw)
    yield_impact_bps = (
        (vwap_ytm - top_bid.ytm) * Decimal("10000")
        if vwap_ytm is not None
        else ZERO
    )

    local_el = arc_price_elasticity(
        top_bid.clean_price_per_100, top_bid.quantity,
        marginal_bid.clean_price_per_100, trade_size,
    )
    return SlippageEstimate(
        trade_size=trade_size,
        top_price_per_100=top_bid.clean_price_per_100,
        vwap_price_per_100=vwap,
        marginal_price_per_100=marginal_bid.clean_price_per_100,
        price_impact_pct=price_impact_pct,
        yield_impact_bps=yield_impact_bps,
        local_arc_elasticity=local_el,
    )
