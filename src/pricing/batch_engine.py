"""High-throughput vectorized NumPy SOA bond pricing, YTM, and risk engine."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
import numpy as np

from ..core.calendar import HolidayCalendar
from ..core.daycount import year_fraction
from ..core.types import DayCountConvention, Frequency, InstrumentKind
from ..instruments.schedule import build_schedule
from ..instruments.termsheet import BondSpec
from ..market.curves import YieldCurve


@dataclass(frozen=True)
class CompiledPortfolio:
    """Contiguous Structure-of-Arrays (SOA) representation of a bond portfolio."""

    bond_ids: tuple[str, ...]
    n_bonds: int
    total_flows: int
    # Per-bond arrays (length n_bonds)
    bond_starts: np.ndarray        # int64 start index in flat flow arrays
    bond_counts: np.ndarray        # int64 flow count per bond
    notionals: np.ndarray          # float64
    accrued: np.ndarray            # float64
    frequencies: np.ndarray        # float64 (1, 2, 4, 12; 1 for zero-coupon)
    settle_times: np.ndarray       # float64 time from valuation_date to settlement_date
    credit_spreads: np.ndarray     # float64 decimal (bps / 10000)
    init_ytm_guess: np.ndarray     # float64 coupon rate initial guess
    has_flows_mask: np.ndarray     # bool
    # Flat CSR flow arrays (length total_flows)
    flow_bond_idx: np.ndarray      # int64 owning bond index
    flow_amounts: np.ndarray       # float64
    flow_pay_times: np.ndarray     # float64 time from valuation_date to payment_date
    flow_p_exps: np.ndarray        # float64 period exponent for YTM compounding


@dataclass(frozen=True)
class BatchValuationResult:
    """Vectorized valuation and risk output arrays aligned with `CompiledPortfolio.bond_ids`."""

    bond_ids: tuple[str, ...]
    dirty_prices: np.ndarray
    clean_prices: np.ndarray
    accrued_interests: np.ndarray
    dirty_prices_par100: np.ndarray
    clean_prices_par100: np.ndarray
    ytms: np.ndarray
    macaulay_durations: np.ndarray
    modified_durations: np.ndarray
    convexities: np.ndarray
    dv01_per_100: np.ndarray


def compile_portfolio(
    bonds: list[BondSpec],
    curve: YieldCurve,
    settlement_overrides: dict[str, date] | None = None,
) -> CompiledPortfolio:
    """Compile heterogeneous BondSpecs into a cache-friendly contiguous SOA tensor representation."""
    n_bonds = len(bonds)
    bond_ids: list[str] = []
    bond_starts = np.zeros(n_bonds, dtype=np.int64)
    bond_counts = np.zeros(n_bonds, dtype=np.int64)
    notionals = np.zeros(n_bonds, dtype=np.float64)
    accrued_arr = np.zeros(n_bonds, dtype=np.float64)
    frequencies = np.ones(n_bonds, dtype=np.float64)
    settle_times = np.zeros(n_bonds, dtype=np.float64)
    credit_spreads = np.zeros(n_bonds, dtype=np.float64)
    init_guesses = np.zeros(n_bonds, dtype=np.float64)
    has_flows = np.zeros(n_bonds, dtype=bool)

    flow_bond_idx_list: list[int] = []
    flow_amt_list: list[float] = []
    flow_time_list: list[float] = []
    flow_pexp_list: list[float] = []

    val_date = curve.valuation_date
    cal_cache: dict = {}

    def _get_cal(name):
        if name not in cal_cache:
            cal_cache[name] = HolidayCalendar(name)
        return cal_cache[name]

    def _fwd_lookup(_fd: date, acc_s: date, acc_e: date, alpha: Decimal) -> Decimal:
        t1 = curve.time_from_date_dec(acc_s)
        t2 = curve.time_from_date_dec(acc_e)
        if t2 <= t1:
            return curve.zero_rate_dec(t1)
        df1 = curve.discount_factor_dec(t1)
        df2 = curve.discount_factor_dec(t2)
        return (df1 / df2 - Decimal("1")) / alpha

    cursor = 0
    for b_idx, bond in enumerate(bonds):
        bond_ids.append(bond.bond_id)
        cal = _get_cal(bond.calendar)
        if settlement_overrides and bond.bond_id in settlement_overrides:
            settle = settlement_overrides[bond.bond_id]
        elif bond.settlement_days == 0:
            settle = val_date
        else:
            settle = cal.shift_business_days(val_date, bond.settlement_days)

        fwd_cb = _fwd_lookup if bond.instrument_kind == InstrumentKind.FLOATING_RATE else None
        sched = build_schedule(bond, forward_rate_lookup=fwd_cb, valuation_date=val_date)
        acc_amt, is_ex_div, _ = sched.accrued_interest(settle, bond)

        notionals[b_idx] = float(bond.notional)
        accrued_arr[b_idx] = float(acc_amt)
        freq_int = int(bond.frequency.value) if bond.frequency != Frequency.ZERO else 1
        frequencies[b_idx] = float(freq_int)
        settle_times[b_idx] = float(curve.time_from_date_dec(settle))
        credit_spreads[b_idx] = float(bond.credit_spread_bps) / 10000.0
        init_guesses[b_idx] = max(-0.05, min(0.50, float(bond.coupon_rate)))

        bond_starts[b_idx] = cursor
        cum_p = 0.0
        first_seen = False
        cnt = 0

        for ev in sched.events:
            if ev.payment_date <= settle:
                continue
            eff_cf = float(ev.principal_amount if (not first_seen and is_ex_div) else ev.total_amount)

            if bond.instrument_kind == InstrumentKind.ZERO_COUPON:
                p_exp = float(year_fraction(settle, ev.payment_date, bond.day_count))
            elif not first_seen:
                if settle <= ev.accrual_start:
                    gap = float(year_fraction(settle, ev.accrual_start, bond.day_count))
                    p_exp = (gap + float(ev.day_count_fraction)) * float(freq_int)
                else:
                    alpha_acc = float(
                        year_fraction(
                            ev.accrual_start,
                            settle,
                            bond.day_count,
                            ref_start=ev.ref_start,
                            ref_end=ev.ref_end,
                            freq=bond.frequency,
                            termination_date=bond.maturity_date,
                            is_last_period=ev.is_final,
                        )
                    )
                    ev_alpha = float(ev.day_count_fraction)
                    rem_alpha = ev_alpha - alpha_acc
                    if ev_alpha > 0.0 and not ev.is_stub:
                        p_exp = rem_alpha / ev_alpha
                    else:
                        p_exp = rem_alpha * float(freq_int)
                cum_p = p_exp
            else:
                step_p = 1.0 if not ev.is_stub else float(ev.day_count_fraction) * float(freq_int)
                cum_p += step_p
                p_exp = cum_p

            first_seen = True
            if eff_cf != 0.0:
                flow_bond_idx_list.append(b_idx)
                flow_amt_list.append(eff_cf)
                flow_time_list.append(float(curve.time_from_date_dec(ev.payment_date)))
                flow_pexp_list.append(p_exp)
                cnt += 1

        bond_counts[b_idx] = cnt
        has_flows[b_idx] = cnt > 0
        cursor += cnt

    return CompiledPortfolio(
        bond_ids=tuple(bond_ids),
        n_bonds=n_bonds,
        total_flows=cursor,
        bond_starts=bond_starts,
        bond_counts=bond_counts,
        notionals=notionals,
        accrued=accrued_arr,
        frequencies=frequencies,
        settle_times=settle_times,
        credit_spreads=credit_spreads,
        init_ytm_guess=init_guesses,
        has_flows_mask=has_flows,
        flow_bond_idx=np.array(flow_bond_idx_list, dtype=np.int64),
        flow_amounts=np.array(flow_amt_list, dtype=np.float64),
        flow_pay_times=np.array(flow_time_list, dtype=np.float64),
        flow_p_exps=np.array(flow_pexp_list, dtype=np.float64),
    )


def _segmented_sum(values: np.ndarray, starts: np.ndarray, has_flows: np.ndarray, n_bonds: int) -> np.ndarray:
    """Deterministic segmented sum using np.add.reduceat on non-empty bonds."""
    out = np.zeros(n_bonds, dtype=np.float64)
    if len(values) == 0 or not np.any(has_flows):
        return out
    if np.all(has_flows):
        return np.add.reduceat(values, starts)
    active_starts = starts[has_flows]
    out[has_flows] = np.add.reduceat(values, active_starts)
    return out


def _solve_batch_ytm_and_risk(
    compiled: CompiledPortfolio,
    dirty_prices: np.ndarray,
    tol: float = 1e-12,
    max_iter: int = 35,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized safeguarded Halley YTM solver + exact duration/convexity across all bonds."""
    n = compiled.n_bonds
    ytms = np.full(n, np.nan, dtype=np.float64)
    mac_durs = np.zeros(n, dtype=np.float64)
    mod_durs = np.zeros(n, dtype=np.float64)
    convexities = np.zeros(n, dtype=np.float64)
    dv01_100 = np.zeros(n, dtype=np.float64)

    if compiled.total_flows == 0:
        return ytms, mac_durs, mod_durs, convexities, dv01_100

    valid = compiled.has_flows_mask & (dirty_prices > 0.0)
    if not np.any(valid):
        return ytms, mac_durs, mod_durs, convexities, dv01_100

    f_bond = compiled.frequencies
    b_idx = compiled.flow_bond_idx
    cf = compiled.flow_amounts
    p_exp = compiled.flow_p_exps
    starts = compiled.bond_starts
    has_flows = compiled.has_flows_mask

    lo = -0.95 * f_bond
    hi = np.full(n, 5.0, dtype=np.float64)
    y = np.clip(compiled.init_ytm_guess.copy(), lo + 1e-3, hi - 1e-3)
    active = valid.copy()

    inv_f_flow = 1.0 / f_bond[b_idx]

    for _ in range(max_iter):
        if not np.any(active):
            break

        base_bond = 1.0 + y / f_bond
        base_flow = base_bond[b_idx]
        inv_base_flow = 1.0 / base_flow

        disc = np.power(base_flow, -p_exp)
        pv_k = cf * disc
        dp_k = -p_exp * inv_f_flow * pv_k * inv_base_flow
        d2p_k = p_exp * (p_exp + 1.0) * (inv_f_flow * inv_f_flow) * pv_k * (inv_base_flow * inv_base_flow)

        p_val = _segmented_sum(pv_k, starts, has_flows, n)
        dp_val = _segmented_sum(dp_k, starts, has_flows, n)
        d2p_val = _segmented_sum(d2p_k, starts, has_flows, n)

        f_val = p_val - dirty_prices
        converged = active & ((np.abs(f_val) <= tol) | (np.abs(hi - lo) <= tol))
        active = active & (~converged)
        if not np.any(active):
            break

        # Narrow bracket
        lo = np.where(active & (f_val > 0.0), np.maximum(lo, y), lo)
        hi = np.where(active & (f_val <= 0.0), np.minimum(hi, y), hi)

        # Safeguarded Halley step
        denom = 2.0 * dp_val * dp_val - f_val * d2p_val
        with np.errstate(divide="ignore", invalid="ignore"):
            cand = y - (2.0 * f_val * dp_val) / denom
        in_bracket = np.isfinite(cand) & (cand > lo) & (cand < hi) & (denom != 0.0)
        y_next = np.where(in_bracket, cand, 0.5 * (lo + hi))
        y = np.where(active, y_next, y)

    ytms = np.where(valid, y, np.nan)

    # Compute exact analytical duration & convexity in one vectorized pass
    base_bond = np.where(valid, 1.0 + y / f_bond, 1.0)
    base_flow = base_bond[b_idx]
    pv_k = cf * np.power(base_flow, -p_exp)
    t_k = p_exp * inv_f_flow
    weighted_t = _segmented_sum(t_k * pv_k, starts, has_flows, n)
    conv_sum = _segmented_sum(p_exp * (p_exp + 1.0) * (inv_f_flow * inv_f_flow) * pv_k, starts, has_flows, n)

    with np.errstate(divide="ignore", invalid="ignore"):
        mac_durs = np.where(valid, weighted_t / dirty_prices, 0.0)
        mod_durs = np.where(valid, mac_durs / base_bond, 0.0)
        convexities = np.where(valid, conv_sum / (dirty_prices * base_bond * base_bond), 0.0)
        dirty_100 = dirty_prices * (100.0 / compiled.notionals)
        dv01_100 = mod_durs * dirty_100 * 1e-4

    return ytms, mac_durs, mod_durs, convexities, dv01_100


def price_compiled_batch(
    compiled: CompiledPortfolio,
    curve: YieldCurve,
    solve_ytm: bool = True,
) -> BatchValuationResult:
    """Price a pre-compiled SOA portfolio in a single vectorized NumPy pass."""
    n = compiled.n_bonds
    if compiled.total_flows == 0:
        zeros = np.zeros(n, dtype=np.float64)
        return BatchValuationResult(
            bond_ids=compiled.bond_ids,
            dirty_prices=zeros,
            clean_prices=-compiled.accrued,
            accrued_interests=compiled.accrued.copy(),
            dirty_prices_par100=zeros,
            clean_prices_par100=-compiled.accrued * (100.0 / compiled.notionals),
            ytms=np.full(n, np.nan, dtype=np.float64),
            macaulay_durations=zeros,
            modified_durations=zeros,
            convexities=zeros,
            dv01_per_100=zeros,
        )

    b_idx = compiled.flow_bond_idx
    flow_spreads = compiled.credit_spreads[b_idx]
    df_flows = curve.discount_factors_np(compiled.flow_pay_times, spread_arr=flow_spreads)
    df_settle = curve.discount_factors_np(compiled.settle_times, spread_arr=compiled.credit_spreads)
    fwd_dfs = df_flows / df_settle[b_idx]

    pv_flows = compiled.flow_amounts * fwd_dfs
    dirty_prices = _segmented_sum(pv_flows, compiled.bond_starts, compiled.has_flows_mask, n)
    clean_prices = dirty_prices - compiled.accrued

    scale_100 = 100.0 / compiled.notionals
    dirty_100 = dirty_prices * scale_100
    clean_100 = clean_prices * scale_100

    if solve_ytm:
        ytms, mac_d, mod_d, conv, dv01 = _solve_batch_ytm_and_risk(compiled, dirty_prices)
    else:
        ytms = np.full(n, np.nan, dtype=np.float64)
        mac_d = np.zeros(n, dtype=np.float64)
        mod_d = np.zeros(n, dtype=np.float64)
        conv = np.zeros(n, dtype=np.float64)
        dv01 = np.zeros(n, dtype=np.float64)

    return BatchValuationResult(
        bond_ids=compiled.bond_ids,
        dirty_prices=dirty_prices,
        clean_prices=clean_prices,
        accrued_interests=compiled.accrued.copy(),
        dirty_prices_par100=dirty_100,
        clean_prices_par100=clean_100,
        ytms=ytms,
        macaulay_durations=mac_d,
        modified_durations=mod_d,
        convexities=conv,
        dv01_per_100=dv01,
    )


def price_portfolio_batch(
    bonds: list[BondSpec],
    curve: YieldCurve,
    solve_ytm: bool = True,
) -> BatchValuationResult:
    """Compile and price a list of BondSpecs end-to-end."""
    compiled = compile_portfolio(bonds, curve)
    return price_compiled_batch(compiled, curve, solve_ytm=solve_ytm)
