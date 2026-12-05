"""50-digit Decimal exact pricing oracle: PV, Clean/Dirty, YTM, Z-spread, Duration, Convexity, KRD."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
import math

from ..core.calendar import HolidayCalendar
from ..core.daycount import year_fraction
from ..core.types import (
    DayCountConvention,
    Frequency,
    HUNDRED,
    InstrumentKind,
    ORACLE_CTX,
    ONE,
    ValuationResult,
    ZERO,
    dec_exp,
    dec_pow,
    quantize_price,
    to_dec,
)
from ..instruments.schedule import CashFlowEvent, CashFlowSchedule, build_schedule
from ..instruments.termsheet import BondSpec
from ..market.curves import YieldCurve
from .lattice import price_callable_puttable_lattice


DEFAULT_KEY_TENORS: tuple[Decimal, ...] = (
    Decimal("0.5"),
    Decimal("1"),
    Decimal("2"),
    Decimal("5"),
    Decimal("10"),
    Decimal("20"),
    Decimal("30"),
)


def _settlement_date(bond: BondSpec, valuation_date: date, override: date | None) -> date:
    if override is not None:
        return override
    if bond.settlement_days == 0:
        return valuation_date
    return HolidayCalendar(bond.calendar).shift_business_days(valuation_date, bond.settlement_days)


def _remaining_cashflows_and_periods(
    bond: BondSpec,
    schedule: CashFlowSchedule,
    settlement_date: date,
    is_ex_div: bool,
) -> list[tuple[CashFlowEvent, Decimal, Decimal]]:
    """Return list of (event, effective_cf_amount, period_exponent) for settlement > dated_date.

    `period_exponent` is measured in compounding periods `f` (or years if `ZERO_COUPON`).
    """
    freq_int = int(bond.frequency.value)
    freq_dec = Decimal(freq_int) if freq_int > 0 else ONE

    remaining: list[tuple[CashFlowEvent, Decimal, Decimal]] = []
    cum_periods = ZERO
    first_active_seen = False

    for ev in schedule.events:
        if ev.payment_date <= settlement_date:
            continue

        # Determine effective cash flow (ex-dividend drops coupon on the first period).
        if not first_active_seen and is_ex_div:
            eff_cf = ev.principal_amount
        else:
            eff_cf = ev.total_amount

        if bond.instrument_kind == InstrumentKind.ZERO_COUPON:
            p_exp = year_fraction(settlement_date, ev.payment_date, bond.day_count)
        elif not first_active_seen:
            if settlement_date <= ev.accrual_start:
                # Forward-settling before first accrual start.
                gap = year_fraction(settlement_date, ev.accrual_start, bond.day_count)
                p_exp = ORACLE_CTX.multiply(ORACLE_CTX.add(gap, ev.day_count_fraction), freq_dec)
            else:
                alpha_acc = year_fraction(
                    ev.accrual_start,
                    settlement_date,
                    bond.day_count,
                    ref_start=ev.ref_start,
                    ref_end=ev.ref_end,
                    freq=bond.frequency,
                    termination_date=bond.maturity_date,
                    is_last_period=ev.is_final,
                )
                rem_alpha = ORACLE_CTX.subtract(ev.day_count_fraction, alpha_acc)
                # Regular coupon periods scale exactly to 1.0 period per ev.day_count_fraction * freq_dec;
                # normalize by ev.day_count_fraction so regular periods yield exact integer steps.
                if ev.day_count_fraction > ZERO and not ev.is_stub:
                    p_exp = ORACLE_CTX.divide(rem_alpha, ev.day_count_fraction)
                else:
                    p_exp = ORACLE_CTX.multiply(rem_alpha, freq_dec)
            cum_periods = p_exp
        else:
            step_p = ONE if not ev.is_stub else ORACLE_CTX.multiply(ev.day_count_fraction, freq_dec)
            cum_periods = ORACLE_CTX.add(cum_periods, step_p)
            p_exp = cum_periods

        first_active_seen = True
        if eff_cf != ZERO:
            remaining.append((ev, eff_cf, p_exp))

    return remaining


def price_from_ytm(
    bond: BondSpec,
    schedule: CashFlowSchedule,
    settlement_date: date,
    ytm: Decimal,
) -> Decimal:
    """Compute exact 50-digit dirty price given periodic (or annual for ZCB) YTM."""
    _, is_ex_div, _ = schedule.accrued_interest(settlement_date, bond)
    legs = _remaining_cashflows_and_periods(bond, schedule, settlement_date, is_ex_div)
    if not legs:
        return ZERO

    freq_dec = Decimal(int(bond.frequency.value)) if bond.frequency != Frequency.ZERO else ONE
    base = ORACLE_CTX.add(ONE, ORACLE_CTX.divide(ytm, freq_dec))
    if base <= ZERO:
        raise ValueError(f"Yield {ytm} causes non-positive discounting base {base}.")

    pv = ZERO
    for _, cf, p_exp in legs:
        disc = dec_pow(base, -p_exp)
        pv = ORACLE_CTX.add(pv, ORACLE_CTX.multiply(cf, disc))
    return pv


def solve_ytm(
    bond: BondSpec,
    schedule: CashFlowSchedule,
    settlement_date: date,
    target_dirty_price: Decimal,
    tol: Decimal = Decimal("1e-16"),
) -> Decimal | None:
    """Solve exact YTM using safeguarded Halley's method with Brent-Dekker bisection fallback."""
    _, is_ex_div, _ = schedule.accrued_interest(settlement_date, bond)
    legs = _remaining_cashflows_and_periods(bond, schedule, settlement_date, is_ex_div)
    if not legs or target_dirty_price <= ZERO:
        return None

    freq_dec = Decimal(int(bond.frequency.value)) if bond.frequency != Frequency.ZERO else ONE
    inv_f = ORACLE_CTX.divide(ONE, freq_dec)

    def _eval_and_derivs(y: Decimal) -> tuple[Decimal, Decimal, Decimal]:
        base = ORACLE_CTX.add(ONE, ORACLE_CTX.divide(y, freq_dec))
        inv_base = ORACLE_CTX.divide(ONE, base)
        inv_base2 = ORACLE_CTX.multiply(inv_base, inv_base)
        p_val = ZERO
        dp = ZERO
        d2p = ZERO
        for _, cf, p_exp in legs:
            disc = dec_pow(base, -p_exp)
            pv_k = ORACLE_CTX.multiply(cf, disc)
            p_val = ORACLE_CTX.add(p_val, pv_k)
            # dp/dy = -p_exp / f * pv_k / base
            term1 = ORACLE_CTX.multiply(ORACLE_CTX.multiply(-p_exp, inv_f), ORACLE_CTX.multiply(pv_k, inv_base))
            dp = ORACLE_CTX.add(dp, term1)
            # d2p/dy2 = p_exp * (p_exp + 1) / f^2 * pv_k / base^2
            p_plus_1 = ORACLE_CTX.add(p_exp, ONE)
            coeff2 = ORACLE_CTX.multiply(ORACLE_CTX.multiply(p_exp, p_plus_1), ORACLE_CTX.multiply(inv_f, inv_f))
            d2p = ORACLE_CTX.add(d2p, ORACLE_CTX.multiply(coeff2, ORACLE_CTX.multiply(pv_k, inv_base2)))
        return ORACLE_CTX.subtract(p_val, target_dirty_price), dp, d2p

    # Bracket search
    lo = ORACLE_CTX.multiply(Decimal("-0.95"), freq_dec)
    hi = Decimal("5.0")
    f_lo, _, _ = _eval_and_derivs(lo)
    f_hi, _, _ = _eval_and_derivs(hi)
    if f_lo * f_hi > ZERO:
        return None

    # Initial guess near coupon rate
    y = max(lo + Decimal("0.001"), min(hi - Decimal("0.001"), bond.coupon_rate))
    for _ in range(80):
        f_val, dp, d2p = _eval_and_derivs(y)
        if abs(f_val) <= tol or abs(hi - lo) <= tol:
            return y

        if f_val > ZERO:
            lo = max(lo, y)
        else:
            hi = min(hi, y)

        # Halley step: y_next = y - 2*f*f' / (2*(f')^2 - f*f'')
        denom = ORACLE_CTX.subtract(
            ORACLE_CTX.multiply(Decimal(2), ORACLE_CTX.multiply(dp, dp)),
            ORACLE_CTX.multiply(f_val, d2p),
        )
        y_next: Decimal | None = None
        if denom != ZERO:
            step = ORACLE_CTX.divide(ORACLE_CTX.multiply(Decimal(2), ORACLE_CTX.multiply(f_val, dp)), denom)
            candidate = ORACLE_CTX.subtract(y, step)
            if lo < candidate < hi:
                y_next = candidate

        if y_next is None:
            y = ORACLE_CTX.divide(ORACLE_CTX.add(lo, hi), Decimal(2))
        else:
            y = y_next

    return y


def solve_z_spread_bps(
    bond: BondSpec,
    schedule: CashFlowSchedule,
    curve: YieldCurve,
    settlement_date: date,
    target_dirty_price: Decimal,
    tol: Decimal = Decimal("1e-12"),
) -> Decimal | None:
    """Solve continuous Z-spread (bps) over `curve` matching `target_dirty_price`."""
    _, is_ex_div, _ = schedule.accrued_interest(settlement_date, bond)
    legs = _remaining_cashflows_and_periods(bond, schedule, settlement_date, is_ex_div)
    if not legs or target_dirty_price <= ZERO:
        return None

    t_settle = curve.time_from_date_dec(settlement_date)
    df_settle = curve.discount_factor_dec(t_settle)

    cf_nodes: list[tuple[Decimal, Decimal, Decimal]] = []
    for ev, eff_cf, _ in legs:
        t_pay = curve.time_from_date_dec(ev.payment_date)
        dt = ORACLE_CTX.subtract(t_pay, t_settle)
        fwd_df = ORACLE_CTX.divide(curve.discount_factor_dec(t_pay), df_settle)
        cf_nodes.append((eff_cf, dt, fwd_df))

    def _f_df(z: Decimal) -> tuple[Decimal, Decimal]:
        p = ZERO
        dp = ZERO
        for eff_cf, dt, fwd_df in cf_nodes:
            pv_k = ORACLE_CTX.multiply(ORACLE_CTX.multiply(eff_cf, fwd_df), dec_exp(-ORACLE_CTX.multiply(z, dt)))
            p = ORACLE_CTX.add(p, pv_k)
            dp = ORACLE_CTX.subtract(dp, ORACLE_CTX.multiply(dt, pv_k))
        return ORACLE_CTX.subtract(p, target_dirty_price), dp

    lo, hi = Decimal("-0.5"), Decimal("2.0")
    f_lo, _ = _f_df(lo)
    f_hi, _ = _f_df(hi)
    if f_lo * f_hi > ZERO:
        return None

    z = ORACLE_CTX.divide(bond.credit_spread_bps, Decimal("10000"))
    if not (lo < z < hi):
        z = ZERO

    for _ in range(60):
        f_val, dp = _f_df(z)
        if abs(f_val) <= tol or abs(hi - lo) <= tol:
            return ORACLE_CTX.multiply(z, Decimal("10000"))
        if f_val > ZERO:
            lo = max(lo, z)
        else:
            hi = min(hi, z)
        if dp != ZERO:
            cand = ORACLE_CTX.subtract(z, ORACLE_CTX.divide(f_val, dp))
            z = cand if lo < cand < hi else ORACLE_CTX.divide(ORACLE_CTX.add(lo, hi), Decimal(2))
        else:
            z = ORACLE_CTX.divide(ORACLE_CTX.add(lo, hi), Decimal(2))

    return ORACLE_CTX.multiply(z, Decimal("10000"))


def _curve_dirty_price(
    bond: BondSpec,
    schedule: CashFlowSchedule,
    curve: YieldCurve,
    settlement_date: date,
    is_ex_div: bool,
) -> Decimal:
    t_settle = curve.time_from_date_dec(settlement_date)
    spread_dec = ORACLE_CTX.divide(bond.credit_spread_bps, Decimal("10000"))
    df_settle = curve.discount_factor_dec(t_settle, extra_spread_dec=spread_dec)

    pv = ZERO
    first_seen = False
    for ev in schedule.events:
        if ev.payment_date <= settlement_date:
            continue
        eff_cf = ev.principal_amount if (not first_seen and is_ex_div) else ev.total_amount
        first_seen = True
        t_pay = curve.time_from_date_dec(ev.payment_date)
        df_pay = curve.discount_factor_dec(t_pay, extra_spread_dec=spread_dec)
        fwd_df = ORACLE_CTX.divide(df_pay, df_settle)
        pv = ORACLE_CTX.add(pv, ORACLE_CTX.multiply(eff_cf, fwd_df))
    return pv


def _analytical_risk_from_ytm(
    bond: BondSpec,
    schedule: CashFlowSchedule,
    settlement_date: date,
    dirty_price: Decimal,
    ytm: Decimal | None,
) -> tuple[Decimal, Decimal, Decimal, Decimal]:
    """Compute (macaulay_duration, modified_duration, convexity, dv01_per_100)."""
    if ytm is None or dirty_price <= ZERO:
        return ZERO, ZERO, ZERO, ZERO

    _, is_ex_div, _ = schedule.accrued_interest(settlement_date, bond)
    legs = _remaining_cashflows_and_periods(bond, schedule, settlement_date, is_ex_div)
    freq_dec = Decimal(int(bond.frequency.value)) if bond.frequency != Frequency.ZERO else ONE
    inv_f = ORACLE_CTX.divide(ONE, freq_dec)
    base = ORACLE_CTX.add(ONE, ORACLE_CTX.divide(ytm, freq_dec))
    if base <= ZERO:
        return ZERO, ZERO, ZERO, ZERO

    weighted_t = ZERO
    conv_sum = ZERO
    for _, cf, p_exp in legs:
        pv_k = ORACLE_CTX.multiply(cf, dec_pow(base, -p_exp))
        t_k = ORACLE_CTX.multiply(p_exp, inv_f)
        weighted_t = ORACLE_CTX.add(weighted_t, ORACLE_CTX.multiply(t_k, pv_k))
        term_c = ORACLE_CTX.multiply(
            ORACLE_CTX.multiply(p_exp, ORACLE_CTX.add(p_exp, ONE)),
            ORACLE_CTX.multiply(inv_f, inv_f),
        )
        conv_sum = ORACLE_CTX.add(conv_sum, ORACLE_CTX.multiply(term_c, pv_k))

    mac_dur = ORACLE_CTX.divide(weighted_t, dirty_price)
    mod_dur = ORACLE_CTX.divide(mac_dur, base)
    base2 = ORACLE_CTX.multiply(base, base)
    convexity = ORACLE_CTX.divide(conv_sum, ORACLE_CTX.multiply(dirty_price, base2))

    scale_to_100 = ORACLE_CTX.divide(HUNDRED, bond.notional)
    dirty_100 = ORACLE_CTX.multiply(dirty_price, scale_to_100)
    dv01_100 = ORACLE_CTX.multiply(ORACLE_CTX.multiply(mod_dur, dirty_100), Decimal("0.0001"))
    return mac_dur, mod_dur, convexity, dv01_100


def price_bond_exact(
    bond: BondSpec,
    curve: YieldCurve,
    settlement_date: date | None = None,
    lattice_volatility: float = 0.012,
    lattice_steps_per_year: int = 24,
    compute_krd: bool = True,
    key_tenors: tuple[Decimal, ...] = DEFAULT_KEY_TENORS,
) -> ValuationResult:
    """Price any BondSpec deterministically using 50-digit Decimal arithmetic (or calibrated lattice for options)."""
    settle = _settlement_date(bond, curve.valuation_date, settlement_date)

    # Forward rate lookup for floating-rate bonds.
    def _fwd_lookup(_fix_date: date, acc_start: date, acc_end: date, alpha: Decimal) -> Decimal:
        t1 = curve.time_from_date_dec(acc_start)
        t2 = curve.time_from_date_dec(acc_end)
        if t2 <= t1:
            return curve.zero_rate_dec(t1)
        df1 = curve.discount_factor_dec(t1)
        df2 = curve.discount_factor_dec(t2)
        return ORACLE_CTX.divide(ORACLE_CTX.subtract(ORACLE_CTX.divide(df1, df2), ONE), alpha)

    fwd_cb = _fwd_lookup if bond.instrument_kind == InstrumentKind.FLOATING_RATE else None
    schedule = build_schedule(bond, forward_rate_lookup=fwd_cb, valuation_date=curve.valuation_date)
    accrued, is_ex_div, _ = schedule.accrued_interest(settle, bond)

    has_options = bool(bond.call_schedule or bond.put_schedule)
    if has_options:
        dirty_price, accrued = price_callable_puttable_lattice(
            bond,
            schedule,
            curve,
            settle,
            volatility=lattice_volatility,
            oas_bps=0.0,
            steps_per_year=lattice_steps_per_year,
        )
    else:
        dirty_price = _curve_dirty_price(bond, schedule, curve, settle, is_ex_div)

    clean_price = ORACLE_CTX.subtract(dirty_price, accrued)
    scale_to_100 = ORACLE_CTX.divide(HUNDRED, bond.notional)
    dirty_100 = ORACLE_CTX.multiply(dirty_price, scale_to_100)
    clean_100 = ORACLE_CTX.multiply(clean_price, scale_to_100)
    accrued_100 = ORACLE_CTX.multiply(accrued, scale_to_100)

    ytm = solve_ytm(bond, schedule, settle, dirty_price)
    z_spread = solve_z_spread_bps(bond, schedule, curve, settle, dirty_price)
    mac_dur, mod_dur, convexity, dv01_100 = _analytical_risk_from_ytm(
        bond, schedule, settle, dirty_price, ytm
    )

    # Effective duration via +/- 1 bp parallel curve shock (critical for callable/puttable/FRN).
    eff_dur: Decimal | None = None
    krd_map: dict[str, Decimal] = {}
    if compute_krd and dirty_price > ZERO:
        bp = Decimal("1")
        dy = Decimal("0.0001")
        curve_up = curve.parallel_shift(bp)
        curve_dn = curve.parallel_shift(-bp)
        if has_options:
            p_up, _ = price_callable_puttable_lattice(
                bond, schedule, curve_up, settle,
                volatility=lattice_volatility, steps_per_year=lattice_steps_per_year,
            )
            p_dn, _ = price_callable_puttable_lattice(
                bond, schedule, curve_dn, settle,
                volatility=lattice_volatility, steps_per_year=lattice_steps_per_year,
            )
        else:
            sched_up = build_schedule(bond, forward_rate_lookup=(
                (lambda _fd, a_s, a_e, al: _fwd_on(curve_up, a_s, a_e, al))
                if bond.instrument_kind == InstrumentKind.FLOATING_RATE else None
            ), valuation_date=curve.valuation_date)
            sched_dn = build_schedule(bond, forward_rate_lookup=(
                (lambda _fd, a_s, a_e, al: _fwd_on(curve_dn, a_s, a_e, al))
                if bond.instrument_kind == InstrumentKind.FLOATING_RATE else None
            ), valuation_date=curve.valuation_date)
            p_up = _curve_dirty_price(bond, sched_up, curve_up, settle, is_ex_div)
            p_dn = _curve_dirty_price(bond, sched_dn, curve_dn, settle, is_ex_div)

        eff_dur = ORACLE_CTX.divide(
            ORACLE_CTX.subtract(p_dn, p_up),
            ORACLE_CTX.multiply(ORACLE_CTX.multiply(Decimal(2), dirty_price), dy),
        )
        if has_options:
            conv_eff = ORACLE_CTX.divide(
                ORACLE_CTX.subtract(ORACLE_CTX.add(p_up, p_dn), ORACLE_CTX.multiply(Decimal(2), dirty_price)),
                ORACLE_CTX.multiply(dirty_price, ORACLE_CTX.multiply(dy, dy)),
            )
            convexity = conv_eff
            dv01_100 = ORACLE_CTX.multiply(ORACLE_CTX.multiply(eff_dur, dirty_100), dy)

        for kt in key_tenors:
            c_k_up = curve.key_rate_shift(kt, key_tenors, bp)
            c_k_dn = curve.key_rate_shift(kt, key_tenors, -bp)
            if has_options:
                pk_up, _ = price_callable_puttable_lattice(
                    bond, schedule, c_k_up, settle,
                    volatility=lattice_volatility, steps_per_year=lattice_steps_per_year,
                )
                pk_dn, _ = price_callable_puttable_lattice(
                    bond, schedule, c_k_dn, settle,
                    volatility=lattice_volatility, steps_per_year=lattice_steps_per_year,
                )
            else:
                pk_up = _curve_dirty_price(bond, schedule, c_k_up, settle, is_ex_div)
                pk_dn = _curve_dirty_price(bond, schedule, c_k_dn, settle, is_ex_div)
            krd_val = ORACLE_CTX.divide(
                ORACLE_CTX.subtract(pk_dn, pk_up),
                ORACLE_CTX.multiply(ORACLE_CTX.multiply(Decimal(2), dirty_price), dy),
            )
            krd_map[f"{kt}Y"] = quantize_price(krd_val, Decimal("0.000001"))

    return ValuationResult(
        bond_id=bond.bond_id,
        dirty_price=quantize_price(dirty_price),
        clean_price=quantize_price(clean_price),
        accrued_interest=quantize_price(accrued),
        dirty_price_par100=quantize_price(dirty_100),
        clean_price_par100=quantize_price(clean_100),
        accrued_par100=quantize_price(accrued_100),
        ytm=quantize_price(ytm, Decimal("0.0000000001")) if ytm is not None else None,
        z_spread_bps=quantize_price(z_spread, Decimal("0.0001")) if z_spread is not None else None,
        oas_bps=Decimal("0.0000") if has_options else None,
        macaulay_duration=quantize_price(mac_dur, Decimal("0.000001")),
        modified_duration=quantize_price(mod_dur, Decimal("0.000001")),
        effective_duration=quantize_price(eff_dur, Decimal("0.000001")) if eff_dur is not None else None,
        convexity=quantize_price(convexity, Decimal("0.000001")),
        dv01_per_100=quantize_price(dv01_100, Decimal("0.000001")),
        key_rate_durations=krd_map,
        is_ex_dividend=is_ex_div,
        cashflow_count=len(schedule.events),
    )


def _fwd_on(curve: YieldCurve, acc_start: date, acc_end: date, alpha: Decimal) -> Decimal:
    t1 = curve.time_from_date_dec(acc_start)
    t2 = curve.time_from_date_dec(acc_end)
    if t2 <= t1:
        return curve.zero_rate_dec(t1)
    df1 = curve.discount_factor_dec(t1)
    df2 = curve.discount_factor_dec(t2)
    return ORACLE_CTX.divide(ORACLE_CTX.subtract(ORACLE_CTX.divide(df1, df2), ONE), alpha)
