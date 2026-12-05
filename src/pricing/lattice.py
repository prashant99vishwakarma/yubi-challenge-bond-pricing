"""Deterministic short-rate binomial lattice for callable and puttable bonds (OAS pricing)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
import math
import numpy as np

from ..core.daycount import year_fraction
from ..core.types import DayCountConvention, ORACLE_CTX, ONE, ZERO, to_dec
from ..instruments.schedule import CashFlowSchedule
from ..instruments.termsheet import BondSpec
from ..market.curves import YieldCurve


def price_callable_puttable_lattice(
    bond: BondSpec,
    schedule: CashFlowSchedule,
    curve: YieldCurve,
    settlement_date: date,
    volatility: float = 0.012,
    oas_bps: float = 0.0,
    steps_per_year: int = 24,
) -> tuple[Decimal, Decimal]:
    """Price a bond with embedded call/put options on a calibrated Ho-Lee binomial lattice.

    Calibrates step drifts alpha_i analytically via forward-induction Arrow-Debreu state
    prices so the lattice matches `curve` discount factors to machine precision.

    Returns (dirty_price, accrued_interest) as 50-digit Decimals.
    """
    accrued, is_ex_div, _ = schedule.accrued_interest(settlement_date, bond)
    future_events = [
        ev for ev in schedule.events
        if ev.payment_date > settlement_date
    ]
    if not future_events:
        return accrued, accrued

    maturity_t = float(
        year_fraction(settlement_date, future_events[-1].payment_date, DayCountConvention.ACT_365_FIXED)
    )
    if maturity_t <= 0.0:
        return accrued, accrued

    n_steps = max(4, int(round(maturity_t * steps_per_year)))
    dt = maturity_t / n_steps
    oas_dec = oas_bps / 10000.0
    credit_dec = float(bond.credit_spread_bps) / 10000.0
    total_spread = oas_dec + credit_dec

    # Precompute curve discount factors from settlement_date onto lattice grid t_i = i * dt.
    t_settle_val = curve.time_from_date_dec(settlement_date)
    df_settle_val = float(curve.discount_factor_dec(t_settle_val))

    df_grid = np.ones(n_steps + 1, dtype=np.float64)
    for i in range(1, n_steps + 1):
        t_from_val = float(t_settle_val) + i * dt
        df_val = float(curve.discount_factor_dec(to_dec(f"{t_from_val:.12f}")))
        df_grid[i] = df_val / df_settle_val

    # Map cash flows onto discrete lattice steps.
    cf_at_step = np.zeros(n_steps + 1, dtype=np.float64)
    for idx, ev in enumerate(future_events):
        if is_ex_div and idx == 0:
            # Seller keeps next coupon; buyer still receives principal if any (e.g. final ex-div).
            amt = float(ev.principal_amount)
        else:
            amt = float(ev.total_amount)
        t_ev = float(year_fraction(settlement_date, ev.payment_date, DayCountConvention.ACT_365_FIXED))
        step_idx = min(n_steps, max(1, int(round(t_ev / dt))))
        cf_at_step[step_idx] += amt

    # Map call and put exercise strikes (converted to bond notional scale, dirty strike = clean + accrued).
    scale = float(bond.notional) / 100.0
    call_strike_at_step: dict[int, float] = {}
    put_strike_at_step: dict[int, float] = {}

    for opt in bond.call_schedule:
        if opt.exercise_date > settlement_date:
            t_opt = float(year_fraction(settlement_date, opt.exercise_date, DayCountConvention.ACT_365_FIXED))
            step_idx = min(n_steps - 1, max(1, int(round(t_opt / dt))))
            # Compute accrued at exercise date for clean->dirty strike conversion.
            opt_date_acc, _, _ = schedule.accrued_interest(opt.exercise_date, bond)
            dirty_strike = float(opt.strike_per_100) * scale + float(opt_date_acc)
            call_strike_at_step[step_idx] = min(call_strike_at_step.get(step_idx, float("inf")), dirty_strike)

    for opt in bond.put_schedule:
        if opt.exercise_date > settlement_date:
            t_opt = float(year_fraction(settlement_date, opt.exercise_date, DayCountConvention.ACT_365_FIXED))
            step_idx = min(n_steps - 1, max(1, int(round(t_opt / dt))))
            opt_date_acc, _, _ = schedule.accrued_interest(opt.exercise_date, bond)
            dirty_strike = float(opt.strike_per_100) * scale + float(opt_date_acc)
            put_strike_at_step[step_idx] = max(put_strike_at_step.get(step_idx, 0.0), dirty_strike)

    # Forward induction: Arrow-Debreu prices Q[j] at step i to calibrate alpha[i].
    dr_half = volatility * math.sqrt(dt)
    alphas = np.zeros(n_steps, dtype=np.float64)
    q = np.array([1.0], dtype=np.float64)

    for i in range(n_steps):
        j_idx = np.arange(i + 1, dtype=np.float64)
        spread_offsets = dr_half * (2.0 * j_idx - i)
        # Closed-form drift alpha_i matching df_grid[i + 1]
        weighted_sum = float(np.sum(q * np.exp(-spread_offsets * dt)))
        alpha_i = math.log(weighted_sum / df_grid[i + 1]) / dt
        alphas[i] = alpha_i

        # Propagate Arrow-Debreu prices to step i + 1
        rates_i = alpha_i + spread_offsets
        step_dfs = np.exp(-rates_i * dt)
        q_next = np.zeros(i + 2, dtype=np.float64)
        contrib = 0.5 * q * step_dfs
        q_next[:-1] += contrib
        q_next[1:] += contrib
        q = q_next

    # Backward induction from terminal step n_steps down to 0.
    values = np.full(n_steps + 1, cf_at_step[n_steps], dtype=np.float64)
    for i in range(n_steps - 1, -1, -1):
        j_idx = np.arange(i + 1, dtype=np.float64)
        rates_i = alphas[i] + dr_half * (2.0 * j_idx - i) + total_spread
        disc = np.exp(-rates_i * dt)
        cont = 0.5 * (values[1:] + values[:-1]) * disc

        # Apply embedded options before adding current-step coupon (ex-coupon call/put semantics).
        if i in call_strike_at_step:
            cont = np.minimum(cont, call_strike_at_step[i])
        if i in put_strike_at_step:
            cont = np.maximum(cont, put_strike_at_step[i])

        values = cont + cf_at_step[i]

    dirty_price = to_dec(f"{float(values[0]):.12f}")
    return dirty_price, accrued


def solve_oas_bps(
    bond: BondSpec,
    schedule: CashFlowSchedule,
    curve: YieldCurve,
    settlement_date: date,
    target_dirty_price: Decimal,
    volatility: float = 0.012,
    steps_per_year: int = 24,
) -> Decimal:
    """Solve Option-Adjusted Spread (in bps) matching `target_dirty_price` via Brent-Dekker."""
    target = float(target_dirty_price)

    def _err(spread_bps: float) -> float:
        p, _ = price_callable_puttable_lattice(
            bond, schedule, curve, settlement_date,
            volatility=volatility, oas_bps=spread_bps, steps_per_year=steps_per_year,
        )
        return float(p) - target

    lo, hi = -2000.0, 5000.0
    f_lo, f_hi = _err(lo), _err(hi)
    if f_lo * f_hi > 0:
        lo, hi = -5000.0, 20000.0
        f_lo, f_hi = _err(lo), _err(hi)

    for _ in range(60):
        mid = 0.5 * (lo + hi)
        f_mid = _err(mid)
        if abs(f_mid) < 1e-8 or abs(hi - lo) < 1e-6:
            return to_dec(f"{mid:.6f}")
        if f_lo * f_mid <= 0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid
    return to_dec(f"{0.5 * (lo + hi):.6f}")
