"""High-throughput benchmarking, latency percentile, and Decimal-vs-Batch parity harness."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
import time
import numpy as np

from ..core.types import (
    BusinessDayConvention,
    CalendarName,
    CurveInterpolation,
    DayCountConvention,
    Frequency,
    InstrumentKind,
    StubRule,
)
from ..instruments.termsheet import AmortizationStep, BondSpec, CouponStep, EmbeddedOptionStep, FloatingSpec
from ..market.curves import YieldCurve, bootstrap_par_curve
from ..pricing.batch_engine import compile_portfolio, price_compiled_batch
from ..pricing.exact_pricer import price_bond_exact


@dataclass(frozen=True)
class BenchmarkReport:
    n_bonds_batch: int
    n_flows_batch: int
    compile_ms: float
    batch_price_p50_ms: float
    batch_price_p95_ms: float
    batch_price_p99_ms: float
    batch_throughput_bonds_per_sec: float
    exact_oracle_bonds: int
    exact_oracle_ms: float
    oracle_throughput_bonds_per_sec: float
    speedup_factor: float
    max_dirty_price_abs_diff: float
    max_ytm_abs_diff_bps: float


def generate_synthetic_portfolio(
    n_bonds: int,
    valuation_date: date = date(2026, 6, 15),
) -> list[BondSpec]:
    """Deterministically generate a realistic heterogeneous fixed-income portfolio."""
    day_counts = (
        DayCountConvention.ACT_ACT_ICMA,
        DayCountConvention.ACT_365_FIXED,
        DayCountConvention.THIRTY_360_US,
        DayCountConvention.THIRTY_E_360,
        DayCountConvention.ACT_360,
    )
    freqs = (Frequency.SEMI_ANNUAL, Frequency.ANNUAL, Frequency.QUARTERLY)
    calendars = (CalendarName.IN_MUMBAI, CalendarName.US_FED, CalendarName.TARGET2)

    bonds: list[BondSpec] = []
    for i in range(n_bonds):
        dc = day_counts[i % len(day_counts)]
        freq = freqs[i % len(freqs)]
        cal = calendars[i % len(calendars)]
        tenor_years = 1 + (i % 15)
        issue_offset_days = 30 + (i % 360)
        issue = valuation_date - timedelta(days=issue_offset_days)
        maturity = date(valuation_date.year + tenor_years, valuation_date.month, min(valuation_date.day, 28))
        coupon = Decimal(f"{0.045 + 0.0025 * (i % 20):.4f}")
        spread = Decimal(f"{(i % 12) * 15}")

        kind_sel = i % 10
        if kind_sel == 0:
            bonds.append(
                BondSpec(
                    bond_id=f"ZCB-{i:06d}",
                    instrument_kind=InstrumentKind.ZERO_COUPON,
                    issue_date=issue,
                    maturity_date=maturity,
                    coupon_rate=Decimal("0"),
                    frequency=Frequency.ZERO,
                    day_count=DayCountConvention.ACT_365_FIXED,
                    calendar=cal,
                    credit_spread_bps=spread,
                )
            )
        elif kind_sel == 1:
            bonds.append(
                BondSpec(
                    bond_id=f"AMORT-{i:06d}",
                    instrument_kind=InstrumentKind.AMORTIZING,
                    issue_date=issue,
                    maturity_date=maturity,
                    coupon_rate=coupon,
                    frequency=freq,
                    day_count=dc,
                    calendar=cal,
                    uniform_amortizing_periods=4,
                    credit_spread_bps=spread,
                )
            )
        elif kind_sel == 2:
            step_dt = date(valuation_date.year + max(1, tenor_years // 2), 1, 15)
            bonds.append(
                BondSpec(
                    bond_id=f"STEP-{i:06d}",
                    instrument_kind=InstrumentKind.STEP_UP,
                    issue_date=issue,
                    maturity_date=maturity,
                    coupon_rate=coupon,
                    frequency=freq,
                    day_count=dc,
                    calendar=cal,
                    coupon_steps=(CouponStep(step_dt, coupon + Decimal("0.015")),),
                    credit_spread_bps=spread,
                )
            )
        else:
            bonds.append(
                BondSpec(
                    bond_id=f"FIX-{i:06d}",
                    instrument_kind=InstrumentKind.FIXED_BULLET,
                    issue_date=issue,
                    maturity_date=maturity,
                    coupon_rate=coupon,
                    frequency=freq,
                    day_count=dc,
                    calendar=cal,
                    stub_rule=StubRule.BACKWARD_SHORT,
                    credit_spread_bps=spread,
                )
            )
    return bonds


def build_sample_curve(valuation_date: date = date(2026, 6, 15)) -> YieldCurve:
    par_quotes = [
        (0.5, 0.0620),
        (1.0, 0.0640),
        (2.0, 0.0665),
        (3.0, 0.0685),
        (5.0, 0.0710),
        (7.0, 0.0725),
        (10.0, 0.0740),
        (15.0, 0.0752),
        (20.0, 0.0760),
    ]
    return bootstrap_par_curve(
        curve_id="IN_SOVEREIGN_PAR_BOOT",
        valuation_date=valuation_date,
        par_quotes=par_quotes,
        frequency=2,
        interpolation=CurveInterpolation.LOG_LINEAR_DF,
    )


def run_benchmark(
    n_bonds_batch: int = 25000,
    n_oracle_compare: int = 200,
    n_reprice_iters: int = 25,
) -> BenchmarkReport:
    """Measure compilation, batch re-pricing latency percentiles, throughput, and Decimal parity."""
    val_date = date(2026, 6, 15)
    curve = build_sample_curve(val_date)
    bonds = generate_synthetic_portfolio(n_bonds_batch, val_date)

    t0 = time.perf_counter()
    compiled = compile_portfolio(bonds, curve)
    compile_ms = (time.perf_counter() - t0) * 1000.0

    # Warmup
    _ = price_compiled_batch(compiled, curve, solve_ytm=True)

    latencies_ms: list[float] = []
    batch_res = None
    for _ in range(n_reprice_iters):
        ts = time.perf_counter()
        batch_res = price_compiled_batch(compiled, curve, solve_ytm=True)
        latencies_ms.append((time.perf_counter() - ts) * 1000.0)

    assert batch_res is not None
    lat_arr = np.array(latencies_ms, dtype=np.float64)
    p50 = float(np.percentile(lat_arr, 50))
    p95 = float(np.percentile(lat_arr, 95))
    p99 = float(np.percentile(lat_arr, 99))
    batch_tps = n_bonds_batch / (p50 / 1000.0)

    # Exact Decimal oracle timing & parity check on subset
    oracle_bonds = bonds[:n_oracle_compare]
    t_or_start = time.perf_counter()
    max_p_diff = 0.0
    max_y_diff_bps = 0.0
    for idx, b in enumerate(oracle_bonds):
        exact = price_bond_exact(b, curve, compute_krd=False)
        p_diff = abs(float(exact.dirty_price_par100) - float(batch_res.dirty_prices_par100[idx]))
        max_p_diff = max(max_p_diff, p_diff)
        if exact.ytm is not None and np.isfinite(batch_res.ytms[idx]):
            y_diff_bps = abs(float(exact.ytm) - float(batch_res.ytms[idx])) * 10000.0
            max_y_diff_bps = max(max_y_diff_bps, y_diff_bps)
    oracle_ms = (time.perf_counter() - t_or_start) * 1000.0
    oracle_tps = n_oracle_compare / (oracle_ms / 1000.0)
    speedup = batch_tps / oracle_tps if oracle_tps > 0 else 0.0

    return BenchmarkReport(
        n_bonds_batch=n_bonds_batch,
        n_flows_batch=compiled.total_flows,
        compile_ms=compile_ms,
        batch_price_p50_ms=p50,
        batch_price_p95_ms=p95,
        batch_price_p99_ms=p99,
        batch_throughput_bonds_per_sec=batch_tps,
        exact_oracle_bonds=n_oracle_compare,
        exact_oracle_ms=oracle_ms,
        oracle_throughput_bonds_per_sec=oracle_tps,
        speedup_factor=speedup,
        max_dirty_price_abs_diff=max_p_diff,
        max_ytm_abs_diff_bps=max_y_diff_bps,
    )
