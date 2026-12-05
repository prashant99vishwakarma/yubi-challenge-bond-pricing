"""Unified CLI entrypoint for Yubi High-Precision Bond Pricing Engine."""

from __future__ import annotations

import argparse
from datetime import date
from decimal import Decimal
import json
from pathlib import Path
import sys
import unittest

from .benchmarks.runner import run_benchmark
from .core.calendar import HolidayCalendar
from .core.types import (
    BusinessDayConvention,
    CalendarName,
    CurveInterpolation,
    DayCountConvention,
    Frequency,
    InstrumentKind,
    StubRule,
)
from .elasticity.demand import InvestorBid, clear_primary_issuance, compute_execution_slippage
from .instruments.termsheet import AmortizationStep, BondSpec, CouponStep, EmbeddedOptionStep, FloatingSpec
from .market.curves import YieldCurve, bootstrap_par_curve
from .pricing.exact_pricer import price_bond_exact


DEFAULT_SAMPLE_PATH = Path(__file__).resolve().parents[1] / "data" / "sample_portfolio.json"


def _parse_bond(raw: dict) -> BondSpec:
    coupon_steps = tuple(
        CouponStep(effective_date=date.fromisoformat(s["effective_date"]), coupon_rate=Decimal(str(s["coupon_rate"])))
        for s in raw.get("coupon_steps", [])
    )
    amort_steps = tuple(
        AmortizationStep(
            payment_date=date.fromisoformat(s["payment_date"]),
            principal_fraction=Decimal(str(s["principal_fraction"])),
        )
        for s in raw.get("amortization_schedule", [])
    )
    call_sched = tuple(
        EmbeddedOptionStep(
            exercise_date=date.fromisoformat(s["exercise_date"]),
            strike_per_100=Decimal(str(s["strike_per_100"])),
            is_call=True,
        )
        for s in raw.get("call_schedule", [])
    )
    put_sched = tuple(
        EmbeddedOptionStep(
            exercise_date=date.fromisoformat(s["exercise_date"]),
            strike_per_100=Decimal(str(s["strike_per_100"])),
            is_call=False,
        )
        for s in raw.get("put_schedule", [])
    )
    fspec = None
    if raw.get("floating_spec"):
        fr = raw["floating_spec"]
        fspec = FloatingSpec(
            index_name=fr.get("index_name", "SOFR"),
            spread_bps=Decimal(str(fr.get("spread_bps", "0"))),
            cap_rate=Decimal(str(fr["cap_rate"])) if fr.get("cap_rate") is not None else None,
            floor_rate=Decimal(str(fr["floor_rate"])) if fr.get("floor_rate") is not None else None,
            fixing_lag_days=int(fr.get("fixing_lag_days", 2)),
        )

    return BondSpec(
        bond_id=raw["bond_id"],
        instrument_kind=InstrumentKind(raw.get("instrument_kind", "FIXED_BULLET")),
        issue_date=date.fromisoformat(raw["issue_date"]),
        maturity_date=date.fromisoformat(raw["maturity_date"]),
        dated_date=date.fromisoformat(raw["dated_date"]) if raw.get("dated_date") else None,
        coupon_rate=Decimal(str(raw["coupon_rate"])),
        notional=Decimal(str(raw.get("notional", "100"))),
        frequency=Frequency(int(raw.get("frequency", 2))),
        day_count=DayCountConvention(raw.get("day_count", "ACT/ACT_ICMA")),
        accrual_bdc=BusinessDayConvention(raw.get("accrual_bdc", "UNADJUSTED")),
        payment_bdc=BusinessDayConvention(raw.get("payment_bdc", "MODIFIED_FOLLOWING")),
        calendar=CalendarName(raw.get("calendar", "WEEKEND_ONLY")),
        stub_rule=StubRule(raw.get("stub_rule", "BACKWARD_SHORT")),
        end_of_month=bool(raw.get("end_of_month", True)),
        settlement_days=int(raw.get("settlement_days", 1)),
        ex_dividend_days=int(raw.get("ex_dividend_days", 0)),
        redemption_price_per_100=Decimal(str(raw.get("redemption_price_per_100", "100"))),
        coupon_steps=coupon_steps,
        amortization_schedule=amort_steps,
        uniform_amortizing_periods=int(raw.get("uniform_amortizing_periods", 0)),
        floating_spec=fspec,
        call_schedule=call_sched,
        put_schedule=put_sched,
        credit_spread_bps=Decimal(str(raw.get("credit_spread_bps", "0"))),
    )


def _load_scenario(path: Path) -> tuple[YieldCurve, list[BondSpec], dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    val_date = date.fromisoformat(payload["valuation_date"])
    c_raw = payload["curve"]
    interp = CurveInterpolation(c_raw.get("interpolation", "LOG_LINEAR_DF"))
    if "par_quotes" in c_raw:
        curve = bootstrap_par_curve(
            curve_id=c_raw["curve_id"],
            valuation_date=val_date,
            par_quotes=[(float(t), float(r)) for t, r in c_raw["par_quotes"]],
            interpolation=interp,
        )
    else:
        curve = YieldCurve.from_zero_rates(
            curve_id=c_raw["curve_id"],
            valuation_date=val_date,
            points=c_raw["zero_rates"],
            interpolation=interp,
        )
    bonds = [_parse_bond(b) for b in payload["bonds"]]
    return curve, bonds, payload


def cmd_run(args: argparse.Namespace) -> int:
    input_path = Path(args.input) if args.input else DEFAULT_SAMPLE_PATH
    curve, bonds, payload = _load_scenario(input_path)
    val_report = curve.validate()

    valuations = []
    bond_map = {b.bond_id: b for b in bonds}
    for b in bonds:
        res = price_bond_exact(b, curve, compute_krd=True)
        valuations.append(
            {
                "bond_id": res.bond_id,
                "kind": b.instrument_kind.value,
                "clean_par100": str(res.clean_price_par100),
                "dirty_par100": str(res.dirty_price_par100),
                "accrued_par100": str(res.accrued_par100),
                "ytm_pct": f"{float(res.ytm) * 100:.6f}" if res.ytm is not None else None,
                "z_spread_bps": str(res.z_spread_bps) if res.z_spread_bps is not None else None,
                "mod_duration": str(res.modified_duration),
                "eff_duration": str(res.effective_duration) if res.effective_duration is not None else None,
                "convexity": str(res.convexity),
                "dv01_per_100": str(res.dv01_per_100),
                "krd_sum": str(sum(res.key_rate_durations.values(), Decimal("0"))),
                "cashflow_count": res.cashflow_count,
            }
        )

    auction_out = None
    slippage_out = None
    if "primary_issuance_auction" in payload:
        auc = payload["primary_issuance_auction"]
        target_bond = bond_map[auc["target_bond_id"]]
        settle = HolidayCalendar(target_bond.calendar).shift_business_days(
            curve.valuation_date, target_bond.settlement_days
        )
        bids = [
            InvestorBid(
                bidder_id=b["bidder_id"],
                quantity=Decimal(str(b["quantity"])),
                limit_yield=Decimal(str(b["limit_yield"])) if b.get("limit_yield") is not None else None,
                limit_price_per_100=(
                    Decimal(str(b["limit_price_per_100"])) if b.get("limit_price_per_100") is not None else None
                ),
            )
            for b in auc["bids"]
        ]
        clr = clear_primary_issuance(
            target_bond,
            settle,
            bids,
            target_issue_size=Decimal(str(auc["target_issue_size"])),
            auction_type=auc.get("auction_type", "UNIFORM"),
        )
        slip = compute_execution_slippage(target_bond, settle, bids, Decimal(str(auc["target_issue_size"])))
        auction_out = {
            "target_bond_id": clr.target_bond_id if hasattr(clr, "target_bond_id") else target_bond.bond_id,
            "auction_type": clr.auction_type,
            "target_issue_size": str(clr.target_issue_size),
            "allocated_size": str(clr.allocated_size),
            "bid_to_cover": f"{float(clr.bid_to_cover):.4f}",
            "clearing_clean_par100": f"{float(clr.clearing_clean_price_per_100):.6f}",
            "clearing_ytm_pct": f"{float(clr.clearing_ytm) * 100:.6f}",
            "marginal_price_elasticity": f"{float(clr.marginal_price_elasticity):.4f}",
            "total_gross_proceeds": f"{float(clr.total_gross_proceeds):.2f}",
        }
        slippage_out = {
            "vwap_clean_par100": f"{float(slip.vwap_price_per_100):.6f}",
            "price_impact_pct": f"{float(slip.price_impact_pct):.4f}",
            "yield_impact_bps": f"{float(slip.yield_impact_bps):.4f}",
            "local_arc_elasticity": f"{float(slip.local_arc_elasticity):.4f}",
        }

    bench = None
    if not args.skip_benchmark:
        b_res = run_benchmark(
            n_bonds_batch=args.bench_bonds,
            n_oracle_compare=args.bench_oracle,
            n_reprice_iters=15,
        )
        bench = {
            "n_bonds_batch": b_res.n_bonds_batch,
            "n_flows_batch": b_res.n_flows_batch,
            "compile_ms": round(b_res.compile_ms, 2),
            "batch_price_p50_ms": round(b_res.batch_price_p50_ms, 3),
            "batch_price_p95_ms": round(b_res.batch_price_p95_ms, 3),
            "batch_price_p99_ms": round(b_res.batch_price_p99_ms, 3),
            "batch_throughput_bonds_per_sec": round(b_res.batch_throughput_bonds_per_sec, 1),
            "oracle_throughput_bonds_per_sec": round(b_res.oracle_throughput_bonds_per_sec, 1),
            "speedup_factor": round(b_res.speedup_factor, 1),
            "max_dirty_price_abs_diff": b_res.max_dirty_price_abs_diff,
            "max_ytm_abs_diff_bps": b_res.max_ytm_abs_diff_bps,
        }

    out = {
        "curve_validation": {
            "curve_id": val_report.curve_id,
            "is_valid": val_report.is_valid,
            "min_forward_rate": round(val_report.min_forward_rate, 6),
            "errors": list(val_report.errors),
        },
        "valuations": valuations,
        "auction_clearing": auction_out,
        "execution_slippage": slippage_out,
        "benchmark": bench,
    }

    if args.json:
        print(json.dumps(out, indent=2))
        return 0

    print(f"=== Yubi High-Precision Bond Pricing Engine (Curve: {val_report.curve_id}, Valid: {val_report.is_valid}) ===")
    print(f"{'Bond ID':<20} {'Kind':<14} {'Clean':>10} {'Dirty':>10} {'Accrued':>9} {'YTM%':>9} {'ModDur':>8} {'EffDur':>8} {'DV01':>8}")
    print("-" * 106)
    for v in valuations:
        ytm_s = v["ytm_pct"] if v["ytm_pct"] is not None else "N/A"
        eff_s = v["eff_duration"] if v["eff_duration"] is not None else "-"
        print(
            f"{v['bond_id']:<20} {v['kind']:<14} "
            f"{float(v['clean_par100']):>10.4f} {float(v['dirty_par100']):>10.4f} "
            f"{float(v['accrued_par100']):>9.4f} {float(ytm_s):>9.4f} "
            f"{float(v['mod_duration']):>8.4f} {eff_s:>8} {float(v['dv01_per_100']):>8.4f}"
        )

    if auction_out and slippage_out:
        print("\n=== Primary Issuance Clearing & Price Elasticity of Demand ===")
        print(
            f"Bond: {auction_out['target_bond_id']} | Type: {auction_out['auction_type']} | "
            f"Bid-to-Cover: {auction_out['bid_to_cover']}x | "
            f"Clearing Clean: {auction_out['clearing_clean_par100']} | "
            f"Clearing YTM: {auction_out['clearing_ytm_pct']}% | "
            f"Marginal Elasticity: {auction_out['marginal_price_elasticity']}"
        )
        print(
            f"Execution Slippage (Size={auction_out['target_issue_size']}): "
            f"VWAP={slippage_out['vwap_clean_par100']} | "
            f"Price Impact={slippage_out['price_impact_pct']}% | "
            f"Yield Impact={slippage_out['yield_impact_bps']} bps"
        )

    if bench:
        print("\n=== High-Throughput Vectorized SOA Benchmark & Decimal50 Parity ===")
        print(
            f"Portfolio: {bench['n_bonds_batch']} bonds ({bench['n_flows_batch']} cash flows) | "
            f"Compile: {bench['compile_ms']} ms"
        )
        print(
            f"Batch Re-Price Latency: p50={bench['batch_price_p50_ms']} ms, "
            f"p95={bench['batch_price_p95_ms']} ms, p99={bench['batch_price_p99_ms']} ms | "
            f"Throughput: {bench['batch_throughput_bonds_per_sec']:,.0f} bonds/sec "
            f"({bench['speedup_factor']}x vs 50-digit Decimal oracle)"
        )
        print(
            f"Oracle Parity: max |Delta P| = {bench['max_dirty_price_abs_diff']:.2e}, "
            f"max |Delta YTM| = {bench['max_ytm_abs_diff_bps']:.2e} bps"
        )
    return 0


def cmd_verify(_args: argparse.Namespace) -> int:
    tests_dir = Path(__file__).resolve().parents[1] / "tests"
    suite = unittest.defaultTestLoader.discover(start_dir=str(tests_dir), pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bond-pricer",
        description="Deterministic High-Precision Bond Pricing & Demand Elasticity Engine",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run end-to-end sample pricing, elasticity clearing, and benchmark.")
    p_run.add_argument("--input", type=str, default=None, help="Path to portfolio JSON file.")
    p_run.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    p_run.add_argument("--skip-benchmark", action="store_true", help="Skip large-scale throughput benchmark.")
    p_run.add_argument("--bench-bonds", type=int, default=10000, help="Batch size for throughput benchmark.")
    p_run.add_argument("--bench-oracle", type=int, default=100, help="Oracle subset size for parity check.")
    p_run.set_defaults(func=cmd_run)

    p_ver = sub.add_parser("verify", help="Run full automated invariant and edge-case test suite.")
    p_ver.set_defaults(func=cmd_verify)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
