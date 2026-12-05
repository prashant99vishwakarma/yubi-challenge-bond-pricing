# Yubi Engineering Campus Challenge — Problem 1: High-Precision Bond Pricing Engine

A deterministic, high-throughput fixed-income pricing, risk, and demand-elasticity engine engineered with a dual-tier **50-digit Decimal Oracle** + **Vectorized NumPy Structure-of-Arrays (SOA) Batch Kernel**.

## One-Command Execution Routine

Run the complete validation, sample portfolio valuation, primary issuance clearing, and 25,000-bond throughput benchmark in under 30 seconds:

```bash
python -m unittest discover -s tests -p "test_*.py" -v && python -m src.cli run
```

Or via `make` / `docker`:

```bash
make run
# or
docker build -t yubi-bond-pricing:latest . && docker run --rm yubi-bond-pricing:latest
```

## Architectural Execution Flow

1. **Market Data & Curve Bootstrapping (`src/market/`)**:
   - Bootstraps zero/discount curves from par quotes, constructs Nelson-Siegel-Svensson (NSS) parametric curves, or interpolates zero nodes via **Log-Linear Discount Factors** or **Fritsch-Carlson Monotone Cubic Hermite (PCHIP)**.
   - Runs static no-arbitrage checks (positive discount factors, strictly increasing tenors, non-negative implied forward rates).
2. **Term-Sheet & Cash-Flow Engine (`src/core/`, `src/instruments/`)**:
   - Resolves holiday calendars (`IN_MUMBAI`, `US_FED`, `TARGET2`, `WEEKEND_ONLY`), ISDA business-day conventions, End-of-Month (EOM) preservation, short/long stubs, ex-dividend windows, step-up coupons, sinking-fund amortization, and capped/floored FRN resets.
   - Evaluates 8 day-count conventions (`ACT/360`, `ACT/365F`, `ACT/365L`, `ACT/ACT_ISDA`, `ACT/ACT_ICMA`, `30/360_US`, `30E/360`, `30E/360_ISDA`) in 50-digit `Decimal` arithmetic (`ROUND_HALF_EVEN`).
3. **Dual-Engine Valuation (`src/pricing/`)**:
   - **Exact Decimal Oracle (`exact_pricer.py`)**: Computes dirty/clean/accrued prices, safeguarded Halley+Brent YTM, Z-spread, Macaulay/Modified/Effective Duration, Convexity, DV01, and partition-of-unity Key-Rate Durations.
   - **Calibrated Ho-Lee Binomial Lattice (`lattice.py`)**: Analytical Arrow-Debreu forward induction for callable/puttable OAS pricing.
   - **Vectorized SOA Batch Kernel (`batch_engine.py`)**: Compiles heterogeneous portfolios into contiguous CSR NumPy arrays and executes segmented reductions (`np.add.reduceat`) + vectorized Halley YTM solving at **>105,000 bonds/sec** with `< 5e-9` parity drift against the Decimal oracle.
4. **Price Elasticity of Demand & Market Clearing (`src/elasticity/`)**:
   - Models discrete investor order books, isoelastic demand, and duration-coupled logistic yield demand.
   - Computes point/arc price elasticity, Uniform & Discriminatory primary auction clearing, and execution VWAP/yield slippage.

## Repository Layout

```text
yubi-challenge-bond-pricing/
├── README.md
├── SUBMISSION.md
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.txt
├── data/
│   └── sample_portfolio.json
├── src/
│   ├── cli.py
│   ├── core/          # Precision contexts, calendars, day-count fractions
│   ├── market/        # Curves, bootstrapping, PCHIP, NSS, validation
│   ├── instruments/   # Term-sheet specs & cash-flow schedule builder
│   ├── pricing/       # Exact Decimal oracle, binomial lattice, NumPy SOA batch kernel
│   ├── elasticity/    # Demand elasticity, primary auction clearing, slippage
│   └── benchmarks/    # Throughput, latency percentiles, parity harness
└── tests/             # Unit, edge-case, and mathematical invariant test suite
```
