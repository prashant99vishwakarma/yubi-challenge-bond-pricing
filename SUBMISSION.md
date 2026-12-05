Submission Header: Problem 1 – High-Precision Bond Pricing Engine
Candidate Name: [Candidate Full Name]
Institution & Roll Identifier: [College Name | Roll Number]
GitHub Repository Link: [URL]
Target Commit Hash: [Exact 7-to-40 character SHA]

## 1. Problem Definition
Institutional fixed-income platforms require deterministic bond pricing across heterogeneous term sheets, strict day-count and calendar conventions, arbitrage-checked market curves, and primary issuance demand clearing—while scaling from single-instrument audit precision to high-throughput portfolio risk runs without floating-point divergence.

## 2. Solution Approach with usecase
1. **Market Ingestion**: Load benchmark par quotes or zero curves, validate forward-rate monotonicity, and bootstrap/interpolate discount factors (`LOG_LINEAR_DF`, `PCHIP_ZERO`, `NELSON_SIEGEL_SVENSSON`).
2. **Schedule Compilation**: Expand term sheets (Fixed Bullet, ZCB, FRN, Amortizing, Step-Up, Callable/Puttable) into deterministic cash-flow legs with business-day adjustments, EOM preservation, irregular stubs, and ex-dividend flags.
3. **Exact Valuation & Risk**: Price instruments via the 50-digit `Decimal` oracle (`exact_pricer.py`) or calibrated binomial lattice (`lattice.py`), producing Clean/Dirty/Accrued prices, YTM, Z-spread/OAS, Duration, Convexity, DV01, and Key-Rate Durations.
4. **High-Throughput Batching**: Compile portfolios into contiguous Structure-of-Arrays (SOA) tensors (`batch_engine.py`) for vectorized mark-to-market re-pricing across curve shocks.
5. **Primary Issuance Clearing**: Convert investor price/yield bids into duration-coupled demand curves (`demand.py`), clearing Dutch Uniform or Discriminatory auctions and reporting marginal price elasticity and VWAP slippage.

**Decision Trade-Off**: We paired an exact 50-digit `Decimal` oracle with a contiguous `float64` NumPy SOA kernel rather than choosing pure Python `Decimal` (too slow at scale) or pure `float64` (risks rounding drift on accrued/day-count edge cases).

## 3. User Interface Design wherever applicable
The engine exposes a deterministic CLI (`python -m src.cli run` / `verify`) supporting human-readable fixed-income blotter tables, machine-readable `--json` output for downstream pipelines, and reproducible benchmark flags (`--bench-bonds`, `--bench-oracle`).

## 4. System Architecture & Technical Approach
- **Precision & Day-Count Core (`src/core/`)**: Uses Python's C-accelerated `libmpdec` (`Context(prec=50, rounding=ROUND_HALF_EVEN)`) across 8 ISDA/ICMA/FIMMDA day-count conventions, including quasi-coupon sub-period splitting for `ACT/ACT_ICMA` long stubs.
- **Curves & Lattice (`src/market/`, `src/pricing/lattice.py`)**: Implements Fritsch-Carlson monotone cubic PCHIP and ridge-fitted NSS curves. Embedded call/put options use a Ho-Lee recombining binomial lattice where step drifts $\alpha_i = \frac{1}{\Delta t}\ln(\sum_j Q_{i,j}e^{-\sigma\sqrt{\Delta t}(2j-i)\Delta t}/DF_{i+1})$ are solved analytically via Arrow-Debreu state prices.
- **Vectorized Batch Kernel (`src/pricing/batch_engine.py`)**: Flattens irregular bond schedules into CSR arrays (`flow_amounts`, `flow_pay_times`, `flow_p_exps`) and executes deterministic left-to-right segmented sums (`np.add.reduceat`) plus a vectorized safeguarded Halley-Newton YTM solver.
- **Demand Elasticity (`src/elasticity/demand.py`)**: Couples yield-space logistic demand $Q(y)$ to bond Modified Duration $D_{\text{mod}}$ via $\varepsilon_d(P) = -\frac{\eta_y(y)}{D_{\text{mod}}(y)}$, enabling consistent clearing across price and yield bids.

## 5. Invariants, Concurrency & Edge Conditions
Our 25-test automated suite (`tests/`) enforces:
- **Day-Count**: Zero identity, antisymmetry, partition additivity, leap-year splits, and Feb 28/29 EOM rules.
- **Pricing**: $\text{Clean} + \text{Accrued} = \text{Dirty}$ (including negative ex-dividend accrued), par-bond identity (`clean == 100` when `coupon == flat_ytm`), YTM round-trip (`< 1e-6` price, `< 1e-12` negative-yield solver), $\sum \text{KRD}_i \approx D_{\text{eff}}$, and option bounds ($P_{\text{callable}} \le P_{\text{straight}} \le P_{\text{puttable}}$).
- **Determinism & Parity**: Bit-identical repeated batch runs and `< 1e-7` price parity against the 50-digit Decimal oracle.
- **Elasticity**: Law of demand ($\varepsilon_d < 0$), analytical vs. finite-difference elasticity parity, pro-rata tie-breaking conservation, and clearing-price monotonicity vs. issue size.

## 6. Empirical Benchmarks & Performance Metrics
Measured on Windows (`Python 3.14.3`, `numpy==2.5.3`) across a synthetic 25,000-bond portfolio (454,948 cash flows; 15 re-pricing iterations; 200-bond Decimal oracle comparison):
- **Portfolio Compilation**: `15,738.7 ms` (one-time schedule tensor build)
- **Batch Re-Price Latency**: `p50 = 237.16 ms`, `p95 = 248.24 ms`, `p99 = 254.17 ms`
- **Throughput & Speedup**: **105,414 bonds/sec** (**4,414.8x** speedup over 50-digit Decimal oracle)
- **Oracle Parity**: `max |ΔP| = 4.96e-09` per 100 par; `max |ΔYTM| = 4.99e-07 bps`

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-Offs**: Pre-compiling CSR tensors trades O(total cash flows) memory (~15 MB per 25k bonds) for cache-contiguous vectorization; normal Ho-Lee trees trade lognormal positivity for exact closed-form calibration and negative-rate support.
- **10x Scale Bottlenecks (250k+ bonds / 4.5M+ flows)**: Schedule compilation (`15.7s` at 25k) becomes CPU-bound in single-process Python (`~157s` at 250k), and `np.add.reduceat` hits single-core memory bandwidth.
- **Remediation**: Partition compilation across `multiprocessing` worker pools by curve/calendar shard, cache recurring schedule templates, and offload the CSR kernel to Cython/SIMD or C++20 with OpenMP.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used**: Google Antigravity (Gemini 4 Hydrogen).
- **Flawed Logic Diagnosed & Fixed**: During curve construction, `YieldCurve.from_zero_rates` initially stored raw periodic zero rates while setting `compounding=PERIODIC`, whereas `discount_factor_dec` evaluated `exp(-r*t)` assuming continuous rates. `test_par_bond_identity` caught a `0.530552` clean-price discrepancy on a 5Y par bond. Diagnosis traced the compounding mismatch; converting input periodic/simple zero rates to continuous equivalents (`-ln(DF)/t`) upon curve initialization restored exact par repricing (`< 1e-6`).
