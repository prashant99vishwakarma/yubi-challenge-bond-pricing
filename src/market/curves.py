"""Deterministic yield curves, PCHIP & NSS interpolation, bootstrapping, and scenario shocks."""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
import numpy as np

from ..core.daycount import year_fraction
from ..core.types import (
    CompoundingConvention,
    CurveInterpolation,
    DayCountConvention,
    ORACLE_CTX,
    ONE,
    ZERO,
    dec_exp,
    dec_ln,
    dec_pow,
    to_dec,
)
from .validation import CurveValidationReport, validate_curve_nodes


@dataclass(frozen=True)
class NSSParameters:
    """Nelson-Siegel-Svensson parametric curve parameters."""

    beta0: Decimal
    beta1: Decimal
    beta2: Decimal
    beta3: Decimal
    tau1: Decimal
    tau2: Decimal

    def zero_rate_dec(self, t: Decimal) -> Decimal:
        if t <= ZERO:
            return ORACLE_CTX.add(self.beta0, self.beta1)
        x1 = ORACLE_CTX.divide(t, self.tau1)
        x2 = ORACLE_CTX.divide(t, self.tau2)
        e1 = dec_exp(-x1)
        e2 = dec_exp(-x2)
        f1 = ONE if x1 < Decimal("1e-12") else ORACLE_CTX.divide(ORACLE_CTX.subtract(ONE, e1), x1)
        f2 = ZERO if x1 < Decimal("1e-12") else ORACLE_CTX.subtract(f1, e1)
        f3_base = ONE if x2 < Decimal("1e-12") else ORACLE_CTX.divide(ORACLE_CTX.subtract(ONE, e2), x2)
        f3 = ZERO if x2 < Decimal("1e-12") else ORACLE_CTX.subtract(f3_base, e2)
        return (
            self.beta0
            + ORACLE_CTX.multiply(self.beta1, f1)
            + ORACLE_CTX.multiply(self.beta2, f2)
            + ORACLE_CTX.multiply(self.beta3, f3)
        )

    def zero_rates_np(self, t: np.ndarray) -> np.ndarray:
        t_safe = np.maximum(t, 1e-12)
        x1 = t_safe / float(self.tau1)
        x2 = t_safe / float(self.tau2)
        e1 = np.exp(-x1)
        e2 = np.exp(-x2)
        f1 = np.where(x1 < 1e-8, 1.0 - 0.5 * x1, (1.0 - e1) / x1)
        f2 = f1 - e1
        f3_base = np.where(x2 < 1e-8, 1.0 - 0.5 * x2, (1.0 - e2) / x2)
        f3 = f3_base - e2
        return float(self.beta0) + float(self.beta1) * f1 + float(self.beta2) * f2 + float(self.beta3) * f3


def _compute_pchip_slopes_dec(x: tuple[Decimal, ...], y: tuple[Decimal, ...]) -> tuple[Decimal, ...]:
    """Fritsch-Carlson monotone cubic Hermite derivative slopes in 50-digit Decimal."""
    n = len(x)
    if n == 1:
        return (ZERO,)
    if n == 2:
        s = ORACLE_CTX.divide(ORACLE_CTX.subtract(y[1], y[0]), ORACLE_CTX.subtract(x[1], x[0]))
        return (s, s)

    h = [ORACLE_CTX.subtract(x[i + 1], x[i]) for i in range(n - 1)]
    delta = [ORACLE_CTX.divide(ORACLE_CTX.subtract(y[i + 1], y[i]), h[i]) for i in range(n - 1)]
    d = [ZERO] * n

    for i in range(1, n - 1):
        if delta[i - 1] == ZERO or delta[i] == ZERO or (delta[i - 1] > ZERO) != (delta[i] > ZERO):
            d[i] = ZERO
        else:
            w1 = ORACLE_CTX.add(ORACLE_CTX.multiply(Decimal(2), h[i]), h[i - 1])
            w2 = ORACLE_CTX.add(h[i], ORACLE_CTX.multiply(Decimal(2), h[i - 1]))
            denom = ORACLE_CTX.add(
                ORACLE_CTX.divide(w1, delta[i - 1]),
                ORACLE_CTX.divide(w2, delta[i]),
            )
            d[i] = ORACLE_CTX.divide(ORACLE_CTX.add(w1, w2), denom)

    # Endpoint slopes with non-overshooting clamp
    d[0] = _endpoint_slope_dec(h[0], h[1], delta[0], delta[1])
    d[n - 1] = _endpoint_slope_dec(h[n - 2], h[n - 3], delta[n - 2], delta[n - 3])
    return tuple(d)


def _endpoint_slope_dec(h0: Decimal, h1: Decimal, del0: Decimal, del1: Decimal) -> Decimal:
    num = ORACLE_CTX.subtract(
        ORACLE_CTX.multiply(ORACLE_CTX.add(ORACLE_CTX.multiply(Decimal(2), h0), h1), del0),
        ORACLE_CTX.multiply(h0, del1),
    )
    d = ORACLE_CTX.divide(num, ORACLE_CTX.add(h0, h1))
    if (d > ZERO) != (del0 > ZERO) and d != ZERO:
        return ZERO
    if (del0 > ZERO) != (del1 > ZERO) and abs(d) > abs(Decimal(3) * del0):
        return ORACLE_CTX.multiply(Decimal(3), del0)
    return d


def _eval_pchip_dec(
    x: tuple[Decimal, ...],
    y: tuple[Decimal, ...],
    d: tuple[Decimal, ...],
    xq: Decimal,
) -> Decimal:
    if xq <= x[0]:
        return y[0]
    if xq >= x[-1]:
        return y[-1]
    idx = bisect.bisect_right(x, xq) - 1
    idx = max(0, min(idx, len(x) - 2))
    h = ORACLE_CTX.subtract(x[idx + 1], x[idx])
    t = ORACLE_CTX.divide(ORACLE_CTX.subtract(xq, x[idx]), h)
    t2 = ORACLE_CTX.multiply(t, t)
    t3 = ORACLE_CTX.multiply(t2, t)
    two = Decimal(2)
    three = Decimal(3)

    h00 = two * t3 - three * t2 + ONE
    h10 = t3 - two * t2 + t
    h01 = -two * t3 + three * t2
    h11 = t3 - t2
    return (
        ORACLE_CTX.multiply(h00, y[idx])
        + ORACLE_CTX.multiply(ORACLE_CTX.multiply(h10, h), d[idx])
        + ORACLE_CTX.multiply(h01, y[idx + 1])
        + ORACLE_CTX.multiply(ORACLE_CTX.multiply(h11, h), d[idx + 1])
    )


def _eval_pchip_np(x: np.ndarray, y: np.ndarray, d: np.ndarray, xq: np.ndarray) -> np.ndarray:
    n = len(x)
    if n == 1:
        return np.full_like(xq, y[0], dtype=np.float64)
    idx = np.searchsorted(x, xq, side="right") - 1
    idx = np.clip(idx, 0, n - 2)
    h = x[idx + 1] - x[idx]
    t = (xq - x[idx]) / h
    t = np.where(xq <= x[0], 0.0, np.where(xq >= x[-1], 1.0, t))
    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    res = h00 * y[idx] + h10 * h * d[idx] + h01 * y[idx + 1] + h11 * h * d[idx + 1]
    res = np.where(xq <= x[0], y[0], res)
    res = np.where(xq >= x[-1], y[-1], res)
    return res


@dataclass(frozen=True)
class YieldCurve:
    """Immutable, deterministic multi-method yield curve supporting Decimal oracle and NumPy batch."""

    curve_id: str
    valuation_date: date
    tenors: tuple[Decimal, ...]
    zero_rates: tuple[Decimal, ...]
    discount_factors: tuple[Decimal, ...]
    day_count: DayCountConvention = DayCountConvention.ACT_365_FIXED
    compounding: CompoundingConvention = CompoundingConvention.CONTINUOUS
    interpolation: CurveInterpolation = CurveInterpolation.LOG_LINEAR_DF
    nss_params: NSSParameters | None = None
    allow_negative_rates: bool = False

    def __post_init__(self) -> None:
        # Precompute PCHIP slopes and float64 arrays via object.__setattr__ for frozen dataclass.
        slopes = _compute_pchip_slopes_dec(self.tenors, self.zero_rates)
        object.__setattr__(self, "_pchip_slopes_dec", slopes)
        object.__setattr__(self, "_tenors_np", np.array([float(t) for t in self.tenors], dtype=np.float64))
        object.__setattr__(self, "_rates_np", np.array([float(r) for r in self.zero_rates], dtype=np.float64))
        object.__setattr__(self, "_dfs_np", np.array([float(df) for df in self.discount_factors], dtype=np.float64))
        object.__setattr__(self, "_log_dfs_np", np.log(self._dfs_np))
        object.__setattr__(self, "_pchip_slopes_np", np.array([float(s) for s in slopes], dtype=np.float64))

    @classmethod
    def from_zero_rates(
        cls,
        curve_id: str,
        valuation_date: date,
        points: list[tuple[float | Decimal | str, float | Decimal | str]],
        day_count: DayCountConvention = DayCountConvention.ACT_365_FIXED,
        compounding: CompoundingConvention = CompoundingConvention.CONTINUOUS,
        interpolation: CurveInterpolation = CurveInterpolation.LOG_LINEAR_DF,
        allow_negative_rates: bool = False,
    ) -> "YieldCurve":
        sorted_pts = sorted(((to_dec(t), to_dec(r)) for t, r in points), key=lambda x: x[0])
        tenors = tuple(p[0] for p in sorted_pts)
        rates = tuple(p[1] for p in sorted_pts)
        dfs: list[Decimal] = []
        for t, r in sorted_pts:
            if compounding == CompoundingConvention.CONTINUOUS:
                dfs.append(dec_exp(-ORACLE_CTX.multiply(r, t)))
            elif compounding == CompoundingConvention.ANNUAL:
                dfs.append(dec_pow(ORACLE_CTX.add(ONE, r), -t))
            elif compounding == CompoundingConvention.SIMPLE:
                dfs.append(ORACLE_CTX.divide(ONE, ORACLE_CTX.add(ONE, ORACLE_CTX.multiply(r, t))))
            else:
                # Semi-annual default periodic
                half_r = ORACLE_CTX.divide(r, Decimal(2))
                dfs.append(dec_pow(ORACLE_CTX.add(ONE, half_r), -ORACLE_CTX.multiply(Decimal(2), t)))
        rates_cont = (
            rates
            if compounding == CompoundingConvention.CONTINUOUS
            else tuple(-ORACLE_CTX.divide(dec_ln(df), t) for t, df in zip(tenors, dfs))
        )
        return cls(
            curve_id=curve_id,
            valuation_date=valuation_date,
            tenors=tenors,
            zero_rates=rates_cont,
            discount_factors=tuple(dfs),
            day_count=day_count,
            compounding=CompoundingConvention.CONTINUOUS,
            interpolation=interpolation,
            allow_negative_rates=allow_negative_rates,
        )

    @classmethod
    def from_discount_factors(
        cls,
        curve_id: str,
        valuation_date: date,
        points: list[tuple[float | Decimal | str, float | Decimal | str]],
        day_count: DayCountConvention = DayCountConvention.ACT_365_FIXED,
        interpolation: CurveInterpolation = CurveInterpolation.LOG_LINEAR_DF,
        allow_negative_rates: bool = False,
    ) -> "YieldCurve":
        sorted_pts = sorted(((to_dec(t), to_dec(df)) for t, df in points), key=lambda x: x[0])
        tenors = tuple(p[0] for p in sorted_pts)
        dfs = tuple(p[1] for p in sorted_pts)
        rates = tuple(-ORACLE_CTX.divide(dec_ln(df), t) for t, df in sorted_pts)
        return cls(
            curve_id=curve_id,
            valuation_date=valuation_date,
            tenors=tenors,
            zero_rates=rates,
            discount_factors=dfs,
            day_count=day_count,
            compounding=CompoundingConvention.CONTINUOUS,
            interpolation=interpolation,
            allow_negative_rates=allow_negative_rates,
        )

    @classmethod
    def from_nss(
        cls,
        curve_id: str,
        valuation_date: date,
        params: NSSParameters,
        grid_tenors: tuple[Decimal, ...] = (
            Decimal("0.25"),
            Decimal("0.5"),
            Decimal("1"),
            Decimal("2"),
            Decimal("3"),
            Decimal("5"),
            Decimal("7"),
            Decimal("10"),
            Decimal("15"),
            Decimal("20"),
            Decimal("30"),
        ),
        day_count: DayCountConvention = DayCountConvention.ACT_365_FIXED,
    ) -> "YieldCurve":
        rates = tuple(params.zero_rate_dec(t) for t in grid_tenors)
        dfs = tuple(dec_exp(-ORACLE_CTX.multiply(r, t)) for t, r in zip(grid_tenors, rates))
        return cls(
            curve_id=curve_id,
            valuation_date=valuation_date,
            tenors=grid_tenors,
            zero_rates=rates,
            discount_factors=dfs,
            day_count=day_count,
            compounding=CompoundingConvention.CONTINUOUS,
            interpolation=CurveInterpolation.NELSON_SIEGEL_SVENSSON,
            nss_params=params,
        )

    def validate(self) -> CurveValidationReport:
        return validate_curve_nodes(
            self.curve_id,
            self.tenors,
            self.discount_factors,
            allow_negative_rates=self.allow_negative_rates,
        )

    def time_from_date_dec(self, target_date: date) -> Decimal:
        if target_date <= self.valuation_date:
            return ZERO
        return year_fraction(self.valuation_date, target_date, self.day_count)

    def zero_rate_dec(self, t: Decimal) -> Decimal:
        if t <= ZERO:
            return self.zero_rates[0]
        if self.interpolation == CurveInterpolation.NELSON_SIEGEL_SVENSSON and self.nss_params is not None:
            return self.nss_params.zero_rate_dec(t)
        if self.interpolation == CurveInterpolation.PCHIP_ZERO:
            return _eval_pchip_dec(self.tenors, self.zero_rates, self._pchip_slopes_dec, t)
        if self.interpolation == CurveInterpolation.LINEAR_ZERO:
            if t <= self.tenors[0]:
                return self.zero_rates[0]
            if t >= self.tenors[-1]:
                return self.zero_rates[-1]
            idx = bisect.bisect_right(self.tenors, t) - 1
            t0, t1 = self.tenors[idx], self.tenors[idx + 1]
            r0, r1 = self.zero_rates[idx], self.zero_rates[idx + 1]
            w = ORACLE_CTX.divide(ORACLE_CTX.subtract(t, t0), ORACLE_CTX.subtract(t1, t0))
            return ORACLE_CTX.add(r0, ORACLE_CTX.multiply(w, ORACLE_CTX.subtract(r1, r0)))

        # LOG_LINEAR_DF: ln(DF) linear -> -ln(DF)/t
        df = self.discount_factor_dec(t)
        return -ORACLE_CTX.divide(dec_ln(df), t)

    def discount_factor_dec(self, t: Decimal, extra_spread_dec: Decimal = ZERO) -> Decimal:
        if t <= ZERO:
            return ONE

        if self.interpolation == CurveInterpolation.LOG_LINEAR_DF:
            if t <= self.tenors[0]:
                # Flat continuous zero extrapolation at short end
                base_df = dec_exp(-ORACLE_CTX.multiply(self.zero_rates[0], t))
            elif t >= self.tenors[-1]:
                # Flat instantaneous forward extrapolation from final interval (or zero rate if 1 point)
                if len(self.tenors) >= 2:
                    t_a, t_b = self.tenors[-2], self.tenors[-1]
                    df_a, df_b = self.discount_factors[-2], self.discount_factors[-1]
                    fwd = ORACLE_CTX.divide(dec_ln(ORACLE_CTX.divide(df_a, df_b)), ORACLE_CTX.subtract(t_b, t_a))
                    base_df = ORACLE_CTX.multiply(df_b, dec_exp(-ORACLE_CTX.multiply(fwd, ORACLE_CTX.subtract(t, t_b))))
                else:
                    base_df = dec_exp(-ORACLE_CTX.multiply(self.zero_rates[-1], t))
            else:
                idx = bisect.bisect_right(self.tenors, t) - 1
                t0, t1 = self.tenors[idx], self.tenors[idx + 1]
                ln_df0 = dec_ln(self.discount_factors[idx])
                ln_df1 = dec_ln(self.discount_factors[idx + 1])
                w = ORACLE_CTX.divide(ORACLE_CTX.subtract(t, t0), ORACLE_CTX.subtract(t1, t0))
                ln_df = ORACLE_CTX.add(ln_df0, ORACLE_CTX.multiply(w, ORACLE_CTX.subtract(ln_df1, ln_df0)))
                base_df = dec_exp(ln_df)
        else:
            r = self.zero_rate_dec(t)
            base_df = dec_exp(-ORACLE_CTX.multiply(r, t))

        if extra_spread_dec != ZERO:
            return ORACLE_CTX.multiply(base_df, dec_exp(-ORACLE_CTX.multiply(extra_spread_dec, t)))
        return base_df

    def discount_factor_date_dec(self, pay_date: date, extra_spread_dec: Decimal = ZERO) -> Decimal:
        t = self.time_from_date_dec(pay_date)
        return self.discount_factor_dec(t, extra_spread_dec=extra_spread_dec)

    def forward_rate_dec(self, t1: Decimal, t2: Decimal) -> Decimal:
        """Simple annualized forward rate over [t1, t2] implied by discount factors."""
        if t2 <= t1:
            return self.zero_rate_dec(t1)
        df1 = self.discount_factor_dec(t1)
        df2 = self.discount_factor_dec(t2)
        dt = ORACLE_CTX.subtract(t2, t1)
        return ORACLE_CTX.divide(ORACLE_CTX.subtract(ORACLE_CTX.divide(df1, df2), ONE), dt)

    def discount_factors_np(self, t_arr: np.ndarray, spread_arr: np.ndarray | float = 0.0) -> np.ndarray:
        """Vectorized float64 discount factors matching Decimal oracle interpolation rules."""
        t = np.asarray(t_arr, dtype=np.float64)
        if self.interpolation == CurveInterpolation.LOG_LINEAR_DF:
            tn = self._tenors_np
            log_dfs = self._log_dfs_np
            if len(tn) == 1:
                r0 = self._rates_np[0]
                log_df = -r0 * t
            else:
                log_df = np.interp(t, tn, log_dfs)
                # Short-end flat zero extrapolation
                short_mask = t < tn[0]
                if np.any(short_mask):
                    log_df = np.where(short_mask, -self._rates_np[0] * t, log_df)
                # Long-end flat forward extrapolation
                long_mask = t > tn[-1]
                if np.any(long_mask):
                    fwd = (log_dfs[-2] - log_dfs[-1]) / (tn[-1] - tn[-2])
                    log_df = np.where(long_mask, log_dfs[-1] - fwd * (t - tn[-1]), log_df)
            base_df = np.where(t <= 0.0, 1.0, np.exp(log_df))
        elif self.interpolation == CurveInterpolation.NELSON_SIEGEL_SVENSSON and self.nss_params is not None:
            r = self.nss_params.zero_rates_np(t)
            base_df = np.where(t <= 0.0, 1.0, np.exp(-r * t))
        elif self.interpolation == CurveInterpolation.PCHIP_ZERO:
            r = _eval_pchip_np(self._tenors_np, self._rates_np, self._pchip_slopes_np, t)
            base_df = np.where(t <= 0.0, 1.0, np.exp(-r * t))
        else:
            r = np.interp(t, self._tenors_np, self._rates_np)
            base_df = np.where(t <= 0.0, 1.0, np.exp(-r * t))

        return base_df * np.exp(-np.asarray(spread_arr, dtype=np.float64) * np.maximum(t, 0.0))

    def parallel_shift(self, shift_bps: Decimal | float) -> "YieldCurve":
        shift_dec = ORACLE_CTX.divide(to_dec(shift_bps), Decimal("10000"))
        new_rates = tuple(ORACLE_CTX.add(r, shift_dec) for r in self.zero_rates)
        new_dfs = tuple(
            dec_exp(-ORACLE_CTX.multiply(r, t)) for r, t in zip(new_rates, self.tenors)
        )
        new_nss = None
        if self.nss_params is not None:
            new_nss = NSSParameters(
                beta0=ORACLE_CTX.add(self.nss_params.beta0, shift_dec),
                beta1=self.nss_params.beta1,
                beta2=self.nss_params.beta2,
                beta3=self.nss_params.beta3,
                tau1=self.nss_params.tau1,
                tau2=self.nss_params.tau2,
            )
        return YieldCurve(
            curve_id=f"{self.curve_id}_shift_{shift_bps}bps",
            valuation_date=self.valuation_date,
            tenors=self.tenors,
            zero_rates=new_rates,
            discount_factors=new_dfs,
            day_count=self.day_count,
            compounding=CompoundingConvention.CONTINUOUS,
            interpolation=self.interpolation,
            nss_params=new_nss,
            allow_negative_rates=self.allow_negative_rates,
        )

    def key_rate_shift(
        self,
        key_tenor: Decimal,
        all_key_tenors: tuple[Decimal, ...],
        shift_bps: Decimal | float,
    ) -> "YieldCurve":
        """Apply a triangular tent shock centered at `key_tenor` across `all_key_tenors`.

        Partition-of-unity property ensures sum of individual KRD shocks == parallel shift.
        """
        shift_dec = ORACLE_CTX.divide(to_dec(shift_bps), Decimal("10000"))
        sorted_keys = sorted(all_key_tenors)
        k_idx = sorted_keys.index(key_tenor)
        left_k = sorted_keys[k_idx - 1] if k_idx > 0 else None
        right_k = sorted_keys[k_idx + 1] if k_idx < len(sorted_keys) - 1 else None

        # Evaluate zero rates at union of curve tenors and key tenors so tent peaks are represented.
        union_tenors = tuple(sorted(set(self.tenors) | set(sorted_keys)))
        new_rates: list[Decimal] = []
        new_dfs: list[Decimal] = []
        for t in union_tenors:
            base_r = self.zero_rate_dec(t)
            weight = ZERO
            if t == key_tenor:
                weight = ONE
            elif t < key_tenor:
                if left_k is None:
                    weight = ONE
                elif t > left_k:
                    weight = ORACLE_CTX.divide(t - left_k, key_tenor - left_k)
            else:
                if right_k is None:
                    weight = ONE
                elif t < right_k:
                    weight = ORACLE_CTX.divide(right_k - t, right_k - key_tenor)

            shocked_r = ORACLE_CTX.add(base_r, ORACLE_CTX.multiply(shift_dec, weight))
            new_rates.append(shocked_r)
            new_dfs.append(dec_exp(-ORACLE_CTX.multiply(shocked_r, t)))

        interp = (
            CurveInterpolation.LINEAR_ZERO
            if self.interpolation == CurveInterpolation.NELSON_SIEGEL_SVENSSON
            else self.interpolation
        )
        return YieldCurve(
            curve_id=f"{self.curve_id}_krd_{key_tenor}Y",
            valuation_date=self.valuation_date,
            tenors=union_tenors,
            zero_rates=tuple(new_rates),
            discount_factors=tuple(new_dfs),
            day_count=self.day_count,
            compounding=CompoundingConvention.CONTINUOUS,
            interpolation=interp,
            allow_negative_rates=True,
        )


def bootstrap_par_curve(
    curve_id: str,
    valuation_date: date,
    par_quotes: list[tuple[float | Decimal, float | Decimal]],
    frequency: int = 2,
    day_count: DayCountConvention = DayCountConvention.ACT_365_FIXED,
    interpolation: CurveInterpolation = CurveInterpolation.LOG_LINEAR_DF,
) -> YieldCurve:
    """Bootstrap an exact discount curve from (maturity_years, par_coupon_rate) quotes.

    Assumes quotes on the coupon grid (or interpolated par yields at regular steps `1/frequency`).
    """
    sorted_q = sorted(((to_dec(t), to_dec(r)) for t, r in par_quotes), key=lambda x: x[0])
    dt = ORACLE_CTX.divide(ONE, Decimal(frequency))
    tenors_q = [float(t) for t, _ in sorted_q]
    rates_q = [float(r) for _, r in sorted_q]

    max_t = sorted_q[-1][0]
    n_steps = int(round(float(max_t) * frequency))
    grid_tenors: list[Decimal] = []
    grid_dfs: list[Decimal] = []

    for step in range(1, n_steps + 1):
        t_cur = ORACLE_CTX.multiply(Decimal(step), dt)
        # Linearly interpolate par rate onto uniform coupon grid when sparse.
        c_par = to_dec(float(np.interp(float(t_cur), tenors_q, rates_q)))
        coupon_leg = ORACLE_CTX.multiply(c_par, dt)
        sum_prev_dfs = sum(grid_dfs, ZERO)
        df_cur = ORACLE_CTX.divide(
            ORACLE_CTX.subtract(ONE, ORACLE_CTX.multiply(coupon_leg, sum_prev_dfs)),
            ORACLE_CTX.add(ONE, coupon_leg),
        )
        grid_tenors.append(t_cur)
        grid_dfs.append(df_cur)

    # Return nodes at the original quoted tenors (interpolated on the bootstrapped DF grid)
    # or full uniform grid for maximum precision. Returning full grid preserves exact par repricing!
    zero_rates = tuple(-ORACLE_CTX.divide(dec_ln(df), t) for t, df in zip(grid_tenors, grid_dfs))
    return YieldCurve(
        curve_id=curve_id,
        valuation_date=valuation_date,
        tenors=tuple(grid_tenors),
        zero_rates=zero_rates,
        discount_factors=tuple(grid_dfs),
        day_count=day_count,
        compounding=CompoundingConvention.CONTINUOUS,
        interpolation=interpolation,
    )


def fit_nss_curve(
    curve_id: str,
    valuation_date: date,
    tenors: list[float],
    zero_rates: list[float],
    tau1_init: float = 1.5,
    tau2_init: float = 4.5,
) -> YieldCurve:
    """Fit Nelson-Siegel-Svensson parameters deterministically via grid search over (tau1, tau2) + ridge OLS."""
    t_arr = np.asarray(tenors, dtype=np.float64)
    y_arr = np.asarray(zero_rates, dtype=np.float64)

    best_err = float("inf")
    best_params: tuple[np.ndarray, float, float] | None = None

    tau1_grid = (0.5, 1.0, 1.5, 2.5, 4.0)
    tau2_grid = (2.0, 4.5, 7.5, 12.0)

    def _design(t: np.ndarray, tau1: float, tau2: float) -> np.ndarray:
        x1 = np.maximum(t, 1e-9) / tau1
        x2 = np.maximum(t, 1e-9) / tau2
        e1 = np.exp(-x1)
        e2 = np.exp(-x2)
        f1 = (1.0 - e1) / x1
        f2 = f1 - e1
        f3 = (1.0 - e2) / x2 - e2
        return np.column_stack([np.ones_like(t), f1, f2, f3])

    ridge = 1e-8 * np.eye(4)
    for tau1 in tau1_grid:
        for tau2 in tau2_grid:
            if abs(tau1 - tau2) < 0.25:
                continue
            X = _design(t_arr, tau1, tau2)
            betas = np.linalg.solve(X.T @ X + ridge, X.T @ y_arr)
            err = float(np.sum((X @ betas - y_arr) ** 2))
            if err < best_err:
                best_err = err
                best_params = (betas, tau1, tau2)

    if best_params is None:
        X = _design(t_arr, tau1_init, tau2_init)
        betas = np.linalg.solve(X.T @ X + ridge, X.T @ y_arr)
        best_params = (betas, tau1_init, tau2_init)

    betas, tau1_best, tau2_best = best_params
    params = NSSParameters(
        beta0=to_dec(f"{betas[0]:.12f}"),
        beta1=to_dec(f"{betas[1]:.12f}"),
        beta2=to_dec(f"{betas[2]:.12f}"),
        beta3=to_dec(f"{betas[3]:.12f}"),
        tau1=to_dec(f"{tau1_best:.6f}"),
        tau2=to_dec(f"{tau2_best:.6f}"),
    )
    return YieldCurve.from_nss(curve_id=curve_id, valuation_date=valuation_date, params=params)
