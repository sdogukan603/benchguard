from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal

import numpy as np
from scipy.stats import norm
from .exact_rank import mid, mul, cmp, logratio, acceleration
from fractions import Fraction

from .decision import (
    DecisionResult,
    decide_from_interval,
    validate_policy_params,
    validate_samples,
)

BiasMode = Literal["midrank", "strict_lt"]


@dataclass(frozen=True)
class BcaDiagnostics:
    p0: float | None
    z0: float | None
    acceleration: float | None
    z_low_adj: float | None
    z_high_adj: float | None
    p_low: float | None
    p_high: float | None
    ties_present: bool
    boot_ties_present: bool
    zero_width_interval: bool
    degeneracy_reason: str | None


@dataclass(frozen=True)
class BcaResult:
    theta_hat: float
    lower: float | None
    upper: float | None
    bias_mode: BiasMode
    boot_theta: np.ndarray | None
    diagnostics: BcaDiagnostics
    decision: DecisionResult


def exact_bca_log_median_ci(
    baseline: Any,
    candidate: Any,
    *,
    direction: int = 1,
    alpha: float = 0.05,
    resamples: int = 9999,
    seed: int = 20261222,
    tolerance: float = 1.05,
    min_samples: int = 5,
    bias_mode: BiasMode = "midrank",
) -> BcaResult:
    empty_diag = BcaDiagnostics(
        None, None, None, None, None, None, None, False, False, False, None
    )
    try:
        validate_policy_params(
            tolerance,
            min_samples,
            direction=direction,
            resamples=resamples,
            alpha=alpha,
            seed=seed,
        )
    except ValueError as exc:
        dec = DecisionResult("INVALID", f"invalid_policy:{exc}", None, None, math.nan)
        return BcaResult(math.nan, None, None, "midrank", None, empty_diag, dec)

    if bias_mode not in ("midrank", "strict_lt"):
        dec = DecisionResult(
            "INVALID", "invalid_policy:bias_mode", None, None, math.nan
        )
        return BcaResult(math.nan, None, None, "midrank", None, empty_diag, dec)

    d_int = int(direction)
    n_res = int(resamples)
    min_n = int(min_samples)
    alpha_f = float(alpha)
    seed_int = int(seed)

    try:
        b_arr = validate_samples("baseline", baseline)
        c_arr = validate_samples("candidate", candidate)
    except ValueError as exc:
        dec = decide_from_interval(
            None,
            None,
            tolerance=tolerance,
            n_baseline=0,
            n_candidate=0,
            min_samples=min_n,
            input_valid=False,
            input_reason=str(exc),
        )
        return BcaResult(math.nan, None, None, bias_mode, None, empty_diag, dec)

    nb, nc = b_arr.size, c_arr.size
    B, C = mid(b_arr), mid(c_arr)
    theta_hat = 0.5 * d_int * logratio(C, B)
    ties_present = bool(np.unique(b_arr).size < nb or np.unique(c_arr).size < nc)

    if nb < min_n or nc < min_n:
        dec = decide_from_interval(
            None,
            None,
            tolerance=tolerance,
            n_baseline=nb,
            n_candidate=nc,
            min_samples=min_n,
        )
        diag = BcaDiagnostics(
            None, None, None, None, None, None, None, ties_present, False, False, None
        )
        return BcaResult(theta_hat, None, None, bias_mode, None, diag, dec)

    rng = np.random.default_rng(seed_int)
    idx_b = rng.integers(0, nb, size=(n_res, nb))
    idx_c = rng.integers(0, nc, size=(n_res, nc))
    pairs = [(mid(b_arr[i]), mid(c_arr[j])) for i, j in zip(idx_b, idx_c)]
    signs = [d_int * cmp(mul(y, B), mul(C, x)) for x, y in pairs]
    boot_theta = np.asarray([0.5 * d_int * logratio(y, x) for x, y in pairs])

    # Exact rational keys for diagnostic ties, not rounded log equality.
    def key(pair):
        x, y = pair
        return Fraction(y[0], x[0]) * Fraction(2) ** (y[1] - x[1])

    boot_ties_present = len(set(map(key, pairs))) < n_res
    p0 = (
        signs.count(-1) + (0.5 * signs.count(0) if bias_mode == "midrank" else 0)
    ) / n_res
    if not math.isfinite(p0) or p0 <= 0.0 or p0 >= 1.0:
        reason = "degenerate_z0_extreme_proportion"
        diag = BcaDiagnostics(
            p0,
            None,
            None,
            None,
            None,
            None,
            None,
            ties_present,
            boot_ties_present,
            False,
            reason,
        )
        dec = decide_from_interval(
            None,
            None,
            tolerance=tolerance,
            n_baseline=nb,
            n_candidate=nc,
            min_samples=min_n,
            degeneracy_reason=reason,
        )
        return BcaResult(theta_hat, None, None, bias_mode, boot_theta, diag, dec)

    z0 = float(norm.ppf(p0))
    if not math.isfinite(z0):
        reason = "nonfinite_z0"
        diag = BcaDiagnostics(
            p0,
            None,
            None,
            None,
            None,
            None,
            None,
            ties_present,
            boot_ties_present,
            False,
            reason,
        )
        dec = decide_from_interval(
            None,
            None,
            tolerance=tolerance,
            n_baseline=nb,
            n_candidate=nc,
            min_samples=min_n,
            degeneracy_reason=reason,
        )
        return BcaResult(theta_hat, None, None, bias_mode, boot_theta, diag, dec)

    acc = acceleration(b_arr, c_arr, d_int)
    acc_reason = "zero_jackknife_variance" if acc is None else None
    if acc_reason is not None or acc is None:
        reason = acc_reason or "acceleration_unavailable"
        diag = BcaDiagnostics(
            p0,
            z0,
            None,
            None,
            None,
            None,
            None,
            ties_present,
            boot_ties_present,
            False,
            reason,
        )
        dec = decide_from_interval(
            None,
            None,
            tolerance=tolerance,
            n_baseline=nb,
            n_candidate=nc,
            min_samples=min_n,
            degeneracy_reason=reason,
        )
        return BcaResult(theta_hat, None, None, bias_mode, boot_theta, diag, dec)

    z_low = float(norm.ppf(alpha_f / 2.0))
    z_high = float(norm.ppf(1.0 - alpha_f / 2.0))

    def _adj(z_a: float) -> tuple[float | None, float | None, str | None]:
        denom = 1.0 - acc * (z0 + z_a)
        if not math.isfinite(denom) or abs(denom) <= 1e-12:
            return None, None, "bca_denominator_singular"
        z_adj = z0 + (z0 + z_a) / denom
        if not math.isfinite(z_adj):
            return None, None, "bca_z_adj_nonfinite"
        prob = float(norm.cdf(z_adj))
        if not math.isfinite(prob) or prob <= 0.0 or prob >= 1.0:
            return None, None, "bca_quantile_out_of_support"
        return z_adj, prob, None

    z_low_adj, p_low, r_low = _adj(z_low)
    z_high_adj, p_high, r_high = _adj(z_high)
    if z_low_adj is None or z_high_adj is None or p_low is None or p_high is None:
        reason = r_low or r_high or "bca_quantile_error"
        diag = BcaDiagnostics(
            p0,
            z0,
            acc,
            z_low_adj,
            z_high_adj,
            p_low,
            p_high,
            ties_present,
            boot_ties_present,
            False,
            reason,
        )
        dec = decide_from_interval(
            None,
            None,
            tolerance=tolerance,
            n_baseline=nb,
            n_candidate=nc,
            min_samples=min_n,
            degeneracy_reason=reason,
        )
        return BcaResult(theta_hat, None, None, bias_mode, boot_theta, diag, dec)

    if p_low >= p_high:
        reason = "bca_adjusted_quantiles_inverted"
        diag = BcaDiagnostics(
            p0,
            z0,
            acc,
            z_low_adj,
            z_high_adj,
            p_low,
            p_high,
            ties_present,
            boot_ties_present,
            False,
            reason,
        )
        dec = decide_from_interval(
            None,
            None,
            tolerance=tolerance,
            n_baseline=nb,
            n_candidate=nc,
            min_samples=min_n,
            degeneracy_reason=reason,
        )
        return BcaResult(theta_hat, None, None, bias_mode, boot_theta, diag, dec)

    lower = float(np.quantile(boot_theta, p_low, method="linear"))
    upper = float(np.quantile(boot_theta, p_high, method="linear"))

    if lower == upper:
        reason = "zero_width_bootstrap_interval"
        diag = BcaDiagnostics(
            p0,
            z0,
            acc,
            z_low_adj,
            z_high_adj,
            p_low,
            p_high,
            ties_present,
            boot_ties_present,
            True,
            reason,
        )
        dec = decide_from_interval(
            None,
            None,
            tolerance=tolerance,
            n_baseline=nb,
            n_candidate=nc,
            min_samples=min_n,
            degeneracy_reason=reason,
        )
        return BcaResult(theta_hat, lower, upper, bias_mode, boot_theta, diag, dec)

    diag = BcaDiagnostics(
        p0,
        z0,
        acc,
        z_low_adj,
        z_high_adj,
        p_low,
        p_high,
        ties_present,
        boot_ties_present,
        False,
        None,
    )
    dec = decide_from_interval(
        lower,
        upper,
        tolerance=tolerance,
        n_baseline=nb,
        n_candidate=nc,
        min_samples=min_n,
    )
    return BcaResult(theta_hat, lower, upper, bias_mode, boot_theta, diag, dec)
