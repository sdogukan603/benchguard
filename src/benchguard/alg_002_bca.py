from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal

import numpy as np
from scipy.stats import norm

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


def _theta_log_median(log_b: np.ndarray, log_c: np.ndarray, direction: int) -> float:
    return float(direction * (np.median(log_c) - np.median(log_b)))


def compute_two_sample_jackknife_acceleration(
    log_b: np.ndarray,
    log_c: np.ndarray,
    direction: int,
) -> tuple[float | None, str | None]:
    nb = log_b.size
    nc = log_c.size
    if nb < 2 or nc < 2:
        return None, "jackknife_requires_n_ge_2"

    theta_full = _theta_log_median(log_b, log_c, direction)
    inf_b = np.empty(nb, dtype=np.float64)
    inf_c = np.empty(nc, dtype=np.float64)

    for i in range(nb):
        sub_b = np.delete(log_b, i)
        inf_b[i] = (nb - 1) * (theta_full - _theta_log_median(sub_b, log_c, direction))

    for j in range(nc):
        sub_c = np.delete(log_c, j)
        inf_c[j] = (nc - 1) * (theta_full - _theta_log_median(log_b, sub_c, direction))

    inf_b = inf_b - np.mean(inf_b)
    inf_c = inf_c - np.mean(inf_c)

    u_b = inf_b / float(nb)
    u_c = inf_c / float(nc)

    var_sum = float(np.sum(u_b**2) + np.sum(u_c**2))
    if not math.isfinite(var_sum) or var_sum <= 0.0:
        return None, "zero_jackknife_variance"

    num = float(np.sum(u_b**3) + np.sum(u_c**3))
    denom = 6.0 * (var_sum**1.5)
    if not math.isfinite(denom) or denom == 0.0:
        return None, "zero_acceleration_denominator"

    acc = num / denom
    if not math.isfinite(acc):
        return None, "nonfinite_acceleration"
    return acc, None


def compute_bias_proportion(
    boot_theta: np.ndarray,
    theta_hat: float,
    bias_mode: BiasMode,
) -> float:
    if bias_mode == "strict_lt":
        return float(np.mean(boot_theta < theta_hat))
    lt = float(np.mean(boot_theta < theta_hat))
    eq = float(np.mean(boot_theta == theta_hat))
    return lt + 0.5 * eq


def bca_log_median_ci(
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

    log_b = np.log(b_arr)
    log_c = np.log(c_arr)
    nb, nc = log_b.size, log_c.size
    theta_hat = _theta_log_median(log_b, log_c, d_int)
    ties_present = (np.unique(log_b).size < nb) or (np.unique(log_c).size < nc)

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
    boot_theta = d_int * (
        np.median(log_c[idx_c], axis=1) - np.median(log_b[idx_b], axis=1)
    )
    boot_ties_present = bool(np.unique(boot_theta).size < boot_theta.size)

    p0 = compute_bias_proportion(boot_theta, theta_hat, bias_mode)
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

    acc, acc_reason = compute_two_sample_jackknife_acceleration(log_b, log_c, d_int)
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
