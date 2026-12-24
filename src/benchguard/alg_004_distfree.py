"""ALG-004: Distribution-free confidence interval for log-median difference.

Assumptions & Coverage Semantics:
- Baseline and candidate samples are independent, finite, strictly positive, and IID
  within each group.
- For each group k in {B, C}, order statistics [X_(r_low), X_(r_high)] achieve exact
  coverage P(X_(r_low) <= med <= X_(r_high)) = F_Bin(r_high - 1; n, 0.5) - F_Bin(r_low - 1; n, 0.5)
  under continuous parent distributions, and a conservative lower bound (>= target)
  when ties are present.
- Combining two independent (1 - alpha/2) intervals via Bonferroni/union bound guarantees
  joint theoretical coverage lower bound >= 1 - alpha.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy.stats import binom

from .decision import (
    DecisionResult,
    decide_from_interval,
    validate_policy_params,
    validate_samples,
)


@dataclass(frozen=True)
class OrderStatInterval:
    lower: float
    upper: float
    r_low: int
    r_high: int
    theoretical_coverage_lower_bound: float


@dataclass(frozen=True)
class DistFreeResult:
    theta_hat: float
    lower: float | None
    upper: float | None
    baseline_ci: OrderStatInterval | None
    candidate_ci: OrderStatInterval | None
    joint_coverage_lower_bound: float
    assumptions: str
    ties_present: bool
    achievable: bool
    reason: str | None
    decision: DecisionResult


def _exact_order_stat_ci(
    sorted_vals: np.ndarray, target_coverage: float
) -> OrderStatInterval | None:
    n = sorted_vals.size
    best: OrderStatInterval | None = None
    best_width = math.inf

    for k in range(1, (n + 1) // 2 + 1):
        r_low = k
        r_high = n - k + 1
        if r_low > r_high:
            continue
        cov_lb = float(binom.cdf(r_high - 1, n, 0.5) - binom.cdf(r_low - 1, n, 0.5))
        if cov_lb >= target_coverage:
            lo = float(sorted_vals[r_low - 1])
            hi = float(sorted_vals[r_high - 1])
            width = hi - lo
            if width < best_width:
                best_width = width
                best = OrderStatInterval(lo, hi, r_low, r_high, cov_lb)
    return best


def distribution_free_log_median_ci(
    baseline: Any,
    candidate: Any,
    *,
    direction: int = 1,
    alpha: float = 0.05,
    tolerance: float = 1.05,
    min_samples: int = 5,
    seed: int = 20261222,
) -> DistFreeResult:
    assumptions = "independent_samples; within_group_iid; continuous_exact_or_ties_conservative_lower_bound"
    try:
        validate_policy_params(
            tolerance, min_samples, direction=direction, seed=seed, alpha=alpha
        )
    except ValueError as exc:
        dec = DecisionResult("INVALID", f"invalid_policy:{exc}", None, None, math.nan)
        return DistFreeResult(
            math.nan, None, None, None, None, 0.0, assumptions, False, False, None, dec
        )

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
            min_samples=min_samples,
            input_valid=False,
            input_reason=str(exc),
        )
        return DistFreeResult(
            math.nan, None, None, None, None, 0.0, assumptions, False, False, None, dec
        )

    log_b = np.sort(np.log(b_arr))
    log_c = np.sort(np.log(c_arr))
    nb, nc = log_b.size, log_c.size
    theta_hat = float(int(direction) * (np.median(log_c) - np.median(log_b)))
    ties_present = bool((np.unique(log_b).size < nb) or (np.unique(log_c).size < nc))

    if nb < int(min_samples) or nc < int(min_samples):
        dec = decide_from_interval(
            None,
            None,
            tolerance=tolerance,
            n_baseline=nb,
            n_candidate=nc,
            min_samples=min_samples,
        )
        return DistFreeResult(
            theta_hat,
            None,
            None,
            None,
            None,
            0.0,
            assumptions,
            ties_present,
            False,
            None,
            dec,
        )

    per_sample_target = 1.0 - (float(alpha) / 2.0)
    ci_b = _exact_order_stat_ci(log_b, per_sample_target)
    ci_c = _exact_order_stat_ci(log_c, per_sample_target)

    if ci_b is None or ci_c is None:
        reason = "exact_binomial_coverage_unachievable"
        dec = decide_from_interval(
            None,
            None,
            tolerance=tolerance,
            n_baseline=nb,
            n_candidate=nc,
            min_samples=min_samples,
            degeneracy_reason=reason,
        )
        return DistFreeResult(
            theta_hat,
            None,
            None,
            ci_b,
            ci_c,
            0.0,
            assumptions,
            ties_present,
            False,
            reason,
            dec,
        )

    joint_lb = max(
        0.0,
        ci_b.theoretical_coverage_lower_bound
        + ci_c.theoretical_coverage_lower_bound
        - 1.0,
    )
    if int(direction) == 1:
        lower = ci_c.lower - ci_b.upper
        upper = ci_c.upper - ci_b.lower
    else:
        lower = -(ci_c.upper - ci_b.lower)
        upper = -(ci_c.lower - ci_b.upper)

    dec = decide_from_interval(
        lower,
        upper,
        tolerance=tolerance,
        n_baseline=nb,
        n_candidate=nc,
        min_samples=min_samples,
    )
    return DistFreeResult(
        theta_hat,
        float(lower),
        float(upper),
        ci_b,
        ci_c,
        float(joint_lb),
        assumptions,
        ties_present,
        True,
        None,
        dec,
    )
