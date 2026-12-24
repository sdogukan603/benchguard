from dataclasses import dataclass
from .decision import DecisionResult, validate_samples
from .percentile_welch import alg001, alg003
from .alg_002_bca import bca_log_median_ci
from .alg_002_exact import exact_bca_log_median_ci
from .alg_004_distfree import distribution_free_log_median_ci
import numpy as np


@dataclass(frozen=True)
class CanonicalIntervalResult:
    algorithm_id: str
    estimand_type: str
    theta_hat: float
    lower: float | None
    upper: float | None
    nominal_alpha: float
    n_baseline: int
    n_candidate: int
    theoretical_coverage_bound: float | None
    diagnostics: dict
    decision: DecisionResult


def compare(
    algorithm_id,
    baseline,
    candidate,
    *,
    direction=1,
    alpha=0.05,
    tolerance=1.05,
    min_samples=5,
    seed=20261222,
    resamples=9999,
):
    methods = {
        "ALG-001": alg001,
        "ALG-002": bca_log_median_ci,
        "ALG-002C": exact_bca_log_median_ci,
        "ALG-003": alg003,
        "ALG-004": distribution_free_log_median_ci,
    }
    fn = methods[algorithm_id]
    kw = dict(
        direction=direction, alpha=alpha, tolerance=tolerance, min_samples=min_samples
    )
    if algorithm_id in ("ALG-001", "ALG-002", "ALG-002C"):
        kw.update(seed=seed, resamples=resamples)
    # Uniform input contract, including timedelta arrays rejected before conversion.
    for x in (baseline, candidate):
        if isinstance(x, np.ndarray) and x.dtype.kind not in "iuf":
            baseline = None
            break
    r = fn(baseline, candidate, **kw)
    counts = []
    for name, x in [("baseline", baseline), ("candidate", candidate)]:
        try:
            counts.append(len(validate_samples(name, x)))
        except (ValueError, TypeError, OverflowError):
            counts.append(0)
    diag = {}
    for key in ("ties_present", "degeneracy_reason", "df", "achievable", "reason"):
        if hasattr(r, key):
            diag[key] = getattr(r, key)
    if hasattr(r, "diagnostics"):
        diag.update(vars(r.diagnostics))
    diag["zero_width_interval"] = (
        r.lower is not None and r.upper is not None and r.lower == r.upper
    )
    return CanonicalIntervalResult(
        algorithm_id,
        "log_mean_difference" if algorithm_id == "ALG-003" else "log_median_difference",
        r.estimate if hasattr(r, "estimate") else r.theta_hat,
        r.lower,
        r.upper,
        alpha,
        *counts,
        getattr(r, "joint_coverage_lower_bound", None),
        diag,
        r.decision,
    )
