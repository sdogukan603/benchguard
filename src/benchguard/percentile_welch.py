from dataclasses import dataclass
import math
import numpy as np
from scipy import stats
from .decision import (
    DecisionResult,
    decide_from_interval,
    validate_policy_params,
    validate_samples,
    _is_strict_int,
)


@dataclass(frozen=True)
class Interval:
    estimate: float
    lower: float | None
    upper: float | None
    method: str
    estimand: str
    n_baseline: int
    n_candidate: int
    ties_present: bool
    degeneracy_reason: str | None
    decision: DecisionResult
    boot_theta: np.ndarray | None = None
    df: float | None = None


def _run(
    method,
    baseline,
    candidate,
    *,
    direction,
    alpha,
    tolerance,
    min_samples,
    resamples=9999,
    seed=20261222,
    batch=256,
):
    estimand = "log_median_difference" if method == "ALG-001" else "log_mean_difference"
    nb = nc = 0
    ties = False
    estimate = math.nan

    def result(lo=None, hi=None, reason=None, invalid=None, boot=None, df=None):
        dec = decide_from_interval(
            lo,
            hi,
            tolerance=tolerance,
            n_baseline=nb,
            n_candidate=nc,
            min_samples=min_samples,
            degeneracy_reason=reason,
            input_valid=invalid is None,
            input_reason=invalid or "ok",
        )
        return Interval(
            estimate, lo, hi, method, estimand, nb, nc, ties, reason, dec, boot, df
        )

    try:
        validate_policy_params(
            tolerance,
            min_samples,
            direction=direction,
            alpha=alpha,
            resamples=resamples,
            seed=seed,
        )
        if not _is_strict_int(batch) or batch < 1:
            raise ValueError("batch must be a positive integer")
    except ValueError as exc:
        return Interval(
            estimate,
            None,
            None,
            method,
            estimand,
            0,
            0,
            False,
            None,
            DecisionResult("INVALID", f"invalid_policy:{exc}", None, None, math.nan),
        )
    try:
        for x in (baseline, candidate):
            if isinstance(x, np.ndarray) and x.dtype.kind not in "iuf":
                raise ValueError("unsupported sample dtype")
        b, c = (
            np.log(validate_samples("baseline", baseline)),
            np.log(validate_samples("candidate", candidate)),
        )
    except (ValueError, TypeError, OverflowError) as exc:
        return result(invalid=str(exc))
    nb, nc = b.size, c.size
    ties = bool(np.unique(b).size < nb or np.unique(c).size < nc)
    if method == "ALG-001":
        estimate = float(direction * (np.median(c) - np.median(b)))
    else:
        estimate = float(
            direction * (np.mean(c - c[0]) - np.mean(b - b[0]) + (c[0] - b[0]))
        )
    if min(nb, nc) < min_samples:
        return result()
    if method == "ALG-001":
        rb, rc = [
            np.random.default_rng(s) for s in np.random.SeedSequence(int(seed)).spawn(2)
        ]
        boot = np.empty(resamples)
        for start in range(0, resamples, batch):
            k = min(batch, resamples - start)
            bi = rb.integers(0, nb, size=(k, nb), dtype=np.int64)
            ci = rc.integers(0, nc, size=(k, nc), dtype=np.int64)
            boot[start : start + k] = direction * (
                np.median(c[ci], axis=1) - np.median(b[bi], axis=1)
            )
        lo, hi = map(
            float, np.quantile(boot, [alpha / 2, 1 - alpha / 2], method="linear")
        )
        return result(
            lo, hi, "zero_width_bootstrap_interval" if lo == hi else None, boot=boot
        )
    vb = float(np.var(b - b[0], ddof=1) / nb)
    vc = float(np.var(c - c[0], ddof=1) / nc)
    v = vb + vc
    if v == 0:
        return result(estimate, estimate, "zero_welch_variance")
    df = 1 / ((vb / v) ** 2 / (nb - 1) + (vc / v) ** 2 / (nc - 1))
    margin = float(stats.t.isf(alpha / 2, df) * math.sqrt(v))
    return result(estimate - margin, estimate + margin, df=df)


def alg001(
    baseline,
    candidate,
    *,
    direction=1,
    alpha=0.05,
    tolerance=1.05,
    min_samples=5,
    resamples=9999,
    seed=20261222,
    batch=256,
):
    return _run(
        "ALG-001",
        baseline,
        candidate,
        direction=direction,
        alpha=alpha,
        tolerance=tolerance,
        min_samples=min_samples,
        resamples=resamples,
        seed=seed,
        batch=batch,
    )


def alg003(
    baseline, candidate, *, direction=1, alpha=0.05, tolerance=1.05, min_samples=5
):
    return _run(
        "ALG-003",
        baseline,
        candidate,
        direction=direction,
        alpha=alpha,
        tolerance=tolerance,
        min_samples=min_samples,
    )
