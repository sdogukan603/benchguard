from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal

import numpy as np

Verdict = Literal[
    "REGRESSION",
    "IMPROVEMENT",
    "EQUIVALENT",
    "INCONCLUSIVE",
    "INVALID",
]


@dataclass(frozen=True)
class DecisionResult:
    verdict: Verdict
    reason: str
    lower: float | None
    upper: float | None
    log_tolerance: float


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(
        value, (bool, np.bool_)
    )


def _is_strict_real_number(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_, complex, np.complexfloating)):
        return False
    return isinstance(value, (int, float, np.integer, np.floating))


def _safe_to_float64(value: Any, label: str) -> float:
    if not _is_strict_real_number(value):
        raise ValueError(f"{label} must be a non-boolean real numeric value")
    try:
        fv = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} overflowed float64 range") from exc
    if not math.isfinite(fv):
        raise ValueError(f"{label} must be finite in float64")
    return fv


def validate_seed(seed: Any) -> int:
    if not _is_strict_int(seed):
        raise ValueError("seed must be an integer (not bool/float/str)")
    val = int(seed)
    if val < 0 or val > (2**64 - 1):
        raise ValueError("seed must be in [0, 2**64 - 1]")
    return val


def validate_sample_counts(n_baseline: Any, n_candidate: Any) -> tuple[int, int]:
    if not _is_strict_int(n_baseline) or not _is_strict_int(n_candidate):
        raise ValueError("n_baseline and n_candidate must be non-negative integers")
    nb = int(n_baseline)
    nc = int(n_candidate)
    if nb < 0 or nc < 0:
        raise ValueError("n_baseline and n_candidate must be >= 0")
    return nb, nc


def validate_policy_params(
    tolerance: Any,
    min_samples: Any,
    *,
    direction: Any = 1,
    resamples: Any = 9999,
    alpha: Any = 0.05,
    seed: Any = 20261222,
) -> float:
    if not _is_strict_int(direction) or int(direction) not in (-1, 1):
        raise ValueError("direction must be integer -1 or +1 (not bool/str/float)")

    alpha_f = _safe_to_float64(alpha, "alpha")
    if not (0.0 < alpha_f < 1.0):
        raise ValueError("alpha must be in (0, 1)")

    if not _is_strict_int(resamples) or int(resamples) < 100:
        raise ValueError("resamples must be an integer >= 100")

    validate_seed(seed)

    tol = _safe_to_float64(tolerance, "tolerance")
    if tol <= 1.0:
        raise ValueError("tolerance must be > 1.0")

    if not _is_strict_int(min_samples) or int(min_samples) < 2:
        raise ValueError("min_samples must be an integer >= 2")

    return math.log(tol)


def validate_samples(name: str, values: Any) -> np.ndarray:
    if isinstance(
        values, (str, bytes, bytearray, dict, set, complex, np.complexfloating)
    ):
        raise ValueError(f"{name} must be a 1D real numeric sequence or ndarray")

    if isinstance(values, np.ndarray):
        if values.ndim != 1 or values.size == 0:
            raise ValueError(f"{name} ndarray must be non-empty 1D")
        if np.iscomplexobj(values) or np.issubdtype(values.dtype, np.complexfloating):
            raise ValueError(f"{name} must not contain complex values")
        if values.dtype == bool or np.issubdtype(values.dtype, np.bool_):
            raise ValueError(f"{name} must not contain booleans")
        if not np.issubdtype(values.dtype, np.number):
            raise ValueError(f"{name} must be real numeric")
        try:
            with np.errstate(over="raise", invalid="raise"):
                arr = values.astype(np.float64, copy=True)
        except (FloatingPointError, OverflowError, ValueError) as exc:
            raise ValueError(f"{name} overflowed or failed float64 conversion") from exc
    elif isinstance(values, (list, tuple)):
        if len(values) == 0:
            raise ValueError(f"{name} must be a non-empty sequence")
        items: list[float] = []
        for idx, v in enumerate(values):
            fv = _safe_to_float64(v, f"{name}[{idx}]")
            items.append(fv)
        arr = np.asarray(items, dtype=np.float64)
    else:
        raise ValueError(f"{name} must be a list, tuple, or 1D real numpy ndarray")

    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"{name} must contain finite strictly positive float64 values")
    return arr


def decide_from_interval(
    lower: Any,
    upper: Any,
    *,
    tolerance: Any = 1.05,
    n_baseline: Any,
    n_candidate: Any,
    min_samples: Any = 5,
    degeneracy_reason: str | None = None,
    input_valid: bool = True,
    input_reason: str = "ok",
) -> DecisionResult:
    try:
        log_tol = validate_policy_params(tolerance, min_samples)
        nb, nc = validate_sample_counts(n_baseline, n_candidate)
    except ValueError as exc:
        return DecisionResult("INVALID", f"invalid_policy:{exc}", None, None, math.nan)

    if not input_valid:
        return DecisionResult(
            "INVALID", f"invalid_input:{input_reason}", None, None, log_tol
        )

    if nb < int(min_samples) or nc < int(min_samples):
        return DecisionResult(
            "INCONCLUSIVE", "insufficient_samples", None, None, log_tol
        )

    if degeneracy_reason:
        return DecisionResult(
            "INCONCLUSIVE", f"degenerate:{degeneracy_reason}", None, None, log_tol
        )

    if lower is None or upper is None:
        return DecisionResult("INVALID", "missing_interval_bounds", None, None, log_tol)
    if not _is_strict_real_number(lower) or not _is_strict_real_number(upper):
        return DecisionResult("INVALID", "nonreal_interval_bounds", None, None, log_tol)

    try:
        lo = float(lower)
        hi = float(upper)
    except OverflowError:
        return DecisionResult(
            "INVALID", "overflow_interval_bounds", None, None, log_tol
        )

    if math.isnan(lo) or math.isnan(hi):
        return DecisionResult("INVALID", "nan_interval_bounds", lo, hi, log_tol)
    if lo > hi:
        return DecisionResult("INVALID", "inverted_interval_bounds", lo, hi, log_tol)
    if not math.isfinite(lo) or not math.isfinite(hi):
        return DecisionResult("INCONCLUSIVE", "unbounded_interval", lo, hi, log_tol)

    if lo > log_tol:
        return DecisionResult(
            "REGRESSION", "lower_exceeds_log_tolerance", lo, hi, log_tol
        )
    if hi < -log_tol:
        return DecisionResult(
            "IMPROVEMENT", "upper_below_neg_log_tolerance", lo, hi, log_tol
        )
    if lo > -log_tol and hi < log_tol:
        return DecisionResult(
            "EQUIVALENT", "interval_within_equivalence_band", lo, hi, log_tol
        )
    return DecisionResult(
        "INCONCLUSIVE", "straddles_equivalence_boundary", lo, hi, log_tol
    )
