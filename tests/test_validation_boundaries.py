from fractions import Fraction
import math

import numpy as np
import pytest

from benchguard.alg_002_bca import (
    bca_log_median_ci,
    compute_two_sample_jackknife_acceleration,
)
from benchguard.alg_002_exact import exact_bca_log_median_ci
from benchguard.alg_004_distfree import distribution_free_log_median_ci
from benchguard.decision import (
    decide_from_interval,
    validate_policy_params,
    validate_sample_counts,
    validate_samples,
)
from benchguard.exact_rank import cmp, encode


def test_exponent_alignment():
    a, b = encode(2.5), encode(3.0)
    assert a == (5, -1)
    assert b == (3, 0)
    x, y = Fraction(5, 2), Fraction(3)
    assert cmp(a, b) == (x > y) - (x < y)
    assert cmp(b, a) == (y > x) - (y < x)


@pytest.mark.parametrize("value", [0.0, -1.0, math.nan, math.inf, -math.inf])
def test_invalid_encoding(value):
    with pytest.raises(ValueError, match="positive finite required"):
        encode(value)


@pytest.mark.parametrize("value", [True, 5.0])
def test_invalid_count(value):
    with pytest.raises(ValueError, match="non-negative integers"):
        validate_sample_counts(value, 5)


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.05])
def test_invalid_alpha(alpha):
    with pytest.raises(ValueError, match="alpha must be"):
        validate_policy_params(1.05, 5, alpha=alpha)


@pytest.mark.parametrize("tolerance", [1.0, 0.95])
def test_invalid_tolerance(tolerance):
    with pytest.raises(ValueError, match="tolerance must be"):
        validate_policy_params(tolerance, 5)


@pytest.mark.parametrize(
    "value,reason",
    [
        ("123", "1D real numeric sequence"),
        ({}, "1D real numeric sequence"),
        ([], "non-empty sequence"),
        (np.empty(0), "non-empty 1D"),
        (np.ones((2, 2)), "non-empty 1D"),
        (np.array([True, False]), "booleans"),
        (np.array([1 + 2j]), "complex"),
        (np.array([10**400], dtype=object), "real numeric"),
    ],
)
def test_invalid_samples(value, reason):
    with pytest.raises(ValueError, match=reason):
        validate_samples("baseline", value)


@pytest.mark.parametrize(
    "lower,reason",
    [(None, "missing_interval_bounds"), (True, "nonreal_interval_bounds")],
)
def test_invalid_bounds(lower, reason):
    result = decide_from_interval(lower, 0.1, n_baseline=5, n_candidate=5)
    assert result.verdict == "INVALID"
    assert result.reason == reason


@pytest.mark.parametrize("algorithm", [bca_log_median_ci, exact_bca_log_median_ci])
@pytest.mark.parametrize(
    "kwargs,reason",
    [
        ({"bias_mode": "invalid"}, "invalid_policy:bias_mode"),
        ({"tolerance": 0.9}, "invalid_policy:tolerance must be > 1.0"),
    ],
)
def test_invalid_bca_policy(algorithm, kwargs, reason):
    result = algorithm([1.0] * 5, [1.0] * 5, **kwargs)
    assert result.decision.verdict == "INVALID"
    assert result.decision.reason == reason
    assert math.isnan(result.theta_hat)
    assert result.lower is None and result.upper is None


def test_invalid_distfree_policy():
    result = distribution_free_log_median_ci([1.0] * 5, [1.0] * 5, alpha=1.5)
    assert result.decision.verdict == "INVALID"
    assert result.decision.reason.startswith("invalid_policy:alpha")
    assert result.achievable is False
    assert math.isnan(result.theta_hat)


def test_short_jackknife():
    assert compute_two_sample_jackknife_acceleration(
        np.array([0.0]), np.array([0.0, 1.0]), 1
    ) == (None, "jackknife_requires_n_ge_2")


@pytest.mark.parametrize("algorithm", [bca_log_median_ci, exact_bca_log_median_ci])
def test_strict_constant_bootstrap(algorithm):
    result = algorithm([1.0] * 5, [1.0] * 5, bias_mode="strict_lt", resamples=100)
    assert result.theta_hat == 0.0
    assert result.diagnostics.p0 == 0.0
    assert result.diagnostics.degeneracy_reason == "degenerate_z0_extreme_proportion"
    assert result.decision.verdict == "INCONCLUSIVE"
    assert result.lower is None and result.upper is None
