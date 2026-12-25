import math
import numpy as np
import pytest
from scipy.stats import binom
from hypothesis import given, settings, strategies as st
from benchguard.unified import compare
from benchguard.percentile_welch import alg001
from benchguard.alg_004_distfree import distribution_free_log_median_ci
from benchguard.decision import decide_from_interval

IDS = ["ALG-001", "ALG-002C", "ALG-003", "ALG-004"]
S = settings(max_examples=40, derandomize=True, deadline=None, database=None)
# Dyadic log-spaced inputs: exact powers of two avoid artificial near-ties.
series = st.lists(st.integers(-12, 12), min_size=7, max_size=25).map(
    lambda x: np.exp2(np.asarray(x, dtype=float))
)


def run(a, b, c, **kw):
    return compare(a, b, c, resamples=399, **kw)


def same(x, y):
    if x is None or y is None:
        assert x is y
    else:
        assert x == pytest.approx(y, abs=1e-12, rel=0)


@pytest.mark.parametrize("aid", IDS)
@S
@given(b=series, c=series)
def test_direction_and_repeat(aid, b, c):
    r = run(aid, b, c)
    t = run(aid, b, c)
    s = run(aid, b, c, direction=-1)
    assert r.decision.verdict != "INVALID"
    assert r.decision == t.decision
    same(r.theta_hat, t.theta_hat)
    same(r.lower, t.lower)
    same(r.upper, t.upper)
    same(s.theta_hat, -r.theta_hat)
    same(s.lower, None if r.upper is None else -r.upper)
    same(s.upper, None if r.lower is None else -r.lower)
    assert s.decision.verdict == {
        "REGRESSION": "IMPROVEMENT",
        "IMPROVEMENT": "REGRESSION",
    }.get(r.decision.verdict, r.decision.verdict)
    if r.lower is not None and r.upper is not None:
        assert math.isfinite(r.lower) and math.isfinite(r.upper) and r.lower <= r.upper


@pytest.mark.parametrize("aid", IDS)
@S
@given(b=series, c=series, k=st.integers(-8, 8))
def test_scale(aid, b, c, k):
    r = run(aid, b, c)
    s = run(aid, b * 2.0**k, c * 2.0**k)
    same(r.theta_hat, s.theta_hat)
    # BCa midrank and degeneracy can change at floating-point ties: expose rather than mask.
    same(r.lower, s.lower)
    same(r.upper, s.upper)


@pytest.mark.parametrize("aid", ["ALG-003", "ALG-004"])
@S
@given(b=series, c=series)
def test_permutation(aid, b, c):
    r = run(aid, b, c)
    s = run(aid, b[::-1], c[::-1])
    same(r.theta_hat, s.theta_hat)
    same(r.lower, s.lower)
    same(r.upper, s.upper)


@S
@given(b=series, c=series, batch=st.integers(1, 500))
def test_batch(b, c, batch):
    r = alg001(b, c, resamples=399, batch=399)
    s = alg001(b, c, resamples=399, batch=batch)
    assert np.array_equal(r.boot_theta, s.boot_theta)


@pytest.mark.parametrize("aid", IDS)
@pytest.mark.parametrize(
    "bad",
    [
        [True] * 7,
        ["1"] * 7,
        [0] * 7,
        [-1] * 7,
        [float("nan")] * 7,
        [float("inf")] * 7,
        [10**400] * 7,
        np.ones(7, dtype=complex),
        np.ones(7, dtype="timedelta64[D]"),
    ],
)
def test_invalid(aid, bad):
    assert run(aid, bad, [1] * 7).decision.verdict == "INVALID"


@pytest.mark.parametrize("aid", IDS)
@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_small(aid, n):
    assert run(aid, [1] * n, [2] * 8).decision.reason == "insufficient_samples"


@pytest.mark.parametrize("n", range(5, 41))
def test_exact_coverage(n):
    r = distribution_free_log_median_ci(np.arange(1, n + 1), np.arange(2, n + 2))
    if n < 7:
        assert not r.achievable
        return
    assert r.achievable
    for ci in (r.baseline_ci, r.candidate_ci):
        assert ci.r_low + ci.r_high == n + 1
        assert binom.cdf(ci.r_low - 1, n, 0.5) <= 0.0125
        assert binom.sf(ci.r_high - 1, n, 0.5) <= 0.0125
    assert r.joint_coverage_lower_bound >= 0.95


@pytest.mark.parametrize("aid", IDS)
def test_constant(aid):
    r = run(aid, [1] * 30, [2] * 30)
    assert r.decision.verdict == ("REGRESSION" if aid == "ALG-004" else "INCONCLUSIVE")


def test_boundary():
    t = math.log(1.05)
    for lower, u in [(t, t), (-t, -t), (-t, t)]:
        assert (
            decide_from_interval(lower, u, n_baseline=30, n_candidate=30).verdict
            == "INCONCLUSIVE"
        )
