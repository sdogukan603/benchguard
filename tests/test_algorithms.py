import numpy as np
import pytest
from scipy import stats
from types import SimpleNamespace
from dataclasses import replace
from benchguard.percentile_welch import alg001, alg003
from benchguard.decision import decide_from_interval


@pytest.mark.parametrize("nb,nc", [(10, 100), (100, 10), (20, 50), (50, 20), (35, 40)])
@pytest.mark.parametrize("direction", [1, -1])
def test_oracles(nb, nc, direction):
    rng = np.random.default_rng(nb * 13 + nc)
    b = np.exp(rng.normal(0, 0.03, nb))
    c = np.exp(rng.normal(0.08, 0.06, nc))
    r = alg001(b, c, resamples=999, direction=direction)

    def check(r):
        assert r.estimate == pytest.approx(
            direction * (np.median(np.log(c)) - np.median(np.log(b))), abs=1e-12
        )
        pub = stats.bootstrap(
            (np.log(b), np.log(c)),
            lambda x, y, axis: direction
            * (np.median(y, axis=axis) - np.median(x, axis=axis)),
            vectorized=True,
            paired=False,
            method="percentile",
            n_resamples=0,
            bootstrap_result=SimpleNamespace(bootstrap_distribution=r.boot_theta),
        )
        np.testing.assert_array_equal(pub.bootstrap_distribution, r.boot_theta)
        np.testing.assert_allclose(
            [r.lower, r.upper], pub.confidence_interval, atol=1e-12, rtol=0
        )

    check(r)
    with pytest.raises(AssertionError):
        check(replace(r, lower=r.lower + 0.01))
    w = alg003(b, c, direction=direction)
    ref = stats.ttest_ind(direction * np.log(c), direction * np.log(b), equal_var=False)

    def check_w(w):
        assert w.estimate == pytest.approx(
            direction * (np.mean(np.log(c)) - np.mean(np.log(b))), abs=1e-12
        )
        np.testing.assert_allclose(
            [w.lower, w.upper], ref.confidence_interval(), atol=1e-12, rtol=0
        )
        assert w.df == pytest.approx(ref.df, abs=1e-12, rel=1e-12)

    check_w(w)
    with pytest.raises(AssertionError):
        check_w(replace(w, df=w.df + 1))


@pytest.mark.parametrize("batch", [1, 2, 7, 256, 1000])
def test_batch(batch):
    b = np.arange(1.0, 12.0)
    c = np.arange(2.0, 20.0)
    np.testing.assert_array_equal(
        alg001(b, c, resamples=999, batch=batch).boot_theta,
        alg001(b, c, resamples=999, batch=999).boot_theta,
    )


@pytest.mark.parametrize("fn", [alg001, alg003])
@pytest.mark.parametrize(
    "bad",
    [
        [True] * 5,
        ["1"] * 5,
        [10**400] * 5,
        [0] * 5,
        [np.nan] * 5,
        np.ones(5, dtype=complex),
        np.ones(5, dtype="timedelta64[D]"),
    ],
)
def test_invalid(fn, bad):
    assert fn(bad, [1] * 5).decision.verdict == "INVALID"


@pytest.mark.parametrize("fn", [alg001, alg003])
def test_policy(fn):
    for kw in [
        dict(direction=True),
        dict(direction=1.0),
        dict(alpha="0.05"),
        dict(tolerance=True),
        dict(min_samples=1),
    ]:
        assert fn([1] * 5, [2] * 5, **kw).decision.verdict == "INVALID"
    assert fn([1] * 3, [2] * 5).decision.verdict == "INCONCLUSIVE"
    assert fn([100] * 20, [120] * 20).decision.verdict == "INCONCLUSIVE"


@pytest.mark.parametrize("fn", [alg001, alg003])
@pytest.mark.parametrize(
    "ratio,verdict", [(1.2, "REGRESSION"), (0.8, "IMPROVEMENT"), (1.01, "EQUIVALENT")]
)
def test_decisions(fn, ratio, verdict):
    b = np.exp(np.linspace(-0.01, 0.01, 30))
    c = ratio * b
    r = fn(b, c)
    assert r.decision.verdict == verdict
    s = fn(b, c, direction=-1)
    np.testing.assert_allclose(
        [s.lower, s.upper], [-r.upper, -r.lower], atol=1e-12, rtol=0
    )
    t = fn(b * 1000, c * 1000)
    np.testing.assert_allclose(
        [t.lower, t.upper], [r.lower, r.upper], atol=1e-12, rtol=0
    )


def test_one_constant():
    b = np.ones(10) * 100
    c = np.linspace(110, 120, 20)
    r = alg003(b, c)
    assert r.df == pytest.approx(19)
    assert r.decision.verdict == "REGRESSION"


def test_estimands():
    b = np.ones(20)
    c = np.r_[np.ones(19), np.exp(10)]
    a, w = alg001(b, c), alg003(b, c)
    assert a.estimate == 0 and w.estimate == pytest.approx(0.5)
    assert a.estimand != w.estimand


def test_boot_policy():
    for kw in [
        dict(batch=True),
        dict(batch=1.5),
        dict(seed=True),
        dict(resamples=99.5),
    ]:
        assert alg001([1] * 5, [2] * 5, **kw).decision.verdict == "INVALID"


def test_unbounded():
    assert (
        decide_from_interval(-np.inf, np.inf, n_baseline=5, n_candidate=5).verdict
        == "INCONCLUSIVE"
    )


def test_minor_degeneracy():
    a = alg001([100] * 20, [120] * 20)
    assert a.degeneracy_reason == "zero_width_bootstrap_interval"
    assert a.decision.reason == "degenerate:zero_width_bootstrap_interval"
    w = alg003([100] * 20, [120] * 20)
    assert w.df is None and w.degeneracy_reason == "zero_welch_variance"
    assert w.decision.reason == "degenerate:zero_welch_variance"
    r = alg003(np.ones(10) * 100, np.linspace(110, 120, 20), direction=-1)
    assert r.df == pytest.approx(19) and r.decision.verdict == "IMPROVEMENT"
