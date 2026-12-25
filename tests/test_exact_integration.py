import numpy as np
import pytest
from scipy.stats import norm
from decimal import Decimal as D, localcontext
from benchguard.alg_002_exact import exact_bca_log_median_ci as run
from benchguard.unified import compare
from tests.oracles.exact_reference import key, ref_acc


@pytest.mark.parametrize("nb,nc", [(7, 7), (6, 8), (5, 8), (10, 20), (20, 10)])
@pytest.mark.parametrize("d", [1, -1])
def test_interval_oracle(nb, nc, d):
    rng = np.random.default_rng(42)
    b = np.exp2(rng.integers(-5, 5, nb).astype(float))
    c = np.exp2(rng.integers(-5, 5, nc).astype(float))
    r = run(b, c, direction=d, resamples=399)
    rng = np.random.default_rng(20261222)
    bi = rng.integers(0, nb, size=(399, nb))
    ci = rng.integers(0, nc, size=(399, nc))
    truth = key(c) / key(b)
    ratios = [key(c[j]) / key(b[i]) for i, j in zip(bi, ci)]
    p = (
        sum(d * ((x > truth) - (x < truth)) < 0 for x in ratios)
        + 0.5 * sum(x == truth for x in ratios)
    ) / 399
    assert r.diagnostics.p0 == p
    a = ref_acc(b, c, d)
    if a is None or not 0 < p < 1:
        assert r.decision.verdict == "INCONCLUSIVE"
        return
    assert r.diagnostics.acceleration == pytest.approx(a, abs=2e-14)
    with localcontext() as ctx:
        ctx.prec = 100
        boot = np.array(
            [float(D(d) / 2 * (D(x.numerator) / D(x.denominator)).ln()) for x in ratios]
        )
        theta = float(D(d) / 2 * (D(truth.numerator) / D(truth.denominator)).ln())
    assert r.theta_hat == pytest.approx(theta, abs=1e-13)
    np.testing.assert_allclose(r.boot_theta, boot, atol=1e-13, rtol=1e-14)
    z = norm.ppf(p)
    q = norm.ppf([0.025, 0.975])
    probs = norm.cdf(z + (z + q) / (1 - a * (z + q)))
    assert [r.lower, r.upper] == pytest.approx(np.quantile(boot, probs), abs=1e-12)


def test_regression_fixture():
    b = np.array([1, 1, 0.5, 0.5, 1, 2, 1])
    c = np.array([1, 1, 1, 4, 2, 2, 4])
    r = run(b, c, resamples=399)
    s = run(2 * b, 2 * c, resamples=399)
    t = run(b, c, direction=-1, resamples=399)
    assert r.upper == s.upper == pytest.approx(1.4983057082038074)
    assert [t.lower, t.upper] == pytest.approx([-r.upper, -r.lower], abs=1e-12)
    assert compare("ALG-002C", b, c, resamples=399).upper == r.upper


def test_policy():
    assert (
        run([1] * 6, [2] * 6).diagnostics.degeneracy_reason == "zero_jackknife_variance"
    )
    assert run([1] * 4, [2] * 6).decision.verdict == "INCONCLUSIVE"
    assert run([True] * 6, [2] * 6).decision.verdict == "INVALID"
