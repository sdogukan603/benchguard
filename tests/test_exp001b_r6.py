from __future__ import annotations

import inspect
import math

import numpy as np
import pytest
from scipy.stats import _resampling as scipy_resampling
from scipy.stats._resampling import BootstrapResult
from scipy.stats import bootstrap, norm


from benchguard import alg_002_bca
from benchguard.alg_002_bca import (
    BcaResult,
    bca_log_median_ci,
    compute_bias_proportion,
    compute_two_sample_jackknife_acceleration,
)
from benchguard.alg_004_distfree import distribution_free_log_median_ci
from benchguard.decision import decide_from_interval


def _call_scipy_private_bca_interval(
    data: tuple[np.ndarray, np.ndarray],
    statistic,
    axis: int,
    alpha_two_sided: float,
    theta_hat_b: np.ndarray,
    batch: int | None = None,
) -> tuple[float, float, float]:
    """Runtime-inspected adapter for installed scipy.stats._resampling._bca_interval."""
    fn = scipy_resampling._bca_interval
    sig = inspect.signature(fn)
    params = list(sig.parameters.keys())
    assert (
        "data" in params
        and "statistic" in params
        and "alpha" in params
        and "theta_hat_b" in params
    )

    kwargs = {
        "data": data,
        "statistic": statistic,
        "axis": axis,
        "alpha": alpha_two_sided / 2.0,
        "theta_hat_b": theta_hat_b,
        "batch": batch,
    }
    if "xp" in params:
        kwargs["xp"] = np

    raw = fn(**kwargs)
    assert isinstance(raw, tuple) and len(raw) == 3, (
        f"Expected 3-tuple (alpha_1, alpha_2, a_hat), got {type(raw)}"
    )
    alpha_1, alpha_2, a_hat = raw
    return float(alpha_1), float(alpha_2), float(a_hat)


def _independent_math_oracle(
    log_b: np.ndarray,
    log_c: np.ndarray,
    boot_theta: np.ndarray,
    theta_hat: float,
    direction: int,
    alpha: float,
) -> tuple[float, float, float, float, float, float]:
    """Oracle B: Independent Efron BCa reference."""
    nb = len(log_b)
    nc = len(log_c)
    t_full = direction * (float(np.median(log_c)) - float(np.median(log_b)))
    jb = [
        (nb - 1)
        * (
            t_full
            - direction
            * (
                float(np.median(log_c))
                - float(np.median([log_b[k] for k in range(nb) if k != i]))
            )
        )
        for i in range(nb)
    ]
    jc = [
        (nc - 1)
        * (
            t_full
            - direction
            * (
                float(np.median([log_c[k] for k in range(nc) if k != j]))
                - float(np.median(log_b))
            )
        )
        for j in range(nc)
    ]
    mb = sum(jb) / nb
    mc = sum(jc) / nc
    ub = [(x - mb) / nb for x in jb]
    uc = [(x - mc) / nc for x in jc]
    a_ref = (sum(x**3 for x in ub) + sum(x**3 for x in uc)) / (
        6.0 * ((sum(x**2 for x in ub) + sum(x**2 for x in uc)) ** 1.5)
    )

    less = sum(1 for v in boot_theta if v < theta_hat) / len(boot_theta)
    equal = sum(1 for v in boot_theta if v == theta_hat) / len(boot_theta)
    p0_ref = less + 0.5 * equal
    z0_ref = float(norm.ppf(p0_ref))
    zl = float(norm.ppf(alpha / 2.0))
    zu = float(norm.ppf(1.0 - alpha / 2.0))
    pl_ref = float(norm.cdf(z0_ref + (z0_ref + zl) / (1.0 - a_ref * (z0_ref + zl))))
    pu_ref = float(norm.cdf(z0_ref + (z0_ref + zu) / (1.0 - a_ref * (z0_ref + zu))))
    lo_ref = float(np.quantile(boot_theta, pl_ref, method="linear"))
    hi_ref = float(np.quantile(boot_theta, pu_ref, method="linear"))
    return a_ref, z0_ref, pl_ref, pu_ref, lo_ref, hi_ref


def _assert_matches_scipy_oracles(
    ours: BcaResult,
    log_b: np.ndarray,
    log_c: np.ndarray,
    *,
    alpha: float = 0.05,
    tol: float = 1e-12,
) -> None:
    """Shared 3-layer oracle assertion comparing against private, textbook, and public SciPy BCa."""
    assert ours.diagnostics.degeneracy_reason is None
    assert ours.boot_theta is not None
    assert ours.diagnostics.acceleration is not None
    assert ours.diagnostics.z0 is not None
    assert ours.diagnostics.p_low is not None
    assert ours.diagnostics.p_high is not None
    assert ours.lower is not None and ours.upper is not None

    def stat_fn(xb, xc, axis=-1):
        return np.median(xc, axis=axis) - np.median(xb, axis=axis)

    # Oracle A: private SciPy _bca_interval on identical boot_theta
    alpha_1, alpha_2, a_hat_scipy = _call_scipy_private_bca_interval(
        (log_b, log_c),
        stat_fn,
        axis=-1,
        alpha_two_sided=alpha,
        theta_hat_b=ours.boot_theta,
        batch=None,
    )
    lo_a = float(np.quantile(ours.boot_theta, alpha_1, method="linear"))
    hi_a = float(np.quantile(ours.boot_theta, alpha_2, method="linear"))

    assert abs(ours.diagnostics.acceleration - a_hat_scipy) <= tol
    assert abs(ours.diagnostics.p_low - alpha_1) <= tol
    assert abs(ours.diagnostics.p_high - alpha_2) <= tol
    assert abs(ours.lower - lo_a) <= tol
    assert abs(ours.upper - hi_a) <= tol

    # Oracle B: independent textbook math oracle
    a_ref, z0_ref, pl_ref, pu_ref, lo_ref, hi_ref = _independent_math_oracle(
        log_b, log_c, ours.boot_theta, ours.theta_hat, 1, alpha
    )
    assert abs(ours.diagnostics.acceleration - a_ref) <= tol
    assert abs(ours.diagnostics.z0 - z0_ref) <= tol
    assert abs(ours.diagnostics.p_low - pl_ref) <= tol
    assert abs(ours.diagnostics.p_high - pu_ref) <= tol
    assert abs(ours.lower - lo_ref) <= tol
    assert abs(ours.upper - hi_ref) <= tol

    # Oracle C (REV-029): public scipy.stats.bootstrap using supplied BootstrapResult & n_resamples=0
    supplied_res = BootstrapResult(
        None,
        ours.boot_theta,
        float(np.std(ours.boot_theta, ddof=1)),
    )
    pub = bootstrap(
        (log_b, log_c),
        statistic=stat_fn,
        paired=False,
        vectorized=True,
        n_resamples=0,
        confidence_level=1.0 - alpha,
        method="BCa",
        bootstrap_result=supplied_res,
    )
    assert np.array_equal(pub.bootstrap_distribution, ours.boot_theta)
    assert abs(ours.lower - float(pub.confidence_interval.low)) <= tol
    assert abs(ours.upper - float(pub.confidence_interval.high)) <= tol


@pytest.mark.parametrize("nb,nc", [(10, 100), (100, 10), (20, 50), (50, 20), (35, 40)])
def test_rev028_rev029_unequal_sample_sizes_three_layer_oracle(nb: int, nc: int):
    rng = np.random.default_rng(1000 + nb * 13 + nc)
    b = np.exp(rng.normal(0.0, 0.03, size=nb))
    c = np.exp(rng.normal(0.08, 0.03, size=nc))

    # Shift 0.08 with sigma=0.03 lies strictly inside [-log(1.25), log(1.25)] (~0.2231) -> EQUIVALENT
    ours = bca_log_median_ci(
        b, c, resamples=999, seed=20261222, tolerance=1.25, bias_mode="midrank"
    )
    assert ours.decision.verdict == "EQUIVALENT"
    _assert_matches_scipy_oracles(ours, np.log(b), np.log(c), alpha=0.05, tol=1e-12)


def test_mutation_rejected_after_clean_oracle_verification(monkeypatch):
    rng = np.random.default_rng(77)
    b = np.exp(rng.normal(2.0, 0.03, size=35))
    c = np.exp(rng.normal(2.0, 0.03, size=40))
    log_b = np.log(b)
    log_c = np.log(c)

    # First verify unmodified fixture passes the shared oracle assertion
    clean = bca_log_median_ci(
        b, c, resamples=999, seed=20261222, tolerance=1.25, bias_mode="midrank"
    )
    _assert_matches_scipy_oracles(clean, log_b, log_c, alpha=0.05, tol=1e-12)

    # Inject corrupted acceleration and confirm shared oracle assertion rejects it
    orig_fn = compute_two_sample_jackknife_acceleration
    monkeypatch.setattr(
        alg_002_bca,
        "compute_two_sample_jackknife_acceleration",
        lambda lb, lc, d: ((orig_fn(lb, lc, d)[0] or 0.0) + 0.05, None),
    )
    mutated = bca_log_median_ci(
        b, c, resamples=999, seed=20261222, tolerance=1.25, bias_mode="midrank"
    )
    with pytest.raises(AssertionError):
        _assert_matches_scipy_oracles(mutated, log_b, log_c, alpha=0.05, tol=1e-12)


def test_natural_discrete_vs_controlled_zero_width_branch(monkeypatch):
    # 1. Constant samples -> zero_jackknife_variance
    res_const = bca_log_median_ci([5.0] * 8, [5.0] * 8, resamples=250, seed=20261222)
    assert res_const.decision.verdict == "INCONCLUSIVE"
    assert res_const.decision.reason == "degenerate:zero_jackknife_variance"
    assert res_const.diagnostics.zero_width_interval is False

    # 2. Natural discrete multimodal sample (non-zero width, valid finite interval)
    b_nat = [8.0, 10.0, 10.0, 10.2, 10.2, 12.0]
    c_nat = [8.0, 10.0, 10.0, 10.2, 10.2, 12.0]
    res_nat = bca_log_median_ci(
        b_nat, c_nat, resamples=120, seed=20261222, bias_mode="midrank"
    )
    assert res_nat.diagnostics.zero_width_interval is False
    assert (
        res_nat.lower is not None
        and res_nat.upper is not None
        and res_nat.lower < res_nat.upper
    )

    # 3. Controlled test-only monkeypatch forcing equal quantile bounds -> zero_width_bootstrap_interval
    b_cont = np.exp(np.linspace(0.0, 0.1, 10))
    c_cont = np.exp(np.linspace(0.01, 0.11, 10))
    monkeypatch.setattr(alg_002_bca.np, "quantile", lambda arr, q, method="linear": 0.0)
    res_zw = bca_log_median_ci(
        b_cont, c_cont, resamples=300, seed=20261222, bias_mode="midrank"
    )
    assert res_zw.diagnostics.zero_width_interval is True
    assert res_zw.decision.verdict == "INCONCLUSIVE"
    assert res_zw.decision.reason == "degenerate:zero_width_bootstrap_interval"


def test_singularity_branch_unconditional(monkeypatch):
    b = np.exp(np.linspace(0.0, 0.1, 10))
    c = np.exp(np.linspace(0.01, 0.11, 10))
    base_res = bca_log_median_ci(b, c, resamples=300, seed=20261222)
    assert base_res.diagnostics.z0 is not None
    singular_acc = 1.0 / (base_res.diagnostics.z0 + float(norm.ppf(0.975)))

    monkeypatch.setattr(
        alg_002_bca,
        "compute_two_sample_jackknife_acceleration",
        lambda lb, lc, d: (singular_acc, None),
    )
    res_sing = bca_log_median_ci(b, c, resamples=300, seed=20261222)
    assert res_sing.decision.verdict == "INCONCLUSIVE"
    assert res_sing.decision.reason == "degenerate:bca_denominator_singular"


def test_input_validation_overflow_and_policy_guards():
    assert (
        bca_log_median_ci([1.0, 0.0, 1.0, 1.0, 1.0], [1.0] * 5).decision.verdict
        == "INVALID"
    )
    assert (
        distribution_free_log_median_ci(
            [1.0, float("nan"), 1.0, 1.0, 1.0], [1.0] * 5
        ).decision.verdict
        == "INVALID"
    )
    assert (
        bca_log_median_ci([True, 1.0, 1.0, 1.0, 1.0], [1.0] * 5).decision.verdict
        == "INVALID"
    )
    assert (
        distribution_free_log_median_ci(["1.0"] * 5, [1.0] * 5).decision.verdict
        == "INVALID"
    )
    assert (
        bca_log_median_ci(
            np.array([1.0 + 1j, 1.0, 1.0, 1.0, 1.0]), [1.0] * 5
        ).decision.verdict
        == "INVALID"
    )
    assert bca_log_median_ci([10**400] * 6, [1.0] * 6).decision.verdict == "INVALID"

    b_huge = [1e308, 1.01e308, 1.02e308, 1.03e308, 1.04e308, 1.05e308]
    c_huge = [1.005e308, 1.015e308, 1.025e308, 1.035e308, 1.045e308, 1.055e308]
    assert (
        bca_log_median_ci(
            b_huge, c_huge, resamples=400, seed=20261222, tolerance=1.2
        ).decision.verdict
        != "INVALID"
    )

    b = [1.0] * 6
    c = [1.0] * 6
    assert bca_log_median_ci(b, c, direction=True).decision.verdict == "INVALID"  # type: ignore[arg-type]
    assert bca_log_median_ci(b, c, resamples=999.5).decision.verdict == "INVALID"  # type: ignore[arg-type]
    assert bca_log_median_ci(b, c, tolerance="1.05").decision.verdict == "INVALID"  # type: ignore[arg-type]
    assert bca_log_median_ci(b, c, min_samples=1).decision.verdict == "INVALID"
    assert bca_log_median_ci(b, c, seed=True).decision.verdict == "INVALID"  # type: ignore[arg-type]
    assert bca_log_median_ci(b, c, seed=-1).decision.verdict == "INVALID"
    assert (
        decide_from_interval(1.0, 0.5, n_baseline=6, n_candidate=6).verdict == "INVALID"
    )
    assert (
        decide_from_interval(math.nan, 0.1, n_baseline=6, n_candidate=6).verdict
        == "INVALID"
    )
    assert (
        decide_from_interval(0.0, 0.0, n_baseline=-1, n_candidate=6).verdict
        == "INVALID"
    )
    assert (
        decide_from_interval(-(10**400), 1.0, n_baseline=6, n_candidate=6).verdict
        == "INVALID"
    )


def test_ties_determinism_and_bias_modes():
    b = np.round(np.linspace(10.0, 10.05, 12), 1)
    c = np.round(np.linspace(10.0, 10.05, 12), 1)
    r1 = bca_log_median_ci(b, c, resamples=500, seed=20261222, bias_mode="midrank")
    r2 = bca_log_median_ci(b, c, resamples=500, seed=20261222, bias_mode="midrank")
    assert r1.diagnostics.ties_present is True
    assert r1.diagnostics.boot_ties_present is True
    assert r1.decision == r2.decision

    r_strict = bca_log_median_ci(
        b, c, resamples=500, seed=20261222, bias_mode="strict_lt"
    )
    assert r_strict.bias_mode == "strict_lt"
    assert math.isclose(
        compute_bias_proportion(r1.boot_theta, r1.theta_hat, "midrank"),
        r1.diagnostics.p0,
        abs_tol=1e-15,
    )


def test_alg004_full_suite():
    res_small = distribution_free_log_median_ci(
        [1.0, 1.1, 0.9], [1.0, 1.1, 0.9], min_samples=5
    )
    assert res_small.decision.verdict == "INCONCLUSIVE"
    assert res_small.decision.reason == "insufficient_samples"

    res_unach = distribution_free_log_median_ci(
        [1.0, 1.1, 0.9, 1.05, 0.95], [1.0] * 5, alpha=0.05
    )
    assert res_unach.achievable is False
    assert res_unach.decision.verdict == "INCONCLUSIVE"
    assert (
        res_unach.decision.reason == "degenerate:exact_binomial_coverage_unachievable"
    )

    b = [100.0 + i * 0.1 for i in range(30)]
    c_slower = [125.0 + i * 0.1 for i in range(30)]
    res_reg = distribution_free_log_median_ci(
        b, c_slower, direction=1, alpha=0.05, tolerance=1.05
    )
    assert res_reg.achievable is True
    assert res_reg.joint_coverage_lower_bound >= 0.95
    assert res_reg.decision.verdict == "REGRESSION"

    res_imp = distribution_free_log_median_ci(
        b, c_slower, direction=-1, alpha=0.05, tolerance=1.05
    )
    assert res_imp.decision.verdict == "IMPROVEMENT"
    assert math.isclose(res_reg.theta_hat, -res_imp.theta_hat, rel_tol=1e-12)

    res_eq = distribution_free_log_median_ci(
        b, [100.0 + i * 0.1 for i in range(30)], alpha=0.05, tolerance=1.20
    )
    assert res_eq.decision.verdict == "EQUIVALENT"

    res_ties = distribution_free_log_median_ci(
        [10.0] * 15 + [10.01] * 15, [10.0] * 30, tolerance=1.20
    )
    assert res_ties.ties_present is True
    assert res_ties.achievable is True
