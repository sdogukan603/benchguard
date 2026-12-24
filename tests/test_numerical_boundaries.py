import math

import numpy as np
import pytest

from benchguard.alg_002_bca import (
    bca_log_median_ci,
    compute_two_sample_jackknife_acceleration,
)
from benchguard.alg_002_exact import exact_bca_log_median_ci


def test_acceleration_denominator_underflow():
    s = 1e-110
    assert s * s / 8 > 0
    assert compute_two_sample_jackknife_acceleration(
        np.array([0.0, s]), np.zeros(2), 1
    ) == (None, "zero_acceleration_denominator")


@pytest.mark.parametrize("algorithm", [bca_log_median_ci, exact_bca_log_median_ci])
@pytest.mark.parametrize(
    "baseline,alpha,reason",
    [
        ([1, 2, 4, 8, 16], 0.95, "zero_width_bootstrap_interval"),
        ([1, 2, 4, 8, 16], 1e-20, "bca_denominator_singular"),
        ([1, 1, 1, 2, 2], 1e-100, "bca_quantile_out_of_support"),
    ],
)
def test_numerical_degeneracy(algorithm, baseline, alpha, reason):
    result = algorithm(baseline, [1] * 5, alpha=alpha, seed=20261222, resamples=999)
    diag = result.diagnostics
    assert diag.degeneracy_reason == reason
    assert result.decision.verdict == "INCONCLUSIVE"
    assert result.decision.reason == "degenerate:" + reason
    assert result.decision.lower is None and result.decision.upper is None
    if reason == "zero_width_bootstrap_interval":
        assert diag.zero_width_interval
        assert result.lower == result.upper
        assert result.lower is not None and math.isfinite(result.lower)
        assert 0 < diag.p_low < diag.p_high < 1
    else:
        assert result.lower is None and result.upper is None
        assert not diag.zero_width_interval
        assert 1.0 - alpha / 2.0 == 1.0
