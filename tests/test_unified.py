import numpy as np
import pytest
from benchguard.unified import compare


@pytest.mark.parametrize("aid", ["ALG-001", "ALG-002", "ALG-003", "ALG-004"])
def test_adapter(aid):
    b = np.exp(np.linspace(-0.02, 0.02, 30))
    c = b * 1.2
    r = compare(aid, b, c, resamples=999)
    assert r.algorithm_id == aid and r.n_baseline == r.n_candidate == 30
    assert r.decision.verdict == "REGRESSION"
    assert r.theta_hat == pytest.approx(np.log(1.2))
    s = compare(aid, b, c, direction=-1, resamples=999)
    assert s.decision.verdict == "IMPROVEMENT"
    assert compare(aid, b[:3], c, resamples=999).decision.verdict == "INCONCLUSIVE"
    assert (
        compare(aid, np.ones(5, dtype="timedelta64[D]"), c).decision.verdict
        == "INVALID"
    )


def test_distfree_constant():
    r = compare("ALG-004", [100] * 30, [120] * 30)
    assert r.lower == r.upper and r.decision.verdict == "REGRESSION"
