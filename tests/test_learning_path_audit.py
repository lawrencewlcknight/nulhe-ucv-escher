"""Exact pipeline checks, including an explicit unresolved averaging defect."""
from copy import deepcopy

import numpy as np
import pytest

from tools.audit_learning_path import policy_average_probe, residual_sampling_probe


def test_fixed_proposal_recovers_temporally_weighted_policy():
    result = policy_average_probe(adaptive=False)
    np.testing.assert_allclose(result["grouped_target"], [.26, .74], atol=2e-8, rtol=0)


@pytest.mark.xfail(strict=True, reason=(
    "Adaptive traverser reach is omitted from policy-replay weighting; "
    "the production pipeline returns [.5,.5] instead of [.26,.74]."))
def test_adaptive_proposal_recovers_temporally_weighted_policy():
    result = policy_average_probe()
    np.testing.assert_allclose(result["grouped_target"], [.26, .74], atol=2e-8, rtol=0)


@pytest.mark.parametrize("adaptive", [False, True])
def test_recursive_control_variate_returns_remain_unbiased(adaptive):
    result = policy_average_probe(adaptive=adaptive)
    for row in result["iterations"]:
        assert row["estimated_root_value"] == pytest.approx(row["exact_root_value"], abs=1e-14)


def test_second_moment_reduces_variance_in_exact_nonzero_mean_example():
    result = residual_sampling_probe()
    current = result["current_variance_only"]
    candidate = result["residual_second_moment"]
    np.testing.assert_allclose(candidate["expected_advantages"], current["expected_advantages"], atol=1e-14)
    assert current["total_advantage_variance"] == pytest.approx(25.3933333333333)
    assert candidate["total_advantage_variance"] == pytest.approx(9.80814596069613)


def test_exact_probes_preserve_numpy_global_rng():
    before = deepcopy(np.random.get_state())
    policy_average_probe()
    residual_sampling_probe()
    after = np.random.get_state()
    assert before[0] == after[0] and before[2:] == after[2:]
    np.testing.assert_array_equal(before[1], after[1])
