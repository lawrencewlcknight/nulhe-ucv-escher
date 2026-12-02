"""Small exact checks of the production traversal and policy-replay pipeline.

Run with ``PYTHONPATH=. python tools/audit_learning_path.py``. No networks,
self-play training, checkpoints, cloud access, or production settings are changed.
The two-stage game isolates temporal policy averaging from neural approximation.
"""
from collections import deque
from dataclasses import dataclass
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from unbiased_escher.efficient_replay import CompactReservoirBuffer
from unbiased_escher.estimator import (
    control_variate_advantage,
    residual_adaptive_sampling_policy,
)
from unbiased_escher.replay_grouping import grouped_policy_data
from unbiased_escher.solver import UnbiasedControlVariateEscher


@dataclass(frozen=True)
class TwoStageState:
    """Player 0 enters player 1's information set or ends the game."""
    path: tuple = ()

    def is_terminal(self):
        return self.path == (1,) or len(self.path) == 2

    def current_player(self):
        return -4 if self.is_terminal() else len(self.path)

    def legal_actions(self):
        return [] if self.is_terminal() else [0, 1]

    def legal_actions_mask(self):
        return [0, 0] if self.is_terminal() else [1, 1]

    def num_distinct_actions(self):
        return 2

    def child(self, action):
        return TwoStageState(self.path + (action,))

    def returns(self):
        payoff = (1 if self.path[-1] == 0 else -1) if len(self.path) == 2 else 0
        return [payoff, -payoff]


class FrozenCalibration:
    def __init__(self, variances):
        self.variances = np.asarray(variances, dtype=float)

    def predict_all(self, *_):
        return np.zeros(2), self.variances, np.zeros((2, 1))

    def add(self, *_):
        pass


def policy_average_probe(*, adaptive=True):
    """Enumerate exact rational path frequencies, using real dfs and grouping.

    Each iteration has 100 trajectories. Root proposal probabilities are
    (.8,.2) then (.2,.8), or (.5,.5) for the fixed-proposal control. Player 1
    uses (.9,.1) then (.1,.9), with no preceding actions of its own: its own
    reach is therefore one. With gamma=2, its intended average is (.26,.74).
    """
    solver = object.__new__(UnbiasedControlVariateEscher)
    solver.nodes_touched = 0
    solver.action_size = 2
    solver.max_utility = 1.0
    solver.fixed_control_variate_beta = 1.0
    solver.sampling_uniform_floor_mass = .2
    solver.calibration_minimum_variance = 1e-5
    solver._minimum_sample_probability = 1.0
    solver.skip_chance_state = lambda state: state
    solver.get_infostate_tensor = lambda state, player=None: np.array([len(state.path)], dtype=np.float32)
    solver.get_history_tensor = lambda state: np.array([len(state.path)], dtype=np.float32)
    solver._record_estimate_diagnostics = lambda **kwargs: None
    solver.q_value_trainer = SimpleNamespace(
        get_baseline_and_disagreement=lambda *_: (np.zeros(2), np.zeros(2)),
        add_data=lambda *_: None,
    )
    replay = CompactReservoirBuffer(200, 1, 2)
    solver.ave_policy_trainer = SimpleNamespace(add_data=replay.add)
    policies = (np.array([.9, .1]), np.array([.1, .9]))
    observed = []
    for iteration, policy in enumerate(policies, 1):
        solver.num_iteration = iteration
        variances = ([49., 1.] if iteration == 1 else [1., 49.]) if adaptive else [1., 1.]
        solver.calibration_trainer = FrozenCalibration(variances)
        proposal = residual_adaptive_sampling_policy(variances, [1, 1], uniform_floor_mass=.2)
        solver.regret_trainers = [
            SimpleNamespace(get_policy=lambda *_: np.array([.5, .5]), add_data=lambda *_: None),
            SimpleNamespace(get_policy=lambda *_, policy=policy: policy, add_data=lambda *_: None),
        ]
        enter_count = round(100 * proposal[0])
        first_action_count = round(enter_count * policy[0])
        paths = ([(0, 0)] * first_action_count
                 + [(0, 1)] * (enter_count - first_action_count)
                 + [(1,)] * (100 - enter_count))
        calls = deque((action, proposal if depth == 0 else policy)
                      for path in paths for depth, action in enumerate(path))

        def exact_draw(actions, *, p):
            action, expected = calls.popleft()
            np.testing.assert_allclose(p, expected, rtol=0, atol=1e-14)
            assert action in actions and p[action] > 0
            return action

        with patch("unbiased_escher.solver.np.random.choice", side_effect=exact_draw):
            returns = [solver.dfs(TwoStageState(), traverser=0) for _ in paths]
        assert not calls
        # Changing the proposal does NOT bias the continuation-value estimator.
        expected_value = .5 * (policy[0] - policy[1])
        np.testing.assert_allclose(np.mean(returns), expected_value, rtol=0, atol=1e-14)
        observed.append({"iteration": iteration, "proposal_enter": float(proposal[0]),
                         "policy_rows": enter_count, "policy": policy.tolist(),
                         "estimated_root_value": float(np.mean(returns)),
                         "exact_root_value": float(expected_value)})
    data, stats = grouped_policy_data(replay, iteration=2, gamma=2, device="cpu")
    assert stats["unique_groups"] == 1
    actual = data[1][0].numpy().astype(float)
    intended = (policies[0] + 4 * policies[1]) / 5
    return {"iterations": observed, "grouped_target": actual.tolist(),
            "intended_own_reach_weighted_average": intended.tolist(),
            "max_absolute_error": float(np.max(np.abs(actual - intended)))}


def residual_sampling_probe():
    """Exact one-node variance, not a poker-strength or runtime prediction."""
    means = np.array([0., 1., 4.])
    conditional_variances = np.full(3, .01)
    policy = np.full(3, 1 / 3)
    expected_advantages = means - means.mean()
    result = {}
    for name, scores in (("current_variance_only", conditional_variances),
                         ("residual_second_moment", conditional_variances + means**2)):
        proposal = residual_adaptive_sampling_policy(scores, np.ones(3), uniform_floor_mass=.2)
        mean = np.zeros(3)
        second = np.zeros(3)
        for action in range(3):
            for sign in (-1, 1):
                estimate = control_variate_advantage(
                    np.zeros(3), beta=np.ones(3), sampled_action=action,
                    sample_probability=proposal[action],
                    sampled_return=means[action] + sign * .1,
                    policy=policy, legal_actions_mask=np.ones(3))
                mass = proposal[action] / 2
                mean += mass * estimate.advantages
                second += mass * estimate.advantages**2
        np.testing.assert_allclose(mean, expected_advantages, rtol=0, atol=1e-12)
        result[name] = {"proposal": proposal.tolist(), "expected_advantages": mean.tolist(),
                        "total_advantage_variance": float(np.sum(second - mean**2))}
    return result


def run_audit():
    return {"scope": "exact small-game checks; no claim about production bb/100 impact",
            "policy_average_adaptive": policy_average_probe(),
            "policy_average_fixed_control": policy_average_probe(adaptive=False),
            "residual_sampling": residual_sampling_probe()}


if __name__ == "__main__":
    print(json.dumps(run_audit(), indent=2))
