"""Turn-only deployment, public-only queries and exact committed likelihoods."""
import numpy as np
import pytest
import torch

from hulhe_escher.advanced_search import AdvancedSearchPolicy
from hulhe_escher.belief_value_core import ValueLearner
from hulhe_escher.belief_value_policy import BeliefValueSearchPolicy, BeliefValueSearchConfig
from hulhe_escher.rebel_public import PublicBeliefState, HAND_INDEX
from hulhe_escher.search_beliefs import SearchBudgetExpired, public_context
from hulhe_escher.search_game import SearchGame


class Uniform:
    def action_probabilities(self, state):
        return {a: 1/len(state.legal_actions()) for a in state.legal_actions()}


def state(street=2, holes=(48, 49, 0, 1)):
    game = SearchGame()
    result = game.new_initial_state()
    for card in holes:
        result.apply_action(card)
    cards = iter((12, 17, 22, 27, 32))
    while result.is_chance_node() or result.decision_view().street < street:
        result.apply_action(next(cards) if result.is_chance_node() else 1)
    return result


@pytest.fixture(autouse=True)
def one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def make_policy(native, **settings):
    model = ValueLearner(width=8, depth=1, kind='turn_boundary', seed=31).freeze()
    config = BeliefValueSearchConfig(turn_iterations=4, turn_min_iterations=2, max_decision_seconds=30., **settings)
    return BeliefValueSearchPolicy(native.get_game(), Uniform(), model, config)


def test_turn_strategy_all_hands_commit_equals_played_policy_and_ignores_opponent_holes():
    first, second = state(), state(holes=(44, 45, 0, 1))
    assert first.decision_view() == second.decision_view()
    class ObservationOnly:
        def decision_view(self):
            return first.decision_view()
        def __getattr__(self, name):
            raise AssertionError('Access to hidden native state: ' + name)
    policy = make_policy(first)
    actual = policy.action_probabilities(ObservationOnly())
    other = make_policy(second).action_probabilities(second)
    assert actual == other
    assert policy.diagnostics()['turn_value_searches'] == 1
    committed = policy.beliefs.committed_policies[public_context(first.decision_view())]
    assert len(committed) == 1128
    for hand, row in committed.items():
        assert dict(row) == policy.last_rows[HAND_INDEX[hand]]
    own = HAND_INDEX[tuple(sorted(first.decision_view().hole_cards))]
    for action, probability in actual.items():
        assert policy.beliefs.likelihood(first.decision_view(), action)[own] == probability


def test_early_streets_do_not_query_boundary_or_reconstruct_ranges(monkeypatch):
    for street in (0, 1):
        native = state(street)
        policy = make_policy(native)
        def forbidden(*args, **kwargs):
            pytest.fail('Early street must retain blueprint behavior')
        monkeypatch.setattr(policy.boundary_model, 'many_values', forbidden)
        monkeypatch.setattr(policy.beliefs, 'at', forbidden)
        assert policy.action_probabilities(native) == Uniform().action_probabilities(native)


def test_river_delegates_to_identical_existing_advanced_solver(monkeypatch):
    native = state(3)
    policy = make_policy(native)
    calls = []
    def inherited(self, view, public, reach, blueprint, deadline):
        calls.append(view.street)
        return blueprint, False
    monkeypatch.setattr(AdvancedSearchPolicy, '_late', inherited)
    assert policy.action_probabilities(native) == Uniform().action_probabilities(native)
    assert calls == [3]


def test_budget_fallback_commits_all_hand_blueprint(monkeypatch):
    from hulhe_escher import belief_value_policy as module
    native = state()
    policy = make_policy(native)
    def expired(*args, **kwargs):
        raise SearchBudgetExpired()
    monkeypatch.setattr(module, 'solve_turn', expired)
    actual = policy.action_probabilities(native)
    assert actual == Uniform().action_probabilities(native)
    assert policy.diagnostics()['turn_value_fallback_incomplete'] == 1
    assert len(policy.last_rows) == 1128


def test_public_query_uses_supplied_factors_and_matches_native_query():
    native = state()
    policy, public_policy = make_policy(native), make_policy(native)
    actual = policy.action_probabilities(native)
    # Uniform own/opponent historical policies yield uniform factors. Opponent
    # likelihood flooring leaves a uniform strategy unchanged.
    pbs = PublicBeliefState.from_state(native)
    table = public_policy.public_strategy(pbs)
    own = HAND_INDEX[tuple(sorted(native.decision_view().hole_cards))]
    np.testing.assert_allclose(table[own, list(actual)], list(actual.values()), atol=1e-12)
    np.testing.assert_allclose(table[pbs.valid_hands].sum(1), 1)
    assert not table[~pbs.valid_hands].any()
    assert public_policy.oracle.deadline is None
