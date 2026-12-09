from dataclasses import replace
import time
import numpy as np
import pytest
from hulhe_escher.advanced_search import AdvancedSearchConfig, AdvancedSearchPolicy, CommittedBeliefs
from hulhe_escher.search_game import SearchGame as load_hunl_game
from hulhe_escher.search_beliefs import BlueprintOracle, HANDS, HAND_ARRAY, HAND_INDEX, public_context, SearchBudgetExpired

class Uniform:
    def action_probabilities(self, state):
        legal = state.legal_actions()
        return {a: 1 / len(legal) for a in legal}

def position(street=0, holes=((48, 49), (0, 1))):
    game = load_hunl_game()
    state = game.new_initial_state()
    for card in (*holes[0], *holes[1]):
        state.apply_action(card)
    board = iter((12, 17, 22, 27, 32))
    while state.is_chance_node() or state.decision_view().street < street:
        state.apply_action(next(board) if state.is_chance_node() else 1)
    return state

def test_committed_all_hand_model_matches_play_exactly_and_never_rewrites_past():
    state = position()
    view = state.decision_view()
    beliefs = CommittedBeliefs(state.get_game(), BlueprintOracle(Uniform(), 5000), .1)
    rows = {i: {a: (.9 if a == 1 else .1 / (sum(view.legal_mask)-1))
                for a, legal in enumerate(view.legal_mask) if legal} for i in range(len(HANDS))}
    actual = rows[HAND_INDEX[tuple(sorted(view.hole_cards))]]
    beliefs.commit_rows(view, rows, actual)
    # Own action has no added likelihood floor, even with an exaggerated .1
    # opponent floor. Mutating caller dictionaries cannot change the snapshot.
    rows[0][1] = .01
    likelihood = beliefs.likelihood(view, 1)
    np.testing.assert_allclose(likelihood, .9)
    state.apply_action(1)
    beliefs.observe(state.decision_view())
    with pytest.raises(ValueError, match='rewrite'):
        beliefs.commit_rows(view, None, actual)
    with pytest.raises(RuntimeError, match='speculative'):
        beliefs.remember(object())
    assert not beliefs.speculative_policies

def test_budget_fallback_commits_the_blueprint_for_all_hands(monkeypatch):
    state = position(3)
    policy = AdvancedSearchPolicy(state.get_game(), Uniform())
    def expired(*args): raise SearchBudgetExpired()
    monkeypatch.setattr(policy.beliefs, 'at', expired)
    result = policy.action_probabilities(state)
    assert result == Uniform().action_probabilities(state._native)
    assert policy.oracle.deadline is None
    assert policy.diagnostics()['fallback_decisions'] == 1
    valid = ~np.isin(HAND_ARRAY, state._cards[4:]).any(axis=1)
    np.testing.assert_allclose(policy.beliefs.likelihood(state.decision_view(), 1)[valid], result[1])

def test_river_policy_only_reads_actor_view_and_commits_counterfactual_rows():
    state = position(3)
    class ObservationOnly:
        def decision_view(self): return state.decision_view()
        def __getattr__(self, name): raise AssertionError('Private state access: ' + name)
    cfg = AdvancedSearchConfig(late_iterations=80, late_min_iterations=32,
                               max_decision_seconds=30.)
    agent = AdvancedSearchPolicy(state.get_game(), Uniform(), cfg)
    result = agent.action_probabilities(ObservationOnly())
    assert sum(result.values()) == pytest.approx(1.)
    assert agent.diagnostics()['searched_decisions'] == 1
    assert agent.diagnostics()['late_all_hand_root_updates'] == 80 * 1081
    snapshot = agent.beliefs.committed_policies[public_context(state.decision_view())]
    assert len(snapshot) == 1081
    for index in (HAND_INDEX[(0, 1)], HAND_INDEX[(48, 49)]):
        assert dict(snapshot[HANDS[index]]) == agent.last_rows[index]
    for action, probability in result.items():
        native = state.decision_view().native_actions[action]
        actual = HAND_INDEX[tuple(sorted(state.decision_view().hole_cards))]
        assert agent.beliefs.likelihood(state.decision_view(), native)[actual] == probability

def test_same_actor_observation_independent_of_live_opponent_hole_cards():
    a, b = position(3), position(3, holes=((44, 45), (0, 1)))
    assert a.decision_view() == b.decision_view()  # Postflop actor is seat 1.
    cfg = AdvancedSearchConfig(late_iterations=70, late_min_iterations=32,
                               max_decision_seconds=30.)
    first = AdvancedSearchPolicy(a.get_game(), Uniform(), cfg).action_probabilities(a)
    second = AdvancedSearchPolicy(b.get_game(), Uniform(), cfg).action_probabilities(b)
    assert first == second

def test_structural_limit_falls_back_without_any_terminal_estimate():
    state = position(3)
    agent = AdvancedSearchPolicy(state.get_game(), Uniform(), AdvancedSearchConfig(late_max_nodes=1))
    assert agent.action_probabilities(state) == Uniform().action_probabilities(state._native)
    assert agent.diagnostics()['late_stop_structural_limit'] == 1

def test_default_early_streets_play_blueprint_without_search_preprocessing(monkeypatch):
    state = position()
    agent = AdvancedSearchPolicy(state.get_game(), Uniform())
    def must_not_run(*args):
        raise AssertionError('Blueprint-only street unnecessarily rebuilt full ranges')
    monkeypatch.setattr(agent.beliefs, 'at', must_not_run)
    result = agent.action_probabilities(state)
    assert result == Uniform().action_probabilities(state._native)
    assert agent.diagnostics()['blueprint_street_decisions'] == 1
    assert agent.diagnostics().get('searched_decisions', 0) == 0
    assert agent.diagnostics().get('fallback_decisions', 0) == 0
    np.testing.assert_allclose(agent.beliefs.likelihood(state.decision_view(), 1), result[1])

@pytest.mark.parametrize('certificate,reason', [
    (None, 'river_rejected_certificate_timeout'),
    ({'search_nash_conv_bb': 1., 'blueprint_nash_conv_bb': .1}, 'river_rejected_nash_conv'),
])
def test_river_maturity_gate_commits_blueprint_on_rejection(monkeypatch, certificate, reason):
    from hulhe_escher.range_search import RangeSearch
    monkeypatch.setattr(RangeSearch, 'river_certificate', lambda *args, **kwargs: certificate)
    state = position(3)
    agent = AdvancedSearchPolicy(state.get_game(), Uniform(), AdvancedSearchConfig(
        late_iterations=65, max_decision_seconds=30.))
    result = agent.action_probabilities(state)
    assert result == Uniform().action_probabilities(state._native)
    assert agent.diagnostics()[reason] == 1
    assert agent.diagnostics()['fallback_decisions'] == 1
    np.testing.assert_allclose(agent.beliefs.likelihood(state.decision_view(), 1)[HAND_INDEX[(0, 1)]], result[1])

def test_turn_gate_requires_board_coverage_even_with_many_iterations(monkeypatch):
    from hulhe_escher import range_search
    class InadequateCoverage:
        def __init__(self, *args, **kwargs): pass
        def advance(self, *args, **kwargs):
            return {'iterations': 2000, 'stopped_reason': 'deadline',
                    'turn_distinct_boards': 47, 'turn_board_counts': {i: 40 for i in range(47)}}
        def root_policy(self): raise AssertionError('Rejected solver must not deploy')
    monkeypatch.setattr(range_search, 'RangeSearch', InadequateCoverage)
    state = position(2)
    agent = AdvancedSearchPolicy(state.get_game(), Uniform())
    result = agent.action_probabilities(state)
    assert result == Uniform().action_probabilities(state._native)
    assert agent.diagnostics()['late_rejected_board_coverage'] == 1

def test_solver_numerical_failure_is_explicit_fallback(monkeypatch):
    from hulhe_escher import range_search
    class NonfiniteSolver:
        def __init__(self, *args, **kwargs): pass
        def advance(self, *args, **kwargs):
            return {'iterations': 2000, 'stopped_reason': 'nonfinite_update'}
        def root_policy(self): raise AssertionError('Numerically failed solver must not deploy')
    monkeypatch.setattr(range_search, 'RangeSearch', NonfiniteSolver)
    state = position(2)
    agent = AdvancedSearchPolicy(state.get_game(), Uniform())
    assert agent.action_probabilities(state) == Uniform().action_probabilities(state._native)
    assert agent.diagnostics()['late_rejected_nonfinite'] == 1
