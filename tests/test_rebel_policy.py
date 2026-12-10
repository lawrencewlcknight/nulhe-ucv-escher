"""Playable policy uses public ranges, its own likelihoods, and no hidden deal."""
from types import SimpleNamespace

import numpy as np
import pytest

from hulhe_escher.evaluate import AlwaysCallPolicy, play_hand
from hulhe_escher.game import load_hulhe_game
from hulhe_escher.rebel_policy import BaselinePrior, ReBeLPolicy
from hulhe_escher.rebel_public import HAND_ARRAY, HAND_INDEX, PublicBeliefState
from hulhe_escher.search_game import decision_view
from hulhe_escher.strategic_audit.library import build_state, replace_cards


def prior(pbs):
    result = np.zeros((1326, 3))
    result[:, list(pbs.legal)] = 1/len(pbs.legal)
    result[~pbs.valid_hands] = 0.
    return result


class RangeModel:
    def __init__(self):
        self.calls = []

    def policy(self, pbs, baseline):
        self.calls.append(pbs)
        # Different holdings choose differently, and public beliefs affect the
        # returned policy. No actual hand occurs in this full-hand construction.
        weights = np.stack((1.+HAND_ARRAY[:, 0] % 5, 2.+HAND_ARRAY[:, 1] % 7,
                            3.+HAND_ARRAY.sum(1) % 11), axis=1)
        weights[:, 2] *= 1+500*pbs.reach[0, HAND_INDEX[(10, 11)]]
        weights[:, [a for a in range(3) if a not in pbs.legal]] = 0.
        weights /= weights.sum(1, keepdims=True)
        weights[~pbs.valid_hands] = 0.
        return weights


def state_at(actions, *, hero=0, hole=(10, 11), board=()):
    return build_state(dict(hero=hero, hole=list(hole), board=list(board), actions=actions))[0]


def test_same_public_state_and_own_hand_ignore_actual_opponent_cards():
    state = state_at([[],], hero=0)
    other = replace_cards(state, opponent=(40, 41))
    first_model, second_model = RangeModel(), RangeModel()
    first = ReBeLPolicy(first_model, prior).action_probabilities(state)
    second = ReBeLPolicy(second_model, prior).action_probabilities(other)
    assert first == second
    assert len(first_model.calls) == len(second_model.calls) == 1
    np.testing.assert_array_equal(first_model.calls[0].reach, second_model.calls[0].reach)
    assert first_model.calls[0].public_history == second_model.calls[0].public_history


def test_actual_game_read_boundary_allows_only_acting_information():
    state = state_at([[2]], hero=1, hole=(10, 11))

    class PrivateEvent:
        player = -1

        @property
        def action(self):
            pytest.fail('Actual private deal identities must not be read')

    class OwnObservationOnly:
        def current_player(self):
            return state.current_player()

        def information_state_tensor(self, player):
            assert player == state.current_player()
            return state.information_state_tensor(player)

        def full_history(self):
            return [PrivateEvent() for _ in range(4)] + list(state.full_history())[4:]

        def legal_actions_mask(self):
            return state.legal_actions_mask()

    policy = ReBeLPolicy(RangeModel(), prior)
    result = policy.action_probabilities(OwnObservationOnly())
    assert set(result) == set(state.legal_actions())
    assert sum(result.values()) == pytest.approx(1.)
    assert not policy.last_diagnostics['online_search']


def test_later_belief_uses_exact_previously_played_full_hand_table():
    model = RangeModel()
    policy = ReBeLPolicy(model, prior)
    state = state_at([[]], hero=0)
    first = policy.action_probabilities(state)
    root_pbs, root_table = next(iter(policy.cache.values()))
    own = HAND_INDEX[(10, 11)]
    assert first[2] == root_table[own, 2]
    state.apply_action(2)
    policy.action_probabilities(state)
    view = decision_view(state)
    later = policy.belief_from_public(view.public_history, view.board_cards)
    expected = root_pbs.reach.copy()
    expected[0] *= root_table[:, 2]
    expected /= expected.sum(1, keepdims=True)
    np.testing.assert_allclose(later.reach, expected, atol=1e-15)
    # Computing beliefs never conditions the range on the actually held cards.
    assert np.count_nonzero(later.reach[0]) == 1326
    assert len(model.calls) == 2


def test_earlier_street_policy_never_sees_future_board():
    state = state_at([[1, 1], [1]], hero=0, board=(4, 20, 36))
    model = RangeModel()
    policy = ReBeLPolicy(model, prior)
    policy.action_probabilities(state)
    assert [pbs.board for pbs in model.calls[:2]] == [(), ()]
    assert all(pbs.board == (4, 20, 36) for pbs in model.calls[2:])
    for pbs in model.calls:
        if not pbs.board:
            assert np.count_nonzero(pbs.reach[0]) == 1326
        else:
            assert np.all(pbs.reach[:, np.isin(HAND_ARRAY, pbs.board).any(1)] == 0.)


def test_action_rows_are_hand_specific_but_public_table_is_shared():
    state = state_at([[]], hero=0, hole=(10, 11))
    other = state_at([[]], hero=0, hole=(28, 31))
    model = RangeModel()
    policy = ReBeLPolicy(model, prior)
    first = policy.action_probabilities(state)
    second = policy.action_probabilities(other)
    assert first != second and len(model.calls) == 1
    with pytest.raises(ValueError, match='acting player'):
        policy.action_probabilities(state, 1)


def test_baseline_prior_constructs_every_board_compatible_hand():
    state = state_at([[1, 1], [1]], hero=0, board=(4, 20, 36))
    pbs = PublicBeliefState.from_state(state)
    baseline = BaselinePrior(AlwaysCallPolicy(), capacity=2)
    table = baseline(pbs)
    assert table.shape == (1326, 3) and not table.flags.writeable
    assert np.all(table[pbs.valid_hands, 1] == 1.)
    assert np.all(table[~pbs.valid_hands] == 0.)
    assert baseline(pbs) is table


def test_evaluator_contract_runs_a_complete_native_hand_without_search():
    policy = ReBeLPolicy(RangeModel(), prior)
    record = play_hand(load_hulhe_game(), [policy, policy], list(range(9)), seed=13, pair=0, leg=0)
    assert sum(record['returns_chips']) == 0.
    assert record['actions']
    assert all(row['opponent_lookup']['online_search'] is False for row in record['actions'])


def test_bad_policy_or_zero_likelihood_fails_explicitly():
    state = state_at([[]], hero=0)
    bad = SimpleNamespace(policy=lambda pbs, prior: np.full((1326, 3), np.nan))
    with pytest.raises(ValueError, match='Invalid'):
        ReBeLPolicy(bad, prior).action_probabilities(state)
    call_only = SimpleNamespace(policy=lambda pbs, prior: np.tile([0., 1., 0.], (1326, 1)))
    policy = ReBeLPolicy(call_only, prior)
    state.apply_action(2)
    with pytest.raises(ValueError, match='zero learned-policy likelihood'):
        policy.action_probabilities(state)
