"""Native-payoff and independently enumerated deal oracles for supervision."""
from collections import defaultdict

import numpy as np
import pytest

from hulhe_escher.public_supervision_core import evaluate_public_subtree
from hulhe_escher.rebel_public import PublicBeliefState, board_mask
from hulhe_escher.search_beliefs import HANDS, HAND_INDEX, rebuild_public
from hulhe_escher.search_game import SearchGame


H = len(HANDS)
BOARD = (12, 17, 22, 27, 32)
SMALL = ((0, 1), (0, 8), (8, 9), (36, 37), (44, 45), (48, 49))
IDS = np.asarray([HAND_INDEX[h] for h in SMALL])


def state_at(board_size=5):
    game = SearchGame()
    state = game.new_initial_state()
    for card in (48, 49, 0, 1):
        state.apply_action(card)
    board_cursor = 0
    while len(state._cards) < board_size + 4:
        if state.is_chance_node():
            state.apply_action(BOARD[board_cursor])
            board_cursor += 1
        else:
            state.apply_action(1)
    return state


def profile(pbs):
    """Nonuniform hand-dependent strategy, independent of factor reaches."""
    ids = np.arange(H, dtype=float)
    logits = np.stack((1. + ids % 7, 2. + ids % 5, 3. + ids % 3), axis=1)
    logits *= (1. + ((len(pbs.public_history) + pbs.actor) % 3) * np.arange(3))
    logits[:, [a for a in range(3) if a not in pbs.legal]] = 0
    logits /= logits.sum(1, keepdims=True)
    logits[~pbs.valid_hands] = 0
    return logits


def factors(board=BOARD):
    reach = np.zeros((2, H))
    reach[0, IDS] = (.8, .2, .4, .1, .2, .3)
    reach[1, IDS] = (.45, .3, .15, 1.2, .6, .3)
    reach[:, ~board_mask(board)] = 0
    return reach


def _native_river_oracle(initial, reaches):
    """Enumerate compatible deals, native outcomes and action continuations.

    This oracle never uses evaluator nodes, rank kernels, blocker arithmetic,
    counterfactual backups, or returned targets. A separate scalar recursion
    computes ordinary expected utility for each fully specified deal. Another
    scalar reach product supplies the independently weighted CF labels.
    """
    pbs = PublicBeliefState.from_state(initial)
    strategy_cache = {}
    qsum, regret_sum = defaultdict(lambda: np.zeros((H, 3))), defaultdict(lambda: np.zeros((H, 3)))
    root = np.zeros((2, H))
    def probabilities(state):
        public = PublicBeliefState.from_state(state)
        key = public.public_history
        if key not in strategy_cache:
            strategy_cache[key] = profile(public)
        return key, strategy_cache[key]
    for first, i in zip(SMALL, IDS, strict=True):
        for second, j in zip(SMALL, IDS, strict=True):
            if set(first) & set(second):
                continue
            native = rebuild_public(initial.get_game(), pbs.public_history, pbs.board, (first, second))
            def visit(state, plans):
                if state.is_terminal():
                    return np.asarray(state.returns(), dtype=float) / 100.
                key, pi = probabilities(state)
                actor = state.current_player()
                own, other = (i, j) if actor == 0 else (j, i)
                q = {}
                for action in state.legal_actions():
                    new_plans = plans.copy()
                    new_plans[actor] *= pi[own, action]
                    q[action] = visit(state.child(action), new_plans)
                value = sum(pi[own, action] * payoff for action, payoff in q.items())
                weight = reaches[1-actor, other] * plans[1-actor]
                for action in q:
                    qsum[key][own, action] += weight * q[action][actor]
                    regret_sum[key][own, action] += weight * (q[action][actor] - value[actor])
                return value
            pair_value = visit(native, np.ones(2))
            root[0, i] += reaches[1, j] * pair_value[0]
            root[1, j] += reaches[0, i] * pair_value[1]
    return root, qsum, regret_sum


def test_all_river_decision_targets_match_independent_native_deal_oracle():
    state = state_at()
    reach = factors()
    result = evaluate_public_subtree(PublicBeliefState.from_state(state), profile, reach)
    expected_root, expected_q, expected_regret = _native_river_oracle(state, reach)
    np.testing.assert_allclose(result.root_values[:, IDS], expected_root[:, IDS], atol=3e-12)
    assert len(result.targets) >= 10
    assert {t.pbs.public_history for t in result.targets} == set(expected_q)
    for target in result.targets:
        np.testing.assert_allclose(target.action_values[IDS], expected_q[target.pbs.public_history][IDS], atol=3e-12)
        np.testing.assert_allclose(target.advantages[IDS], expected_regret[target.pbs.public_history][IDS], atol=3e-12)
        np.testing.assert_allclose((target.policy * target.advantages).sum(1), 0., atol=4e-12)
        np.testing.assert_array_equal(target.factor_reach, reach * target.realization_reach)
        assert target.chance_weight == 1.
        assert not target.advantages.flags.writeable
    # The joint-weighted zero-sum identity independently catches signs and
    # accidental use of the acting player's reach inside its CF value.
    assert abs(sum(reach[p] @ result.root_values[p] for p in (0, 1))) < 1e-11


def test_factor_scaling_and_zero_own_reach_do_not_normalize_or_remove_counterfactuals():
    pbs = PublicBeliefState.from_state(state_at())
    reach = factors()
    a = evaluate_public_subtree(pbs, profile, reach)
    scaled = reach.copy()
    scaled[0] *= 7.3
    scaled[1] = 0.
    b = evaluate_public_subtree(pbs, profile, scaled)
    np.testing.assert_allclose(b.root_values[1], 7.3 * a.root_values[1], atol=2e-11)
    np.testing.assert_array_equal(b.root_values[0], 0.)
    assert any(np.max(np.abs(t.advantages)) > 0 for t in b.targets if t.actor == 1)


def test_board_plays_for_every_hand_showdown_ties_are_exactly_zero():
    old = PublicBeliefState.from_state(state_at())
    royal_flush = (32, 36, 40, 44, 48)
    state = rebuild_public(SearchGame(), old.public_history, royal_flush, ((0, 1), (4, 5)))
    pbs = PublicBeliefState.from_state(state)
    reach = np.broadcast_to(pbs.valid_hands, (2, H)).astype(float).copy()
    def check_call(public):
        result = np.zeros((H, 3))
        result[public.valid_hands, 1] = 1.
        return result
    result = evaluate_public_subtree(pbs, check_call, reach)
    np.testing.assert_array_equal(result.root_values, 0.)


def _native_pair_value(state, holes, cache):
    """Scalar native expectation, including real private-conditioned chance."""
    if state.is_terminal():
        return np.asarray(state.returns(), dtype=float) / 100.
    if state.is_chance_node():
        events = state._native.chance_outcomes()
        return sum(prob * _native_pair_value(state.child(card), holes, cache) for card, prob in events)
    pbs = PublicBeliefState.from_state(state)
    key = (pbs.public_history, pbs.board)
    if key not in cache:
        cache[key] = profile(pbs)
    pi = cache[key][HAND_INDEX[tuple(sorted(holes[state.current_player()]))]]
    return sum(pi[action] * _native_pair_value(state.child(action), holes, cache)
               for action in state.legal_actions())


def test_turn_chance_enumeration_matches_44_card_private_deal_oracle():
    state = state_at(4).child(1).child(1)
    assert state.is_chance_node()
    pbs = PublicBeliefState.from_state(state)
    holes = ((0, 1), (48, 49))
    reach = np.zeros((2, H))
    ids = [HAND_INDEX[h] for h in holes]
    reach[0, ids[0]], reach[1, ids[1]] = 2., 3.
    result = evaluate_public_subtree(pbs, profile, reach, chance_mode="enumerate",
                                     record_filter=lambda p: len(p.public_history) == len(pbs.public_history) + 1)
    native = rebuild_public(state.get_game(), pbs.public_history, pbs.board, holes)
    expected = _native_pair_value(native, holes, {})
    np.testing.assert_allclose(result.root_values[[0, 1], ids], expected * (3., 2.), atol=1e-11)
    assert result.diagnostics["river_boards"] == 48
    assert len(result.targets) == 48
    assert all(t.chance_weight == 1. / 44. for t in result.targets)
    assert abs(reach[0] @ result.root_values[0] + reach[1] @ result.root_values[1]) < 1e-11


class _AllCardsOnce:
    def choice(self, available, *, size, replace):
        assert replace and size == 48
        return available.copy()


def test_sampled_public_card_importance_weights_average_to_exact_enumeration():
    state = state_at(4).child(1).child(1)
    pbs = PublicBeliefState.from_state(state)
    reach = factors(pbs.board)
    exact = evaluate_public_subtree(pbs, profile, reach, chance_mode="enumerate", collect_decisions=False)
    # Enumerating a balanced set of 48 iid-outcome possibilities tests the
    # sample weight itself, without a probabilistic/tolerance-flaky assertion.
    sampled = evaluate_public_subtree(pbs, profile, reach, river_samples=48, rng=_AllCardsOnce(),
                                      collect_decisions=False)
    np.testing.assert_allclose(sampled.root_values, exact.root_values, atol=1e-12)
    assert sampled.diagnostics["chance_draws"] == 48
    assert not sampled.targets


def test_complete_turn_betting_and_river_backup_matches_native_private_deal_expectation():
    state = state_at(4)
    pbs = PublicBeliefState.from_state(state)
    holes = ((0, 1), (48, 49))
    ids = [HAND_INDEX[h] for h in holes]
    reach = np.zeros((2, H))
    reach[0, ids[0]], reach[1, ids[1]] = .7, 2.3
    result = evaluate_public_subtree(pbs, profile, reach, chance_mode="enumerate",
        record_filter=lambda p: p.public_history == pbs.public_history)
    actual = rebuild_public(state.get_game(), pbs.public_history, pbs.board, holes)
    cache = {}
    expected = _native_pair_value(actual, holes, cache)
    np.testing.assert_allclose(result.root_values[[0, 1], ids], expected * (2.3, .7), atol=2e-11)
    root = result.targets[0]
    for action in pbs.legal:
        value = _native_pair_value(actual.child(action), holes, cache)
        np.testing.assert_allclose(root.action_values[ids[pbs.actor], action],
                                   value[pbs.actor] * reach[1-pbs.actor, ids[1-pbs.actor]], atol=2e-11)
    assert result.diagnostics["chance_nodes"] > 1
    assert result.diagnostics["river_boards"] == 48


def test_batched_policy_and_filtered_collection_preserve_values():
    class Batch:
        def __init__(self): self.calls = 0
        def many_policies(self, pbss):
            self.calls += 1
            return [profile(p) for p in pbss]
    pbs = PublicBeliefState.from_state(state_at())
    expected = evaluate_public_subtree(pbs, profile, factors(), collect_decisions=False)
    batch = Batch()
    actual = evaluate_public_subtree(pbs, batch, factors(),
        record_filter=lambda p: p.public_history == pbs.public_history, policy_batch_size=7)
    np.testing.assert_array_equal(actual.root_values, expected.root_values)
    assert len(actual.targets) == 1
    assert batch.calls == actual.diagnostics["policy_calls"]
    assert batch.calls < actual.diagnostics["decisions"]


def test_streaming_records_match_retained_records_including_zero_reach_branches():
    pbs = PublicBeliefState.from_state(state_at())
    reach = np.zeros((2, H))
    retained = evaluate_public_subtree(pbs, profile, reach)
    streamed = []
    result = evaluate_public_subtree(pbs, profile, reach, collect_decisions=False,
                                     on_decision=streamed.append)
    assert len(streamed) == len(retained.targets) == result.diagnostics["decisions"]
    assert not result.targets
    for actual, expected in zip(streamed, retained.targets, strict=True):
        assert actual.pbs.public_history == expected.pbs.public_history
        np.testing.assert_array_equal(actual.advantages, expected.advantages)
        np.testing.assert_array_equal(actual.action_values, 0.)


@pytest.mark.parametrize("bad", [np.nan, -1., np.inf])
def test_invalid_factors_fail_before_evaluation(bad):
    reach = factors()
    reach[0, IDS[0]] = bad
    with pytest.raises(ValueError, match="factor"):
        evaluate_public_subtree(PublicBeliefState.from_state(state_at()), profile, reach)


def test_resource_guard_and_invalid_strategy_return_no_partial_labels():
    pbs = PublicBeliefState.from_state(state_at())
    with pytest.raises(RuntimeError, match="no partial labels"):
        evaluate_public_subtree(pbs, profile, factors(), max_nodes=2)
    def broken(public):
        result = profile(public)
        result[IDS[0]] = 0.
        return result
    with pytest.raises(ValueError, match="normalize"):
        evaluate_public_subtree(pbs, broken, factors())
